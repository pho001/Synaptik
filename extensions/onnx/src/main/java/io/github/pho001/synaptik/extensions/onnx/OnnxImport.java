package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.Version;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ExtentEquivalence;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeValues;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.RandomResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TopKResult;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.FlexAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.ExtendedNormalizationOps;
import io.github.pho001.synaptik.tensor.ops.ImageShapeOps;
import io.github.pho001.synaptik.tensor.ops.LinearOps;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RangeOps;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeSliceWindow;
import io.github.pho001.synaptik.tensor.ops.ScalarOps;
import io.github.pho001.synaptik.tensor.ops.UniqueOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.Set;
import java.util.IdentityHashMap;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.BiConsumer;
import java.util.function.BiFunction;
import java.util.function.BiPredicate;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxImport {
    private static final int MIN_IR = 1, MAX_IR = Version.IR_VERSION.getNumber();
    private static final int MIN_OPSET = 1, MAX_OPSET = 28;
    private static final String RNG_NAME = "onnx/rng";
    private static final TensorDescriptor RNG_DESCRIPTOR = new TensorDescriptor(DataType.INT64, Shape.of(2));

    private OnnxImport() {}

    record BatchRepair(boolean enabled, Set<Onnx.BatchShapeConflict> conflicts) {}

    static ModelArtifact convert(ModelProto model, OnnxExternalData external, BatchRepair batchRepair, boolean author) {
        long ir = model.getIrVersion();
        require(ir >= MIN_IR && ir <= MAX_IR, "Supported IR versions are " + MIN_IR + "–" + MAX_IR + ", got " + ir);
        require(model.hasGraph() && model.getUnknownFields().asMap().isEmpty(), "Expected an ONNX model graph");
        if (model.getTrainingInfoCount() != 0) {
            require(ir >= 7, "TrainingInfo requires ONNX IR 7");
            return OnnxTrainingImport.read(model, external);
        }
        var expanded = expand(model);
        var graph = expanded.graph();
        var metadata = metadata(model, graph);
        var configurations = OnnxGraphAnnotations.readConfigurations(model.getConfigurationList(), ir);
        if (OnnxStructuredImport.usesStructuredValues(graph) || OnnxGraphAnnotations.regionsAnnotated(graph)
                || OnnxGradient.hasReplacement(expanded.nodes())) {
            return OnnxStructuredImport.convert(expanded, ir, metadata, configurations, external);
        }
        var constraints = new ShapeConstraints();
        boolean editable = author && model.getFunctionsCount() == 0 && OnnxAuthoring.supports(graph);
        for (;;) {
            try { return convert(expanded, ir, metadata, configurations, constraints, external, batchRepair, editable); }
            catch (RebindShapes rebind) { /* Capture again with the newly proven equal extents. */ }
        }
    }

    static OnnxLocalFunctions.Expanded expand(ModelProto model) {
        for (var declaration : model.getOpsetImportList())
            if (declaration.getDomain().isEmpty() || declaration.getDomain().equals("ai.onnx"))
                checkOpset(declaration.getVersion());
        return OnnxLocalFunctions.expand(model);
    }

    static ModelMetadata metadata(ModelProto model, GraphProto graph) {
        return new ModelMetadata(graph.getName(), model.getProducerName(), model.getProducerVersion(),
                model.getDomain(), model.getModelVersion(), model.getDocString(), properties(model.getMetadataPropsList()),
                graph.getDocString(), properties(graph.getMetadataPropsList()));
    }

    static Map<String, String> properties(List<StringStringEntryProto> entries) {
        if (entries.isEmpty()) return Map.of();
        require(entries.size() <= Onnx.MAX_NODES, "Too many ONNX metadata properties");
        var properties = new LinkedHashMap<String, String>();
        for (var entry : entries) {
            require(entry.hasKey() && entry.hasValue() && entry.getUnknownFields().asMap().isEmpty(), "Invalid ONNX metadata property");
            require(properties.putIfAbsent(entry.getKey(), entry.getValue()) == null, "Duplicate ONNX metadata key: " + entry.getKey());
        }
        return properties;
    }

    private static void checkOpset(long opset) {
        require(opset >= MIN_OPSET && opset <= MAX_OPSET,
                "Supported default-domain opsets are " + MIN_OPSET + "–" + MAX_OPSET + ", got " + opset);
    }

    /** Tensor kernel ports and the scheduled wire and native members. */
    record TensorSource(String name, TensorSchedule schedule, List<ValueInfoProto> inputs, List<ValueInfoProto> outputs,
                        List<ValueInfoProto> valueInfo, List<TensorProto> initializers, List<SparseTensorProto> sparse,
                        Map<String, TensorDescriptor> nativeInputs, NativeBindings bindings,
                        Map<NodeProto, RandomTape> randomTapes,
                        ControlCapture controlCapture, boolean validationOnly) {}

    /** Extra lexical values used by a schedule of already native instructions. */
    record NativeBindings(Map<String, long[]> indices, Map<String, NativeLiteral> literals, String replayEntry) {}

    record RandomTape(String entry, String result, String mask) {}
    record RandomReplay(RandomTape tape, boolean samePoint, boolean chained, List<String> controlPrimal) {}
    record ControlCapture(Set<NodeProto> candidates, Map<NodeProto, List<String>> recorded, Supplier<String> names) {}

    /** An already typed operation scheduled as a kernel, not as an invented serialized node. */
    record NativeInvocation(List<String> inputs, List<String> outputs, OnnxGradientRouting.NativePlan operation) {}

    record RetainedKernel(Map<String, Tensor> expressions, Map<NodeProto, NativeInvocation> invocations,
                          Map<NodeProto, RetainedEffect> random, Map<String, Tensor> buffers,
                          Map<String, NativeLiteral> literals, boolean exactExpressions, boolean wantsDimensionChecks) {}

    sealed interface NativeLiteral {
        TensorDescriptor descriptor();

        record Dense(TensorDescriptor descriptor, OnnxTensor.Literal payload) implements NativeLiteral {}
        record Sparse(TensorDescriptor descriptor, Payload payload) implements NativeLiteral {}
    }

    record AliasPlan() implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var literal = regions.inputLiteral(0);
            if (literal != null) regions.constants.literals.put(regions.context, literal);
            return operands;
        }
    }

    record LiteralPlan(NativeLiteral literal) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(regions.bind(literal));
        }
    }

    interface SamplingPlan {
        RandomResult draw(List<Tensor> operands, GraphRngState state);
    }

    sealed interface RetainedEffect permits NativeRandom, NativeSampling, NativeDropout, PreparedControl {}

    @FunctionalInterface
    private interface ControlPlan {
        OnnxControl.Result lower(List<Tensor> inputs, Map<String, Tensor> captures, Constants constants,
                                 String context, Supplier<Tensor> rng, boolean observe);
    }

    /** A dense control region closed over its translated schedule and lexical port names. */
    record PreparedControl(List<String> inputs, int operandCount, boolean stochastic,
                           boolean foldedSelector, NativeRandom exact, ControlPlan plan) implements RetainedEffect {
        private PreparedControl withExact(NativeRandom tape) {
            return new PreparedControl(inputs, operandCount, stochastic, foldedSelector, tape, plan);
        }

        boolean admits(Set<String> changed, boolean nested) {
            return !foldedSelector || !nested && !changed.contains(inputs.getFirst());
        }

        private OnnxControl.Result lower(List<Tensor> values, Regions regions, Supplier<Tensor> rng, boolean observe) {
            var captures = new HashMap<String, Tensor>(inputs.size());
            for (int i = 0; i < inputs.size(); i++)
                if (!inputs.get(i).isEmpty()) captures.put(inputs.get(i), values.get(i));
            return plan.lower(values.subList(0, operandCount), captures, regions.constants, regions.context, rng, observe);
        }

        private NativeInvocation local(List<String> outputs) {
            return new NativeInvocation(inputs, outputs, (values, regions) -> {
                var result = lower(values, regions, stochastic ? regions.constants::rng : Regions::noRng, false);
                if (result.rng() != null) regions.finishRandom(GraphRngState.fromTensor(result.rng()));
                return result.outputs();
            });
        }

        NativeInvocation replay(List<String> outputs, RandomReplay replay) {
            if (!stochastic) return local(outputs);
            var arguments = new ArrayList<>(inputs);
            if (!replay.chained()) arguments.add(replay.tape().entry());
            var observed = replay.samePoint() && replay.controlPrimal() != null ? replay.controlPrimal() : List.<String>of();
            arguments.addAll(observed);
            int observationStart = inputs.size() + (replay.chained() ? 0 : 1);
            return new NativeInvocation(List.copyOf(arguments), outputs, (values, regions) -> {
                var result = lower(values, regions, replay.chained()
                        ? () -> regions.replayRandom().tensor() : () -> values.get(inputs.size()),
                        replay.controlPrimal() != null);
                if (replay.chained() && result.rng() != null)
                    regions.advanceReplay(GraphRngState.fromTensor(result.rng()));
                if (!observed.isEmpty()) {
                    require(observed.size() == result.primal().size(), "Control primal tape does not match its replay");
                    var recorded = new IdentityHashMap<Tensor, Tensor>(observed.size());
                    for (int i = 0; i < observed.size(); i++)
                        recorded.put(result.primal().get(i), values.get(observationStart + i));
                    regions.recordPrimal(recorded);
                }
                return result.outputs();
            });
        }
    }

    record NativeSampling(List<String> inputs, SamplingPlan plan) implements RetainedEffect {
        NativeInvocation replay(List<String> outputs, RandomReplay replay) {
            var arguments = new ArrayList<>(inputs);
            if (!replay.chained()) arguments.add(replay.tape().entry());
            if (replay.samePoint()) arguments.add(replay.tape().result());
            return new NativeInvocation(List.copyOf(arguments), outputs, (values, regions) -> {
                int next = inputs.size();
                var state = replay.chained() ? regions.replayRandom() : GraphRngState.fromTensor(values.get(next++));
                var draw = plan.draw(values.subList(0, inputs.size()), state);
                if (replay.chained()) regions.advanceReplay(draw.nextState());
                if (replay.samePoint()) regions.recordPrimal(Map.of(draw.output(), values.get(next)));
                return List.of(draw.output());
            });
        }
    }

    record NativeDropout(List<String> inputs, DropoutPlan plan) implements RetainedEffect {
        NativeInvocation replay(List<String> outputs, RandomReplay replay) {
            var arguments = new ArrayList<>(inputs);
            if (!replay.chained()) arguments.add(replay.tape().entry());
            if (replay.samePoint()) {
                arguments.add(replay.tape().result());
                arguments.add(replay.tape().mask());
            }
            return new NativeInvocation(List.copyOf(arguments), outputs, (values, regions) -> {
                int next = inputs.size();
                var state = replay.chained() ? regions.replayRandom() : GraphRngState.fromTensor(values.get(next++));
                var draw = draw(values, state);
                if (replay.chained()) regions.advanceReplay(draw.nextState());
                if (replay.samePoint())
                    regions.recordPrimal(Map.of(draw.output(), values.get(next), draw.mask(), values.get(next + 1)));
                return publications(values.getFirst(), draw, outputs);
            });
        }

        private RandomOps.DynamicDropoutResult draw(List<Tensor> values, GraphRngState state) {
            var input = values.getFirst();
            var ratio = inputs.size() > 1 ? values.get(1) : null;
            var mode = inputs.size() > 2 ? values.get(2) : null;
            var format = checkedDropoutInput(input, plan.opset());
            var encodedRatio = ratio != null && checkedDropoutRatio(ratio, plan.opset());
            if (mode != null) checkDropoutMode(mode);
            return plan.draw(input, ratio, mode, state, format, encodedRatio);
        }

        private List<Tensor> publications(Tensor input, RandomOps.DynamicDropoutResult draw, List<String> outputs) {
            if (outputs.size() == 1) return List.of(draw.output());
            return Arrays.asList(draw.output(), outputs.get(1).isEmpty() ? null : plan.mask(input, draw.mask()));
        }
    }

    /** A closed native primal: the final formal is the RNG cursor, not an implicit state slot. */
    record NativeRandom(List<String> inputs, List<Tensor> buffers, FunctionBody primal,
                        Set<String> foldedOperands, Set<String> invariantScalars) implements RetainedEffect {
        FunctionBody rebind(Set<String> changed, Function<String, TensorDescriptor> point, boolean portable) {
            IdentityHashMap<Tensor, Tensor> replacements = null;
            for (int i = 0; i < inputs.size(); i++) {
                var name = inputs.get(i);
                if (!changed.contains(name)) continue;
                if (foldedOperands.contains(name)) return null;
                var actual = point.apply(name);
                // A loop's limit and condition also have a scalar ABI when produced in the slice.
                if (actual == null && invariantScalars.contains(name)) continue;
                if (actual == null) return null;
                var formal = primal.formals().get(i);
                if (formal.descriptor().equals(actual)) continue;
                if (!portable) return null;
                if (replacements == null) replacements = new IdentityHashMap<>();
                replacements.put(formal, Tensor.input(actual));
            }
            if (replacements == null) return primal;
            try {
                var pointInputs = replacements;
                var formals = primal.formals().stream().map(formal -> pointInputs.getOrDefault(formal, formal)).toList();
                return FunctionBody.recomputing(formals, TensorExpressions.reinfer(primal.outputs(), pointInputs));
            } catch (IllegalArgumentException incompatible) {
                // Embedded geometry in a native producer may still require specialization.
                return null;
            }
        }

        NativeInvocation replay(List<String> outputs, RandomReplay replay, List<String> stored, FunctionBody rebound) {
            var arguments = new ArrayList<>(inputs);
            arguments.addAll(stored);
            var tape = replay.tape();
            if (!replay.chained()) arguments.add(tape.entry());
            var observed = replay.samePoint() ? replay.controlPrimal() : List.<String>of();
            arguments.addAll(observed);
            return new NativeInvocation(List.copyOf(arguments), outputs, (values, regions) -> {
                int next = inputs.size() + stored.size();
                var operands = new ArrayList<>(values.subList(0, next));
                operands.add(replay.chained() ? regions.replayRandom().tensor() : values.get(next++));
                var results = TensorExpressions.inline(rebound, operands);
                int count = outputs.size();
                if (replay.chained()) regions.advanceReplay(GraphRngState.fromTensor(results.get(count)));
                if (!observed.isEmpty()) {
                    var recorded = new IdentityHashMap<Tensor, Tensor>(observed.size());
                    for (int i = 0; i < observed.size(); i++) recorded.put(results.get(count + 1 + i), values.get(next + i));
                    regions.recordPrimal(recorded);
                }
                return results.subList(0, count);
            });
        }
    }

    /** Initial wire import or replay of already imported native invocations. */
    record TensorSchedule(List<NodeProto> nodes, List<NativeInvocation> natives) {
        TensorSchedule(List<NodeProto> nodes) { this(nodes, List.of()); }

        static TensorSchedule nativeOnly(NativeInvocation invocation) {
            return new TensorSchedule(List.of(), List.of(invocation));
        }

        int size() { return nodes.size() + natives.size(); }

        static final class Builder {
            private final List<NativeInvocation> natives = new ArrayList<>();

            void add(NativeInvocation invocation) { natives.add(invocation); }
            TensorSchedule build() { return new TensorSchedule(List.of(), natives); }
        }
    }

    static ModelArtifact tensorKernel(TensorSource source, Map<NodeProto, OnnxLocalFunctions.Node> nodes,
                                      long ir, List<GraphAnnotations.DeviceConfiguration> configurations,
                                      OnnxExternalData external,
                                      Consumer<RetainedKernel> retain) {
        var constraints = new ShapeConstraints();
        for (;;) {
            try { return convert(source, nodes, ir, null, configurations, constraints, external, true, retain, null, false); }
            catch (RebindShapes rebind) { /* Capture again with the newly proven equal extents. */ }
        }
    }

    private static ModelArtifact convert(OnnxLocalFunctions.Expanded expanded, long ir, ModelMetadata metadata,
                                         List<GraphAnnotations.DeviceConfiguration> configurations,
                                         ShapeConstraints constraints, OnnxExternalData external, BatchRepair batchRepair, boolean author) {
        var graph = expanded.graph();
        require(graph.getQuantizationAnnotationCount() == 0 && graph.getUnknownFields().asMap().isEmpty(),
                "Quantization annotations are unsupported");
        return convert(new TensorSource(graph.getName(), new TensorSchedule(graph.getNodeList()), graph.getInputList(), graph.getOutputList(),
                        graph.getValueInfoList(), graph.getInitializerList(), graph.getSparseInitializerList(),
                        Map.of(), null, Map.of(), null, false),
                expanded.nodes(), ir, metadata, configurations, constraints, external, false, null, batchRepair, author);
    }

    private static ModelArtifact convert(TensorSource graph, Map<NodeProto, OnnxLocalFunctions.Node> contexts, long ir,
                                         ModelMetadata metadata, List<GraphAnnotations.DeviceConfiguration> configurations,
                                         ShapeConstraints constraints, OnnxExternalData external, boolean kernel,
                                         Consumer<RetainedKernel> retain, BatchRepair batchRepair, boolean author) {
        require(!graph.name().isEmpty() && !graph.outputs().isEmpty(), "Graph needs a name and at least one output");
        var schedule = graph.schedule();
        require(schedule.size() <= Onnx.MAX_NODES && graph.inputs().size() <= Onnx.MAX_NODES
                        && graph.outputs().size() <= Onnx.MAX_NODES
                        && (long) graph.initializers().size() + graph.sparse().size() <= Onnx.MAX_NODES,
                "ONNX graph exceeds the 10,000-entry limit");

        var publicInputs = new LinkedHashMap<String, ValueInfoProto>();
        for (var input : graph.inputs()) {
            String name = input.getName();
            require(!name.isEmpty() && publicInputs.putIfAbsent(name, input) == null,
                    "Empty or duplicate value definition: " + name);
        }
        var defaultStates = new HashMap<String, String>();
        var bindings = graph.bindings();
        var liveOutputs = graph.outputs();
        var constants = new Constants(graph.name(), schedule, liveOutputs, contexts, constraints, external, ir);
        if (retain != null || author) constants.retainedInvocations = new IdentityHashMap<>();
        if (retain != null) constants.retainedRandom = new IdentityHashMap<>();
        constants.randomTapes = graph.randomTapes();
        constants.controlCapture = graph.controlCapture();
        var dimensions = constants.symbols;
        var values = new HashMap<String, Tensor>();
        for (var initializer : graph.initializers()) {
            var name = initializer.getName();
            var info = publicInputs.remove(name);
            String defaultState = ir >= 4 && info != null ? constants.nextBufferName() : null;
            var tensor = constants.bind(initializer, constants.scope + "/" + name, defaultState);
            if (ir <= 3) {
                require(info != null, "ONNX IR through 3 requires a matching graph input for initializer " + name);
                checkAnnotation(info, tensor.descriptor(), constants);
            } else if (info != null) {
                addDefault(info, tensor, defaultState, constants, defaultStates);
            }
            define(values, name, tensor);
        }
        require(ir >= 6 || graph.sparse().isEmpty(), "Sparse initializers require ONNX IR 6");
        for (var initializer : graph.sparse()) {
            var name = initializer.getValues().getName();
            var info = publicInputs.remove(name);
            require(!name.isEmpty(), "Sparse initializer needs a name");
            String defaultState = info == null ? null : constants.nextBufferName();
            var tensor = constants.bindSparse(initializer, name, constants.scope + "/" + name, defaultState);
            if (info != null) addDefault(info, tensor, defaultState, constants, defaultStates);
            define(values, name, tensor);
        }
        var orderedInputs = new ArrayList<Tensor>();
        publicInputs.forEach((name, info) -> {
            var descriptor = graph.nativeInputs().get(name);
            if (descriptor == null) descriptor = inputDescriptor(info, dimensions, constraints);
            else if (descriptor.shape().isRanked()) {
                var shape = descriptor.shape();
                Dimension[] resolved = null;
                for (int i = 0; i < shape.rank(); i++) {
                    var axis = shape.dimension(i);
                    var representative = constraints.resolve(axis);
                    if (axis instanceof DynamicDimension dynamic) dimensions.putIfAbsent(dynamic.symbol(), representative);
                    if (!axis.equals(representative)) {
                        if (resolved == null) resolved = shape.dimensions().toArray(Dimension[]::new);
                        resolved[i] = representative;
                    }
                }
                if (resolved != null) descriptor = descriptor.withShape(Shape.ofDimensions(resolved));
            }
            var tensor = Tensor.input(descriptor);
            if (descriptor.shape().isRanked()) constants.inputAxes.addAll(descriptor.shape().dimensions());
            define(values, name, tensor);
            orderedInputs.add(tensor);
        });
        if (bindings != null) {
            if (bindings.replayEntry() != null)
                constants.replayCursor = GraphRngState.fromTensor(lookup(values, bindings.replayEntry()));
            bindings.indices().forEach((name, indices) -> define(values, name, constants.bindIndices(name, indices)));
            bindings.literals().forEach((name, literal) -> define(values, name, constants.bind(name, literal)));
        }
        var used = new HashSet<String>();
        var ranks = nodeRanks(graph.valueInfo());
        for (var info : liveOutputs) {
            used.add(info.getName());
            rememberRank(ranks, info);
        }
        if (schedule.nodes().isEmpty()) readNatives(schedule.natives(), ranks, values, constants);
        else readNodes(schedule.nodes(), ranks, used, values, constants);
        var annotations = new TopLevelAnnotations(constants, batchRepair, orderedInputs);
        if (constants.runtimeDependent || !constants.runtimeExtents.isEmpty()) {
            for (var info : graph.outputs()) annotations.trackRuntimeOwner(values.get(info.getName()));
            for (var info : graph.valueInfo()) {
                if (info.getType().getTensorType().hasShape()) annotations.trackRuntimeOwner(values.get(info.getName()));
            }
        }
        for (var info : graph.valueInfo()) {
            var value = values.get(info.getName());
            if (value != null && info.getType().hasTensorType() && info.getType().getTensorType().hasShape())
                annotations.check(info, value.descriptor(), false);
        }
        var outputs = new ArrayList<Tensor>();
        var published = new HashSet<Tensor>();
        var publishedPorts = graph.validationOnly() && !constants.extraPublications.isEmpty()
                ? List.<ValueInfoProto>of() : graph.outputs();
        for (var info : publishedPorts) {
            var output = lookup(values, info.getName());
            if (!kernel || info.hasType()) annotations.check(info, output.descriptor(), true);
            published.add(output);
            outputs.add(output);
        }
        for (var entry : constants.extraPublications.entrySet()) {
            require(kernel && !values.containsKey(entry.getKey()), "Invalid private kernel publication " + entry.getKey());
            var value = entry.getValue();
            // A kernel may expose the entry snapshot to its enclosing structured region,
            // but the mutable state binding itself must not be a forward output.
            published.add(value);
            outputs.add(value != constants.rngInput && value != constants.rngCurrent ? value : value.contiguous());
        }
        boolean effectOnly = graph.validationOnly() && constants.rngCurrent != null && constants.extraPublications.isEmpty();
        if (effectOnly) outputs.clear();
        int publicOutputCount = outputs.size();
        if (!effectOnly) {
            for (var root : annotations.validationRoots) if (published.add(root)) outputs.add(root);
        }
        var projection = OnnxGraphAnnotations.select(schedule.nodes(), values, ir);
        var live = constants.retainUsedWeights(outputs, projection.selected(), defaultStates.values());
        var schema = new StateSchema(constants.entries);
        // Model capture binds state inputs in schema order, including initializer_10 before initializer_2.
        for (var entry : schema.entries()) orderedInputs.add(constants.weights.get(entry.name()));
        var updates = constants.rngCurrent == null ? Map.<String, Tensor>of() : Map.of(RNG_NAME, constants.rngCurrent);
        var request = effectOnly ? null : CaptureRequest.forward(outputs).withInputs(orderedInputs);
        StatefulGraph inference;
        GraphAnnotations graphAnnotations = null;
        Map<Tensor, ValueId> captured = Map.of();
        Graph authoredGraph = null;
        if (projection.selected().isEmpty() && !author) {
            inference = effectOnly ? StateCapture.captureUpdates(orderedInputs, schema, constants.weights, updates)
                    : StateCapture.capture(request, schema, constants.weights, updates);
            if (!configurations.isEmpty()) graphAnnotations = new GraphAnnotations(Map.of(), configurations);
        } else {
            var selected = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            selected.addAll(projection.selected());
            if (author) selected.addAll(values.values());
            var mapped = effectOnly
                    ? StateCapture.captureUpdatesWithValues(orderedInputs, schema, constants.weights, updates, selected)
                    : StateCapture.captureForwardWithValues(request, schema, constants.weights, updates, selected);
            captured = mapped.values();
            inference = mapped.graph();
            var executable = inference.graph().graph();
            var extra = new LinkedHashSet<Tensor>();
            boolean extendAnnotations = !captured.keySet().containsAll(projection.selected());
            if (!extendAnnotations)
                graphAnnotations = projection.resolve(executable, captured, configurations, Optional.empty());
            if (author) {
                // Replay private roots in declaration order, just like revision capture. A live multi-output
                // use may have separate producers for the results omitted from the public signature.
                for (var node : schedule.nodes()) {
                    boolean tuple = node.getOutputCount() > 1 && !node.getOpType().equals("Dropout")
                            && node.getOutputList().stream()
                            .map(values::get).anyMatch(live::contains);
                    for (String name : node.getOutputList()) {
                        var value = values.get(name);
                        if (value != null && (tuple || live.contains(value)) && !captured.containsKey(value))
                            extra.add(value);
                    }
                }
            }
            // A private sibling can depend on an initializer pruned from the public program.
            // Keep the original program in that case, without resurrecting state solely for editing.
            if (!extra.isEmpty() && !closedOverInputs(extra, live, orderedInputs)) {
                author = false;
                extra.clear();
            }
            if (extendAnnotations) {
                for (var value : projection.selected()) if (!captured.containsKey(value)) extra.add(value);
            }
            if (!extra.isEmpty()) {
                // Visit the original publications first so private expressions append without renumbering.
                var roots = new ArrayList<>(outputs);
                roots.addAll(updates.values());
                roots.addAll(extra);
                var retained = StateCapture.captureForwardWithValues(CaptureRequest.forward(roots).withInputs(orderedInputs),
                        schema, constants.weights, Map.of(), selected);
                var expandedGraph = retained.graph().graph().graph();
                var exportGraph = new Graph(expandedGraph.values(), expandedGraph.nodes(), expandedGraph.inputs(), executable.outputs());
                if (author) {
                    authoredGraph = exportGraph;
                    captured = retained.values();
                }
                if (extendAnnotations)
                    graphAnnotations = projection.resolve(exportGraph, retained.values(), configurations, Optional.of(exportGraph));
            }
        }
        if (outputs.size() != publicOutputCount)
            inference = new StatefulGraph(inference.graph(), inference.schema(), inference.bindings(), publicOutputCount);
        var operands = GraphSpecializer.shapeValueInputs(inference.graph());
        if (!operands.isEmpty()) {
            var inputIds = new HashSet<>(inference.graph().graph().inputs());
            var computed = operands.stream().filter(id -> !inputIds.contains(id)).toList();
            if (!computed.isEmpty()) GraphSpecializer.shapeValueGraph(inference.graph(), computed);
        }
        var program = new ModelProgram(inference, Optional.empty(), annotations.bindings).withPortNames(
                List.copyOf(publicInputs.keySet()),
                effectOnly ? List.of() : java.util.stream.Stream.concat(publishedPorts.stream().map(ValueInfoProto::getName),
                        constants.extraPublications.keySet().stream()).toList());
        if (metadata != null) program = program.withMetadata(metadata);
        if (!defaultStates.isEmpty()) {
            var defaults = new ArrayList<ModelProgram.InputDefault>(defaultStates.size());
            for (int position = 0; position < graph.inputs().size(); position++) {
                String name = graph.inputs().get(position).getName();
                var state = defaultStates.get(name);
                if (state != null) defaults.add(new ModelProgram.InputDefault(position, name, state));
            }
            program = program.withInputDefaults(defaults);
        }
        if (graphAnnotations != null && (!graphAnnotations.nodes().isEmpty() || !graphAnnotations.configurations().isEmpty()))
            program = program.withAnnotations(graphAnnotations);
        try {
            // Validate every sidecar before allocating snapshot storage, including for pruned state slots.
            for (var entry : constants.externalSlices.entrySet()) {
                try { entry.getKey().validate(); }
                catch (IOException failure) { throw contextual(entry.getValue(), failure); }
            }
            var snapshot = StateSnapshot.read(schema, (entry, destination) ->
                    constants.payloads.get(entry.name()).write(destination));
            if (retain != null) {
                var literals = new HashMap<String, NativeLiteral>();
                for (var initializer : graph.initializers()) {
                    var name = initializer.getName();
                    var literal = constants.nativeLiteral(name, values.get(name));
                    if (literal != null) literals.put(name, literal);
                }
                for (var initializer : graph.sparse()) {
                    var name = initializer.getValues().getName();
                    var literal = constants.nativeLiteral(name, values.get(name));
                    if (literal != null) literals.put(name, literal);
                }
                // Kernel dimension pins are not transferred with a detached expression.
                // Decoded literals have their own concrete descriptors and remain reusable.
                if (annotations.bindings.isEmpty()) {
                    boolean exact = schema.entries().stream().noneMatch(entry -> entry.role() == StateRole.RNG);
                    Map<String, Tensor> buffers = constants.weights;
                    if (!constants.defaultLeaves.isEmpty()) {
                        buffers = new LinkedHashMap<>(buffers);
                        buffers.values().removeIf(constants.defaultLeaves::contains);
                    }
                    retain.accept(new RetainedKernel(Collections.unmodifiableMap(values), constants.retainedInvocations,
                            constants.retainedRandom, Collections.unmodifiableMap(buffers), literals, exact, false));
                } else {
                    // Declarative sampling parameters and standalone literal descriptors
                    // do not inherit dimension pins from the captured kernel.
                    constants.retainedRandom.values().removeIf(effect ->
                            effect instanceof NativeRandom || effect instanceof PreparedControl);
                    if (!literals.isEmpty() || !constants.retainedRandom.isEmpty() || !constants.retainedInvocations.isEmpty())
                        retain.accept(new RetainedKernel(Map.of(), constants.retainedInvocations, constants.retainedRandom,
                                Map.of(), literals, false, true));
                }
            }
            var artifact = new ModelArtifact(program, snapshot);
            if (!author || !updates.isEmpty() || outputs.size() != publicOutputCount) return artifact;
            return OnnxAuthoring.finish(artifact, schedule.nodes(), values, captured, constants.retainedInvocations,
                    constants.literals, constants.shapes, authoredGraph == null ? inference.graph().graph() : authoredGraph);
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }

    private static void addDefault(ValueInfoProto info, Tensor tensor, String stateName, Constants constants,
                                   Map<String, String> defaults) {
        require(annotation(info).getDimList().stream().allMatch(TensorShapeProto.Dimension::hasDimValue),
                "Overridable initializer needs a fixed input shape: " + info.getName());
        checkAnnotation(info, tensor.descriptor(), constants);
        defaults.put(info.getName(), stateName);
    }

    private static IOException contextual(String context, IOException failure) {
        return new IOException(context + ": " + failure.getMessage(), failure);
    }

    private static boolean closedOverInputs(Set<Tensor> extra, Set<Tensor> live, List<Tensor> inputs) {
        var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        seen.addAll(inputs);
        var pending = new ArrayDeque<>(extra);
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (live.contains(value) || !seen.add(value)) continue;
            var expression = value.provenance();
            if (expression.isEmpty()) return false;
            pending.addAll(expression.get().producer().inputs());
        }
        return true;
    }

    private static String nodeLabel(int index, NodeProto node) {
        String label = node.getName().isEmpty() ? "" : " (" + node.getName() + ")";
        return "node #" + index + label + " " + node.getOpType();
    }

    private static String nodeSource(int index, NodeProto node, OnnxLocalFunctions.Node semantics) {
        return nodeLabel(index, node) + " [" + semantics.path() + "]";
    }

    private static void readNodes(GraphProto graph, Map<String, Tensor> values, Constants constants) {
        readNodes(graph.getNodeList(), graph.getOutputList(), graph.getValueInfoList(), values, constants);
    }

    private static void chargeNodes(Constants constants, int count) {
        constants.root.nodes += count;
        require(constants.root.nodes <= Onnx.MAX_NODES, "ONNX graph exceeds the 10,000-entry limit across all regions");
    }

    private static void lowerNative(OnnxGradientRouting.NativePlan plan, List<String> inputs, List<String> outputs,
                                    Map<String, Tensor> values, Constants constants, Map<String, Integer> ranks) {
        var operands = inputs.stream().map(name -> name.isEmpty() ? null : lookup(values, name)).toList();
        var name = outputs.getFirst();
        var results = plan.lower(operands, new Regions(constants, name, ranks.getOrDefault(name, -1), inputs, ranks));
        require(results.size() == outputs.size(), "Native gradient routing result count mismatch");
        for (int at = 0; at < results.size(); at++) {
            var output = outputs.get(at);
            if (output.isEmpty()) continue;
            var result = results.get(at);
            trackNativeExtents(result, operands, constants);
            trackRuntimeControl(result, constants);
            define(values, output, result);
        }
    }

    private static void readNodes(List<NodeProto> nodes, List<ValueInfoProto> outputs, List<ValueInfoProto> annotations,
                                  Map<String, Tensor> values, Constants constants) {
        var used = new HashSet<String>();
        outputs.forEach(output -> used.add(output.getName()));
        readNodes(nodes, outputs, annotations, used, values, constants);
    }

    private static void readNodes(List<NodeProto> nodes, List<ValueInfoProto> outputs, List<ValueInfoProto> annotations,
                                  HashSet<String> used, Map<String, Tensor> values, Constants constants) {
        var ranks = nodeRanks(annotations);
        for (var info : outputs) rememberRank(ranks, info);
        readNodes(nodes, ranks, used, values, constants);
    }

    private static Map<String, Integer> nodeRanks(List<ValueInfoProto> annotations) {
        var ranks = new HashMap<String, Integer>();
        for (var info : annotations) rememberRank(ranks, info);
        return ranks;
    }

    private static void readNatives(List<NativeInvocation> invocations, Map<String, Integer> ranks,
                                    Map<String, Tensor> values, Constants constants) {
        chargeNodes(constants, invocations.size());
        for (var invocation : invocations) {
            try {
                lowerNative(invocation.operation(), invocation.inputs(), invocation.outputs(), values, constants, ranks);
            } catch (UncheckedIOException failure) {
                throw new UncheckedIOException(contextual("Native tensor replay " + invocation.outputs(), failure.getCause()));
            } catch (IllegalArgumentException | IllegalStateException | ArithmeticException | IndexOutOfBoundsException failure) {
                throw new IllegalArgumentException("Native tensor replay " + invocation.outputs() + ": " + failure.getMessage(), failure);
            }
        }
    }

    private static void readNodes(List<NodeProto> nodes, Map<String, Integer> ranks, HashSet<String> used,
                                  Map<String, Tensor> values, Constants constants) {
        chargeNodes(constants, nodes.size());
        var denseUses = new HashSet<>(used);
        nodes.reversed().forEach(node -> {
            var inputs = node.getInputList();
            used.addAll(inputs);
            if (OnnxGradient.matches(node)) {
                OnnxGradient.addReferences(node, used);
                if (constants.loopIndex != null) OnnxGradient.addReferences(node, denseUses);
            }
            if (constants.loopIndex != null) {
                boolean standard = node.getDomain().isEmpty();
                boolean forwards = (constants.nodeContexts.get(node).alias() || standard && node.getOpType().equals("Identity"))
                        && node.getOutputCount() == 1 && !denseUses.contains(node.getOutput(0));
                var kind = node.getOpType();
                boolean readsWindow = standard && (kind.equals("Shape") || kind.equals("Size") || OnnxReduction.supports(kind));
                int first = !inputs.isEmpty() && (forwards || readsWindow) ? 1 : 0;
                denseUses.addAll(inputs.subList(first, inputs.size()));
            }
            for (var child : subgraphs(node)) {
                var captures = freeNames(child);
                used.addAll(captures);
                denseUses.addAll(captures);
            }
        });
        for (int i = 0; i < nodes.size(); i++) {
            var node = nodes.get(i);
            var semantics = constants.nodeContexts.get(node);
            long opset = semantics.opset();
            try {
                if (semantics.alias()) {
                    String input = node.getInput(0), output = node.getOutput(0);
                    define(values, output, lookup(values, input));
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                                new AliasPlan()));
                    var literal = constants.literals.get(input);
                    if (literal != null) constants.literals.put(output, literal);
                    continue;
                }
                require(node.getUnknownFields().asMap().isEmpty(), "Unsupported ONNX node fields");
                require(node.getOverload().isEmpty(), "Unknown ONNX operator overload: " + node.getOverload());
                require(constants.parent == null || node.getDeviceConfigurationsCount() == 0,
                        "ONNX device configurations inside regions are unsupported");
                boolean ml = node.getDomain().equals("ai.onnx.ml");
                boolean preview = node.getDomain().equals("ai.onnx.preview");
                boolean gradient = OnnxGradient.matches(node);
                if (ml || preview || node.getDomain().equals("ai.onnx.preview.training")) {
                    List<Tensor> results;
                    if (gradient) {
                        var invocation = OnnxGradient.prepare(node, opset, name -> ranks.getOrDefault(name, -1));
                        if (constants.retainedInvocations != null && constants.rngInput == null)
                            constants.retainedInvocations.put(node, invocation);
                        var coordinates = invocation.inputs().stream().map(name -> lookup(values, name)).toList();
                        results = invocation.operation().lower(coordinates, new Regions(constants, node.getOutput(0), -1));
                    } else {
                        var operands = node.getInputList().stream().map(name -> name.isEmpty() ? null : lookup(values, name)).toList();
                        results = ml ? OnnxMl.read(node, operands, opset, constants.retainedInvocations == null ? null
                                : plan -> constants.retainedInvocations.put(node,
                                        new NativeInvocation(node.getInputList(), node.getOutputList(), plan)))
                                : preview ? List.of(flexAttention(node, operands, opset, values, constants, nodeLabel(i, node)))
                                : lowerRetainedOutputs(node, operands, constants, -1, OnnxTrainingOps.decode(node, opset));
                    }
                    require(results.size() == node.getOutputCount() && (gradient || node.getOutputList().stream().noneMatch(String::isEmpty)),
                            "Unexpected output count for " + node.getDomain() + "::" + node.getOpType());
                    for (int j = 0; j < results.size(); j++) {
                        if (gradient && node.getOutput(j).isEmpty()) continue;
                        var output = results.get(j);
                        Onnx.checkTensorShape(output.descriptor());
                        if (!output.descriptor().shape().isRanked()) constants.runtimeDependent = true;
                        define(values, node.getOutput(j), output);
                    }
                    continue;
                }
                require(node.getDomain().isEmpty(), "Unsupported operator domain: " + node.getDomain());
                checkOpset(opset);
                if (resolvesLiteralInputs(node, opset))
                    constants.resolveLiteralInputs(node, values);
                if (node.getOpType().equals("If")) {
                    require(node.getInputCount() == 1 && node.getOutputCount() > 0
                                    && node.getOutputList().stream().noneMatch(String::isEmpty),
                            "If requires one condition and named outputs");
                    var condition = lookup(values, node.getInput(0));
                    var attrs = attributes(node, opset);
                    var yes = regionGraph(attrs, "then_branch");
                    var no = regionGraph(attrs, "else_branch");
                    require(yes.getOutputCount() == node.getOutputCount() && no.getOutputCount() == node.getOutputCount(),
                            "If branch output counts must match the node");
                    String context = nodeLabel(i, node);
                    var tape = constants.controlTape(node);
                    var result = conditional(node, condition, yes, no, values, constants, context, constants::rng, tape != null);
                    constants.observeControl(node, tape, result, values);
                    if (result.rng() != null) constants.rngCurrent = result.rng();
                    for (int j = 0; j < result.outputs().size(); j++) {
                        var output = result.outputs().get(j);
                        trackRuntimeControl(output, constants);
                        Onnx.checkTensorShape(output.descriptor());
                        define(values, node.getOutput(j), output);
                    }
                    continue;
                }
                if (node.getOpType().equals("Scan") || node.getOpType().equals("Loop")) {
                    boolean scan = node.getOpType().equals("Scan");
                    require(!scan || opset >= 8, "Scan requires opset 8 or later");
                    require(node.getOutputCount() > 0 && node.getOutputList().stream().noneMatch(String::isEmpty),
                            "Control-flow outputs must be named");
                    var attrs = attributes(node, opset);
                    var body = regionGraph(attrs, "body");
                    String context = nodeLabel(i, node) + "/body";
                    var inputs = node.getInputList().stream().map(name -> name.isEmpty() ? null : lookup(values, name)).toList();
                    var tape = constants.controlTape(node);
                    var result = recurrence(node, scan, opset, attrs, body, inputs, values, constants, context,
                            constants::rng, tape != null);
                    constants.observeControl(node, tape, result, values);
                    if (result.rng() != null) constants.rngCurrent = result.rng();
                    require(result.outputs().size() == node.getOutputCount(), "Control-flow output count disagrees with body");
                    for (int j = 0; j < result.outputs().size(); j++) {
                        var output = result.outputs().get(j);
                        trackRuntimeControl(output, constants);
                        Onnx.checkTensorShape(output.descriptor());
                        define(values, node.getOutput(j), output);
                    }
                    continue;
                }
                var operator = node.getOpType();
                if (operator.equals("CausalConvWithState") || operator.equals("NegativeLogLikelihoodLoss")
                        || operator.equals("SoftmaxCrossEntropyLoss")) {
                    var names = node.getOutputList();
                    var attrs = attributes(node, opset);
                    var plan = operator.equals("CausalConvWithState") ? OnnxCausalConvolution.decode(names, attrs, opset)
                            : OnnxLoss.decode(operator, names, attrs, opset);
                    publishRetained(node, values, constants, ranks, plan);
                    continue;
                }
                if (operator.equals("Attention") || operator.equals("RotaryEmbedding") || operator.equals("SwiGLU")
                        || operator.equals("LinearAttention")) {
                    var attrs = attributes(node, opset);
                    var plan = operator.equals("Attention") ? OnnxAttention.decode(node.getOutputList(), attrs, opset)
                            : OnnxTransformer.decode(node, attrs, opset);
                    publishRetained(node, values, constants, ranks, plan);
                    continue;
                }
                if (OnnxRecurrent.Kind.supports(node.getOpType())) {
                    var plan = OnnxRecurrent.decode(OnnxRecurrent.Kind.valueOf(node.getOpType()),
                            node.getOutputList(), attributes(node, opset), opset);
                    publishRetained(node, values, constants, ranks, plan);
                    continue;
                }
                if (node.getOpType().equals("Dropout")) {
                    dropout(node, values, constants, used, opset);
                    continue;
                }
                String normalization = node.getOpType();
                if (normalization.equals("BatchNormalization") || normalization.equals("InstanceNormalization")
                        || normalization.equals("GroupNormalization") || normalization.equals("LayerNormalization")
                        || normalization.equals("RMSNormalization")) {
                    var attrs = attributes(node, opset);
                    var names = node.getOutputList();
                    var plan = switch (normalization) {
                        case "BatchNormalization" -> OnnxBatchNormalization.decode(names, attrs, opset);
                        case "LayerNormalization", "RMSNormalization" -> OnnxAxisNormalization.decode(normalization, names, attrs, opset);
                        default -> OnnxChannelNormalization.decode(normalization, names, attrs, opset);
                    };
                    publishRetained(node, values, constants, ranks, plan);
                    continue;
                }
                if (OnnxQuantized.supports(node.getOpType())) {
                    var plan = OnnxQuantized.decode(node.getOpType(), node.getInputList(), node.getOutputList(), attributes(node, opset), opset);
                    publishRetained(node, values, constants, ranks, plan);
                    continue;
                }
                if (node.getOpType().equals("TopK")) {
                    require(node.getInputCount() == (opset < 10 ? 1 : 2) && node.getOutputCount() == 2
                                    && node.getOutputList().stream().noneMatch(String::isEmpty),
                            "TopK requires both Values and Indices");
                    var attrs = attributes(node, opset);
                    var input = lookup(values, node.getInput(0));
                    var count = opset < 10 ? null : lookup(values, node.getInput(1));
                    long fixed = 0;
                    if (opset < 10) {
                        fixed = integerAttribute(attrs.get("k"), 0);
                        require(fixed > 0, "TopK K must be positive");
                    } else if (constants.literals.containsKey(node.getInput(1))) {
                        var length = OnnxShapeOps.vector(node, constants.literals, 1);
                        require(length.length == 1, "TopK K must be a one-element INT64 vector");
                        fixed = length[0];
                        require(fixed > 0, "TopK K must be positive");
                    }
                    var plan = new TopKPlan(Math.toIntExact(integerAttribute(attrs.get("axis"), -1)),
                            OnnxReduction.flag(attrs, "largest", 1), fixed, opset);
                    // ONNX leaves sorted=0 unspecified; publish a deterministic, spec-conforming order.
                    OnnxReduction.flag(attrs, "sorted", 1);
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    var results = plan.apply(input, count, fixed, constants);
                    for (int j = 0; j < results.size(); j++) {
                        var result = results.get(j);
                        Onnx.checkTensorShape(result.descriptor());
                        define(values, node.getOutput(j), result);
                    }
                    continue;
                }
                if (node.getOpType().equals("Unique")) {
                    require(opset >= 11, "Unique requires opset 11");
                    require(node.getInputCount() == 1 && !node.getInput(0).isEmpty()
                                    && node.getOutputCount() >= 1 && node.getOutputCount() <= 4 && !node.getOutput(0).isEmpty(),
                            "Unique needs one input, Y and up to three optional outputs");
                    var input = lookup(values, node.getInput(0));
                    var attrs = attributes(node, opset);
                    var axis = attrs.containsKey("axis") ? OptionalInt.of(Math.toIntExact(attrs.get("axis").getI()))
                            : OptionalInt.empty();
                    var plan = new UniquePlan(axis, OnnxReduction.flag(attrs, "sorted", 1), node.getOutputCount(), opset);
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    var results = plan.apply(input, constants);
                    for (int j = 0; j < node.getOutputCount(); j++) {
                        if (node.getOutput(j).isEmpty()) continue;
                        Onnx.checkTensorShape(results.get(j).descriptor());
                        define(values, node.getOutput(j), results.get(j));
                    }
                    continue;
                }
                if (node.getOpType().equals("Split")) {
                    require(node.getOutputCount() > 0 && node.getOutputCount() <= Onnx.MAX_NODES
                                    && node.getOutputList().stream().noneMatch(String::isEmpty),
                            "Split requires named outputs");
                    require(node.getInputCount() == 1 || node.getInputCount() == 2
                            && OnnxShapeOps.takesLiteralInputs("Split", opset), "Invalid Split input count");
                    Tensor lengths = node.getInputCount() == 2 && !node.getInput(1).isEmpty() ? lookup(values, node.getInput(1)) : null;
                    var input = lookup(values, node.getInput(0));
                    var plan = OnnxShapeOps.split(node, input, lengths, attributes(node, opset), constants.literals, opset);
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    var parts = plan.read(input, lengths, new Regions(constants, node.getOutput(0), -1));
                    for (int part = 0; part < parts.size(); part++) {
                        Onnx.checkTensorShape(parts.get(part).descriptor());
                        define(values, node.getOutput(part), parts.get(part));
                    }
                    continue;
                }
                if (node.getOpType().equals("MaxPool") && opset >= 8 && node.getOutputCount() == 2
                        && !node.getOutput(1).isEmpty()) {
                    require(node.getInputCount() == 1 && !node.getOutput(0).isEmpty(), "MaxPool requires X and Y");
                    var input = lookup(values, node.getInput(0));
                    var plan = OnnxSpatial.decodePool(input, attributes(node, opset), opset, true, true, 2);
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    var results = plan.apply(input);
                    for (int output = 0; output < results.size(); output++) {
                        Onnx.checkTensorShape(results.get(output).descriptor());
                        define(values, node.getOutput(output), results.get(output));
                    }
                    continue;
                }
                boolean omittedPoolIndices = node.getOpType().equals("MaxPool") && opset >= 8
                        && node.getOutputCount() == 2 && node.getOutput(1).isEmpty();
                require(node.getOutputCount() == 1 || omittedPoolIndices, "Expected one output");
                Tensor output;
                if (node.getOpType().equals("Constant")) {
                    String context = constants.scope + "/" + nodeSource(i, node, semantics);
                    var attribute = node.getAttributeCount() == 1 ? node.getAttribute(0) : null;
                    if (attribute != null && attribute.getName().equals("sparse_value")) {
                        require(opset >= 11 && node.getInputCount() == 0 && attribute.getType() == AttributeType.SPARSE_TENSOR
                                        && attribute.hasSparseTensor() && attribute.getUnknownFields().asMap().isEmpty()
                                        && attribute.getAllFields().keySet().stream().allMatch(field -> switch (field.getNumber()) {
                                            case AttributeProto.NAME_FIELD_NUMBER, AttributeProto.TYPE_FIELD_NUMBER,
                                                 AttributeProto.DOC_STRING_FIELD_NUMBER, AttributeProto.SPARSE_TENSOR_FIELD_NUMBER -> true;
                                            default -> false;
                                        }), "Invalid sparse Constant payload");
                        output = constants.bindSparse(attribute.getSparseTensor(), node.getOutput(0), context);
                    } else {
                        output = constants.bind(OnnxConstants.read(node, opset), context);
                    }
                    if (constants.retainedInvocations != null) {
                        var literal = constants.nativeLiteral(node.getOutput(0), output);
                        if (literal != null) constants.retainedInvocations.put(node,
                                new NativeInvocation(List.of(), node.getOutputList(), new LiteralPlan(literal)));
                    }
                } else {
                    String name = node.getOutput(0);
                    output = operation(node, values, constants, opset, !denseUses.contains(name), ranks.getOrDefault(name, -1));
                    Onnx.checkTensorShape(output.descriptor());
                    if (!output.descriptor().shape().isRanked()) constants.runtimeDependent = true;
                }
                define(values, node.getOutput(0), output);
                if (constants.retainedInvocations != null && !omittedPoolIndices && opset >= 7
                        && !constants.retainedInvocations.containsKey(node))
                    retainDirectExpression(node, output, values, constants.retainedInvocations);
            } catch (UncheckedIOException failure) {
                throw new UncheckedIOException(contextual(nodeSource(i, node, semantics), failure.getCause()));
            } catch (IllegalArgumentException | IllegalStateException | ArithmeticException | IndexOutOfBoundsException failure) {
                throw new IllegalArgumentException(nodeSource(i, node, semantics) + ": " + failure.getMessage(), failure);
            }
        }
    }

    private static void retainDirectExpression(NodeProto node, Tensor value, Map<String, Tensor> values,
                                               Map<NodeProto, NativeInvocation> invocations) {
        var provenance = value.provenance().orElse(null);
        if (provenance == null) return;
        var producer = provenance.producer();
        var operation = producer.operation();
        // Retain only expressions with the original operands and no embedded geometry.
        boolean portable = operation instanceof ElementwiseOperation
                || operation instanceof Operation.Add || operation instanceof Operation.Sub
                || operation instanceof Operation.Mul || operation instanceof Operation.Div
                || operation instanceof Operation.Neg || operation instanceof Operation.Sqrt
                || operation instanceof Operation.Exp || operation instanceof Operation.Log || operation instanceof Operation.Reciprocal
                || operation instanceof Operation.Cast || operation instanceof IndexOperation.Contiguous;
        if (!portable || producer.outputs().size() != 1 || producer.inputs().size() != node.getInputCount()) return;
        for (int i = 0; i < producer.inputs().size(); i++)
            if (producer.inputs().get(i) != values.get(node.getInput(i))) return;
        invocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                (operands, regions) -> List.of(new TensorProducer(operation, operands).output(0))));
    }

    private static void rememberRank(Map<String, Integer> ranks, ValueInfoProto info) {
        if (info.getType().hasTensorType()) rememberRank(ranks, info.getName(), info.getType().getTensorType());
    }

    private static void rememberRank(Map<String, Integer> ranks, String name, TypeProto.Tensor type) {
        if (type != null && type.hasShape()) ranks.put(name, type.getShape().getDimCount());
    }

    private static void dropout(NodeProto node, Map<String, Tensor> values, Constants constants, Set<String> used, long opset) {
        require(node.getOutputCount() >= 1 && node.getOutputCount() <= 2 && !node.getOutput(0).isEmpty()
                        && node.getInputCount() >= 1 && node.getInputCount() <= (opset >= 12 ? 3 : 1),
                "Invalid Dropout signature");
        var input = lookup(values, node.getInput(0));
        var format = checkedDropoutInput(input, opset);
        var attrs = attributes(node, opset);
        boolean training = opset < 7 && integerAttribute(attrs.get("is_test"), 0) == 0;
        var defaultRatio = ScalarValue.float32(opset < 12 ? floatAttribute(attrs.get("ratio"), 0.5f) : 0.5f);
        var ratioConstant = defaultRatio;
        Tensor ratio = null, mode = null;
        boolean fp8Ratio = false;
        if (node.getInputCount() > 1 && !node.getInput(1).isEmpty()) {
            ratio = lookup(values, node.getInput(1));
            fp8Ratio = checkedDropoutRatio(ratio, opset);
            ratioConstant = constants.scalars.get(ratio);
        }
        if (node.getInputCount() == 3 && !node.getInput(2).isEmpty()) {
            mode = lookup(values, node.getInput(2));
            checkDropoutMode(mode);
            var constant = constants.scalars.get(mode);
            training = constant == null || constant.booleanValue();
        }
        boolean implicitInference = opset >= 7 && mode == null;
        boolean zero = !implicitInference && zeroRatio(ratioConstant, fp8Ratio ? OnnxTensor.of(ratio.descriptor()) : null);
        boolean maskRequested = node.getOutputCount() == 2 && !node.getOutput(1).isEmpty();
        if (training && !zero) {
            var plan = new DropoutPlan(opset, defaultRatio,
                    Optional.ofNullable(attrs.get("seed")).map(value -> integerAttribute(value, 0)));
            if (constants.retainsEffect(node))
                constants.retainedRandom.put(node, new NativeDropout(node.getInputList(), plan));
            var state = GraphRngState.fromTensor(constants.rng());
            var dropout = plan.draw(input, ratio, mode, state, format, fp8Ratio);
            constants.finishRandom(node, state, dropout.output(), dropout.mask(), dropout.nextState());
            define(values, node.getOutput(0), dropout.output());
            if (maskRequested) define(values, node.getOutput(1), plan.mask(input, dropout.mask()));
            return;
        }
        boolean undefinedMask = maskRequested && opset < 7 && !training;
        if (undefinedMask)
            require(!used.contains(node.getOutput(1)), "Legacy inference Dropout mask is undefined");
        boolean mask = maskRequested && !undefinedMask;
        if (constants.retainedInvocations != null) {
            // Captures also inherit scalar values during the first read, but a replay
            // may rebind them. Only a declaration in this body can prove inactivity.
            boolean local = constants.parent != null && constants.retainedRandom != null;
            boolean authored = constants.parent == null && constants.retainedRandom == null;
            if (authored || implicitInference || local && (opset < 7
                    || mode != null && !training && constants.declaredScalars.contains(node.getInput(2))
                    || ratio != null && zero && constants.declaredScalars.contains(node.getInput(1)))) {
                var outputs = undefinedMask ? List.of(node.getOutput(0), "") : node.getOutputList();
                // A constant zero ratio can also disable a dynamically controlled call. Keep live ports on the program.
                boolean fixed = ratioConstant != null && !fp8Ratio && (mode == null || constants.scalars.containsKey(mode));
                var probability = fixed ? CastValueConversions.convert(ratioConstant, DataType.FLOAT64).float64Value() : null;
                var plan = new InferenceDropoutPlan(opset, outputs.size(), mask, probability);
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), outputs, plan));
            }
        }
        define(values, node.getOutput(0), input.contiguous());
        if (mask) define(values, node.getOutput(1), inferenceDropoutMask(input, opset));
    }

    record DropoutPlan(long opset, ScalarValue defaultRatio, Optional<Long> seed) {
        RandomOps.DynamicDropoutResult draw(Tensor input, Tensor ratio, Tensor mode, GraphRngState state,
                                            EncodedDataType format, boolean encodedRatio) {
            if (ratio == null) ratio = Tensor.scalar(defaultRatio);
            if (mode == null) mode = Tensor.scalar(ScalarValue.bool(true));
            return format == null
                    ? RandomOps.dropoutWithMode(input, encodedRatio ? OnnxNumericFormats.decode(ratio, DataType.FLOAT32) : ratio,
                            mode, state, seed)
                    : RandomOps.dropoutWithModeEncoded(input, ratio, mode, state, seed, true);
        }

        Tensor mask(Tensor input, Tensor result) {
            return opset >= 10 ? result : result.cast(input.descriptor().dataType());
        }
    }

    private static void checkDropoutMode(Tensor mode) {
        require(mode.descriptor().dataType() == DataType.BOOL && mode.descriptor().shape().rank() == 0,
                "Dropout training_mode must be a BOOL scalar");
    }

    record InferenceDropoutPlan(long opset, int publications, boolean mask, Double probability) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var input = operands.getFirst();
            checkedDropoutInput(input, opset);
            if (operands.size() > 1 && operands.get(1) != null) checkedDropoutRatio(operands.get(1), opset);
            if (operands.size() == 3 && operands.get(2) != null) checkDropoutMode(operands.get(2));
            var output = input.contiguous();
            if (!mask) return publications == 1 ? List.of(output) : Arrays.asList(output, null);
            return List.of(output, inferenceDropoutMask(input, opset));
        }
    }

    private static Tensor inferenceDropoutMask(Tensor input, long opset) {
        var one = ScalarValue.one(opset >= 10 ? DataType.BOOL : input.descriptor().dataType());
        var shape = input.descriptor().shape();
        return shape.isRanked() ? Tensor.full(shape, one) : RuntimeShapeOps.full(RuntimeShapeOps.shape(input), one);
    }

    private static EncodedDataType checkedDropoutInput(Tensor input, long opset) {
        var type = input.descriptor().dataType();
        var format = OnnxNumericFormats.format(input);
        require(type.isFloating() && (type != DataType.BFLOAT16 || opset >= 13)
                        || opset >= 22 && OnnxNumericFormats.float8(format), "Unsupported Dropout data type");
        return format;
    }

    private static boolean checkedDropoutRatio(Tensor ratio, long opset) {
        var type = ratio.descriptor().dataType();
        boolean encoded = opset >= 22 && OnnxNumericFormats.float8(OnnxNumericFormats.format(ratio));
        require(ratio.descriptor().shape().rank() == 0 && (type.isFloating() || encoded),
                "Dropout ratio must be a supported floating-point scalar");
        require(type != DataType.BFLOAT16 || opset >= 22, "Dropout with BFLOAT16 ratio requires opset 22");
        return encoded;
    }

    private static Tensor logicalBitCast(Tensor input, OnnxTensor target) {
        return new TensorProducer(new IndexOperation.LogicalBitCast(input.descriptor().withShape(Shape.scalar()),
                target.descriptor(Shape.scalar())), List.of(input)).output(0);
    }

    private static boolean zeroRatio(ScalarValue constant, OnnxTensor format) {
        if (constant == null) return false;
        if (format != null) {
            int bits = constant.int32Value();
            return bits == 0 || bits == 0x80 && (format == OnnxTensor.FLOAT8E4M3FN || format == OnnxTensor.FLOAT8E5M2);
        }
        return switch (constant.dataType()) {
            case FLOAT64 -> constant.float64Value() == 0;
            case FLOAT32 -> constant.float32Value() == 0;
            case FLOAT16 -> (constant.float16Bits() & 0x7fff) == 0;
            case BFLOAT16 -> (constant.bfloat16Bits() & 0x7fff) == 0;
            default -> false;
        };
    }

    private static boolean sameExtent(Constants constants, Dimension first, Dimension next) {
        if (!constants.conditional && constants.constraints.equal(first, next)) throw new RebindShapes();
        return first.equals(next);
    }

    private static GraphProto regionGraph(Map<String, AttributeProto> attributes, String name) {
        var attribute = attributes.get(name);
        require(attribute != null && attribute.getType() == AttributeType.GRAPH && attribute.hasG(),
                "Missing graph attribute: " + name);
        return attribute.getG();
    }

    private static OnnxControl.Result conditional(NodeProto node, Tensor condition, GraphProto yes, GraphProto no,
                                                   Map<String, Tensor> values, Constants constants, String context,
                                                   Supplier<Tensor> rng, boolean observe) {
        var prepared = constants.retainedRandom == null ? null : new RepeatKernel[2];
        var result = conditional(condition, constants, rng, observe, (branch, local) ->
                body(branch ? yes : no, List.of(), values, constants, false, null, local,
                        context + (branch ? "/then_branch" : "/else_branch"),
                        prepared == null ? null : kernel -> prepared[branch ? 0 : 1] = kernel));
        if (prepared != null && prepared[0] != null && prepared[1] != null) {
            var whenTrue = prepared[0];
            var whenFalse = prepared[1];
            constants.retainControl(node, result, List.of(whenTrue, whenFalse),
                    (inputs, captures, parent, scope, entry, recorded) ->
                            conditional(inputs.getFirst(), parent, entry, recorded, (branch, local) ->
                                    body(branch ? whenTrue : whenFalse, List.of(), captures, parent, false, null, local,
                                            scope + (branch ? "/then_branch" : "/else_branch"))));
        } else if (prepared != null && !observe && constants.declaredScalars.contains(node.getInput(0))) {
            // A selected literal needs no alternate body. A root selector can still be
            // a named Gradient coordinate, so this specialization is guarded on reuse.
            boolean yesBranch = prepared[0] != null;
            var chosen = prepared[yesBranch ? 0 : 1];
            if (chosen != null) {
                var suffix = yesBranch ? "/then_branch" : "/else_branch";
                constants.retainControl(node, result, List.of(chosen), constants.parent == null,
                        (inputs, captures, parent, scope, entry, recorded) -> {
                    var lowered = body(chosen, List.of(), captures, parent, false, null, parent.conditional, scope + suffix);
                    parent.runtimeDependent |= lowered.runtimeDependent();
                    parent.runtimeExtents.addAll(lowered.runtimeExtents());
                    return OnnxControl.inline(lowered, entry);
                });
            }
        }
        return result;
    }

    @FunctionalInterface
    private interface BranchDecoder {
        OnnxControl.Body decode(boolean branch, boolean conditional);
    }

    private static OnnxControl.Result conditional(Tensor condition, Constants constants, Supplier<Tensor> rng,
                                                   boolean observe, BranchDecoder decode) {
        require(condition.descriptor().dataType() == DataType.BOOL, "If condition must be a single BOOL element");
        var predicate = observe ? null : OnnxControl.knownPredicate(condition, constants.scalars);
        if (predicate == null)
            return OnnxControl.conditional(condition, decode.decode(true, true), decode.decode(false, true), rng, observe);
        var chosen = decode.decode(predicate, constants.conditional);
        constants.runtimeDependent |= chosen.runtimeDependent();
        constants.runtimeExtents.addAll(chosen.runtimeExtents());
        return OnnxControl.inline(chosen, rng);
    }

    private static OnnxControl.Result recurrence(NodeProto node, boolean scan, long opset, Map<String, AttributeProto> attrs,
                                                  GraphProto region, List<Tensor> inputs, Map<String, Tensor> values,
                                                  Constants constants, String context, Supplier<Tensor> rng, boolean observe) {
        var prepared = constants.retainedRandom == null ? null : new RepeatKernel[1];
        Consumer<RepeatKernel> retain = prepared == null ? null : kernel -> prepared[0] = kernel;
        OnnxControl.Result result;
        if (scan) {
            Function<List<TensorDescriptor>, OnnxControl.Body> parse = descriptors ->
                    body(region, descriptors, values, constants, false, null, false, context, retain);
            if (opset == 8) {
                var layout = OnnxScan8.layout(attrs, inputs.size(), region.getOutputCount());
                result = OnnxScan8.scan(inputs, layout, parse, rng, observe);
                if (prepared != null && prepared[0] != null) {
                    var source = prepared[0];
                    constants.retainControl(node, result, List.of(source), (args, captures, parent, scope, entry, recorded) ->
                            OnnxScan8.scan(args, layout,
                                    descriptors -> body(source, descriptors, captures, parent, false, null, false, scope + "/body"),
                                    entry, recorded));
                }
            } else {
                var layout = OnnxControl.scanLayout(attrs, inputs.size(), region.getOutputCount());
                result = scan(inputs, layout, parse, constants, rng, observe);
                if (prepared != null && prepared[0] != null) {
                    var source = prepared[0];
                    constants.retainControl(node, result, List.of(source), (args, captures, parent, scope, entry, recorded) ->
                            scan(args, layout,
                                    descriptors -> body(source, descriptors, captures, parent, false, null, false, scope + "/body"),
                                    parent, entry, recorded));
                }
            }
        } else {
            result = loop(region.getInputList(), region.getOutputList(), OnnxImport::regionShape, inputs, opset, constants,
                    (template, limit, local) -> body(region, template, values, constants, true, limit, local, context, retain),
                    rng, observe);
            if (prepared != null && prepared[0] != null) {
                var source = prepared[0];
                constants.retainControl(node, result, List.of(source), (args, captures, parent, scope, entry, recorded) ->
                        loop(source.formals(), source.terminals(), RepeatPort::shape, args, opset, parent,
                                (template, limit, local) -> body(source, template, captures, parent, true, limit, local, scope + "/body"),
                                entry, recorded));
            }
        }
        return result;
    }

    private static OnnxControl.Result scan(List<Tensor> inputs, OnnxControl.ScanLayout layout,
                                           Function<List<TensorDescriptor>, OnnxControl.Body> parse,
                                           Constants constants, Supplier<Tensor> rng, boolean observe) {
        return OnnxControl.scan(inputs, layout, parse, (first, next) -> sameExtent(constants, first, next), rng, observe);
    }

    @FunctionalInterface
    private interface LoopBodyDecoder {
        OnnxControl.Body decode(List<TensorDescriptor> formals, Tensor limit, boolean conditional);
    }

    private static <P> OnnxControl.Result loop(List<P> formals, List<P> results, Function<P, Shape> shape,
                                               List<Tensor> inputs, long opset, Constants constants,
                                               LoopBodyDecoder parse, Supplier<Tensor> rng, boolean observe) {
        var operands = new ArrayList<>(inputs);
        if (formals.size() == 2) while (operands.size() < 2) operands.add(null);
        return OnnxControl.loop(operands, opset, constants.scalars, descriptors -> {
                    var template = loopFormals(formals, results, shape, descriptors, constants);
                    return parse.decode(template, operands.getFirst(), !template.equals(descriptors));
                },
                count -> RuntimeShapeOps.full(count.expandDims(0), ScalarValue.bool(false), runtimeShape(constants, 1)), rng, observe);
    }

    /** Region-local name and an optional native dense annotation. */
    record RepeatPort(String name, TensorDescriptor type) {
        Shape shape() { return type == null ? null : type.shape(); }
    }

    /** Native dense control-flow body and its typed ports. */
    record RepeatKernel(List<RepeatPort> formals, List<RepeatPort> terminals, List<RepeatPort> annotations,
                        TensorSchedule schedule, Map<String, NativeLiteral> literals, Set<String> definitions, List<String> captures) {
        private static RepeatKernel close(List<RepeatPort> formals, List<RepeatPort> terminals, List<RepeatPort> annotations,
                                          TensorSchedule schedule, Map<String, NativeLiteral> literals) {
            var definitions = new HashSet<String>();
            formals.forEach(port -> definitions.add(port.name()));
            definitions.addAll(literals.keySet());
            var captures = new LinkedHashSet<String>();
            terminals.forEach(port -> captures.add(port.name()));
            for (var invocation : schedule.natives()) {
                definitions.addAll(invocation.outputs());
                captures.addAll(invocation.inputs());
            }
            captures.remove("");
            captures.removeAll(definitions);
            return new RepeatKernel(List.copyOf(formals), List.copyOf(terminals), List.copyOf(annotations), schedule,
                    literals, definitions, List.copyOf(captures));
        }

        static final class Builder {
            final TensorSchedule.Builder schedule = new TensorSchedule.Builder();
            final List<RepeatPort> formals = new ArrayList<>();
            final List<RepeatPort> terminals = new ArrayList<>();
            final List<RepeatPort> annotations = new ArrayList<>();
            final Map<String, NativeLiteral> literals = new LinkedHashMap<>();

            RepeatKernel build() {
                return close(formals, terminals, annotations, schedule.build(),
                        Collections.unmodifiableMap(new LinkedHashMap<>(literals)));
            }
        }
    }

    /** A detached member's dense dependencies and its typed result. */
    record MemberKernel(TensorSchedule schedule, String result, TensorDescriptor type, Set<String> definitions,
                        Set<String> captures) {
        static MemberKernel close(TensorSchedule schedule, String result, TensorDescriptor type) {
            var definitions = new HashSet<String>();
            var captures = new LinkedHashSet<String>();
            captures.add(result);
            for (var invocation : schedule.natives()) {
                definitions.addAll(invocation.outputs());
                captures.addAll(invocation.inputs());
            }
            captures.remove("");
            captures.removeAll(definitions);
            return new MemberKernel(schedule, result, type, definitions, captures);
        }
    }

    /** Region translation for native plans, not an operation admitted from the wire. */
    static final class Regions {
        private final Constants constants;
        private final String context;
        private final int annotatedRank;
        private final List<String> inputs;
        private final Map<String, Integer> ranks;

        private Regions(Constants constants, String context, int annotatedRank) {
            this(constants, context, annotatedRank, List.of());
        }

        private Regions(Constants constants, String context, int annotatedRank, List<String> inputs) {
            this(constants, context, annotatedRank, inputs, Map.of());
        }

        private Regions(Constants constants, String context, int annotatedRank, List<String> inputs,
                        Map<String, Integer> ranks) {
            this.constants = constants;
            this.context = context;
            this.annotatedRank = annotatedRank;
            this.inputs = inputs;
            this.ranks = ranks;
        }

        int annotatedRank() { return annotatedRank; }

        Shape runtimeShape(int rank) { return OnnxImport.runtimeShape(constants, rank); }

        boolean dimensionsMatch(Dimension first, Dimension next) { return sameExtent(constants, first, next); }

        void trackExtent(Dimension extent) { trackRuntimeExtent(extent, constants); }

        Dimension runtimeExtent() { return newRuntimeExtent(constants); }

        Set<Tensor> initializerLeaves() { return constants.initializerLeaves(); }

        List<Tensor> jacobian(Tensor target, List<Tensor> point, List<Integer> targets, List<String> outputs) {
            require(constants.rngCurrent == null, "Structured Gradient needs a saved RNG entry for an active dependency");
            var result = StructuredAdjoints.jacobian(target, point, initializerLeaves(), targets,
                    slot -> ranks.getOrDefault(outputs.get(slot), -1), this::runtimeShape, constants.recordedPrimals);
            for (var output : result) {
                Onnx.checkTensorShape(output.descriptor());
                if (!output.descriptor().shape().isRanked()) constants.runtimeDependent = true;
            }
            return result;
        }

        Optional<GraphRngState> inheritedRng() {
            return Optional.ofNullable(constants.rngInput).map(GraphRngState::fromTensor);
        }

        ShapeValues shapeValues() { return constants.shapes; }

        OnnxTensor.Literal inputLiteral(int index) {
            return index < inputs.size() ? constants.literals.get(inputs.get(index)) : null;
        }

        Set<Dimension> runtimeExtents() { return constants.runtimeExtents; }

        Tensor bind(TensorProto literal) { return constants.bind(literal); }

        Tensor bind(NativeLiteral literal) { return constants.bind(context, literal); }

        SequenceAdjoints.Member decodeMember(MemberKernel source, Map<String, Tensor> outer) {
            var local = new Constants(Set.of(), source.definitions(), constants, true, context);
            var values = new HashMap<String, Tensor>();
            for (var name : source.captures()) define(values, name, local.capture(lookup(outer, name)));
            readNatives(source.schedule().natives(), Map.of(), values, local);
            var result = lookup(values, source.result());
            require(source.type().hasSameElementType(result.descriptor()),
                    "Sequence member element type disagrees at " + source.result());
            require(local.rngInput == null, "Stochastic packed regions require an explicit RNG replay");
            constants.runtimeExtents.addAll(local.runtimeExtents);
            return new SequenceAdjoints.Member(List.copyOf(local.captures.keySet()),
                    FunctionBody.recomputing(List.copyOf(local.captures.values()), List.of(result)));
        }

        GraphRngState rng() { return GraphRngState.fromTensor(constants.rng()); }

        void finishRandom(GraphRngState next) { constants.rngCurrent = next.tensor(); }

        GraphRngState replayRandom() {
            require(constants.replayCursor != null, "Ordered map replay is missing its initial RNG state");
            return constants.replayCursor;
        }

        void advanceReplay(GraphRngState next) { constants.replayCursor = next; }

        void publishPrimal(List<String> names, List<Tensor> primal) {
            require(names.size() == primal.size(), "Packed map publication arity mismatch");
            for (int i = 0; i < names.size(); i++)
                require(constants.extraPublications.putIfAbsent(names.get(i), primal.get(i)) == null,
                        "Duplicate packed map publication " + names.get(i));
        }

        void recordPrimal(Map<Tensor, Tensor> primal) { constants.recordedPrimals.putAll(primal); }

        Tensor scalar(ScalarValue value) {
            var tensor = Tensor.scalar(value);
            constants.scalars.put(tensor, value);
            return tensor;
        }

        OnnxControl.Body decode(RepeatKernel source, List<TensorDescriptor> inputs, Map<String, Tensor> captures) {
            var parsed = body(source, inputs, captures, constants, false, null, true, context);
            require(parsed.rng() == null, "Stochastic packed regions require an explicit RNG replay");
            constants.runtimeExtents.addAll(parsed.runtimeExtents());
            return parsed;
        }

        List<Tensor> choose(Tensor condition, RepeatKernel yes, RepeatKernel no, Map<String, Tensor> captures) {
            return conditional(condition, constants, Regions::noRng, false, (branch, local) ->
                    body(branch ? yes : no, List.of(), captures, constants, false, null, local,
                            context + (branch ? "/then_branch" : "/else_branch"))).outputs();
        }

        List<Tensor> repeat(OnnxControl.ScanLayout scan, RepeatKernel source, List<Tensor> operands, Map<String, Tensor> captures) {
            String bodyContext = context + "/body";
            if (scan != null) {
                return scan(operands, scan,
                        descriptors -> body(source, descriptors, captures, constants, false, null, false, bodyContext),
                        constants, Regions::noRng, false).outputs();
            }
            return loop(source.formals(), source.terminals(), RepeatPort::shape, operands, 19, constants,
                    (template, limit, conditional) -> body(source, template, captures, constants, true, limit, conditional, bodyContext),
                    Regions::noRng, false).outputs();
        }

        Tensor join(List<Tensor> members, int axis, boolean newAxis) {
            var inputs = new Tensor[members.size()];
            for (int i = 0; i < inputs.length; i++) {
                var member = members.get(i);
                inputs[i] = newAxis ? member.expandDims(axis) : member;
            }
            return concatenate(axis, inputs, constants);
        }

        private static Tensor noRng() {
            throw new IllegalArgumentException("Stochastic packed regions require an explicit RNG replay");
        }
    }

    private static Tensor flexAttention(NodeProto node, List<Tensor> operands, long opset, Map<String, Tensor> values,
                                        Constants constants, String context) {
        var definition = OnnxFlexAttention.decode(node, opset);
        var plan = definition.plainPlan();
        if (plan != null && node.getOutputCount() == 1) return lowerRetained(node, operands, constants, -1, plan);
        var modifiers = constants.retainedInvocations == null ? null : new RepeatKernel[2];
        var output = definition.read(operands, (phase, region, input) -> modifier(region, input, values, constants,
                context + "/" + phase, modifiers == null ? null
                        : template -> modifiers[phase.equals("score_mod") ? 0 : 1] = template),
                (first, next) -> sameExtent(constants, first, next));
        if (modifiers != null && (modifiers[0] != null || modifiers[1] != null)
                && (definition.score() == null || modifiers[0] != null)
                && (definition.probability() == null || modifiers[1] != null)) {
            var captures = new LinkedHashSet<String>();
            for (var modifier : modifiers) if (modifier != null) captures.addAll(modifier.captures());
            captures.removeAll(node.getInputList());
            var names = new ArrayList<>(node.getInputList());
            names.addAll(captures);
            var inputs = List.copyOf(names);
            constants.retainedInvocations.put(node, new NativeInvocation(inputs, node.getOutputList(),
                    new PreparedFlex(inputs, definition.scale(), definition.precision(), modifiers[0], modifiers[1])));
        }
        return output;
    }

    private static Tensor modifier(GraphProto graph, Tensor input, Map<String, Tensor> values,
                                   Constants constants, String context, Consumer<RepeatKernel> retain) {
        require(!OnnxGraphAnnotations.requiresScope(graph),
                context + ": FlexAttention modifier metadata requires a lexical artifact region");
        require(graph.getInputCount() == 1 && graph.getOutputCount() == 1,
                "FlexAttention modifier needs one input and one output");
        var prepared = retain == null ? null : new RepeatKernel[1];
        var region = body(graph, List.of(input.descriptor()), values, constants, false, null, true, context,
                prepared == null ? null : template -> prepared[0] = template);
        if (prepared != null && prepared[0] != null && region.rng() == null) retain.accept(prepared[0]);
        return bindModifier(region, input, constants);
    }

    record PreparedFlex(List<String> inputs, Optional<ScalarValue> scale, Optional<DataType> precision,
                        RepeatKernel score, RepeatKernel probability) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var captures = new HashMap<String, Tensor>(inputs.size());
            for (int i = 0; i < inputs.size(); i++) captures.put(inputs.get(i), operands.get(i));
            var options = new FlexAttentionOptions(scale, precision, modifier(score, captures, regions, "/score_mod"),
                    modifier(probability, captures, regions, "/prob_mod"));
            return List.of(OnnxFlexAttention.apply(operands.subList(0, 3), options, regions::dimensionsMatch));
        }

        private static Optional<UnaryOperator<Tensor>> modifier(RepeatKernel template, Map<String, Tensor> captures,
                                                                 Regions regions, String phase) {
            if (template == null) return Optional.empty();
            return Optional.of(input -> {
                var region = body(template, List.of(input.descriptor()), captures, regions.constants, false, null, true,
                        regions.context + phase);
                require(region.rng() == null, "A rebound attention modifier cannot acquire an implicit RNG");
                return bindModifier(region, input, regions.constants);
            });
        }
    }

    private static Tensor bindModifier(OnnxControl.Body region, Tensor input, Constants constants) {
        var replacements = new IdentityHashMap<Tensor, Tensor>();
        replacements.put(region.formals().getFirst(), input);
        for (int i = 0; i < region.captures().size(); i++)
            replacements.put(region.capturedFormals().get(i), region.captures().get(i));
        constants.runtimeDependent |= region.runtimeDependent();
        constants.runtimeExtents.addAll(region.runtimeExtents());
        var rng = region.rng();
        if (rng == null) return TensorExpressions.substitute(region.outputs(), replacements).getFirst();
        replacements.put(rng.input(), constants.rng());
        var results = TensorExpressions.substitute(List.of(region.outputs().getFirst(), rng.next()), replacements);
        constants.rngCurrent = results.getLast();
        return results.getFirst();
    }

    private static OnnxControl.Body body(GraphProto graph, List<TensorDescriptor> descriptors,
                                         Map<String, Tensor> outer, Constants parent, boolean loop, Tensor limit,
                                         boolean conditional, String context) {
        return body(graph, descriptors, outer, parent, loop, limit, conditional, context, null);
    }

    private static OnnxControl.Body body(GraphProto graph, List<TensorDescriptor> descriptors,
                                         Map<String, Tensor> outer, Constants parent, boolean loop, Tensor limit,
                                         boolean conditional, String context, Consumer<RepeatKernel> retain) {
        require(graph.getInputCount() == descriptors.size(), "Control-flow body input count disagrees with operands");
        checkRegionFields(graph);
        var constants = new Constants(graph, parent, conditional, context);
        if (retain != null && !OnnxGraphAnnotations.requiresScope(graph))
            constants.retainedRandom = new IdentityHashMap<>();
        var values = new HashMap<String, Tensor>();
        var captures = freeNames(graph);
        for (String name : captures) define(values, name, constants.capture(lookup(outer, name)));
        var formals = bindRegionFormals(graph.getInputList(), ValueInfoProto::getName, OnnxImport::regionShape,
                (port, type) -> checkRegionAnnotation(port, type, constants),
                descriptors, values, constants, loop, limit, conditional);
        bindRegionInitializers(graph.getInitializerList(), graph.getSparseInitializerList(), values, constants);
        readNodes(graph, values, constants);
        checkRegionAnnotations(graph.getValueInfoList(), values, constants);
        var results = new ArrayList<Tensor>();
        for (var info : graph.getOutputList()) {
            var result = lookup(values, info.getName());
            checkRegionAnnotation(info, result.descriptor(), constants);
            results.add(result);
        }
        if (constants.retainedRandom != null)
            retain.accept(prepareBody(graph, constants, values, captures));
        return regionBody(formals, results, constants);
    }

    private static RepeatKernel prepareBody(GraphProto graph, Constants constants, Map<String, Tensor> values,
                                            Set<String> captures) {
        var schedule = new TensorSchedule.Builder();
        for (var node : graph.getNodeList()) {
            var invocation = constants.retainedInvocations.get(node);
            var outputs = List.copyOf(node.getOutputList());
            switch (constants.retainedRandom.get(node)) {
                case NativeSampling random -> invocation = new NativeInvocation(random.inputs(), outputs, (operands, regions) -> {
                    var draw = random.plan().draw(operands, regions.rng());
                    regions.finishRandom(draw.nextState());
                    return List.of(draw.output());
                });
                case NativeDropout dropout -> invocation = new NativeInvocation(dropout.inputs(), outputs, (operands, regions) -> {
                    var draw = dropout.draw(operands, regions.rng());
                    regions.finishRandom(draw.nextState());
                    return dropout.publications(operands.getFirst(), draw, outputs);
                });
                case PreparedControl control when !control.foldedSelector() -> invocation = control.local(outputs);
                case null, default -> { }
            }
            if (invocation == null && node.getDomain().isEmpty() && node.getOpType().equals("Identity")
                    && constants.sliceWindows.containsKey(values.get(outputs.getFirst())))
                invocation = new NativeInvocation(node.getInputList(), outputs, (operands, _) -> operands);
            if (invocation == null) return null;
            var names = List.copyOf(invocation.inputs());
            var semantics = constants.nodeContexts.get(node);
            boolean resolve = !semantics.alias() && node.getDomain().isEmpty() && resolvesLiteralInputs(node, semantics.opset());
            var retained = invocation.operation();
            OnnxGradientRouting.NativePlan operation = switch (retained) {
                case OnnxShapeOps.Query query -> (operands, regions) ->
                        List.of(shapeQuery(query, operands.getFirst(), regions.context, regions.constants));
                case OnnxShapeOps.Reshape plan -> (operands, regions) -> {
                    var request = operands.getLast();
                    return List.of(reshape(operands.getFirst(), request, regions.shapeValues().reshapeSizes(request),
                            plan.allowZero(), regions.annotatedRank(), regions.constants));
                };
                case OnnxIndexing.Gather plan -> (operands, regions) ->
                        List.of(gather(operands.getFirst(), operands.getLast(), plan.axis(), regions.constants, null));
                case OnnxShapeOps.Slice plan when constants.sliceWindows.containsKey(values.get(outputs.getFirst())) ->
                        (operands, regions) -> List.of(rebindSliceWindow(plan, operands, regions));
                case OnnxReduction.Plan plan -> (operands, regions) -> List.of(rebindReduction(plan, operands, regions));
                case TopKPlan plan when plan.opset() >= 10 -> (operands, regions) -> {
                    var count = operands.getLast();
                    var fixed = literalGeometry(count, regions, "TopK K");
                    if (fixed != null) require(fixed.length == 1 && fixed[0] > 0, "TopK K must be one positive integer");
                    return plan.apply(operands.getFirst(), count, fixed == null ? 0 : fixed[0], regions.constants);
                };
                case TilePlan plan when !plan.legacy() -> (operands, regions) -> {
                    var input = operands.getFirst();
                    var repeats = input.descriptor().shape().isRanked()
                            ? literalGeometry(operands.getLast(), regions, "Tile repeats") : null;
                    return repeats == null ? plan.lower(operands, regions) : List.of(input.tile(repeats));
                };
                default -> retained;
            };
            if (resolve) {
                var lowered = operation;
                operation = (operands, regions) -> {
                    regions.constants.resolveLiteralInputs(names, operands::get);
                    return lowered.lower(operands, regions);
                };
            }
            schedule.add(new NativeInvocation(names, invocation.outputs(), operation));
        }
        var literals = new LinkedHashMap<String, NativeLiteral>();
        for (var initializer : graph.getInitializerList()) {
            String name = initializer.getName();
            var literal = constants.nativeLiteral(name, lookup(values, name));
            if (literal == null) return null;
            literals.put(name, literal);
        }
        for (var initializer : graph.getSparseInitializerList()) {
            String name = initializer.getValues().getName();
            var literal = constants.nativeLiteral(name, lookup(values, name));
            if (literal == null) return null;
            literals.put(name, literal);
        }
        // Some intermediate declarations in a fixed region only supply a rank hint. If they
        // cannot be represented natively, leave the original region on its existing path.
        try {
            return new RepeatKernel(graph.getInputList().stream().map(OnnxImport::repeatPort).toList(),
                    graph.getOutputList().stream().map(OnnxImport::repeatPort).toList(),
                    graph.getValueInfoList().stream().map(OnnxImport::repeatPort).toList(), schedule.build(),
                    Collections.unmodifiableMap(literals), definitions(graph), List.copyOf(captures));
        } catch (IllegalArgumentException unsupported) {
            return null;
        }
    }

    private static Tensor rebindSliceWindow(OnnxShapeOps.Slice plan, List<Tensor> operands, Regions regions) {
        var data = operands.getFirst();
        var starts = operands.get(1);
        var ends = operands.get(2);
        var boundShape = starts.descriptor().shape();
        if (data.descriptor().shape().isRanked() && boundShape.isRanked() && boundShape.rank() == 1) {
            long length = boundShape.dimension(0).staticSize().orElse(-1);
            if (length >= 0 && length <= 32) {
                var axisOperand = operands.size() > 3 ? operands.get(3) : null;
                var stepOperand = operands.size() > 4 ? operands.get(4) : null;
                var axes = axisOperand == null ? IntStream.range(0, (int) length).asLongStream().toArray()
                        : regions.shapeValues().constants(axisOperand);
                var steps = stepOperand == null ? IntStream.range(0, (int) length).mapToLong(_ -> 1).toArray()
                        : regions.shapeValues().constants(stepOperand);
                if (axes != null && steps != null && Arrays.stream(steps).allMatch(step -> step == 1 || step == -1))
                    return sliceWindow(data, starts, ends, axes, steps, regions.constants,
                            () -> plan.lower(operands, regions).getFirst());
            }
        }
        return plan.lower(operands, regions).getFirst();
    }

    private static Tensor rebindReduction(OnnxReduction.Plan plan, List<Tensor> operands, Regions regions) {
        var input = operands.getFirst();
        var axesOperand = plan.runtimeAxes() ? operands.get(1) : null;
        if (axesOperand != null) {
            var axes = literalGeometry(axesOperand, regions, "Reduction axes");
            if (axes != null) {
                plan = new OnnxReduction.Plan(plan.kind(), Arrays.stream(axes).mapToInt(Math::toIntExact).toArray(),
                        plan.keep(), plan.noop(), true, plan.encoded(), plan.narrow());
                axesOperand = null;
            }
        }
        return plan.lower(input, axesOperand, regions.constants.sliceWindows.get(input), regions.annotatedRank(), regions::runtimeShape);
    }

    private static long[] literalGeometry(Tensor value, Regions regions, String role) {
        if (regions.inputLiteral(1) == null) return null;
        var type = value.descriptor();
        var sizes = regions.shapeValues().constants(value);
        require(type.dataType() == DataType.INT64 && !type.hasLogicalFormat() && type.shape().rank() == 1 && sizes != null,
                role + " requires a constant rank-one integer parameter");
        return sizes;
    }

    private static RepeatPort repeatPort(ValueInfoProto info) {
        var type = regionTensor(info);
        return new RepeatPort(info.getName(), type == null ? null : OnnxTensor.of(type.getElemType())
                .descriptor(type.hasShape() ? OnnxValueTypes.shape(type.getShape()) : Shape.unranked()));
    }

    private static OnnxControl.Body body(RepeatKernel source, List<TensorDescriptor> descriptors,
                                         Map<String, Tensor> outer, Constants parent, boolean loop,
                                         Tensor limit, boolean conditional, String context) {
        require(source.formals().size() == descriptors.size(), "Control-flow body input count disagrees with operands");
        var constants = new Constants(Set.of(), source.definitions(), parent, conditional, context);
        var values = new HashMap<String, Tensor>();
        for (String name : source.captures()) define(values, name, constants.capture(lookup(outer, name)));
        var formals = bindRegionFormals(source.formals(), RepeatPort::name, RepeatPort::shape,
                (port, type) -> checkRepeatAnnotation(port, type, constants),
                descriptors, values, constants, loop, limit, conditional);
        for (var entry : source.literals().entrySet()) {
            var name = entry.getKey();
            define(values, name, constants.bind(name, entry.getValue()));
        }
        var ranks = new HashMap<String, Integer>();
        for (var annotation : source.annotations()) {
            var shape = annotation.shape();
            if (shape != null && shape.isRanked()) ranks.put(annotation.name(), shape.rank());
        }
        for (var terminal : source.terminals()) {
            var shape = terminal.shape();
            if (shape != null && shape.isRanked()) ranks.put(terminal.name(), shape.rank());
        }
        readNatives(source.schedule().natives(), ranks, values, constants);
        if (constants.conditional) for (var annotation : source.annotations()) {
            var value = values.get(annotation.name());
            if (value != null) checkRepeatAnnotation(annotation, value.descriptor(), constants);
        }
        var results = new ArrayList<Tensor>();
        for (var terminal : source.terminals()) {
            var result = lookup(values, terminal.name());
            checkRepeatAnnotation(terminal, result.descriptor(), constants);
            results.add(result);
        }
        return regionBody(formals, results, constants);
    }

    private static void checkRegionFields(GraphProto graph) {
        require(graph.getQuantizationAnnotationCount() == 0 && graph.getUnknownFields().asMap().isEmpty(),
                "Unsupported control-flow body fields");
    }

    private static <P> List<Tensor> bindRegionFormals(List<P> ports, Function<P, String> name, Function<P, Shape> shape,
                                                     BiConsumer<P, TensorDescriptor> check,
                                                     List<TensorDescriptor> descriptors, Map<String, Tensor> values,
                                                     Constants constants, boolean loop, Tensor limit, boolean conditional) {
        if (loop && conditional) {
            // Carried extents are scoped to a body invocation, not to the initial values.
            for (int i = 2; i < descriptors.size(); i++) {
                var declaration = shape.apply(ports.get(i));
                if (declaration == null || !declaration.isRanked()) continue;
                var actual = descriptors.get(i).shape();
                require(declaration.rank() == 0 || declaration.rank() == actual.rank(),
                        "Loop carry formal rank differs from its initial tensor");
                for (int axis = 0; axis < declaration.rank(); axis++) {
                    if (declaration.dimension(axis) instanceof DynamicDimension symbol
                            && constants.parent.knownAnnotationExtent(symbol.symbol()) == null)
                        constants.symbols.putIfAbsent(symbol.symbol(), actual.dimension(axis));
                }
            }
        }
        var formals = new ArrayList<Tensor>();
        for (int i = 0; i < descriptors.size(); i++) {
            var port = ports.get(i);
            String formalName = name.apply(port);
            var formal = Tensor.input(descriptors.get(i));
            if (!formal.descriptor().shape().isRanked()) constants.runtimeDependent = true;
            check.accept(port, formal.descriptor());
            define(values, formalName, formal);
            formals.add(formal);
        }
        if (loop) {
            constants.loopIndex = formals.getFirst();
            constants.loopLimit = limit == null ? null : constants.parent.shapes.scalar(limit);
        }
        return formals;
    }

    private static void bindRegionInitializers(List<TensorProto> initializers, List<SparseTensorProto> sparse,
                                               Map<String, Tensor> values, Constants constants) {
        for (var initializer : initializers) define(values, initializer.getName(), constants.bind(initializer));
        for (var initializer : sparse) {
            String name = initializer.getValues().getName();
            define(values, name, constants.bindSparse(initializer, name, constants.scope + "/" + name));
        }
    }

    private static void checkRegionAnnotations(List<ValueInfoProto> annotations, Map<String, Tensor> values, Constants constants) {
        if (!constants.conditional) return;
        for (var info : annotations) {
            var value = values.get(info.getName());
            if (value != null) checkRegionAnnotation(info, value.descriptor(), constants);
        }
    }

    private static OnnxControl.Body regionBody(List<Tensor> formals, List<Tensor> results, Constants constants) {
        var rng = constants.rngInput == null ? null : new OnnxControl.Rng(constants.rngInput, constants.rngCurrent);
        return new OnnxControl.Body(formals, results, List.copyOf(constants.captures.keySet()),
                List.copyOf(constants.captures.values()), rng, constants.runtimeDependent, constants.runtimeExtents);
    }

    private static <P> List<TensorDescriptor> loopFormals(List<P> formals, List<P> outputs, Function<P, Shape> shape,
                                                         List<TensorDescriptor> initial, Constants constants) {
        require(formals.size() == initial.size(), "Loop body input count disagrees with operands");
        var result = new ArrayList<>(initial);
        var symbols = new HashMap<String, Dimension>();
        for (int i = 2; i < initial.size(); i++) {
            var descriptor = initial.get(i);
            var declaration = shape.apply(formals.get(i));
            if (declaration == null) continue;
            if (!declaration.isRanked()) {
                result.set(i, descriptor.withShape(Shape.unranked()));
                continue;
            }
            if (!descriptor.shape().isRanked() || declaration.rank() != descriptor.shape().rank()) continue;
            var dims = descriptor.shape().dimensions().toArray(Dimension[]::new);
            var next = i - 1 < outputs.size() ? shape.apply(outputs.get(i - 1)) : null;
            boolean sameRank = next != null && next.isRanked() && next.rank() == dims.length;
            for (int axis = 0; axis < dims.length; axis++) {
                var dim = declaration.dimension(axis);
                if (dim instanceof StaticDimension) continue;
                String name = dim instanceof DynamicDimension symbol ? symbol.symbol() : null;
                var enclosing = name == null ? null : constants.knownAnnotationExtent(name);
                if (enclosing != null) {
                    if (!constants.conditional && constants.constraints.equal(dims[axis], enclosing)) throw new RebindShapes();
                    continue;
                }
                // The same symbol on the corresponding next-carry axis asserts
                // that this extent is invariant. The decoded body still proves it.
                if (name != null && sameRank && dim.equals(next.dimension(axis))) continue;
                dims[axis] = name == null ? DimensionExpressions.unknown(0, Optional.empty())
                        : symbols.computeIfAbsent(name, ignored -> DimensionExpressions.unknown(0, Optional.empty()));
            }
            result.set(i, descriptor.withShape(Shape.ofDimensions(dims)));
        }
        return List.copyOf(result);
    }

    static Set<String> definitions(GraphProto graph) {
        var defined = new HashSet<String>();
        graph.getInputList().forEach(info -> defined.add(info.getName()));
        graph.getInitializerList().forEach(initializer -> defined.add(initializer.getName()));
        graph.getSparseInitializerList().forEach(initializer -> defined.add(initializer.getValues().getName()));
        graph.getNodeList().forEach(node -> defined.addAll(node.getOutputList()));
        return defined;
    }

    static Set<String> freeNames(GraphProto graph) {
        var referenced = new java.util.LinkedHashSet<String>();
        graph.getOutputList().forEach(info -> referenced.add(info.getName()));
        OnnxGraphAnnotations.quantizationReferences(graph, referenced);
        addNodeReferences(graph.getNodeList(), referenced);
        referenced.remove("");
        referenced.removeAll(definitions(graph));
        return referenced;
    }

    private static void addNodeReferences(List<NodeProto> nodes, Set<String> referenced) {
        for (var node : nodes) addNodeReferences(node, referenced);
    }

    static void addNodeReferences(NodeProto node, Set<String> referenced) {
        referenced.addAll(node.getInputList());
        if (OnnxGradient.matches(node)) OnnxGradient.addReferences(node, referenced);
        for (var child : subgraphs(node)) referenced.addAll(freeNames(child));
    }

    static List<GraphProto> subgraphs(NodeProto node) {
        ArrayList<GraphProto> graphs = null;
        for (var attribute : node.getAttributeList()) {
            if (!attribute.hasG() && attribute.getGraphsCount() == 0) continue;
            if (graphs == null) graphs = new ArrayList<>();
            if (attribute.hasG()) graphs.add(attribute.getG());
            graphs.addAll(attribute.getGraphsList());
        }
        return graphs == null ? List.of() : graphs;
    }

    @FunctionalInterface
    private interface Payload {
        void write(OutputStream destination) throws IOException;
    }

    private static final class Constants {
        final ArrayList<StateEntry> entries = new ArrayList<>();
        final LinkedHashMap<String, Tensor> weights = new LinkedHashMap<>();
        final Map<String, Payload> payloads = new HashMap<>();
        final Map<String, OnnxTensor.Literal> literals = new HashMap<>();
        Set<String> declaredScalars = Set.of();
        Map<String, NativeLiteral.Sparse> sparseLiterals = Map.of();
        final Map<OnnxExternalData.Slice, String> externalSlices;
        final OnnxExternalData external;
        final String scope;
        final Map<NodeProto, OnnxLocalFunctions.Node> nodeContexts;
        final Map<Tensor, ScalarValue> scalars;
        final ShapeValues shapes;
        final LinkedHashMap<Tensor, Tensor> captures = new LinkedHashMap<>();
        final Map<String, Tensor> extraPublications = new LinkedHashMap<>();
        final Map<Tensor, Tensor> recordedPrimals = new IdentityHashMap<>();
        Map<NodeProto, NativeInvocation> retainedInvocations;
        Map<NodeProto, RetainedEffect> retainedRandom;
        Map<NodeProto, RandomTape> randomTapes = Map.of();
        ControlCapture controlCapture;
        GraphRngState replayCursor;
        final Set<Dimension> inputAxes = new HashSet<>();
        final Set<Dimension> runtimeExtents = new HashSet<>();
        final long ir;
        final Map<String, Dimension> symbols;
        final Map<Tensor, RuntimeSliceWindow> sliceWindows = new IdentityHashMap<>();
        final Set<String> compileTime;
        final ShapeConstraints constraints;
        final Constants root;
        final Constants parent;
        final boolean conditional;
        Tensor loopIndex;
        Tensor rngInput, rngCurrent;
        ShapeValues.IntegerScalar loopLimit;
        boolean runtimeDependent;
        Set<Tensor> defaultLeaves = Set.of();
        long totalBytes;
        int nodes, initializers;

        private void declareScalar(String name, TensorDescriptor descriptor) {
            if (retainedRandom == null || !descriptor.shape().equals(Shape.scalar())
                    || !(descriptor.dataType() == DataType.BOOL || descriptor.dataType().isFloating())) return;
            if (declaredScalars.isEmpty()) declaredScalars = new HashSet<>();
            declaredScalars.add(name);
        }

        boolean retainsEffect(NodeProto node) {
            return retainedRandom != null && (parent != null || randomTapes.containsKey(node));
        }

        void retainControl(NodeProto node, OnnxControl.Result result, List<RepeatKernel> kernels, ControlPlan plan) {
            retainControl(node, result, kernels, false, plan);
        }

        private void retainControl(NodeProto node, OnnxControl.Result result, List<RepeatKernel> kernels,
                                   boolean foldedSelector, ControlPlan plan) {
            var inputs = new ArrayList<>(node.getInputList());
            var captures = new LinkedHashSet<String>();
            for (var kernel : kernels) captures.addAll(kernel.captures());
            captures.removeAll(inputs);
            inputs.addAll(captures);
            retainedRandom.put(node, new PreparedControl(List.copyOf(inputs), node.getInputCount(), result.rng() != null,
                    foldedSelector, null, plan));
        }

        RandomTape controlTape(NodeProto node) {
            return controlCapture != null && controlCapture.candidates().contains(node) ? randomTapes.get(node) : null;
        }

        void observeControl(NodeProto node, RandomTape tape, OnnxControl.Result result, Map<String, Tensor> values) {
            if (tape == null) return;
            var primal = result.primal();
            if (primal.isEmpty()) return;
            extraPublications.put(tape.entry(), rngCurrent);
            if (retainedRandom != null)
                retainRandom(node, rngCurrent, result.outputs(), primal, result.rng(), values);
            var names = new ArrayList<String>(primal.size());
            for (var value : primal) {
                var name = controlCapture.names().get();
                names.add(name);
                extraPublications.put(name, value);
            }
            controlCapture.recorded().put(node, List.copyOf(names));
        }

        void finishRandom(NodeProto node, GraphRngState entry, Tensor output, Tensor mask, GraphRngState next) {
            rngCurrent = next.tensor();
            var tape = randomTapes.get(node);
            if (tape == null || tape.result() == null) return;
            extraPublications.put(tape.entry(), entry.tensor());
            extraPublications.put(tape.result(), output);
            if (tape.mask() != null) extraPublications.put(tape.mask(), mask);
        }

        private void retainRandom(NodeProto node, Tensor entry, List<Tensor> publications, List<Tensor> residuals,
                                  Tensor next, Map<String, Tensor> values) {
            var names = new LinkedHashSet<String>();
            addNodeReferences(node, names);
            names.remove("");
            var formals = new ArrayList<Tensor>(names.size() + 1);
            var replacements = new IdentityHashMap<Tensor, Tensor>();
            var folded = new HashSet<String>();
            for (var name : names) {
                var value = lookup(values, name);
                var formal = Tensor.input(value.descriptor());
                if (replacements.put(value, formal) != null) return; // Distinct names may be independent cuts.
                formals.add(formal);
                if (literals.containsKey(name) || scalars.containsKey(value)
                        || shapes.scalar(value) != null || shapes.constants(value) != null) folded.add(name);
            }
            var cursor = Tensor.input(entry.descriptor());
            replacements.put(entry, cursor);
            var roots = new ArrayList<Tensor>(publications.size() + residuals.size() + 1);
            roots.addAll(publications);
            roots.add(next);
            roots.addAll(residuals);
            var stored = freeLeaves(roots, replacements.keySet());
            if (!stored.isEmpty()) {
                var buffers = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
                buffers.addAll(root.weights.values());
                for (var leaf : stored) {
                    if (leaf == root.rngInput || root.defaultLeaves.contains(leaf) || !buffers.contains(leaf)) return;
                    var formal = Tensor.input(leaf.descriptor());
                    replacements.put(leaf, formal);
                    formals.add(formal);
                }
            }
            formals.add(cursor);
            var body = FunctionBody.recomputing(formals, TensorExpressions.substitute(roots, replacements));
            Set<String> invariantScalars = Set.of();
            if (node.getOpType().equals("Loop")) {
                var loopScalars = new HashSet<String>(2);
                for (int i = 0; i < Math.min(2, node.getInputCount()); i++)
                    if (!node.getInput(i).isEmpty()) loopScalars.add(node.getInput(i));
                invariantScalars = Set.copyOf(loopScalars);
            }
            var exact = new NativeRandom(List.copyOf(names), stored, body, Set.copyOf(folded), invariantScalars);
            var prepared = retainedRandom.get(node);
            retainedRandom.put(node, prepared instanceof PreparedControl control ? control.withExact(exact) : exact);
        }

        private static List<Tensor> freeLeaves(List<Tensor> roots, Set<Tensor> formals) {
            var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            seen.addAll(formals);
            var pending = new ArrayDeque<>(roots);
            var leaves = new ArrayList<Tensor>();
            while (!pending.isEmpty()) {
                var tensor = pending.removeLast();
                if (!seen.add(tensor)) continue;
                var source = tensor.provenance().orElse(null);
                if (source == null) leaves.add(tensor);
                else pending.addAll(source.producer().inputs());
            }
            return List.copyOf(leaves);
        }

        Constants(String graph, TensorSchedule schedule, List<ValueInfoProto> outputs,
                  Map<NodeProto, OnnxLocalFunctions.Node> contexts, ShapeConstraints constraints,
                  OnnxExternalData external, long ir) {
            nodeContexts = contexts;
            compileTime = schedule.nodes().isEmpty() ? Set.of() : compileTimeValues(schedule.nodes(), outputs, nodeContexts);
            this.external = external;
            this.ir = ir;
            externalSlices = new LinkedHashMap<>();
            scope = "graph " + graph;
            this.constraints = constraints;
            root = this;
            parent = null;
            conditional = false;
            symbols = new HashMap<>();
            shapes = new ShapeValues();
            scalars = new IdentityHashMap<>();
        }

        Constants(GraphProto graph, Constants parent, boolean conditional, String context) {
            this(compileTimeValues(graph.getNodeList(), graph.getOutputList(), parent.nodeContexts),
                    definitions(graph), parent, conditional, context);
        }

        Constants(Set<String> compileTime, Set<String> definitions, Constants parent, boolean conditional, String context) {
            nodeContexts = parent.nodeContexts;
            this.compileTime = compileTime;
            constraints = parent.constraints;
            root = parent.root;
            external = root.external;
            externalSlices = root.externalSlices;
            scope = parent.scope + "/" + context;
            this.parent = parent;
            ir = parent.ir;
            this.conditional = conditional || parent.conditional;
            // Branch-local annotations may reuse enclosing symbols but never bind them.
            symbols = this.conditional ? new HashMap<>() : root.symbols;
            shapes = parent.shapes;
            scalars = parent.scalars;
            retainedInvocations = parent.retainedInvocations;
            literals.putAll(parent.literals);
            definitions.forEach(literals::remove);
        }

        Tensor capture(Tensor tensor) {
            return captures.computeIfAbsent(tensor, value -> {
                var formal = Tensor.input(value.descriptor());
                if (!formal.descriptor().shape().isRanked()) runtimeDependent = true;
                shapes.capture(formal, value);
                var scalar = scalars.get(value);
                if (scalar != null) scalars.put(formal, scalar);
                return formal;
            });
        }

        Set<Tensor> initializerLeaves() {
            var leaves = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            for (var value : root.weights.values())
                if (value != root.rngInput && !root.defaultLeaves.contains(value)) leaves.add(value);
            var stack = new ArrayDeque<Constants>();
            for (var region = this; region.parent != null; region = region.parent) stack.push(region);
            while (!stack.isEmpty()) {
                stack.pop().captures.forEach((actual, formal) -> {
                    if (leaves.contains(actual)) leaves.add(formal);
                });
            }
            return leaves;
        }

        Dimension annotationExtent(String symbol, Dimension inferred) {
            var known = knownAnnotationExtent(symbol);
            return known != null ? known : symbols.computeIfAbsent(symbol, unused -> inferred);
        }

        Dimension knownAnnotationExtent(String symbol) {
            for (var scope = this; scope.conditional; scope = scope.parent) {
                var known = scope.symbols.get(symbol);
                if (known != null) return known;
            }
            return root.symbols.get(symbol);
        }

        private Tensor captureWeight(Tensor weight) {
            return parent == null ? weight : capture(parent.captureWeight(weight));
        }

        Tensor rng() {
            if (rngCurrent != null) return rngCurrent;
            rngInput = Tensor.input(RNG_DESCRIPTOR);
            if (this == root) {
                entries.add(new StateEntry(RNG_NAME, StateRole.RNG, RNG_DESCRIPTOR));
                weights.put(RNG_NAME, rngInput);
                var seed = ByteBuffer.allocate(2 * Long.BYTES).order(ByteOrder.nativeOrder())
                        .putLong(ThreadLocalRandom.current().nextLong()).putLong(0).array();
                payloads.put(RNG_NAME, destination -> destination.write(seed));
            }
            return rngCurrent = rngInput;
        }

        Set<Tensor> retainUsedWeights(List<Tensor> outputs, List<Tensor> annotationRoots, java.util.Collection<String> defaults) {
            var live = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            var pending = new ArrayDeque<>(outputs);
            pending.addAll(annotationRoots);
            for (var name : defaults) pending.add(weights.get(name));
            if (rngCurrent != null) pending.add(rngCurrent);
            while (!pending.isEmpty()) {
                var value = pending.removeLast();
                if (live.add(value)) value.provenance().ifPresent(producer -> pending.addAll(producer.producer().inputs()));
            }
            weights.values().removeIf(weight -> !live.contains(weight));
            entries.removeIf(entry -> !weights.containsKey(entry.name()));
            payloads.keySet().retainAll(weights.keySet());
            return live;
        }

        void resolveLiteralInputs(NodeProto node, Map<String, Tensor> values) {
            var inputs = node.getInputList();
            resolveLiteralInputs(inputs, index -> values.get(inputs.get(index)));
        }

        void resolveLiteralInputs(List<String> inputs, java.util.function.IntFunction<Tensor> operand) {
            for (int i = 1; i < inputs.size(); i++) {
                String name = inputs.get(i);
                if (literals.containsKey(name)) continue;
                var value = operand.apply(i);
                if (value == null || value.descriptor().hasLogicalFormat() || !value.descriptor().shape().isRanked()
                        || value.descriptor().shape().rank() != 1 || !value.descriptor().dataType().isIntegral()) continue;
                var data = shapes.constants(value);
                if (data == null) continue;
                var tensor = TensorProto.newBuilder().setName(name).addDims(data.length);
                writeIntegers(tensor, value.descriptor().dataType(), data);
                var format = OnnxTensor.of(value.descriptor().dataType());
                literals.put(name, format.literal(tensor.build(), data.length * format.width, null));
            }
        }

        Tensor bind(TensorProto initializer) {
            return bind(initializer, scope);
        }

        Tensor bind(TensorProto initializer, String context) {
            return bind(initializer, context, null);
        }

        Tensor bind(TensorProto initializer, String context, String defaultState) {
            String source = initializer.getName();
            var format = OnnxTensor.of(initializer.getDataType());
            require(initializer.getDimsCount() <= 32, "Initializer rank exceeds 32: " + source);
            var descriptor = format.descriptor(Shape.of(initializer.getDimsList().stream().mapToLong(Long::longValue).toArray()));
            int length = Onnx.tensorBytes(descriptor);
            var literal = payload(initializer, format, length, context);
            return bindDecoded(source, descriptor, format, length, literal, context, defaultState);
        }

        NativeLiteral nativeLiteral(String name, Tensor tensor) {
            var dense = literals.get(name);
            return dense == null ? sparseLiterals.get(name) : new NativeLiteral.Dense(tensor.descriptor(), dense);
        }

        Tensor bind(String name, NativeLiteral literal) {
            return bind(name, literal, false);
        }

        private Tensor bind(String name, NativeLiteral literal, boolean counted) {
            var descriptor = literal.descriptor();
            if (literal instanceof NativeLiteral.Sparse sparse) {
                if (!counted) charge(Onnx.tensorBytes(descriptor), name);
                return buffer(null, Tensor.input(descriptor), sparse.payload());
            }
            var payload = ((NativeLiteral.Dense) literal).payload();
            int length = Onnx.tensorBytes(descriptor);
            String context = name.isEmpty() ? scope : scope + "/" + name;
            if (!counted) {
                charge(length, name);
                if (payload.external() != null) externalSlices.put(payload.external(), context);
            }
            return bindDecoded(name, descriptor, OnnxTensor.of(descriptor), length, payload, context, null);
        }

        private Tensor bindDecoded(String source, TensorDescriptor descriptor, OnnxTensor format, int length,
                                   OnnxTensor.Literal literal, String context, String defaultState) {
            var tensor = Tensor.input(descriptor);
            if (defaultState == null) {
                if (!source.isEmpty()) {
                    literals.put(source, literal);
                    declareScalar(source, descriptor);
                }
                if (ShapeValues.canBind(descriptor)) shapes.bind(tensor, literal.data(length));
                if (descriptor.shape().rank() == 0 && !descriptor.hasLogicalFormat())
                    scalars.put(tensor, format.scalar(literal.data(length)));
                if (!source.isEmpty() && compileTime.contains(source)) return tensor;
            }
            return buffer(defaultState, tensor, destination -> {
                try { literal.write(destination); }
                catch (IOException failure) { throw contextual(context, failure); }
            });
        }

        Tensor bindIndices(String name, long[] indices) {
            var descriptor = new TensorDescriptor(DataType.INT64, Shape.of(indices.length));
            int length = Onnx.tensorBytes(descriptor);
            charge(length, name);
            return buffer(null, Tensor.input(descriptor), destination -> {
                if (length == 0) return;
                var bytes = ByteBuffer.allocate(Math.min(length, 16 * 1024)).order(ByteOrder.nativeOrder());
                var lanes = bytes.asLongBuffer();
                for (int i = 0; i < indices.length; i += lanes.capacity()) {
                    int count = Math.min(lanes.capacity(), indices.length - i);
                    lanes.put(0, indices, i, count);
                    destination.write(bytes.array(), 0, count * Long.BYTES);
                }
            });
        }

        Tensor bindSparse(SparseTensorProto initializer, String name, String context) {
            return bindSparse(initializer, name, context, null);
        }

        Tensor bindSparse(SparseTensorProto initializer, String name, String context, String defaultState) {
            var sparse = OnnxSparse.read(initializer);
            var descriptor = sparse.descriptor();
            int length = Onnx.tensorBytes(descriptor);
            charge(length, name);
            var format = sparse.format();
            var elements = payload(initializer.getValues(), format, Math.multiplyExact(sparse.count(), format.width), context + "/values");
            var indices = payload(initializer.getIndices(), OnnxTensor.INT64,
                    Onnx.tensorBytes(sparse.indicesDescriptor()), context + "/indices");
            try {
                var offsets = sparse.offsets(indices);
                var tensor = Tensor.input(descriptor);
                boolean shapeValue = ShapeValues.canBind(descriptor);
                boolean scalar = descriptor.shape().rank() == 0 && !descriptor.hasLogicalFormat();
                if (defaultState == null && (shapeValue || scalar)) {
                    var bytes = sparse.smallValue(length, elements, offsets);
                    literals.put(name, format.hostLiteral(TensorProto.newBuilder().setName(name)
                            .setDataType(format.number).addAllDims(initializer.getDimsList()).build(), bytes));
                    declareScalar(name, descriptor);
                    if (shapeValue) shapes.bind(tensor, bytes);
                    if (scalar) scalars.put(tensor, format.scalar(bytes));
                    if (compileTime.contains(name)) return tensor;
                    return buffer(null, tensor, destination -> destination.write(bytes));
                }
                Payload resolved = destination -> {
                    try { sparse.write(length, elements, offsets, destination); }
                    catch (IOException failure) { throw contextual(context, failure); }
                };
                if (defaultState == null && retainedInvocations != null) {
                    if (sparseLiterals.isEmpty()) sparseLiterals = new HashMap<>();
                    sparseLiterals.put(name, new NativeLiteral.Sparse(descriptor, resolved));
                }
                return buffer(defaultState, tensor, resolved);
            } catch (UncheckedIOException failure) {
                throw new UncheckedIOException(contextual(context, failure.getCause()));
            }
        }

        String nextBufferName() { return "onnx/initializer_" + root.entries.size(); }

        private Tensor buffer(String defaultState, Tensor tensor, Payload payload) {
            String name = defaultState == null ? nextBufferName() : defaultState;
            root.entries.add(new StateEntry(name, StateRole.BUFFER, tensor.descriptor()));
            root.weights.put(name, tensor);
            root.payloads.put(name, payload);
            if (defaultState != null) {
                if (root.defaultLeaves.isEmpty()) root.defaultLeaves = Collections.newSetFromMap(new IdentityHashMap<>());
                root.defaultLeaves.add(tensor);
            }
            return captureWeight(tensor);
        }

        ScalarValue fillValue(AttributeProto attribute, long opset) {
            return OnnxConstants.fillValue(attribute, opset, (tensor, format) ->
                    format.scalar(payload(tensor, format, format.width, scope).data(format.width)));
        }

        private OnnxTensor.Literal payload(TensorProto initializer, OnnxTensor format, int length, String context) {
            charge(length, initializer.getName());
            var literal = format.literal(initializer, length, external);
            if (literal.external() != null) externalSlices.put(literal.external(), context);
            return literal;
        }

        private void charge(int length, String source) {
            require(root.initializers++ < Onnx.MAX_NODES, "ONNX initializers and constants exceed the 10,000-entry limit");
            require(length <= Onnx.MAX_WEIGHT_BYTES, "Initializer exceeds the 256 MiB weight limit: " + source);
            root.totalBytes += length;
            require(root.totalBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES,
                    "Initializers and constants exceed the 1 GiB aggregate weight limit at tensor: " + source);
        }
    }

    private static Set<String> compileTimeValues(List<NodeProto> nodes, List<ValueInfoProto> outputs,
                                                 Map<NodeProto, OnnxLocalFunctions.Node> contexts) {
        var runtime = new HashSet<String>();
        for (var output : outputs) runtime.add(output.getName());
        return compileTimeValues(nodes, runtime, contexts);
    }

    private static Set<String> compileTimeValues(List<NodeProto> nodes, Set<String> published,
                                                 Map<NodeProto, OnnxLocalFunctions.Node> contexts) {
        var runtime = new HashSet<>(published);
        var parameters = new HashSet<String>();
        for (var node : nodes) {
            for (var child : subgraphs(node)) runtime.addAll(freeNames(child));
            for (var configuration : node.getDeviceConfigurationsList())
                for (var sharding : configuration.getShardingSpecList()) runtime.add(sharding.getTensorName());
            if (OnnxGradient.matches(node)) OnnxGradient.addReferences(node, runtime);
            var context = contexts.get(node);
            if (context.alias() || !node.getDomain().isEmpty()) {
                runtime.addAll(node.getInputList());
                continue;
            }
            long opset = context.opset();
            boolean metadata = OnnxShapeOps.takesLiteralInputs(node.getOpType(), opset)
                    && !node.getOpType().equals("Slice") && !node.getOpType().equals("Pad")
                    || Set.of("CastLike", "Expand", "TopK").contains(node.getOpType());
            for (int i = 0; i < node.getInputCount(); i++)
                (metadata && i > 0 || node.getOpType().equals("ConstantOfShape") && i == 0 || node.getOpType().equals("Range")
                        ? parameters : runtime)
                        .add(node.getInput(i));
        }
        parameters.removeAll(runtime);
        return parameters;
    }

    private static TensorShapeProto annotation(ValueInfoProto info) {
        var type = info.getType().getTensorType();
        require(info.getType().hasTensorType() && type.hasShape(), "Expected a tensor of known rank for " + info.getName());
        require(type.getShape().getDimCount() <= 32, "Port rank exceeds 32: " + info.getName());
        return type.getShape();
    }

    private static TensorDescriptor inputDescriptor(ValueInfoProto info, Map<String, Dimension> symbols,
                                                    ShapeConstraints constraints) {
        require(info.getType().hasTensorType(), "Expected a tensor for " + info.getName());
        var type = OnnxTensor.of(info.getType().getTensorType().getElemType());
        if (!info.getType().getTensorType().hasShape()) return type.descriptor(Shape.unranked());
        var shape = annotation(info);
        var axes = new Dimension[shape.getDimCount()];
        for (int axis = 0; axis < axes.length; axis++) {
            var dim = shape.getDim(axis);
            if (dim.hasDimValue()) axes[axis] = fixedDimension(info.getName(), axis, dim.getDimValue());
            else if (!dim.getDimParam().isEmpty()) {
                String symbol = dimensionName(dim.getDimParam());
                axes[axis] = symbols.computeIfAbsent(symbol, name -> constraints.resolve(new DynamicDimension(name)));
            } else axes[axis] = constraints.resolve(constraints.anonymous(info, axis, axes.length));
        }
        var descriptor = type.descriptor(Shape.ofDimensions(axes));
        Onnx.checkTensorShape(descriptor);
        return descriptor;
    }

    private static TypeProto.Tensor regionTensor(ValueInfoProto info) {
        if (!info.hasType()) return null;
        require(info.getType().hasTensorType(), "Expected a tensor for " + info.getName());
        return info.getType().getTensorType();
    }

    private static Shape regionShape(ValueInfoProto info) {
        var type = regionTensor(info);
        return type == null ? null : type.hasShape() ? OnnxValueTypes.shape(type.getShape()) : Shape.unranked();
    }

    private static void checkRepeatAnnotation(RepeatPort port, TensorDescriptor actual, Constants constants) {
        var declared = port.type();
        if (declared == null) return;
        require(declared.hasSameElementType(actual), "Port " + port.name() + " has a different tensor element type");
        var shape = declared.shape();
        if (!shape.isRanked()) return;
        require(actual.shape().isRanked() && shape.rank() == actual.shape().rank(),
                "Port " + port.name() + " rank differs from its tensor");
        for (int axis = 0; axis < shape.rank(); axis++) {
            var dim = shape.dimension(axis);
            checkAnnotationExtent(port.name(), axis, actual.shape().dimension(axis),
                    dim instanceof StaticDimension fixed ? fixed : null,
                    dim instanceof DynamicDimension symbol ? symbol.symbol() : null, constants);
        }
    }

    private static void checkRegionAnnotation(ValueInfoProto info, TensorDescriptor descriptor, Constants constants) {
        checkRegionAnnotation(info.getName(), regionTensor(info), descriptor, constants);
    }

    private static void checkRegionAnnotation(String name, TypeProto.Tensor type, TensorDescriptor descriptor, Constants constants) {
        // Region formals are bound by the enclosing operator; a name-only value is an absent annotation.
        if (type == null) return;
        checkPortType(name, type, descriptor);
        if (type.hasShape()) {
            var shape = type.getShape();
            require(shape.getDimCount() <= 32, "Port rank exceeds 32: " + name);
            checkAnnotationRank(name, shape, descriptor);
            checkAnnotation(name, shape, descriptor, constants);
        }
    }

    private static TensorShapeProto checkedAnnotation(ValueInfoProto info, TensorDescriptor descriptor) {
        var declared = annotation(info);
        checkPortType(info, descriptor);
        checkAnnotationRank(info.getName(), declared, descriptor);
        return declared;
    }
    private static void checkAnnotationRank(String name, TensorShapeProto shape, TensorDescriptor descriptor) {
        require(descriptor.shape().isRanked() && shape.getDimCount() == descriptor.shape().rank(),
                "Port " + name + " rank differs from its tensor");
    }

    private static void checkPortType(ValueInfoProto info, TensorDescriptor descriptor) {
        require(info.getType().hasTensorType(), "Expected a tensor for " + info.getName());
        checkPortType(info.getName(), info.getType().getTensorType(), descriptor);
    }

    private static void checkPortType(String name, TypeProto.Tensor type, TensorDescriptor descriptor) {
        var declared = OnnxTensor.of(type.getElemType());
        var actual = OnnxTensor.of(descriptor);
        require(declared == actual, "Port " + name + " declares " + declared + " but the tensor has " + actual);
    }

    private static void checkAnnotation(ValueInfoProto info, TensorDescriptor descriptor, Constants constants) {
        checkAnnotation(info.getName(), checkedAnnotation(info, descriptor), descriptor, constants);
    }

    private static void checkAnnotation(String name, TensorShapeProto declared, TensorDescriptor descriptor, Constants constants) {
        for (int axis = 0; axis < declared.getDimCount(); axis++) {
            var dim = declared.getDim(axis);
            checkAnnotationExtent(name, axis, descriptor.shape().dimension(axis),
                    dim.hasDimValue() ? fixedDimension(name, axis, dim.getDimValue()) : null,
                    dim.getDimParam().isEmpty() ? null : dimensionName(dim.getDimParam()), constants);
        }
    }

    private static void checkAnnotationExtent(String name, int axis, Dimension inferred,
                                              StaticDimension fixed, String symbol, Constants constants) {
        var expected = fixed != null ? fixed : symbol != null ? constants.annotationExtent(symbol, inferred) : inferred;
        if (fixed != null && !constants.conditional && constants.constraints.proveSlice(inferred, fixed)) throw new RebindShapes();
        if (!constants.conditional && !(inferred instanceof StaticDimension) && constants.constraints.equal(inferred, expected))
            throw new RebindShapes();
        require(expected.equals(inferred), annotationMismatch(name, axis, inferred, expected));
    }

    private static String annotationMismatch(String name, int axis, Dimension inferred, Dimension expected) {
        return "Port " + name + " axis " + axis + " declares " + extentLabel(expected)
                + " but the tensor has " + extentLabel(inferred);
    }

    private static String extentLabel(Dimension dimension) {
        return dimension instanceof StaticDimension fixed ? Long.toString(fixed.size()) : dimension.toString();
    }

    private static final class TopLevelAnnotations {
        private final Constants constants;
        private final BatchRepair batchRepair;
        private final Set<Dimension> batchAxes = new HashSet<>();
        private final Map<Dimension, Tensor> runtimeOwners = new HashMap<>();
        final Set<Tensor> validationRoots = new LinkedHashSet<>();
        private final ExtentEquivalence classes = new ExtentEquivalence();
        final Map<Dimension, Long> bindings = new LinkedHashMap<>();

        TopLevelAnnotations(Constants constants, BatchRepair batchRepair, List<Tensor> inputs) {
            this.constants = constants;
            this.batchRepair = batchRepair;
            if (batchRepair != null) for (var input : inputs) {
                var shape = input.descriptor().shape();
                if (shape.isRanked() && shape.rank() > 0 && shape.dimension(0) instanceof DynamicDimension batch)
                    batchAxes.add(batch);
            }
        }

        void trackRuntimeOwner(Tensor value) {
            if (value == null) return;
            var shape = value.descriptor().shape();
            if (shape.isRanked()) for (var axis : shape.dimensions()) {
                // A rank-specialized producer can introduce anonymous extents without an explicit shape operand.
                // Bind those at publication, not by treating a declaration as a proof before specialization.
                if (constants.runtimeDependent && !constants.inputAxes.contains(axis)
                        && axis instanceof ExpressionDimension expression
                        && expression.expression() instanceof DimensionExpression.Unknown)
                    constants.runtimeExtents.add(axis);
                if (runtimeExtent(axis, constants.runtimeExtents)) runtimeOwners.putIfAbsent(axis, value);
            }
        }

        void check(ValueInfoProto info, TensorDescriptor descriptor, boolean publicOutput) {
            if (publicOutput && !info.getType().getTensorType().hasShape()) {
                checkPortType(info, descriptor);
                return;
            }
            var declared = checkedAnnotation(info, descriptor);
            for (int axis = 0; axis < declared.getDimCount(); axis++) {
                var dim = declared.getDim(axis);
                var inferred = descriptor.shape().dimension(axis);
                Dimension expected;
                if (dim.hasDimValue()) {
                    expected = fixedDimension(info.getName(), axis, dim.getDimValue());
                    var batch = batchAxis(inferred);
                    if (batch != null) {
                        batchRepair.conflicts().add(new Onnx.BatchShapeConflict(info.getName(), axis, dim.getDimValue(), batch.symbol()));
                        if (batchRepair.enabled()) continue;
                    }
                    if (publicOutput && !constants.runtimeExtents.isEmpty() && runtimeExtent(inferred, constants.runtimeExtents)) {
                        var previous = bindings.putIfAbsent(inferred, dim.getDimValue());
                        require(previous == null || previous == dim.getDimValue(),
                                "Port " + info.getName() + " axis " + axis + " has conflicting declared runtime extents");
                        continue;
                    }
                    if (constants.constraints.proveSlice(inferred, (StaticDimension) expected)) throw new RebindShapes();
                } else if (!dim.getDimParam().isEmpty()) {
                    expected = constants.symbols.computeIfAbsent(dimensionName(dim.getDimParam()), unused -> inferred);
                } else continue;
                if (inferred.equals(expected)) continue;
                var runtimeInferred = runtimeOwners.get(inferred);
                var runtimeExpected = runtimeOwners.get(expected);
                require((runtimeInferred != null || descriptorExtent(inferred))
                                && (runtimeExpected != null || descriptorExtent(expected)),
                        annotationMismatch(info.getName(), axis, inferred, expected));
                var left = classes.root(inferred);
                var right = classes.root(expected);
                if (left.equals(right)) continue;
                require(!(left instanceof StaticDimension && right instanceof StaticDimension),
                        annotationMismatch(info.getName(), axis, left, right));
                if (runtimeInferred == null && runtimeExpected == null && constants.constraints.equal(inferred, expected))
                    throw new RebindShapes();
                classes.join(left, right);
                // The descriptor check is an execution root even when its tensor is not published.
                if (runtimeInferred != null) validationRoots.add(runtimeInferred);
                if (runtimeExpected != null) validationRoots.add(runtimeExpected);
                // Do not substitute a formula for an input dimension: the caller's
                // concrete descriptors must bind its independent operands first.
                bindings.put(DimensionExpressions.equalityCheck(inferred, expected), 0L);
            }
        }

        private DynamicDimension batchAxis(Dimension inferred) {
            if (inferred instanceof DynamicDimension batch && batchAxes.contains(batch)) return batch;
            // A reshape with an inferred extent can carry B as exactDivide(k * B, k).
            if (!batchAxes.isEmpty() && inferred instanceof ExpressionDimension formula
                    && formula.expression() instanceof DimensionExpression.ExactQuotient quotient
                    && quotient.divisor() instanceof StaticDimension divisor && divisor.size() > 0) {
                if (divisor.size() == 1 && quotient.dividend() instanceof DynamicDimension batch
                        && batchAxes.contains(batch)) return batch;
                if (quotient.dividend() instanceof ExpressionDimension numerator
                        && numerator.expression() instanceof DimensionExpression.Product product
                        && product.coefficient() == divisor.size() && product.factors().size() == 1) {
                    var term = product.factors().entrySet().iterator().next();
                    if (term.getValue() == 1L && term.getKey() instanceof DynamicDimension batch
                            && batchAxes.contains(batch)) return batch;
                }
            }
            return null;
        }

        private boolean descriptorExtent(Dimension dimension) {
            return ExtentEquivalence.descriptorDerivable(dimension, constants.inputAxes::contains, constants.runtimeExtents);
        }
    }

    private static boolean runtimeExtent(Dimension dimension, Set<Dimension> runtimeExtents) {
        if (runtimeExtents.contains(dimension)) return true;
        if (!(dimension instanceof ExpressionDimension formula)) return false;
        return switch (formula.expression()) {
            case DimensionExpression.LinearCombination sum ->
                    sum.coefficients().keySet().stream().anyMatch(axis -> runtimeExtent(axis, runtimeExtents));
            case DimensionExpression.Product product ->
                    product.factors().keySet().stream().anyMatch(axis -> runtimeExtent(axis, runtimeExtents));
            case DimensionExpression.FloorDivision division -> runtimeExtent(division.dividend(), runtimeExtents);
            case DimensionExpression.CeilingDivision division -> runtimeExtent(division.dividend(), runtimeExtents);
            case DimensionExpression.ClampedShift shift -> runtimeExtent(shift.input(), runtimeExtents);
            case DimensionExpression.ExactQuotient quotient -> runtimeExtent(quotient.dividend(), runtimeExtents)
                    || runtimeExtent(quotient.divisor(), runtimeExtents);
            case DimensionExpression.EqualityCheck equality -> runtimeExtent(equality.left(), runtimeExtents)
                    || runtimeExtent(equality.right(), runtimeExtents);
            case DimensionExpression.RangeLength range -> runtimeExtent(range.start(), runtimeExtents)
                    || runtimeExtent(range.limit(), runtimeExtents);
            case DimensionExpression.Broadcast broadcast -> runtimeExtent(broadcast.left(), runtimeExtents)
                    || runtimeExtent(broadcast.right(), runtimeExtents);
            case DimensionExpression.Unknown ignored -> false;
        };
    }

    private static StaticDimension fixedDimension(String name, int axis, long size) {
        require(size >= 0, "Port " + name + " axis " + axis + " has unsupported extent " + size);
        return new StaticDimension(size);
    }

    static String dimensionName(String symbol) {
        require(!symbol.isBlank() && symbol.equals(symbol.strip()) && symbol.codePoints().noneMatch(Character::isISOControl),
                "Invalid ONNX dimension symbol");
        return symbol;
    }

    private static void define(Map<String, Tensor> values, String name, Tensor tensor) {
        require(!name.isEmpty() && values.putIfAbsent(name, tensor) == null,
                "Empty or duplicate value definition: " + name);
    }

    private static Tensor lookup(Map<String, Tensor> values, String name) {
        var value = values.get(name);
        require(value != null, "Unknown input or graph output: " + name);
        return value;
    }

    private static Tensor lowerRetained(NodeProto node, List<Tensor> operands, Constants constants, int annotatedRank,
                                        OnnxGradientRouting.NativePlan plan) {
        return lowerRetainedOutputs(node, operands, constants, annotatedRank, plan).getFirst();
    }

    private static List<Tensor> lowerRetainedOutputs(NodeProto node, List<Tensor> operands, Constants constants,
                                                     int annotatedRank, OnnxGradientRouting.NativePlan plan) {
        var inputs = node.getInputList();
        if (constants.retainedInvocations != null)
            constants.retainedInvocations.put(node, new NativeInvocation(inputs, node.getOutputList(), plan));
        var context = node.getOutputCount() == 0 ? "" : node.getOutput(0);
        return plan.lower(operands, new Regions(constants, context, annotatedRank, inputs));
    }

    private static void publishRetained(NodeProto node, Map<String, Tensor> values, Constants constants,
                                        Map<String, Integer> ranks, OnnxGradientRouting.NativePlan plan) {
        int rank = node.getOutputCount() == 0 ? -1 : ranks.getOrDefault(node.getOutput(0), -1);
        var outputs = lowerRetainedOutputs(node, Arrays.asList(operands(node, values)), constants, rank, plan);
        for (int i = 0; i < outputs.size(); i++) {
            var result = outputs.get(i);
            if (result == null) continue;
            Onnx.checkTensorShape(result.descriptor());
            define(values, node.getOutput(i), result);
        }
    }

    private static boolean resolvesLiteralInputs(NodeProto node, long opset) {
        return OnnxShapeOps.takesLiteralInputs(node.getOpType(), opset) || node.getOpType().equals("Tile")
                || node.getOpType().equals("TopK");
    }

    private static Tensor operation(NodeProto node, Map<String, Tensor> values, Constants constants, long opset,
                                    boolean allowSliceWindow, int annotatedRank) {
        String kind = node.getOpType();
        switch (kind) {
            case "Resize", "Upsample" -> {
                require(node.getInputCount() != 0 && !node.getInput(0).isEmpty(), kind + " requires input X");
                return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                        OnnxResize.decode(kind, attributes(node, opset), opset));
            }
            case "GridSample", "AffineGrid" -> {
                require(node.getInputCount() == 2 && node.getInputList().stream().noneMatch(String::isEmpty),
                        kind + " requires two inputs");
                var inputs = Arrays.asList(operands(node, values));
                var result = lowerRetained(node, inputs, constants, annotatedRank,
                        OnnxGridImage.decode(kind, attributes(node, opset), opset));
                trackNativeExtents(result, inputs, constants);
                return result;
            }
            case "RoiAlign", "MaxRoiPool" -> {
                int count = kind.equals("RoiAlign") ? 3 : 2;
                require(node.getInputCount() == count && node.getInputList().stream().noneMatch(String::isEmpty),
                        kind + " requires " + count + " inputs");
                return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                        OnnxRoiImage.decode(kind, attributes(node, opset), opset));
            }
            case "Col2Im" -> {
                return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                        OnnxCol2Im.decode(attributes(node, opset), opset, annotatedRank));
            }
            case "TensorScatter" -> {
                require((node.getInputCount() == 2 || node.getInputCount() == 3)
                                && !node.getInput(0).isEmpty() && !node.getInput(1).isEmpty(),
                        "TensorScatter requires cache, update and optional starts");
                var plan = OnnxTensorScatter.decode(attributes(node, opset), opset);
                if (constants.retainedInvocations != null)
                    constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                return plan.apply(lookup(values, node.getInput(0)), lookup(values, node.getInput(1)), optionalInput(node, values, 2));
            }
            case "NonZero", "Compress" -> {
                boolean nonZero = kind.equals("NonZero");
                require(node.getInputCount() == (nonZero ? 1 : 2) && node.getInputList().stream().noneMatch(String::isEmpty),
                        nonZero ? "NonZero requires one input" : "Compress requires data and condition");
                var axis = attributes(node, opset).get("axis");
                OnnxGradientRouting.NativePlan plan = nonZero ? new OnnxDynamicOps.NonZero(opset)
                        : new OnnxDynamicOps.Compress(axis == null ? OptionalLong.empty() : OptionalLong.of(integerAttribute(axis, 0)), opset);
                if (constants.retainedInvocations != null)
                    constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                return plan.lower(Arrays.asList(operands(node, values)), new Regions(constants, node.getOutput(0), annotatedRank)).getFirst();
            }
            case "NonMaxSuppression" -> {
                require(opset >= 10, "NonMaxSuppression requires opset 10");
                require(node.getInputCount() >= 2 && node.getInputCount() <= 5
                                && !node.getInput(0).isEmpty() && !node.getInput(1).isEmpty(),
                        "NonMaxSuppression requires boxes and scores and accepts up to three optional inputs");
                long format = integerAttribute(attributes(node, opset).get("center_point_box"), 0L);
                require(format == 0 || format == 1, "NonMaxSuppression center_point_box must be 0 or 1");
                return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                        new SuppressionPlan(format == 1));
            }
            case "DFT", "STFT", "BlackmanWindow", "HammingWindow", "HannWindow", "MelWeightMatrix" -> {
                var inputs = operands(node, values);
                var attrs = attributes(node, opset);
                var plan = switch (kind) {
                    case "DFT" -> OnnxFourier.decode(attrs, opset);
                    case "STFT" -> OnnxShortTimeFourier.decode(attrs, opset);
                    default -> OnnxSignalGenerators.decode(kind, attrs, opset);
                };
                if (constants.retainedInvocations != null)
                    constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                var result = plan.lower(Arrays.asList(inputs), new Regions(constants, node.getOutput(0), annotatedRank)).getFirst();
                trackNativeExtents(result, Arrays.asList(inputs), constants);
                return result;
            }
            case "RandomUniform", "RandomUniformLike", "RandomNormal", "RandomNormalLike", "Bernoulli", "Multinomial" -> {
                var state = GraphRngState.fromTensor(constants.rng());
                var attrs = attributes(node, opset);
                SamplingPlan plan = kind.equals("Bernoulli") || kind.equals("Multinomial")
                        ? OnnxCategoricalRandom.decode(kind, attrs, opset) : OnnxRandomDraw.decode(kind, attrs, opset);
                var result = plan.draw(Arrays.asList(operands(node, values)), state);
                if (constants.retainsEffect(node))
                    constants.retainedRandom.put(node, new NativeSampling(node.getInputList(), plan));
                constants.finishRandom(node, state, result.output(), null, result.nextState());
                return result.output();
            }
            default -> { }
        }
        int arity = switch (kind) {
            case "Det", "Einsum", "Trilu", "LpPool", "GlobalLpPool" -> 1;
            case "Identity", "Transpose", "Abs", "Neg", "Exp", "Log", "Sqrt", "Floor", "Ceil", "Sin", "Cos",
                    "Sigmoid", "Tanh", "Relu", "Softmax", "LogSoftmax", "Not", "Cast", "Shape", "Size",
                    "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Erf", "Reciprocal", "Sign",
                    "ConstantOfShape", "Clip", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Cosh", "Sinh",
                    "Tan", "Round", "IsNaN", "IsInf", "BitwiseNot", "BitCast", "Gelu", "Swish",
                    "Elu", "Selu", "Celu", "LeakyRelu", "HardSigmoid", "HardSwish", "Softplus", "Softsign",
                    "ThresholdedRelu", "Mish", "Shrink", "DepthToSpace", "SpaceToDepth", "EyeLike", "ArgMin", "ArgMax", "Hardmax" -> 1;
            case "LpNormalization", "MeanVarianceNormalization", "LRN" -> 1;
            case "Add", "Sub", "Mul", "Div", "Pow", "Equal", "Less", "Greater", "And", "Or", "MatMul", "Gemm", "Conv", "Gather",
                    "ConvTranspose", "MaxUnpool",
                    "CenterCropPad",
                    "CastLike", "Expand", "LessOrEqual", "GreaterOrEqual", "Xor", "ReverseSequence",
                    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitShift", "Mod", "PRelu", "GatherElements", "GatherND", "CumSum", "CumProd" -> 2;
            case "Pad", "Reshape", "Unsqueeze" -> OnnxShapeOps.takesLiteralInputs(kind, opset) ? 2 : 1;
            case "Tile" -> opset < 6 ? 3 : 2;
            case "Slice" -> opset >= 10 ? 3 : 1;
            case "Squeeze", "Flatten", "Concat", "Min", "Max", "Sum", "Mean" -> 1;
            case "Where", "Range", "Scatter", "ScatterElements", "ScatterND", "OneHot" -> 3;
            case "DeformConv" -> 3;
            default -> {
                require(OnnxReduction.supports(kind), "Unsupported operator in opset " + opset);
                yield 1;
            }
        };
        int since = switch (kind) {
            case "Sin", "Cos", "Acos", "Asin", "Atan", "Tan" -> 7;
            case "Where", "Erf", "Sign", "Acosh", "Asinh", "Atanh", "Cosh", "Sinh", "IsNaN", "Shrink",
                    "Scatter", "OneHot", "EyeLike", "MaxUnpool", "MeanVarianceNormalization" -> 9;
            case "IsInf", "ThresholdedRelu", "Mod", "ReverseSequence" -> 10;
            case "Round", "GatherElements", "GatherND", "ScatterElements", "ScatterND", "CumSum", "Det" -> 11;
            case "LessOrEqual", "GreaterOrEqual", "Celu", "Einsum" -> 12;
            case "HardSwish", "Trilu" -> 14;
            case "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "Mish" -> 18;
            case "CenterCropPad" -> 18;
            case "DeformConv" -> 19;
            case "Gelu" -> 20;
            case "Swish" -> 24;
            case "BitCast", "CumProd" -> 26;
            case "BitShift" -> 11;
            default -> 1;
        };
        require(opset >= since, kind + " requires opset " + since + " or later");
        boolean gemm = kind.equals("Gemm");
        boolean optional = switch (kind) {
            case "Conv", "Gemm", "ConvTranspose", "MaxUnpool" -> node.getInputCount() == 3;
            case "DeformConv" -> node.getInputCount() == 4 || node.getInputCount() == 5;
            case "Clip" -> opset >= 11 && node.getInputCount() >= 2 && node.getInputCount() <= 3;
            case "Squeeze" -> opset >= 13 && node.getInputCount() == 2;
            case "Trilu" -> node.getInputCount() == 2;
            case "Pad" -> opset >= 11 && node.getInputCount() == 3 || opset >= 18 && node.getInputCount() == 4;
            case "Slice" -> opset >= 10 && (node.getInputCount() == 4 || node.getInputCount() == 5);
            case "Concat", "Min", "Max", "Sum", "Mean", "Einsum" -> node.getInputCount() > 1;
            default -> OnnxReduction.supports(kind) && OnnxReduction.axesInput(kind, opset) && node.getInputCount() == 2;
        };
        require(node.getInputCount() == arity || optional,
                "Unexpected number of inputs: " + node.getInputCount());
        if (gemm && opset < 11)
            require(node.getInputCount() == 3 && !node.getInput(2).isEmpty(), "Gemm requires a bias input before opset 11");
        var attributes = attributes(node, opset);
        if (kind.equals("Range")) {
            require(opset >= 11, "Range requires opset 11");
            var plan = new RangePlan(integerAttribute(attributes.get("stash_type"), 1), opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            var args = node.getInputList().stream().map(name -> lookup(values, name)).toList();
            return plan.lower(args, new Regions(constants, node.getOutput(0), annotatedRank)).getFirst();
        }
        if (kind.equals("ConstantOfShape")) {
            var request = lookup(values, node.getInput(0));
            boolean foldedShape = constants.shapes.dimensions(request) != null;
            var literal = attributes.get("value");
            var valueType = literal == null ? null : OnnxTensor.of(literal.getT().getDataType());
            final FillPlan plan;
            if (valueType != null && valueType.encodedDataType != null) {
                var encoded = valueType.encodedDataType;
                require(opset >= Math.max(encoded.unsigned() ? 9 : 20, OnnxNumericFormats.castOpset(encoded))
                                && !OnnxNumericFormats.packedSix(encoded), "Unsupported ConstantOfShape dtype in opset " + opset);
                var tensor = literal.getT();
                require(tensor.getDimsCount() == 1 && tensor.getDims(0) == 1, "ConstantOfShape value must contain one element");
                var descriptor = valueType.descriptor(Shape.of(1));
                var payload = constants.payload(tensor, valueType, Onnx.tensorBytes(descriptor), constants.scope);
                plan = new FillPlan(null, null, new NativeLiteral.Dense(descriptor, payload), foldedShape);
            } else {
                var fill = constants.fillValue(literal, opset);
                var format = valueType == null ? null : valueType.narrowInteger;
                if (format != null) requireNarrowCast(format, opset);
                plan = new FillPlan(fill, format, null, foldedShape);
            }
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(request, new Regions(constants, node.getOutput(0), annotatedRank), true);
        }
        var left = lookup(values, node.getInput(0));
        var encoded = OnnxNumericFormats.format(left);
        if (kind.equals("LRN") || kind.equals("LpNormalization") || kind.equals("MeanVarianceNormalization")) {
            var type = left.descriptor().dataType();
            int bf16 = kind.equals("LpNormalization") ? 22 : 13;
            require(type.isFloating() && (type != DataType.BFLOAT16 || opset >= bf16),
                    kind + " with " + type + " is unsupported in opset " + opset);
            return lowerRetained(node, List.of(left), constants, annotatedRank, decodeExtendedNormalization(kind, attributes));
        }
        if (kind.equals("Det")) {
            checkOperatorType(kind, left.descriptor().dataType(), opset);
            return lowerRetained(node, List.of(left), constants, annotatedRank,
                    (inputs, regions) -> List.of(inputs.getFirst().determinant()));
        }
        if (kind.equals("Einsum")) {
            checkOperatorType(kind, left.descriptor().dataType(), opset);
            var equation = stringAttribute(attributes.get("equation"), null);
            require(equation != null, "Einsum requires an equation");
            var inputs = node.getInputList().stream().map(name -> lookup(values, name)).toList();
            return lowerRetained(node, inputs, constants, annotatedRank, new EinsumPlan(equation));
        }
        if (kind.equals("Trilu")) {
            long upper = integerAttribute(attributes.get("upper"), 1);
            require(upper == 0 || upper == 1, "Trilu upper must be 0 or 1");
            return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank, new TriluPlan(upper == 1));
        }
        var sliceWindow = constants.sliceWindows.get(left);
        if (sliceWindow != null && kind.equals("Identity")) return left;
        if (kind.equals("Expand")) {
            require(opset >= 8, "Expand requires opset 8");
            var request = lookup(values, node.getInput(1));
            var target = constants.shapes.dimensions(request, true);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        new ExpandPlan(target != null)));
            return expand(left, request, target, annotatedRank, constants);
        }
        if (kind.equals("Tile")) return tile(node, left, values, constants, opset);
        if (kind.equals("ReverseSequence")) {
            int batch = Math.toIntExact(integerAttribute(attributes.get("batch_axis"), 1));
            int time = Math.toIntExact(integerAttribute(attributes.get("time_axis"), 0));
            require((batch == 0 || batch == 1) && (time == 0 || time == 1), "ReverseSequence axes must be 0 or 1");
            var plan = new ReversePlan(new IndexOperation.ReverseSequence(batch, time), opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(List.of(left, lookup(values, node.getInput(1))));
        }
        if (kind.equals("DepthToSpace") || kind.equals("SpaceToDepth") || kind.equals("EyeLike")) {
            var plan = OnnxShapeTransforms.decode(kind, attributes, opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(left);
        }
        if (kind.equals("CenterCropPad")) {
            var requested = lookup(values, node.getInput(1));
            var selection = attributes.get("axes");
            var plan = new CenterCropPlan(selection == null ? null : selection.getIntsList().stream().mapToInt(Math::toIntExact).toArray(),
                    constants.shapes.dimensions(requested) != null);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return centerCropPad(left, requested, constants, plan.axes());
        }
        if (OnnxIndexing.isIndexed(kind)) {
            var plan = OnnxIndexing.decodeIndexed(kind, attributes, opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.lower(Arrays.asList(operands(node, values)), new Regions(constants, node.getOutput(0), annotatedRank)).getFirst();
        }
        if (kind.equals("OneHot")) {
            var depth = lookup(values, node.getInput(1));
            var literal = constants.literals.get(node.getInput(1));
            long axis = integerAttribute(attributes.get("axis"), -1);
            if (constants.retainedInvocations != null) {
                var plan = new OneHotPlan(axis, opset, literal != null || constants.shapes.scalar(depth) != null);
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            }
            return oneHot(left, depth, lookup(values, node.getInput(2)), literal, axis, opset, constants);
        }
        if (kind.equals("Gather")) {
            require(left.descriptor().dataType() != DataType.BFLOAT16 || opset >= 13, "Gather with BFLOAT16 requires opset 13");
            var indices = lookup(values, node.getInput(1));
            require(!indices.descriptor().hasLogicalFormat() && (indices.descriptor().dataType() == DataType.INT32
                    || indices.descriptor().dataType() == DataType.INT64), "Gather indices must be INT32 or INT64");
            int rawAxis = Math.toIntExact(integerAttribute(attributes.get("axis"), 0));
            return gather(left, indices, rawAxis, constants, constants.retainedInvocations == null ? null
                    : folded -> constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(),
                            node.getOutputList(), new OnnxIndexing.Gather(rawAxis, folded))));
        }
        if (kind.equals("Clip")) {
            var plan = new ClipPlan(opset,
                    opset >= 11 ? 0 : floatAttribute(attributes.get("min"), -Float.MAX_VALUE),
                    opset >= 11 ? 0 : floatAttribute(attributes.get("max"), Float.MAX_VALUE));
            return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank, plan);
        }
        if (kind.equals("Min") || kind.equals("Max") || kind.equals("Sum") || kind.equals("Mean")) {
            var inputs = node.getInputList().stream().map(name -> lookup(values, name)).toList();
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        (args, _) -> List.of(variadic(kind, args, opset))));
            return variadic(kind, inputs, opset);
        }
        if (OnnxReduction.supports(kind)) {
            boolean namedAxes = OnnxReduction.axesInput(kind, opset) && node.getInputCount() == 2 && !node.getInput(1).isEmpty();
            boolean runtimeAxes = namedAxes && !constants.literals.containsKey(node.getInput(1));
            Tensor axes = runtimeAxes ? lookup(values, node.getInput(1)) : null;
            var plan = OnnxReduction.plan(node, left.descriptor(), attributes, constants.literals, opset, runtimeAxes);
            if (constants.retainedInvocations != null && !OnnxTensor.nativeFloat8(left.descriptor().dataType())) {
                // A retained call consumes a logical slice, not the forward mask carrier.
                // A folded literal axis is still an operand at the replacement point.
                var inputs = namedAxes ? node.getInputList() : List.of(node.getInput(0));
                constants.retainedInvocations.put(node, new NativeInvocation(inputs, node.getOutputList(),
                        namedAxes ? plan.withDataAxes() : plan));
            }
            return plan.lower(left, axes, sliceWindow, annotatedRank, rank -> runtimeShape(constants, rank));
        }
        if (kind.equals("ArgMin") || kind.equals("ArgMax"))
            return lowerRetained(node, List.of(left), constants, annotatedRank, OnnxOrdering.axisExtreme(kind, attributes, opset));
        if (kind.equals("Hardmax"))
            return lowerRetained(node, List.of(left), constants, annotatedRank, OnnxOrdering.hardmax(attributes, opset));
        if (kind.equals("CumSum") || kind.equals("CumProd")) {
            var axis = lookup(values, node.getInput(1));
            var literal = constants.scalars.get(axis);
            var plan = new PrefixPlan(kind, OnnxReduction.flag(attributes, "exclusive", 0),
                    OnnxReduction.flag(attributes, "reverse", 0), opset, literal != null);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(left, axis, constants);
        }
        if (kind.equals("Cast") || kind.equals("CastLike")) {
            OnnxTensor target = null;
            if (kind.equals("Cast")) {
                var to = attributes.get("to");
                require(to != null, "Cast requires a destination dtype");
                int number = opset < 6 ? TensorProto.DataType.valueOf(stringAttribute(to, "")).getNumber()
                        : Math.toIntExact(integerAttribute(to, 0));
                target = OnnxTensor.of(number);
            } else require(opset >= 15, "CastLike requires opset 15 or later");
            var rounding = switch (stringAttribute(attributes.get("round_mode"), "up")) {
                case "up" -> IndexOperation.CastRounding.UP;
                case "down" -> IndexOperation.CastRounding.DOWN;
                case "nearest" -> IndexOperation.CastRounding.NEAREST;
                case String unknown -> throw new IllegalArgumentException("Unknown Cast round_mode: " + unknown);
            };
            boolean saturate = OnnxReduction.flag(attributes, "saturate", 1);
            return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                    new CastPlan(target, saturate, rounding, opset));
        }
        if (kind.equals("GlobalAveragePool") || kind.equals("GlobalMaxPool")) {
            var type = left.descriptor().dataType();
            require(type.isFloating() && (type != DataType.BFLOAT16 || opset >= 22),
                    kind + " with " + type + " is unsupported in opset " + opset);
            boolean average = kind.equals("GlobalAveragePool");
            CompositionPlan plan = (args, regions) -> {
                var input = args.getFirst();
                require(input.descriptor().shape().rank() >= 3, kind + " requires at least one spatial axis");
                return List.of(io.github.pho001.synaptik.tensor.ops.PoolingOps.global(input, average));
            };
            return lowerRetained(node, List.of(left), constants, annotatedRank, plan);
        }
        if (kind.equals("GlobalLpPool")) return lowerRetained(node, List.of(left), constants, annotatedRank,
                OnnxExtraPooling.globalLpPool(attributes, opset));
        if (kind.equals("Shape") || kind.equals("Size")) {
            require(left.descriptor().dataType() != DataType.BFLOAT16 || opset >= 13, kind + " with BFLOAT16 requires opset 13");
            var query = OnnxShapeOps.query(kind.equals("Size"), attributes);
            var output = node.getOutput(0);
            var result = shapeQuery(query, left, output, constants);
            if (constants.retainedInvocations != null) {
                if (constants.sliceWindows.containsKey(left) || constants.literals.containsKey(output))
                    query = query.specializedByForward();
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), query));
            }
            return result;
        }
        if (kind.equals("Reshape") && opset >= 5) {
            var request = lookup(values, node.getInput(1));
            var target = constants.shapes.reshapeSizes(request);
            boolean allowZero = OnnxReduction.flag(attributes, "allowzero", 0);
            if (constants.retainedInvocations != null) {
                var plan = new OnnxShapeOps.Reshape(allowZero, target != null);
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            }
            return reshape(left, request, target, allowZero, annotatedRank, constants);
        }
        if (kind.equals("Slice")) {
            var regions = new Regions(constants, node.getOutput(0), annotatedRank);
            if (opset < 10) {
                var plan = OnnxShapeOps.legacySlice(attributes);
                if (constants.retainedInvocations != null)
                    constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                return plan.read(left, regions);
            }
            var descriptorSlice = OnnxShapeOps.descriptorSlice(node, left, values, constants.literals,
                    constants.shapes, constants.runtimeExtents);
            var result = descriptorSlice != null ? descriptorSlice : sliceFromBounds(node, left, values, constants, allowSliceWindow);
            if (constants.retainedInvocations != null) {
                var generalSlice = result.provenance()
                        .filter(source -> source.producer().operation() instanceof Operation.SliceFromBounds).isPresent();
                boolean foldedAxes = left.descriptor().shape().isRanked() && node.getInputCount() > 3
                        && !node.getInput(3).isEmpty() && constants.literals.containsKey(node.getInput(3));
                // Descriptor slices and loop windows may both fold named geometry.
                var plan = new OnnxShapeOps.Slice(!generalSlice, foldedAxes);
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            }
            return result;
        }
        if (kind.equals("Pad")) {
            var plan = OnnxPadding.plan(node, attributes, constants.literals, opset);
            var result = OnnxPadding.read(plan, node, left, optionalInput(node, values, 1),
                    optionalInput(node, values, 2), optionalInput(node, values, 3), constants.literals,
                    new Regions(constants, node.getOutput(0), annotatedRank));
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return result;
        }
        if (kind.equals("Squeeze") || kind.equals("Unsqueeze")) {
            boolean squeeze = kind.equals("Squeeze");
            require(left.descriptor().dataType() != DataType.BFLOAT16 || opset >= 13,
                    kind + " with BFLOAT16 requires opset 13");
            var axes = opset >= 13 ? optionalInput(node, values, 1) : null;
            boolean literal = axes != null && constants.literals.containsKey(node.getInput(1));
            var plan = OnnxShapeOps.singleton(squeeze, opset, attributes, literal);
            var fixed = literal ? OnnxShapeOps.vector(node, constants.literals, 1, 32, false, !squeeze) : null;
            var result = plan.read(left, axes, fixed, new Regions(constants, node.getOutput(0), annotatedRank));
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return result;
        }
        if (kind.equals("Reshape")) {
            var plan = new OnnxShapeOps.LegacyReshape(OnnxShapeOps.integers(attributes.get("shape"), "shape"));
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.read(left, new Regions(constants, node.getOutput(0), annotatedRank));
        }
        if (kind.equals("Flatten")) {
            int axis = OnnxShapeOps.flattenAxis(integerAttribute(attributes.get("axis"), 1), opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        new OnnxShapeOps.Flatten(axis)));
            return RuntimeShapeOps.flatten(left, axis);
        }
        if (kind.equals("Concat")) {
            require(opset < 4 || attributes.containsKey("axis"), "Concat requires an axis");
            int axis = Math.toIntExact(integerAttribute(attributes.get("axis"), 1));
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        new ConcatPlan(axis)));
            var inputs = node.getInputList().stream().map(name -> lookup(values, name)).toArray(Tensor[]::new);
            return concatenate(axis, inputs, constants);
        }
        if (kind.equals("MaxPool") || kind.equals("AveragePool")) {
            var plan = OnnxSpatial.decodePool(left, attributes, opset, kind.equals("MaxPool"), false, node.getOutputCount());
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(left).getFirst();
        }
        if (kind.equals("Conv")) {
            var plan = OnnxSpatial.decodeConv(attributes, opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(left, lookup(values, node.getInput(1)), optionalInput(node, values, 2));
        }
        if (kind.equals("ConvTranspose")) {
            var plan = OnnxTransposedConvolution.decode(attributes, opset);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            return plan.apply(left, lookup(values, node.getInput(1)), optionalInput(node, values, 2));
        }
        if (kind.equals("DeformConv"))
            return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                    OnnxDeformableConvolution.decode(attributes, opset));
        if (kind.equals("LpPool")) return lowerRetained(node, List.of(left), constants, annotatedRank,
                OnnxExtraPooling.lpPool(attributes, opset));
        if (kind.equals("MaxUnpool")) return lowerRetained(node, Arrays.asList(operands(node, values)), constants, annotatedRank,
                OnnxExtraPooling.maxUnpool(attributes, node.getInputCount() > 2 && !node.getInput(2).isEmpty(), opset));
        var type = left.descriptor().dataType();
        if (encoded != null) {
            if (kind.equals("Identity") || kind.equals("Transpose")) {
                require(!OnnxNumericFormats.packedSix(encoded)
                                && opset >= Math.max(OnnxNumericFormats.castOpset(encoded),
                                kind.equals("Transpose") && OnnxNumericFormats.float8(encoded) ? 21 : 1),
                        kind + " does not admit " + encoded + " in opset " + opset);
            } else if (!kind.equals("BitCast")) {
                if (encoded.unsigned()) {
                    if (kind.equals("PRelu")) {
                        checkOperatorType(kind, type, opset);
                        var slope = lookup(values, node.getInput(1));
                        sameType(left, slope);
                        return activation(node, left, slope, attributes, opset, constants);
                    }
                    if (arity == 1) return lowerUnary(node, left, constants, OnnxNumericFormats.unsignedUnary(encoded, kind, opset));
                    var right = lookup(values, node.getInput(1));
                    var broadcast = opset < 7 ? legacyBroadcast(attributes) : null;
                    int[] order = broadcastOrder(left, right, broadcast);
                    var result = OnnxNumericFormats.unsignedBinary(order == null ? left : left.permute(order), right, kind, opset, attributes);
                    if (constants.retainedInvocations != null) {
                        if (kind.equals("MatMul")) retainBinary(node, constants, EncodedOps::unsignedMatMul, broadcast, null, false);
                        // The unsigned decoder has already selected the native mode (including Mod and BitShift).
                        else if (result.provenance().orElseThrow().producer().operation() instanceof IndexOperation.UnsignedBinary binary) {
                            var operation = binary.kind();
                            retainBinary(node, constants, (a, b) -> OnnxNumericFormats.binary(a, b, operation), broadcast, null, false);
                        }
                    }
                    return restoreBroadcastOrder(result, order);
                }
                require(opset >= 20 && OnnxNumericFormats.float8(encoded) && (kind.equals("IsInf") || kind.equals("IsNaN")),
                        "Unsupported " + kind + " dtype: " + encoded);
                Function<Tensor, Tensor> test = kind.equals("IsInf") ? infinityTest(attributes) : Tensor::isNaN;
                return lowerUnary(node, left, constants, input -> test.apply(OnnxNumericFormats.decode(input, DataType.FLOAT32)));
            }
        }
        if (kind.equals("BitShift")) require(opset >= 28 || left.descriptor().narrowInteger().filter(format -> !format.signed()).isPresent(),
                "Signed BitShift requires opset 28");
        var narrow = left.descriptor().narrowInteger().orElse(null);
        if (narrow != null) {
            switch (kind) {
                case "Abs", "Neg", "Sign", "BitwiseNot", "Relu" -> {
                    require(narrow.bitWidth() >= 8 && (kind.equals("Abs") && opset >= 6
                                    || kind.equals("Neg") && narrow.signed() && opset >= 6
                                    || kind.equals("Sign") && opset >= 9
                                    || kind.equals("Relu") && narrow.signed() && opset >= 14
                                    || kind.equals("BitwiseNot") && opset >= 18),
                            kind + " does not admit this dtype in opset " + opset);
                    Function<Tensor, Tensor> operation = kind.equals("Relu") ? tensor -> tensor.maximum(ScalarValue.int32(0))
                            : unaryOperation(kind);
                    return lowerUnary(node, left, constants, tensor -> narrow(operation.apply(tensor.cast(DataType.INT32)), narrow));
                }
                case "Add", "Sub", "Mul", "Div", "Mod", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitShift",
                        "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual" -> {
                    int narrowSince = switch (kind) {
                        case "Less", "Greater" -> 9;
                        case "Mod" -> 10;
                        case "Equal" -> 11;
                        case "BitShift" -> 11;
                        case "LessOrEqual", "GreaterOrEqual" -> 12;
                        case "BitwiseAnd", "BitwiseOr", "BitwiseXor" -> 18;
                        default -> 14;
                    };
                    require(narrow.bitWidth() >= 8 && opset >= narrowSince, kind + " does not admit this dtype in opset " + opset);
                    var right = lookup(values, node.getInput(1));
                    sameType(left, right);
                    var operation = binaryOperation(kind, DataType.INT32, DataType.INT32, opset, attributes);
                    return lowerBinary(node, left, right, constants, operation, null, narrow, false);
                }
                case "Identity", "BitCast", "Transpose" -> {}
                default -> throw new IllegalArgumentException("Unsupported " + kind + " dtype: " + narrow);
            }
        }
        if (!kind.equals("Where")) checkOperatorType(kind, type, opset);
        if (arity == 1) {
            var direct = unaryOperation(kind);
            if (direct != null) return lowerUnary(node, left, constants, direct);
            return switch (kind) {
                case "BitCast" -> {
                    var to = attributes.get("to");
                    require(to != null, "BitCast requires a destination dtype");
                    yield lowerRetained(node, List.of(left), constants, annotatedRank,
                            new BitCastPlan(OnnxTensor.of(Math.toIntExact(integerAttribute(to, 0)))));
                }
                case "Transpose" -> {
                    var plan = OnnxShapeOps.transpose(attributes.get("perm"));
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    yield plan.read(left);
                }
                case "IsInf" -> lowerUnary(node, left, constants, infinityTest(attributes));
                case "Gelu" -> lowerUnary(node, left, constants,
                        switch (stringAttribute(attributes.get("approximate"), "none")) {
                            case "none" -> Tensor::gelu;
                            case "tanh" -> Tensor::geluTanhApproximation;
                            default -> throw new IllegalArgumentException("Invalid Gelu approximate attribute");
                        });
                case "Swish", "Elu", "Selu", "Celu", "LeakyRelu", "HardSigmoid", "HardSwish", "Softplus", "Softsign",
                        "ThresholdedRelu", "Mish", "Shrink" -> activation(node, left, null, attributes, opset, constants);
                default -> {
                    int axis = Math.toIntExact(integerAttribute(attributes.get("axis"), opset < 13 ? 1 : -1));
                    var plan = new SoftmaxPlan(axis, kind.equals("LogSoftmax"), opset < 13);
                    if (constants.retainedInvocations != null)
                        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                    yield plan.apply(left);
                }
            };
        }
        var right = lookup(values, node.getInput(1));
        if (kind.equals("Where")) {
            var other = lookup(values, node.getInput(2));
            require(right.descriptor().narrowInteger().map(format -> format.bitWidth() >= 8 && opset >= 9).orElse(true),
                    "Unsupported Where integer dtype");
            require(right.descriptor().encodedDataType().map(format -> format.unsigned() && opset >= 9).orElse(true),
                    "Unsupported Where encoded dtype");
            checkOperatorType(kind, right.descriptor().dataType(), opset);
            sameType(right, other);
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        (args, _) -> List.of(Tensor.where(args.getFirst(), args.get(1), args.get(2)))));
            return Tensor.where(left, right, other);
        }
        if (kind.equals("Pow")) {
            var exponentType = right.descriptor().dataType();
            require(opset >= 12 || exponentType == type, "Pow requires matching dtypes before opset 12");
            require(!exponentType.isBoolean() && (exponentType != DataType.BFLOAT16 || opset >= 15),
                    "Unsupported Pow exponent " + exponentType + " in opset " + opset);
            if (OnnxNumericFormats.unsigned(right))
                return lowerBinary(node, left, right, constants, EncodedOps::unsignedPower, null, null, false);
            require(right.descriptor().encodedDataType().isEmpty(), "Pow does not admit low floating exponents");
        } else sameType(left, right);
        return switch (kind) {
            case "PRelu" -> activation(node, left, right, attributes, opset, constants);
            case "MatMul" -> lowerBinary(node, left, right, constants, Tensor::matmul, null, null, false);
            case "Gemm" -> {
                var plan = new GemmPlan(integerAttribute(attributes.get("transA"), 0) != 0,
                        integerAttribute(attributes.get("transB"), 0) != 0, coefficient(attributes.get("alpha")),
                        coefficient(attributes.get("beta")), opset < 7 && integerAttribute(attributes.get("broadcast"), 0) == 0);
                if (constants.retainedInvocations != null)
                    constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
                yield gemm(left, right, optionalInput(node, values, 2), plan);
            }
            default -> {
                var operation = binaryOperation(kind, type, right.descriptor().dataType(), opset, attributes);
                var broadcast = opset < 7 ? legacyBroadcast(attributes) : null;
                yield lowerBinary(node, left, right, constants, operation, broadcast, null,
                        opset >= 7 && kind.equals("Div") && type.isIntegral());
            }
        };
    }

    private static Tensor lowerUnary(NodeProto node, Tensor operand, Constants constants, Function<Tensor, Tensor> operation) {
        if (constants.retainedInvocations != null)
            constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                    (inputs, _) -> List.of(operation.apply(inputs.getFirst()))));
        return operation.apply(operand);
    }

    // These are already native tensor operations. Retain the selected operation, not
    // a tensor expression whose broadcast or rank may be specialized to the first point.
    private static Function<Tensor, Tensor> unaryOperation(String kind) {
        return switch (kind) {
            case "Identity" -> Tensor::contiguous;
            case "Abs" -> Tensor::abs;
            case "Neg" -> Tensor::neg;
            case "Exp" -> Tensor::exp;
            case "Log" -> Tensor::log;
            case "Sqrt" -> Tensor::sqrt;
            case "Floor" -> Tensor::floor;
            case "Ceil" -> Tensor::ceil;
            case "Sin" -> Tensor::sin;
            case "Cos" -> Tensor::cos;
            case "Acos" -> input -> pointwise(ElementwiseOperation.FloatUnary.ACOS, input);
            case "Acosh" -> input -> pointwise(ElementwiseOperation.FloatUnary.ACOSH, input);
            case "Asin" -> input -> pointwise(ElementwiseOperation.FloatUnary.ASIN, input);
            case "Asinh" -> input -> pointwise(ElementwiseOperation.FloatUnary.ASINH, input);
            case "Atan" -> input -> pointwise(ElementwiseOperation.FloatUnary.ATAN, input);
            case "Atanh" -> input -> pointwise(ElementwiseOperation.FloatUnary.ATANH, input);
            case "Cosh" -> input -> pointwise(ElementwiseOperation.FloatUnary.COSH, input);
            case "Sinh" -> input -> pointwise(ElementwiseOperation.FloatUnary.SINH, input);
            case "Tan" -> input -> pointwise(ElementwiseOperation.FloatUnary.TAN, input);
            case "Round" -> input -> pointwise(ElementwiseOperation.FloatUnary.ROUND, input);
            case "BitwiseNot" -> input -> pointwise(ElementwiseOperation.Bitwise.NOT, input);
            case "IsNaN" -> Tensor::isNaN;
            case "Erf" -> Tensor::erf;
            case "Sign" -> input -> {
                var type = input.descriptor().dataType();
                if (type.isFloating()) return input.sign();
                var zero = Tensor.full(Shape.scalar(), ScalarValue.zero(type));
                return input.greaterThan(zero).cast(type).sub(input.lessThan(zero).cast(type));
            };
            case "Reciprocal" -> Tensor::reciprocal;
            case "Sigmoid" -> Tensor::sigmoid;
            case "Tanh" -> Tensor::tanh;
            case "Relu" -> Tensor::relu;
            case "Not" -> Tensor::logicalNot;
            default -> null;
        };
    }

    private static Tensor activation(NodeProto node, Tensor input, Tensor slope, Map<String, AttributeProto> attributes,
                                     long opset, Constants constants) {
        var plan = OnnxActivations.decode(node.getOpType(), attributes, opset);
        if (constants.retainedInvocations != null)
            constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
        return plan.apply(input, slope);
    }

    private static Tensor optionalInput(NodeProto node, Map<String, Tensor> values, int index) {
        return index < node.getInputCount() && !node.getInput(index).isEmpty()
                ? lookup(values, node.getInput(index)) : null;
    }

    record EinsumPlan(String equation) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, Regions regions) {
            var operands = inputs.toArray(Tensor[]::new);
            var first = inputs.getFirst();
            for (var input : operands) sameType(first, input);
            var encoded = OnnxNumericFormats.format(first);
            if (encoded != null) {
                require(encoded.unsigned(), "Einsum does not admit " + encoded + " data");
                var carrier = encoded == EncodedDataType.UINT64 ? DataType.INT64 : DataType.INT32;
                for (int i = 0; i < operands.length; i++) operands[i] = OnnxNumericFormats.decode(operands[i], carrier);
                return List.of(OnnxNumericFormats.encode(Tensor.einsum(equation, operands), encoded));
            }
            var narrow = first.descriptor().narrowInteger().orElse(null);
            if (narrow != null) {
                require(narrow.bitWidth() >= 8, "Einsum does not admit packed " + narrow + " data");
                for (int i = 0; i < operands.length; i++) operands[i] = operands[i].cast(DataType.INT32);
                return List.of(narrow(Tensor.einsum(equation, operands), narrow));
            }
            return List.of(Tensor.einsum(equation, operands));
        }
    }

    record TriluPlan(boolean upper) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, Regions regions) {
            var diagonal = inputs.size() == 2 ? inputs.get(1) : null;
            return List.of(LinearOps.trilu(inputs.getFirst(), diagonal == null ? Tensor.scalar(ScalarValue.int64(0)) : diagonal, upper));
        }
    }

    private static Tensor reshape(Tensor input, Tensor request, Dimension[] target, boolean allowZero,
                                  int annotatedRank, Constants constants) {
        var source = input.descriptor().shape();
        if (target != null && !source.isRanked() && Arrays.stream(target).allMatch(axis ->
                axis instanceof StaticDimension fixed && (allowZero || fixed.size() != 0))) {
            return input.reshape(Shape.ofDimensions(target));
        }
        // A shape vector can name extents produced by another dynamic region.
        // Keep the value dependency even when those extents have a symbolic expression.
        boolean runtimeTarget = target != null && Arrays.stream(target).anyMatch(axis ->
                axis == null || !allowZero && axis instanceof StaticDimension fixed && fixed.size() == 0
                        ? source.isRanked() && source.dimensions().stream().anyMatch(d -> runtimeExtent(d, constants.runtimeExtents))
                        : runtimeExtent(axis, constants.runtimeExtents) || !OnnxShapeOps.boundDerivable(axis, source));
        if (target == null || !source.isRanked() || runtimeTarget) {
            int rank = shapeVectorRank(request);
            var fallback = runtimeShape(constants, rank < 0 ? annotatedRank : rank);
            var shape = constants.shapes.refineReshapeShape(request, source, allowZero, fallback);
            return RuntimeShapeOps.reshape(input, shapeOperand(request, constants), allowZero, shape);
        }
        return OnnxShapeOps.reshape(input, target, allowZero ? 1 : 0);
    }

    private static Tensor shapeQuery(OnnxShapeOps.Query query, Tensor input, String output, Constants constants) {
        var window = constants.sliceWindows.get(input);
        if (window != null) {
            if (query.size()) return window.size();
            int rank = input.descriptor().shape().rank();
            int start = OnnxShapeOps.clamp(query.start(), rank);
            return window.shape(start, Math.max(start, OnnxShapeOps.clamp(query.end(), rank)));
        }
        var result = query.read(output, input, constants::bind);
        if (!input.descriptor().shape().isRanked()) {
            constants.runtimeDependent = true;
            for (var axis : result.descriptor().shape().dimensions()) trackRuntimeExtent(axis, constants);
        }
        return result;
    }

    private static Tensor gather(Tensor input, Tensor indices, int rawAxis, Constants constants, Consumer<Boolean> retain) {
        var shape = input.descriptor().shape();
        int axis = shape.isRanked() ? shape.normalizeAxis(rawAxis) : rawAxis;
        var fixed = shape.isRanked() && shape.dimension(axis) instanceof StaticDimension dim ? dim : null;
        var index = fixed == null ? null : constants.shapes.scalar(indices);
        boolean scalar = index != null && index.symbolic() == null;
        var indexShape = indices.descriptor().shape();
        var positions = fixed != null && indexShape.isRanked() && indexShape.rank() == 1
                ? constants.shapes.constants(indices) : null;
        if (retain != null) retain.accept(scalar || positions != null);
        if (scalar) return input.select(axis, index.literal());
        if (positions == null) return OnnxIndexing.gather(input, indices, axis);
        boolean normalized = false;
        for (int i = 0; i < positions.length; i++) {
            long position = IndexInference.normalizeSelectIndex(fixed, axis, positions[i]);
            normalized |= position != positions[i];
            positions[i] = position;
        }
        if (positions.length == 1)
            return input.slice(positions, new long[]{positions[0] + 1}, new int[]{axis}, new long[]{1});
        Tensor offsets = indices;
        if (normalized) {
            var literal = TensorProto.newBuilder().addDims(positions.length);
            writeIntegers(literal, DataType.INT64, positions);
            offsets = constants.bind(literal.build());
        }
        return input.gather(offsets, axis);
    }

    record ExpandPlan(boolean folded) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var request = operands.get(1);
            return List.of(expand(operands.getFirst(), request, regions.constants.shapes.dimensions(request, true),
                    regions.annotatedRank(), regions.constants));
        }
    }

    record ConcatPlan(int axis) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(concatenate(axis, operands.toArray(Tensor[]::new), regions.constants));
        }
    }

    private static Tensor expand(Tensor data, Tensor request, List<Dimension> target, int annotatedRank, Constants constants) {
        var source = data.descriptor().shape();
        boolean runtimeTarget = target != null && !constants.runtimeExtents.isEmpty()
                && target.stream().anyMatch(axis -> runtimeExtent(axis, constants.runtimeExtents));
        if (target == null || !source.isRanked() || runtimeTarget) {
            int requestedRank = shapeVectorRank(request);
            int rank = !source.isRanked() || requestedRank < 0 ? annotatedRank : Math.max(source.rank(), requestedRank);
            require(target != null || constants.shapes.constants(request) == null, "Expand extents must be nonnegative");
            var proven = target != null && source.isRanked()
                    ? ShapeBroadcast.broadcast(source, Shape.ofDimensions(target.toArray(Dimension[]::new))).dimensions() : null;
            return new TensorProducer(new Operation.ExpandFromShape(runtimeShape(constants, rank, proven)),
                    List.of(data, shapeOperand(request, constants))).output(0);
        }
        var shape = Shape.ofDimensions(target.toArray(Dimension[]::new));
        var result = ShapeBroadcast.broadcast(source, shape);
        if (constants.shapes.needsCheck(request) || result.dimensions().stream().anyMatch(dimension ->
                dimension instanceof ExpressionDimension formula && formula.expression() instanceof DimensionExpression.Broadcast))
            return new TensorProducer(new IndexOperation.ExpandChecked(shape), List.of(data, shapeOperand(request, constants))).output(0);
        return data.expand(result);
    }

    record TilePlan(boolean legacy, boolean folded) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var data = operands.getFirst();
            var repeats = operands.get(1);
            if (legacy) {
                var axis = operands.get(2);
                var rank = legacyTileRank(data, repeats, axis);
                var repeatLiteral = regions.inputLiteral(1);
                var axisLiteral = regions.inputLiteral(2);
                if (repeatLiteral != null && axisLiteral != null)
                    return List.of(literalTile(data, rank, repeatLiteral, axisLiteral));
                repeats = legacyTileRepeats(data.descriptor().dataType(), rank, repeats, axis);
            } else {
                shapeVectorRank(repeats);
                repeats = shapeOperand(repeats, regions.constants);
            }
            return List.of(runtimeTile(data, repeats, regions.constants));
        }
    }

    private static Tensor tile(NodeProto node, Tensor data, Map<String, Tensor> values, Constants constants, long opset) {
        var inputShape = data.descriptor().shape();
        int rank = inputShape.isRanked() ? inputShape.rank() : -1;
        var repeats = lookup(values, node.getInput(1));
        var type = data.descriptor().dataType();
        if (opset >= 6) {
            require(type != DataType.BFLOAT16 || opset >= 13, "Tile with BFLOAT16 requires opset 13");
            shapeVectorRank(repeats);
            boolean literal = constants.literals.containsKey(node.getInput(1));
            if (constants.retainedInvocations != null) {
                var plan = new TilePlan(false, literal || constants.shapes.constants(repeats) != null);
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(), plan));
            }
            if (rank >= 0 && literal) return data.tile(OnnxShapeOps.vector(node, constants.literals, 32));
            repeats = shapeOperand(repeats, constants);
        } else {
            var axis = lookup(values, node.getInput(2));
            rank = legacyTileRank(data, repeats, axis);
            var repeatLiteral = constants.literals.get(node.getInput(1));
            var axisLiteral = constants.literals.get(node.getInput(2));
            boolean folded = repeatLiteral != null && axisLiteral != null;
            if (constants.retainedInvocations != null)
                constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                        new TilePlan(true, folded)));
            if (folded) return literalTile(data, rank, repeatLiteral, axisLiteral);
            repeats = legacyTileRepeats(type, rank, repeats, axis);
        }
        return runtimeTile(data, repeats, constants);
    }

    private static Tensor literalTile(Tensor data, int rank, OnnxTensor.Literal repeat, OnnxTensor.Literal axis) {
        var type = data.descriptor().dataType();
        var counts = new long[rank];
        Arrays.fill(counts, 1);
        counts[data.descriptor().shape().normalizeAxis(Math.toIntExact(tileInteger(type, axis)))] = tileInteger(type, repeat);
        return data.tile(counts);
    }

    private static int legacyTileRank(Tensor data, Tensor repeats, Tensor axis) {
        var shape = data.descriptor().shape();
        int rank = shape.isRanked() ? shape.rank() : -1;
        var type = data.descriptor().dataType();
        require(rank > 0 && (type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64),
                "Tile before opset 6 requires non-scalar floating data");
        sameType(data, repeats);
        sameType(data, axis);
        for (var arg : List.of(repeats, axis)) {
            var control = arg.descriptor().shape();
            require(control.rank() == 0 || control.equals(Shape.of(1)), "Legacy Tile controls must each contain one value");
        }
        return rank;
    }

    private static Tensor legacyTileRepeats(DataType type, int rank, Tensor repeats, Tensor axis) {
        repeats = repeats.reshape(Shape.scalar());
        axis = axis.reshape(Shape.scalar());
        var count = repeats.cast(DataType.INT64);
        var rawAxis = axis.cast(DataType.INT64);
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var bound = Tensor.scalar(ScalarValue.int64(rank));
        var selected = Tensor.where(rawAxis.lessThan(zero), rawAxis.add(bound), rawAxis);
        var valid = axis.equalTo(rawAxis.cast(type)).logicalAnd(repeats.equalTo(count.cast(type)))
                .logicalAnd(selected.greaterOrEqual(zero)).logicalAnd(selected.lessThan(bound))
                .logicalAnd(count.greaterOrEqual(zero));
        var iota = Tensor.iota(Shape.of(rank), 0, DataType.INT64);
        var one = Tensor.scalar(ScalarValue.int64(1));
        return Tensor.where(valid, Tensor.where(iota.equalTo(selected), count, one), one.neg());
    }

    private static Tensor runtimeTile(Tensor data, Tensor repeats, Constants constants) {
        var tiled = RuntimeShapeOps.tile(data, repeats);
        constants.runtimeDependent = true;
        var result = tiled.descriptor().shape();
        if (result.isRanked()) for (var dimension : result.dimensions()) trackRuntimeExtent(dimension, constants);
        return tiled;
    }

    private static long tileInteger(DataType type, OnnxTensor.Literal literal) {
        var format = OnnxTensor.of(type);
        double value = CastValueConversions.convert(format.scalar(literal.data(format.width)), DataType.FLOAT64).float64Value();
        require(value == Math.rint(value) && value >= -0x1p63 && value < 0x1p63, "Legacy Tile control must be an integer");
        return (long) value;
    }

    private static Tensor[] operands(NodeProto node, Map<String, Tensor> values) {
        return node.getInputList().stream().map(name -> name.isEmpty() ? null : lookup(values, name))
                .toArray(Tensor[]::new);
    }

    record FillPlan(ScalarValue scalar, NarrowInteger format, NativeLiteral encoded, boolean foldedShape)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(apply(operands.getFirst(), regions, false));
        }

        private Tensor apply(Tensor request, Regions regions, boolean counted) {
            var constants = regions.constants;
            var target = constants.shapes.dimensions(request);
            // Only descriptor-derived extents can be used without observing the shape operand.
            boolean runtime = target == null || target.stream().anyMatch(axis -> !ExtentEquivalence.descriptorDerivable(
                    axis, dimension -> dimension instanceof DynamicDimension || constants.inputAxes.contains(dimension),
                    constants.runtimeExtents));
            Shape shape;
            if (runtime) {
                int rank = shapeVectorRank(request);
                require(constants.shapes.constants(request) == null, "ConstantOfShape extents must be nonnegative");
                shape = runtimeShape(constants, rank < 0 ? regions.annotatedRank : rank, target);
            } else shape = Shape.ofDimensions(target.toArray(Dimension[]::new));
            if (encoded != null) {
                var value = constants.bind("", encoded, counted).squeeze(0);
                return runtime ? new TensorProducer(new Operation.ExpandFromShape(shape),
                        List.of(value, shapeOperand(request, constants))).output(0) : value.expand(shape);
            }
            var result = runtime ? RuntimeShapeOps.full(request, scalar, shape) : Tensor.full(shape, scalar);
            return format == null ? result : narrow(result, format);
        }
    }

    record CenterCropPlan(int[] axes, boolean foldedRequest) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(centerCropPad(operands.getFirst(), operands.getLast(), regions.constants, axes));
        }
    }

    record ReversePlan(IndexOperation.ReverseSequence operation, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) { return List.of(apply(operands)); }

        private Tensor apply(List<Tensor> operands) {
            require(operands.getFirst().descriptor().dataType() != DataType.BFLOAT16 || opset >= 28,
                    "ReverseSequence with BFLOAT16 requires opset 28");
            return new TensorProducer(operation, operands).output(0);
        }
    }

    record TopKPlan(int signedAxis, boolean largest, long fixed, long opset) implements OnnxGradientRouting.NativePlan {
        boolean foldedK() { return opset >= 10 && fixed != 0; }

        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return apply(operands.getFirst(), opset < 10 ? null : operands.getLast(),
                    opset < 10 ? fixed : 0, regions.constants);
        }

        private List<Tensor> apply(Tensor input, Tensor count, long k, Constants constants) {
            var type = input.descriptor().dataType();
            require(input.descriptor().narrowInteger().map(format -> format.bitWidth() >= 8 && opset >= 11).orElse(true),
                    "Unsupported TopK integer dtype");
            require(input.descriptor().encodedDataType().map(format -> format.unsigned() && opset >= 11).orElse(true),
                    "Unsupported TopK encoded dtype");
            require((type.isFloating() || opset >= 11 && type.isIntegral()) && (type != DataType.BFLOAT16 || opset >= 24),
                    "TopK with " + type + " is unsupported in opset " + opset);
            var shape = input.descriptor().shape();
            int axis = shape.isRanked() ? shape.normalizeAxis(signedAxis) : signedAxis;
            var keys = OnnxNumericFormats.unsigned(input) ? input : ReductionOps.orderedKey(input, true, true);
            TopKResult top;
            if (k != 0) top = keys.topK(k, axis, largest, true);
            else {
                var result = Shape.unranked();
                if (shape.isRanked()) {
                    var dims = shape.dimensions().toArray(Dimension[]::new);
                    dims[axis] = newRuntimeExtent(constants);
                    result = Shape.ofDimensions(dims);
                }
                top = RuntimeShapeOps.topK(keys, count, axis, largest, true, result);
            }
            return List.of(keys == input ? top.values() : input.gatherElements(top.indices(), axis), top.indices());
        }
    }

    record UniquePlan(OptionalInt axis, boolean sorted, int outputs, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return apply(operands.getFirst(), regions.constants);
        }

        private List<Tensor> apply(Tensor input, Constants constants) {
            require(input.descriptor().dataType() != DataType.BFLOAT16 || opset >= 28,
                    "Unique with BFLOAT16 requires opset 28");
            var results = UniqueOps.unique(input, axis, sorted);
            trackRuntimeExtent(results.get(1).descriptor().shape().dimension(0), constants);
            return results.subList(0, outputs);
        }
    }

    private static Tensor centerCropPad(Tensor data, Tensor requested, Constants constants, int[] selection) {
        var input = data.descriptor();
        require(input.dataType() != DataType.FLOAT8_E4M3 && input.dataType() != DataType.FLOAT8_E5M2,
                "CenterCropPad does not accept float8 tensors");
        var shape = input.shape();
        int[] axes = selection == null ? IntStream.range(0, shape.rank()).toArray()
                : Arrays.stream(selection).map(shape::normalizeAxis).toArray();
        var target = requested.descriptor();
        require(!target.hasLogicalFormat() && (target.dataType() == DataType.INT32 || target.dataType() == DataType.INT64)
                        && target.shape().isRanked() && target.shape().rank() == 1,
                "CenterCropPad needs one INT32 or INT64 size per axis");
        var sizes = constants.shapes.constants(requested);
        if (sizes != null) {
            if (!shape.isFullyStatic()) constants.runtimeDependent = true;
            return ImageShapeOps.centerCropPad(data, sizes, axes);
        }
        constants.runtimeDependent = true;
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        var known = constants.shapes.dimensions(requested);
        require(known == null || known.size() == axes.length, "CenterCropPad needs one size per axis");
        for (int i = 0; i < axes.length; i++)
            dimensions[axes[i]] = known == null ? newRuntimeExtent(constants) : known.get(i);
        return ImageShapeOps.centerCropPad(data, requested, axes, Shape.ofDimensions(dimensions));
    }

    record OneHotPlan(long axis, long opset, boolean foldedDepth) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(oneHot(operands.getFirst(), operands.get(1), operands.getLast(), null, axis, opset, regions.constants));
        }
    }

    private static Tensor oneHot(Tensor indices, Tensor depth, Tensor values, OnnxTensor.Literal literal,
                                 long axis, long opset, Constants constants) {
        var shape = depth.descriptor().shape();
        require(shape.rank() == 0 || shape.equals(Shape.of(1)), "OneHot depth must be a scalar or one-element vector");
        var type = depth.descriptor().dataType();
        require(type != DataType.BOOL && type != DataType.BFLOAT16, "Unsupported OneHot depth dtype: " + type);
        var known = constants.shapes.scalar(depth);
        var size = depth.reshape(Shape.scalar()).cast(DataType.INT64);
        Tensor targets;
        if (known != null && known.symbolic() == null || literal != null) {
            long value;
            if (known != null && known.symbolic() == null) value = known.literal();
            else {
                var format = OnnxTensor.of(type);
                var scalar = format.scalar(literal.data(format.width));
                if (type.isFloating())
                    require(Double.isFinite(CastValueConversions.convert(scalar, DataType.FLOAT64).float64Value()),
                            "OneHot depth must be finite");
                value = CastValueConversions.convert(scalar, DataType.INT64).int64Value();
            }
            require(value >= 0, "OneHot depth must be nonnegative");
            size = Tensor.scalar(ScalarValue.int64(value));
            targets = Tensor.iota(Shape.of(value), 0, DataType.INT64);
        } else if (known != null && known.literal() == 0 && DimensionExpressions.minimum(known.symbolic()) >= 0) {
            targets = Tensor.iota(Shape.ofDimensions(known.symbolic()), 0, DataType.INT64);
        } else {
            targets = iotaFromSize(size, constants);
        }
        return OnnxIndexing.oneHot(indices, size, targets, values, axis, opset);
    }

    static Map<String, AttributeProto> attributes(NodeProto node, long opset) {
        String kind = node.getOpType();
        var attributes = new HashMap<String, AttributeProto>();
        for (var attribute : node.getAttributeList()) {
            String name = attribute.getName();
            int field = switch (kind + "/" + name) {
                case "ConstantOfShape/value" -> AttributeProto.T_FIELD_NUMBER;
                case "Cast/to" -> opset < 6 ? AttributeProto.S_FIELD_NUMBER : AttributeProto.I_FIELD_NUMBER;
                case "Cast/saturate", "CastLike/saturate" -> {
                    require(opset >= 19, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Cast/round_mode", "CastLike/round_mode" -> {
                    require(opset >= 24, "Unsupported attribute: " + name);
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "QuantizeLinear/axis", "DequantizeLinear/axis" -> {
                    require(opset >= 13, "Quantization axis requires opset 13");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "QuantizeLinear/saturate" -> {
                    require(opset >= 19, "QuantizeLinear saturate requires opset 19");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "QuantizeLinear/block_size", "DequantizeLinear/block_size", "QuantizeLinear/output_dtype" -> {
                    require(opset >= 21, name + " requires opset 21");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "QuantizeLinear/precision", "DequantizeLinear/output_dtype" -> {
                    require(opset >= 23, name + " requires opset 23");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Shape/start", "Shape/end" -> {
                    require(opset >= 15, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Slice/starts", "Slice/ends", "Slice/axes" -> {
                    require(opset < 10, "Unsupported attribute: " + name);
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Split/axis" -> AttributeProto.I_FIELD_NUMBER;
                case "Split/split" -> {
                    require(opset < 13, "Unsupported attribute: " + name);
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Split/num_outputs" -> {
                    require(opset >= 18, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Transpose/perm" -> AttributeProto.INTS_FIELD_NUMBER;
                case "Trilu/upper" -> AttributeProto.I_FIELD_NUMBER;
                case "Einsum/equation" -> AttributeProto.S_FIELD_NUMBER;
                case "Gather/axis", "GatherElements/axis", "Scatter/axis", "ScatterElements/axis", "OneHot/axis", "Compress/axis",
                        "DepthToSpace/blocksize", "SpaceToDepth/blocksize", "EyeLike/dtype", "EyeLike/k",
                        "TopK/axis", "Unique/axis", "Unique/sorted", "ReverseSequence/batch_axis",
                        "ReverseSequence/time_axis" -> AttributeProto.I_FIELD_NUMBER;
                case "ArgMin/axis", "ArgMax/axis", "ArgMin/keepdims", "ArgMax/keepdims", "Hardmax/axis",
                        "CumSum/exclusive", "CumSum/reverse", "CumProd/exclusive", "CumProd/reverse" -> AttributeProto.I_FIELD_NUMBER;
                case "ArgMin/select_last_index", "ArgMax/select_last_index" -> {
                    require(opset >= 12, "select_last_index requires opset 12");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "GatherND/batch_dims" -> {
                    require(opset >= 12, "GatherND batch_dims requires opset 12");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "ScatterElements/reduction", "ScatterND/reduction" -> {
                    require(opset >= 16, "Scatter reduction requires opset 16");
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "DepthToSpace/mode", "SpaceToDepth/mode" -> {
                    require(opset >= (kind.equals("DepthToSpace") ? 11 : 28), "Unsupported " + kind + " mode attribute");
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "DFT/axis" -> {
                    require(opset < 20, "DFT axis is a scalar input from opset 20");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "DFT/inverse", "DFT/onesided", "STFT/onesided",
                        "BlackmanWindow/periodic", "HammingWindow/periodic", "HannWindow/periodic",
                        "BlackmanWindow/output_datatype", "HammingWindow/output_datatype", "HannWindow/output_datatype",
                        "MelWeightMatrix/output_datatype" -> AttributeProto.I_FIELD_NUMBER;
                case "Range/stash_type" -> {
                    require(opset >= 27, "Range stash_type requires opset 27");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Resize/mode", "Upsample/mode", "GridSample/mode", "GridSample/padding_mode",
                        "RoiAlign/mode" -> AttributeProto.S_FIELD_NUMBER;
                case "Resize/coordinate_transformation_mode", "Resize/nearest_mode" -> {
                    require(opset >= 11, "Resize " + name + " requires opset 11");
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "Resize/extrapolation_value", "Resize/cubic_coeff_a" -> {
                    require(opset >= 11, "Resize " + name + " requires opset 11");
                    yield AttributeProto.F_FIELD_NUMBER;
                }
                case "Resize/exclude_outside" -> {
                    require(opset >= 11, "Resize exclude_outside requires opset 11");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Resize/axes", "CenterCropPad/axes", "MaxRoiPool/pooled_shape" -> {
                    require(!kind.equals("Resize") || opset >= 18, "Resize axes requires opset 18");
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Resize/antialias" -> {
                    require(opset >= 18, "Resize antialias requires opset 18");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Resize/keep_aspect_ratio_policy" -> {
                    require(opset >= 18, "Resize keep_aspect_ratio_policy requires opset 18");
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "Upsample/height_scale", "Upsample/width_scale" -> {
                    require(opset < 7, "Upsample uses scales from opset 7");
                    yield AttributeProto.F_FIELD_NUMBER;
                }
                case "Upsample/scales" -> {
                    require(opset >= 7 && opset < 9, "Upsample scales attribute requires opsets 7–8");
                    yield AttributeProto.FLOATS_FIELD_NUMBER;
                }
                case "GridSample/align_corners", "AffineGrid/align_corners", "RoiAlign/output_height",
                        "RoiAlign/output_width", "RoiAlign/sampling_ratio",
                        "NonMaxSuppression/center_point_box" -> AttributeProto.I_FIELD_NUMBER;
                case "RoiAlign/spatial_scale", "MaxRoiPool/spatial_scale" -> AttributeProto.F_FIELD_NUMBER;
                case "RoiAlign/coordinate_transformation_mode" -> {
                    require(opset >= 16, "RoiAlign coordinate_transformation_mode requires opset 16");
                    yield AttributeProto.S_FIELD_NUMBER;
                }
                case "TopK/k" -> {
                    require(opset < 10, "TopK uses the K input from opset 10");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "TopK/largest", "TopK/sorted" -> {
                    require(opset >= 11, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Dropout/is_test" -> {
                    require(opset < 7, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Dropout/ratio" -> {
                    require(opset < 12, "Unsupported attribute: " + name);
                    yield AttributeProto.F_FIELD_NUMBER;
                }
                case "Dropout/seed" -> {
                    require(opset >= 12, "Dropout seed requires opset 12");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "RandomUniform/shape", "RandomNormal/shape" -> AttributeProto.INTS_FIELD_NUMBER;
                case "RandomUniform/dtype", "RandomUniformLike/dtype", "RandomNormal/dtype", "RandomNormalLike/dtype",
                        "Bernoulli/dtype", "Multinomial/dtype", "Multinomial/sample_size" -> AttributeProto.I_FIELD_NUMBER;
                case "RandomUniform/low", "RandomUniform/high", "RandomUniform/seed",
                        "RandomUniformLike/low", "RandomUniformLike/high", "RandomUniformLike/seed",
                        "RandomNormal/mean", "RandomNormal/scale", "RandomNormal/seed",
                        "RandomNormalLike/mean", "RandomNormalLike/scale", "RandomNormalLike/seed",
                        "Bernoulli/seed", "Multinomial/seed" -> AttributeProto.F_FIELD_NUMBER;
                case "BatchNormalization/is_test", "BatchNormalization/spatial", "BatchNormalization/training_mode" -> {
                    require(switch (name) {
                        case "is_test" -> opset < 7;
                        case "spatial" -> opset < 9;
                        default -> opset >= 14;
                    }, "Unsupported BatchNormalization attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "BatchNormalization/epsilon", "BatchNormalization/momentum" -> AttributeProto.F_FIELD_NUMBER;
                case "InstanceNormalization/epsilon", "GroupNormalization/epsilon", "LayerNormalization/epsilon",
                        "RMSNormalization/epsilon", "LRN/alpha", "LRN/beta", "LRN/bias" -> AttributeProto.F_FIELD_NUMBER;
                case "GroupNormalization/num_groups", "LayerNormalization/axis", "LayerNormalization/stash_type",
                        "RMSNormalization/axis", "RMSNormalization/stash_type", "LpNormalization/axis",
                        "LpNormalization/p", "LRN/size" -> AttributeProto.I_FIELD_NUMBER;
                case "GroupNormalization/stash_type" -> {
                    require(opset >= 21, "GroupNormalization stash_type requires opset 21");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "MeanVarianceNormalization/axes" -> AttributeProto.INTS_FIELD_NUMBER;
                case "RNN/layout", "GRU/layout", "LSTM/layout" -> {
                    require(opset >= 14, "Recurrent layout requires opset 14");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "RNN/output_sequence", "GRU/output_sequence", "LSTM/output_sequence" -> {
                    require(opset < 7, "Legacy output_sequence requires opset 1–6");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "GRU/linear_before_reset" -> {
                    require(opset >= 3, "GRU linear_before_reset requires opset 3");
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "LSTM/input_forget", "RNN/hidden_size", "GRU/hidden_size", "LSTM/hidden_size" -> AttributeProto.I_FIELD_NUMBER;
                case "RNN/direction", "GRU/direction", "LSTM/direction" -> AttributeProto.S_FIELD_NUMBER;
                case "RNN/activations", "GRU/activations", "LSTM/activations" -> AttributeProto.STRINGS_FIELD_NUMBER;
                case "RNN/activation_alpha", "GRU/activation_alpha", "LSTM/activation_alpha",
                        "RNN/activation_beta", "GRU/activation_beta", "LSTM/activation_beta" -> AttributeProto.FLOATS_FIELD_NUMBER;
                case "RNN/clip", "GRU/clip", "LSTM/clip" -> AttributeProto.F_FIELD_NUMBER;
                case "Scan/body", "Loop/body", "If/then_branch", "If/else_branch" -> AttributeProto.G_FIELD_NUMBER;
                case "Scan/num_scan_inputs" -> AttributeProto.I_FIELD_NUMBER;
                case "Scan/directions" -> {
                    require(opset == 8, "Scan directions is specific to opset 8");
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Scan/scan_input_axes", "Scan/scan_input_directions", "Scan/scan_output_axes", "Scan/scan_output_directions" -> {
                    require(opset >= 9, "Unsupported Scan attribute in opset " + opset + ": " + name);
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Clip/min", "Clip/max" -> {
                    require(opset < 11, "Unsupported attribute: " + name);
                    yield AttributeProto.F_FIELD_NUMBER;
                }
                case "Conv/kernel_shape", "Conv/pads", "Conv/strides", "Conv/dilations",
                        "ConvInteger/kernel_shape", "ConvInteger/pads", "ConvInteger/strides", "ConvInteger/dilations",
                        "QLinearConv/kernel_shape", "QLinearConv/pads", "QLinearConv/strides", "QLinearConv/dilations",
                        "MaxPool/kernel_shape", "MaxPool/pads", "MaxPool/strides", "AveragePool/kernel_shape",
                        "AveragePool/pads", "AveragePool/strides" -> AttributeProto.INTS_FIELD_NUMBER;
                case "ConvTranspose/kernel_shape", "ConvTranspose/pads", "ConvTranspose/strides", "ConvTranspose/dilations",
                        "ConvTranspose/output_padding", "ConvTranspose/output_shape", "DeformConv/kernel_shape", "DeformConv/pads",
                        "DeformConv/strides", "DeformConv/dilations", "LpPool/kernel_shape", "LpPool/pads", "LpPool/strides",
                        "MaxUnpool/kernel_shape", "MaxUnpool/pads", "MaxUnpool/strides" -> AttributeProto.INTS_FIELD_NUMBER;
                case "GlobalLpPool/p", "LpPool/p" -> opset == 1 ? AttributeProto.F_FIELD_NUMBER : AttributeProto.I_FIELD_NUMBER;
                case "LpPool/ceil_mode", "LpPool/dilations" -> {
                    require(opset >= 18, "Unsupported LpPool attribute: " + name);
                    yield name.equals("ceil_mode") ? AttributeProto.I_FIELD_NUMBER : AttributeProto.INTS_FIELD_NUMBER;
                }
                case "AveragePool/dilations" -> {
                    require(opset >= 19, "AveragePool dilations require opset 19");
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "AveragePool/count_include_pad", "AveragePool/ceil_mode" -> {
                    require(opset >= (name.equals("ceil_mode") ? 10 : 7), "Unsupported AveragePool attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "MaxPool/dilations" -> {
                    require(opset >= 10, "Unsupported attribute: " + name);
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "MaxPool/ceil_mode", "MaxPool/storage_order" -> {
                    require(opset >= (name.equals("ceil_mode") ? 10 : 8), "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Conv/group", "ConvInteger/group", "QLinearConv/group", "ConvTranspose/group",
                        "DeformConv/group", "DeformConv/offset_group" -> AttributeProto.I_FIELD_NUMBER;
                case "Conv/auto_pad", "ConvInteger/auto_pad", "QLinearConv/auto_pad", "ConvTranspose/auto_pad",
                        "MaxPool/auto_pad", "AveragePool/auto_pad", "LpPool/auto_pad",
                        "Pad/mode" -> AttributeProto.S_FIELD_NUMBER;
                case "Pad/paddings", "Pad/pads", "Squeeze/axes", "Unsqueeze/axes", "Reshape/shape" -> {
                    require(!OnnxShapeOps.takesLiteralInputs(kind, opset) && (!kind.equals("Pad")
                            || name.equals(opset == 1 ? "paddings" : "pads")), "Unsupported attribute: " + name);
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                case "Pad/value" -> {
                    require(opset < 11, "Unsupported attribute: " + name);
                    yield AttributeProto.F_FIELD_NUMBER;
                }
                case "Reshape/allowzero" -> {
                    require(opset >= 14, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Gemm/alpha", "Gemm/beta" -> AttributeProto.F_FIELD_NUMBER;
                case "Gemm/transA", "Gemm/transB" -> AttributeProto.I_FIELD_NUMBER;
                case "Softmax/axis", "LogSoftmax/axis" -> AttributeProto.I_FIELD_NUMBER;
                case "Flatten/axis", "Concat/axis" -> AttributeProto.I_FIELD_NUMBER;
                case "Elu/alpha", "Selu/alpha", "Selu/gamma", "Celu/alpha", "LeakyRelu/alpha", "HardSigmoid/alpha",
                        "HardSigmoid/beta", "ThresholdedRelu/alpha", "Shrink/bias", "Shrink/lambd", "Swish/alpha" ->
                        AttributeProto.F_FIELD_NUMBER;
                case "IsInf/detect_negative", "IsInf/detect_positive" -> AttributeProto.I_FIELD_NUMBER;
                case "Gelu/approximate" -> AttributeProto.S_FIELD_NUMBER;
                case "BitShift/direction" -> AttributeProto.S_FIELD_NUMBER;
                case "BitCast/to", "Mod/fmod" -> AttributeProto.I_FIELD_NUMBER;
                case "Attention/scale", "Attention/softcap", "SwiGLU/alpha", "LinearAttention/scale" ->
                        AttributeProto.F_FIELD_NUMBER;
                case "Attention/is_causal", "Attention/q_num_heads", "Attention/kv_num_heads",
                        "Attention/softmax_precision", "Attention/qk_matmul_output_mode", "Attention/left_window_size",
                        "Attention/right_window_size", "LinearAttention/chunk_size", "LinearAttention/q_num_heads",
                        "LinearAttention/kv_num_heads", "RotaryEmbedding/interleaved", "RotaryEmbedding/num_heads",
                        "RotaryEmbedding/rotary_embedding_dim", "NegativeLogLikelihoodLoss/ignore_index",
                        "SoftmaxCrossEntropyLoss/ignore_index", "TensorScatter/axis" -> AttributeProto.I_FIELD_NUMBER;
                case "LinearAttention/update_rule", "CausalConvWithState/activation", "NegativeLogLikelihoodLoss/reduction",
                        "SoftmaxCrossEntropyLoss/reduction", "TensorScatter/mode" -> AttributeProto.S_FIELD_NUMBER;
                case "Col2Im/pads", "Col2Im/strides", "Col2Im/dilations" -> AttributeProto.INTS_FIELD_NUMBER;
                case "Add/axis", "Sub/axis", "Mul/axis", "Div/axis", "Pow/axis", "Equal/axis", "Less/axis", "Greater/axis",
                        "And/axis", "Or/axis", "Xor/axis", "Add/broadcast", "Sub/broadcast", "Mul/broadcast", "Div/broadcast",
                        "Equal/broadcast", "Less/broadcast", "Greater/broadcast", "And/broadcast", "Or/broadcast",
                        "Xor/broadcast", "Gemm/broadcast", "Pow/broadcast" -> {
                    require(opset < 7, "Unsupported attribute: " + name);
                    yield AttributeProto.I_FIELD_NUMBER;
                }
                case "Add/consumed_inputs", "Sub/consumed_inputs", "Mul/consumed_inputs", "Div/consumed_inputs",
                        "Abs/consumed_inputs", "Neg/consumed_inputs", "Exp/consumed_inputs", "Log/consumed_inputs",
                        "Sqrt/consumed_inputs", "Floor/consumed_inputs", "Ceil/consumed_inputs", "Relu/consumed_inputs",
                        "Sigmoid/consumed_inputs", "Tanh/consumed_inputs", "Reshape/consumed_inputs",
                        "Reciprocal/consumed_inputs", "Sum/consumed_inputs", "Mean/consumed_inputs",
                        "Min/consumed_inputs", "Max/consumed_inputs", "Clip/consumed_inputs",
                        "Elu/consumed_inputs", "Selu/consumed_inputs", "LeakyRelu/consumed_inputs",
                        "HardSigmoid/consumed_inputs", "PRelu/consumed_inputs",
                        "BatchNormalization/consumed_inputs", "Dropout/consumed_inputs", "InstanceNormalization/consumed_inputs" -> {
                    require(opset < 6 && attribute.getType() == AttributeType.INTS,
                            "Invalid legacy consumed_inputs attribute");
                    yield AttributeProto.INTS_FIELD_NUMBER;
                }
                default -> {
                    require(OnnxReduction.supports(kind), "Unsupported attribute: " + name);
                    boolean axesInput = OnnxReduction.axesInput(kind, opset);
                    yield switch (name) {
                        case "keepdims" -> AttributeProto.I_FIELD_NUMBER;
                        case "noop_with_empty_axes" -> {
                            require(axesInput, "Unsupported attribute: " + name);
                            yield AttributeProto.I_FIELD_NUMBER;
                        }
                        case "axes" -> {
                            require(!axesInput, "Unsupported attribute: " + name);
                            yield AttributeProto.INTS_FIELD_NUMBER;
                        }
                        default -> throw new IllegalArgumentException("Unsupported attribute: " + name);
                    };
                }
            };
            require(attributes.putIfAbsent(name, attribute) == null, "Duplicate attribute: " + name);
            require(attribute.getUnknownFields().asMap().isEmpty()
                            && attribute.getAllFields().keySet().stream().allMatch(descriptor -> switch (descriptor.getNumber()) {
                                case AttributeProto.NAME_FIELD_NUMBER, AttributeProto.TYPE_FIELD_NUMBER,
                                        AttributeProto.DOC_STRING_FIELD_NUMBER -> true;
                                default -> descriptor.getNumber() == field;
                            }),
                    "Invalid payload for attribute: " + name);
        }
        return attributes;
    }

    record CastPlan(OnnxTensor fixedTarget, boolean saturate, IndexOperation.CastRounding rounding, long opset)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var input = operands.getFirst();
            var target = fixedTarget;
            if (target == null) {
                target = OnnxTensor.of(operands.get(1).descriptor());
                require(!OnnxNumericFormats.packedSix(OnnxNumericFormats.format(input))
                        && !OnnxNumericFormats.packedSix(target.encodedDataType), "CastLike does not admit six-bit floats");
            }
            return List.of(cast(input, target, saturate, rounding, opset));
        }

        boolean discrete() {
            return fixedTarget != null && switch (fixedTarget) {
                case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> false;
                default -> true;
            };
        }
    }

    private record BitCastPlan(OnnxTensor target) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var input = operands.getFirst();
            var descriptor = input.descriptor();
            if (descriptor.hasLogicalFormat() || target.narrowInteger != null || target.encodedDataType != null) {
                require(!OnnxNumericFormats.packedSix(OnnxNumericFormats.format(input))
                        && !OnnxNumericFormats.packedSix(target.encodedDataType), "ONNX BitCast does not admit six-bit floats");
                return List.of(new TensorProducer(new IndexOperation.LogicalBitCast(descriptor.withShape(Shape.scalar()),
                        target.descriptor(Shape.scalar())), operands).output(0));
            }
            return List.of(pointwise(new ElementwiseOperation.BitCast(target.type), input));
        }
    }

    private static Tensor cast(Tensor input, OnnxTensor target, boolean saturate,
                               IndexOperation.CastRounding rounding, long opset) {
        require(opset >= 13 || input.descriptor().dataType() != DataType.BFLOAT16 && target.type != DataType.BFLOAT16,
                "Cast with BFLOAT16 requires opset 13");
        input.descriptor().narrowInteger().ifPresent(format -> requireNarrowCast(format, opset));
        var sourceFormat = OnnxNumericFormats.format(input);
        var targetFormat = target.encodedDataType;
        if (sourceFormat != null || targetFormat != null) {
            require((sourceFormat == null || opset >= OnnxNumericFormats.castOpset(sourceFormat))
                            && (targetFormat == null || opset >= OnnxNumericFormats.castOpset(targetFormat)),
                    "Unsupported encoded Cast dtype in opset " + opset);
            if (target.narrowInteger == null)
                return OnnxNumericFormats.cast(input, targetFormat, target.type, saturate, rounding);
            input = OnnxNumericFormats.decode(input, sourceFormat.unsigned() ? DataType.INT64 : DataType.FLOAT64);
        }
        if (target.narrowInteger == null) return input.cast(target.type);
        requireNarrowCast(target.narrowInteger, opset);
        var source = input.descriptor().dataType();
        if (source.isFloating() && target.narrowInteger.bitWidth() < 8) {
            // Float-to-fixed overflow is unspecified by ONNX. Use zero for packed values
            // whose truncation cannot fit, including NaN and infinities, across backends.
            var low = Tensor.scalar(OnnxSpatial.floatingScalar(source, target.narrowInteger.minValue() - 1));
            var high = Tensor.scalar(OnnxSpatial.floatingScalar(source, target.narrowInteger.maxValue() + 1));
            var fits = input.greaterThan(low).logicalAnd(input.lessThan(high));
            input = Tensor.where(fits, input, Tensor.scalar(ScalarValue.zero(source)));
        }
        return narrow(input, target.narrowInteger);
    }

    private static void requireNarrowCast(NarrowInteger format, long opset) {
        int since = switch (format.bitWidth()) {
            case 2 -> 25;
            case 4 -> 21;
            default -> 1;
        };
        require(opset >= since, format + " requires opset " + since);
    }

    static Tensor narrow(Tensor input, NarrowInteger target) {
        if (input.descriptor().narrowInteger().orElse(null) == target) return input;
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(target), List.of(input)).output(0);
    }

    @FunctionalInterface
    interface CompositionPlan extends OnnxGradientRouting.NativePlan {}

    private static CompositionPlan decodeExtendedNormalization(String kind, Map<String, AttributeProto> attributes) {
        return switch (kind) {
            case "LpNormalization" -> {
                int axis = Math.toIntExact(integerAttribute(attributes.get("axis"), -1));
                int p = Math.toIntExact(integerAttribute(attributes.get("p"), 2));
                yield (args, regions) -> List.of(ExtendedNormalizationOps.lpNormalize(args.getFirst(), axis, p));
            }
            case "LRN" -> {
                long size = integerAttribute(attributes.get("size"), 0);
                float alpha = floatAttribute(attributes.get("alpha"), 0.0001f);
                float beta = floatAttribute(attributes.get("beta"), 0.75f);
                float bias = floatAttribute(attributes.get("bias"), 1.0f);
                yield (args, regions) -> List.of(ExtendedNormalizationOps.localResponseNormalize(args.getFirst(), size, alpha, beta, bias));
            }
            case "MeanVarianceNormalization" -> {
                var axes = attributes.get("axes");
                int[] selected = axes == null ? new int[]{0, 2, 3}
                        : Arrays.stream(OnnxShapeOps.integers(axes, "axes")).mapToInt(Math::toIntExact).toArray();
                yield (args, regions) -> List.of(ExtendedNormalizationOps.meanVarianceNormalize(args.getFirst(), selected, 1e-9f));
            }
            default -> throw new AssertionError(kind);
        };
    }

    private static Tensor variadic(String kind, List<Tensor> inputs, long opset) {
        var left = inputs.getFirst();
        var encoded = OnnxNumericFormats.format(left);
        if (encoded != null && encoded.unsigned()) {
            require(opset >= 12 && (kind.equals("Min") || kind.equals("Max")), kind + " does not admit this dtype");
            var reduce = kind.equals("Min") ? UnsignedKind.MIN : UnsignedKind.MAX;
            var result = left;
            for (int i = 1; i < inputs.size(); i++) {
                var right = inputs.get(i);
                sameType(left, right);
                result = OnnxNumericFormats.binary(result, right, reduce);
            }
            return result;
        }
        require(left.descriptor().narrowInteger().map(format -> format.bitWidth() >= 8).orElse(true),
                kind + " does not admit packed integers");
        var type = left.descriptor().dataType();
        require(type.isFloating() ? type != DataType.BFLOAT16 || opset >= 13
                        : type.isIntegral() && opset >= 12 && (kind.equals("Min") || kind.equals("Max")),
                "Unsupported " + kind + " dtype in opset " + opset);
        boolean mean = kind.equals("Mean") && inputs.size() > 1;
        boolean widen = mean && (type == DataType.FLOAT16 || type == DataType.BFLOAT16);
        var result = widen ? left.cast(DataType.FLOAT32) : left;
        for (int i = 1; i < inputs.size(); i++) {
            var next = inputs.get(i);
            sameType(left, next);
            require(opset >= 8 || left.descriptor().shape().equals(next.descriptor().shape()),
                    kind + " in opsets before 8 requires matching shapes");
            result = switch (kind) {
                case "Min" -> result.minimum(next);
                case "Max" -> result.maximum(next);
                default -> result.add(widen ? next.cast(DataType.FLOAT32) : next);
            };
        }
        if (!mean) return result;
        var divisor = OnnxSpatial.floatingScalar(result.descriptor().dataType(), inputs.size());
        var average = result.div(divisor);
        return widen ? average.cast(type) : average;
    }

    private static Tensor pointwise(ElementwiseOperation operation, Tensor... inputs) {
        return new TensorProducer(operation, List.of(inputs)).output(0);
    }

    private static Function<Tensor, Tensor> infinityTest(Map<String, AttributeProto> attributes) {
        boolean negative = OnnxReduction.flag(attributes, "detect_negative", 1);
        boolean positive = OnnxReduction.flag(attributes, "detect_positive", 1);
        if (negative && positive) return Tensor::isInf;
        if (!negative && !positive) return input -> input.lessThan(input);
        return input -> {
            var zero = Tensor.full(Shape.scalar(), ScalarValue.zero(input.descriptor().dataType()));
            return input.isInf().logicalAnd(negative ? input.lessThan(zero) : input.greaterThan(zero));
        };
    }

    private static void checkOperatorType(String kind, DataType type, long opset) {
        boolean supported = switch (kind) {
            case "Not", "And", "Or", "Xor" -> type == DataType.BOOL;
            case "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift" -> type.isIntegral();
            case "BitCast" -> true;
            case "Det" -> type.isFloating() && (type != DataType.BFLOAT16 || opset >= 22);
            case "Einsum" -> !type.isBoolean() && (type != DataType.BFLOAT16 || opset >= 28);
            case "Pow" -> type.isIntegral() ? opset >= 12 : type.isFloating() && (type != DataType.BFLOAT16 || opset >= 13);
            case "Mod" -> type.isIntegral() || type.isFloating() && (type != DataType.BFLOAT16 || opset >= 13);
            case "Celu" -> type == DataType.FLOAT32 || opset >= 28 && type.isFloating();
            case "Shrink" -> type.isIntegral() || type.isFloating() && type != DataType.BFLOAT16;
            case "PRelu" -> type.isIntegral() ? opset >= 9
                    : type.isFloating() && (type != DataType.BFLOAT16 || opset >= 16);
            case "IsInf" -> type == DataType.FLOAT32 || type == DataType.FLOAT64 || opset >= 20 && type.isFloating();
            case "IsNaN", "Reciprocal", "Erf" -> type.isFloating() && (type != DataType.BFLOAT16 || opset >= 13);
            case "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Cosh", "Sinh", "Tan", "Round", "Sin", "Cos",
                    "Elu", "Selu", "HardSigmoid", "HardSwish", "Softplus", "Softsign", "ThresholdedRelu", "Mish" ->
                    type.isFloating() && (type != DataType.BFLOAT16 || opset >= 22);
            case "LeakyRelu" -> type.isFloating() && (type != DataType.BFLOAT16 || opset >= 16);
            case "Gelu", "Swish" -> type.isFloating();
            default -> switch (type) {
                case BOOL -> switch (kind) {
                    case "Identity", "Transpose", "Equal", "Where" -> true;
                    default -> false;
                };
                case INT32, INT64 -> switch (kind) {
                    case "Identity", "Transpose", "Equal", "Where", "Sign", "LessOrEqual", "GreaterOrEqual" -> true;
                    case "Add", "Sub", "Mul", "Neg", "Abs", "Div" -> opset >= 6;
                    case "Relu" -> opset >= 14;
                    case "MatMul", "Gemm", "Less", "Greater" -> opset >= 9;
                    default -> false;
                };
                case BFLOAT16 -> opset >= switch (kind) {
                    case "Where", "LessOrEqual", "GreaterOrEqual" -> 16;
                    default -> 13;
                };
                default -> !kind.equals("Equal") || opset >= 11;
            };
        };
        require(supported, kind + " with " + type + " is unsupported in opset " + opset);
    }

    private static Tensor concatenate(int axis, Tensor[] inputs, Constants constants) {
        var left = inputs[0];
        var first = left.descriptor().shape();
        int joined = first.isRanked() ? first.normalizeAxis(axis) : -1;
        boolean rebind = false;
        for (int operand = 1; operand < inputs.length; operand++) {
            var input = inputs[operand];
            sameType(left, input);
            var shape = input.descriptor().shape();
            if (joined < 0 || !shape.isRanked()) continue;
            require(shape.rank() == first.rank(), "Concat inputs must have equal ranks");
            for (int i = 0; i < shape.rank(); i++)
                if (i != joined && !constants.conditional)
                    rebind |= constants.constraints.equal(first.dimension(i), shape.dimension(i));
        }
        if (rebind) throw new RebindShapes();
        return Tensor.concat(axis, inputs);
    }

    private static void sameType(Tensor left, Tensor right) {
        require(left.descriptor().hasSameElementType(right.descriptor()), "ONNX operands must have the same dtype");
    }

    private static int shapeVectorLength(Tensor request) {
        var descriptor = request.descriptor();
        var shape = descriptor.shape();
        require(descriptor.dataType() == DataType.INT64 && shape.rank() == 1 && shape.isFullyStatic()
                        && shape.elementCount() <= 32,
                "Expected an INT64 shape vector with fixed length up to 32");
        return Math.toIntExact(shape.elementCount());
    }

    private static int shapeVectorRank(Tensor request) {
        var descriptor = request.descriptor();
        var shape = descriptor.shape();
        require(descriptor.dataType() == DataType.INT64 && (!shape.isRanked() || shape.rank() == 1),
                "Expected an INT64 shape vector");
        if (!shape.isFullyStatic()) return -1;
        require(shape.elementCount() <= 32, "Shape vector cannot have more than 32 entries");
        return Math.toIntExact(shape.elementCount());
    }

    private static Tensor shapeOperand(Tensor value, Constants constants) {
        long[] data = constants.shapes.constants(value);
        return data == null ? value : integerVector(data);
    }

    static Tensor integerVector(long[] values) {
        if (values.length == 0) return Tensor.full(Shape.of(0), ScalarValue.int64(0));
        return Tensor.stack(0, Arrays.stream(values).mapToObj(value -> Tensor.scalar(ScalarValue.int64(value))).toArray(Tensor[]::new));
    }

    private static Shape runtimeShape(Constants constants, int rank) {
        return runtimeShape(constants, rank, null);
    }

    private static Shape runtimeShape(Constants constants, int rank, List<Dimension> proven) {
        require(rank >= -1 && rank <= 32, "Expected a tensor of rank at most 32");
        constants.runtimeDependent = true;
        if (rank == -1) return Shape.unranked();
        var dimensions = new Dimension[rank];
        for (int axis = 0; axis < rank; axis++)
            dimensions[axis] = proven != null && proven.get(axis) instanceof StaticDimension fixed
                    ? fixed : newRuntimeExtent(constants);
        return Shape.ofDimensions(dimensions);
    }

    private static Dimension newRuntimeExtent(Constants constants) {
        var dimension = DimensionExpressions.unknown(0, Optional.empty());
        constants.runtimeDependent = true;
        constants.runtimeExtents.add(dimension);
        return dimension;
    }

    private static void trackRuntimeExtent(Dimension dimension, Constants constants) {
        if (dimension instanceof ExpressionDimension expression && expression.expression() instanceof DimensionExpression.Unknown) {
            constants.runtimeDependent = true;
            constants.runtimeExtents.add(dimension);
        }
    }

    private static void trackNativeExtents(Tensor result, List<Tensor> operands, Constants constants) {
        var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        seen.addAll(operands);
        var pending = new ArrayDeque<Tensor>();
        pending.addLast(result);
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (!seen.add(value)) continue;
            var shape = value.descriptor().shape();
            if (!shape.isRanked()) constants.runtimeDependent = true;
            value.provenance().ifPresent(source -> {
                var producer = source.producer();
                if (producer.operation() instanceof Operation.IotaFromSize
                        || producer.operation() instanceof Operation.ReshapeFromShape) {
                    constants.runtimeDependent = true;
                    if (shape.isRanked()) for (var axis : shape.dimensions()) trackRuntimeExtent(axis, constants);
                }
                pending.addAll(producer.inputs());
            });
        }
    }

    private static void trackRuntimeControl(Tensor output, Constants constants) {
        var source = output;
        while (source.provenance().isPresent()) {
            var producer = source.provenance().orElseThrow().producer();
            var operation = producer.operation();
            if (operation instanceof StructuredOperation.RuntimeIf || operation instanceof StructuredOperation.RuntimeLoop) {
                constants.runtimeDependent = true;
                var shape = source.descriptor().shape();
                if (shape.isRanked()) for (var axis : shape.dimensions()) trackRuntimeExtent(axis, constants);
                return;
            }
            // The two Scan paths may normalize declared history layouts after the loop.
            if (!(operation instanceof IndexOperation.Permute || operation instanceof Operation.SliceByDescriptor
                    || operation instanceof Operation.Reshape)) return;
            source = producer.inputs().getFirst();
        }
    }

    private record SuppressionPlan(boolean centerPointBox) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var boxShape = operands.getFirst().descriptor().shape();
            var scoreShape = operands.get(1).descriptor().shape();
            require(boxShape.rank() == 3 && scoreShape.rank() == 3, "NonMaxSuppression needs rank-three boxes and scores");
            var constants = regions.constants;
            require(sameExtent(constants, boxShape.dimension(0), scoreShape.dimension(0))
                            && sameExtent(constants, boxShape.dimension(1), scoreShape.dimension(2))
                            && sameExtent(constants, boxShape.dimension(2), new StaticDimension(4)),
                    "NonMaxSuppression needs matching batch and box counts and four coordinates per box");
            var limit = operands.size() > 2 ? operands.get(2) : null;
            var iou = operands.size() > 3 ? operands.get(3) : null;
            var cutoff = operands.size() > 4 ? operands.get(4) : null;
            var selected = Image.nonMaxSuppression(operands.getFirst(), operands.get(1),
                    limit == null ? Tensor.scalar(ScalarValue.int64(0)) : nmsScalar(limit),
                    iou == null ? Tensor.scalar(ScalarValue.float32(0)) : nmsScalar(iou),
                    Optional.ofNullable(cutoff).map(OnnxImport::nmsScalar), centerPointBox);
            regions.trackExtent(selected.descriptor().shape().dimension(0));
            return List.of(selected);
        }
    }

    private static Tensor nmsScalar(Tensor input) {
        // The ONNX fixtures store scalar parameters as one-element vectors.
        var shape = input.descriptor().shape();
        return shape.rank() == 1 && shape.dimension(0).staticSize().orElse(-1) == 1 ? input.squeeze(0) : input;
    }

    private static Tensor sliceWindow(Tensor data, Tensor starts, Tensor ends, long[] axes, long[] steps,
                                       Constants constants, Supplier<Tensor> materialize) {
        var marker = Tensor.input(data.descriptor());
        constants.sliceWindows.put(marker, new RuntimeSliceWindow(data, starts, ends, axes, steps, materialize));
        return marker;
    }

    private static Tensor sliceFromBounds(NodeProto node, Tensor data, Map<String, Tensor> values, Constants constants,
                                          boolean allowSliceWindow) {
        boolean hasAxes = node.getInputCount() > 3 && !node.getInput(3).isEmpty();
        boolean hasSteps = node.getInputCount() > 4 && !node.getInput(4).isEmpty();
        boolean literalAxes = !hasAxes || constants.literals.containsKey(node.getInput(3));
        boolean literalSteps = !hasSteps || constants.literals.containsKey(node.getInput(4));
        boolean ranked = data.descriptor().shape().isRanked();
        if (ranked && constants.loopIndex != null && allowSliceWindow && literalAxes && literalSteps) {
            var starts = lookup(values, node.getInput(1));
            var ends = lookup(values, node.getInput(2));
            int count = shapeVectorLength(starts.cast(DataType.INT64));
            var axes = hasAxes ? OnnxShapeOps.vector(node, constants.literals, 3, 32, true)
                    : IntStream.range(0, count).asLongStream().toArray();
            var steps = hasSteps ? OnnxShapeOps.vector(node, constants.literals, 4, 32, true)
                    : IntStream.range(0, count).mapToLong(i -> 1).toArray();
            if (Arrays.stream(steps).allMatch(step -> step == 1 || step == -1)) {
                // An exact mask is cheaper when all consumers only inspect or reduce the window.
                return sliceWindow(data, starts, ends, axes, steps, constants,
                        () -> sliceFromBounds(node, data, values, constants, false));
            }
        }
        var fixed = !ranked || constants.loopIndex == null || !literalAxes || !literalSteps ? null
                : iterationWindow(node, data, values, constants, hasAxes, hasSteps);
        if (fixed != null && fixed.extent() instanceof StaticDimension length)
            return gatherWindow(data, lookup(values, node.getInput(1)), fixed.axis(), length.size());
        constants.runtimeDependent = true;
        var starts = lookup(values, node.getInput(1));
        var ends = lookup(values, node.getInput(2));
        var axes = hasAxes ? lookup(values, node.getInput(3)) : null;
        var steps = hasSteps ? lookup(values, node.getInput(4)) : null;
        var shape = data.descriptor().shape();
        if (!ranked) return RuntimeShapeOps.slice(data, starts, ends, axes, steps, Shape.unranked());
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        int count = shapeVectorLength(starts.cast(DataType.INT64));
        require(count <= shape.rank(), "Slice bounds exceed the input rank");
        if (fixed != null) {
            dimensions[fixed.axis()] = fixed.extent();
            trackRuntimeExtent(fixed.extent(), constants);
        } else if (!hasAxes) {
            for (int axis = 0; axis < count; axis++) dimensions[axis] = newRuntimeExtent(constants);
        } else if (literalAxes) {
            for (long axis : OnnxShapeOps.vector(node, constants.literals, 3, 32, true))
                dimensions[shape.normalizeAxis(Math.toIntExact(axis))] = newRuntimeExtent(constants);
        } else if (count != 0) {
            return RuntimeShapeOps.slice(data, starts, ends, axes, steps, runtimeShape(constants, shape.rank()));
        }
        return RuntimeShapeOps.slice(data, starts, ends, axes, steps, Shape.ofDimensions(dimensions));
    }

    private record IterationWindow(int axis, Dimension extent) {}

    private static IterationWindow iterationWindow(NodeProto node, Tensor data, Map<String, Tensor> values,
                                                    Constants constants, boolean hasAxes, boolean hasSteps) {
        var starts = lookup(values, node.getInput(1));
        var begin = unsqueezedScalar(starts);
        var end = unsqueezedScalar(lookup(values, node.getInput(2)));
        var addition = end == null ? null : end.provenance().map(p -> p.producer()).orElse(null);
        if (begin == null || begin != constants.loopIndex || addition == null || !(addition.operation() instanceof Operation.Add))
            return null;
        var args = addition.inputs();
        var width = args.getFirst() == begin ? constants.shapes.scalar(args.getLast())
                : args.getLast() == begin ? constants.shapes.scalar(args.getFirst()) : null;
        if (width == null || width.symbolic() != null || width.literal() <= 0) return null;
        var axes = hasAxes ? OnnxShapeOps.vector(node, constants.literals, 3, 32, true) : new long[]{0};
        var steps = hasSteps ? OnnxShapeOps.vector(node, constants.literals, 4, 32, true) : new long[]{1};
        if (axes.length != 1 || steps.length != 1 || steps[0] != 1) return null;
        var shape = data.descriptor().shape();
        int axis = shape.normalizeAxis(Math.toIntExact(axes[0]));
        long length = width.literal();
        var limit = constants.loopLimit;
        var extent = shape.dimension(axis).staticSize();
        if (limit != null && limit.symbolic() == null && extent.isPresent() && limit.literal() > 0
                && limit.literal() - 1 <= extent.getAsLong() - length)
            return new IterationWindow(axis, new StaticDimension(length));
        // A fixed body result can establish the window extent and enable checked Gather on re-import.
        return new IterationWindow(axis, constants.constraints.resolve(constants.constraints.sliceExtent(node, length)));
    }

    private static Tensor unsqueezedScalar(Tensor vector) {
        var producer = vector.provenance().map(p -> p.producer()).orElse(null);
        if (producer == null || !(producer.operation() instanceof Operation.ExpandDims)) return null;
        var input = producer.inputs().getFirst();
        return input.descriptor().shape().rank() == 0 ? input : null;
    }

    private static Tensor gatherWindow(Tensor input, Tensor start, int axis, long length) {
        var indices = length == 1 ? start : start.add(Tensor.iota(Shape.of(length), 0, DataType.INT64));
        return input.gather(indices, axis);
    }

    record RangePlan(long stash, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(range(operands, regions.constants, stash, opset));
        }
    }

    private static Tensor range(List<Tensor> operands, Constants constants, long stash, long opset) {
        // Standard function expansions also pass one-element vectors as scalar limits.
        if (operands.stream().anyMatch(t -> t.descriptor().shape().equals(Shape.of(1))))
            operands = operands.stream().map(t -> t.descriptor().shape().equals(Shape.of(1)) ? t.squeeze(0) : t).toList();
        var type = operands.getFirst().descriptor().dataType();
        require(operands.stream().allMatch(t -> t.descriptor().dataType() == type && t.descriptor().shape().rank() == 0),
                "Range requires three scalar inputs of the same dtype");
        if (type.isFloating()) {
            var result = OnnxFloatingRange.apply(operands, stash, opset, constants.scalars::get);
            for (var axis : result.descriptor().shape().dimensions()) trackRuntimeExtent(axis, constants);
            return result;
        }
        require(type.isIntegral(), "Range requires numeric inputs");
        var bounds = operands.stream().map(constants.shapes::scalar).toList();
        if (type == DataType.INT64 && bounds.get(1) == null && boundEquals(bounds.get(0), 0) && boundEquals(bounds.get(2), 1)) {
            var limit = operands.get(1).reshape(Shape.scalar()).maximum(ScalarValue.int64(0));
            return iotaFromSize(limit, constants);
        }
        require(!boundEquals(bounds.get(2), 0), "Range delta must be nonzero");
        if (bounds.stream().anyMatch(java.util.Objects::isNull) || bounds.get(2).symbolic() != null
                || type != DataType.INT64 && bounds.stream().anyMatch(bound -> bound.symbolic() != null)) {
            var actuals = new ArrayList<Tensor>(3);
            for (int i = 0; i < 3; i++) {
                var bound = bounds.get(i);
                actuals.add(bound == null ? operands.get(i) : rangeBound(operands.get(i), type, bound));
            }
            var result = RangeOps.range(actuals.get(0), actuals.get(1), actuals.get(2));
            for (var axis : result.descriptor().shape().dimensions()) trackRuntimeExtent(axis, constants);
            return result;
        }
        var start = bounds.get(0);
        var limit = bounds.get(1);
        long delta = bounds.get(2).literal();
        // The ONNX form of native iota must retain the original dimension identity,
        // including when a symbolic extent is the declared axis of a Scan body.
        if (delta == 1 && start.symbolic() == null && start.literal() == 0
                && limit.symbolic() != null && DimensionExpressions.minimum(limit.symbolic()) >= 0) {
            var shape = Shape.ofDimensions(limit.symbolic());
            if (runtimeExtent(limit.symbolic(), constants.runtimeExtents)) {
                constants.runtimeDependent = true;
                return RuntimeShapeOps.iota(operands.get(1), shape);
            }
            return Tensor.iota(shape, 0, type);
        }
        var zero = new StaticDimension(0);
        return RangeOps.descriptorRange(rangeBound(operands.get(0), type, start), start.symbolic() == null ? zero : start.symbolic(),
                start.literal(), rangeBound(operands.get(1), type, limit), limit.symbolic() == null ? zero : limit.symbolic(),
                limit.literal(), delta);
    }

    private static boolean boundEquals(ShapeValues.IntegerScalar bound, long value) {
        return bound != null && bound.symbolic() == null && bound.literal() == value;
    }

    private static Tensor iotaFromSize(Tensor extent, Constants constants) {
        return RuntimeShapeOps.iota(extent, runtimeShape(constants, 1));
    }

    private static Tensor rangeBound(Tensor operand, DataType type, ShapeValues.IntegerScalar bound) {
        if (bound.symbolic() != null) return operand;
        // Literal Range parameters may not have a state slot because shape analysis owns them.
        return Tensor.full(Shape.scalar(), type == DataType.INT64
                ? ScalarValue.int64(bound.literal()) : ScalarValue.int32((int) bound.literal()));
    }

    private static void writeIntegers(TensorProto.Builder tensor, DataType type, long[] data) {
        tensor.setDataType(OnnxTensor.of(type).number);
        if (type == DataType.INT64) {
            for (long value : data) tensor.addInt64Data(value);
        } else {
            for (long value : data) tensor.addInt32Data((int) value);
        }
    }

    private record ClipPlan(long opset, float min, float max) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var input = operands.getFirst();
            var type = input.descriptor().dataType();
            var format = OnnxNumericFormats.format(input);
            require(format == null || format.unsigned(), "Clip does not admit low floating formats");
            require(type.isFloating() ? type != DataType.BFLOAT16 || opset >= 13 : type.isIntegral() && opset >= 12,
                    "Unsupported Clip dtype: " + type);
            if (opset < 11) {
                var lower = Tensor.scalar(OnnxSpatial.floatingScalar(type, min));
                var upper = Tensor.scalar(OnnxSpatial.floatingScalar(type, max));
                return List.of(ScalarOps.clip(input, lower, upper));
            }
            return List.of(ScalarOps.clip(input, operands.size() > 1 ? operands.get(1) : null,
                    operands.size() > 2 ? operands.get(2) : null).contiguous());
        }
    }

    record SoftmaxPlan(int axis, boolean logarithm, boolean suffix) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(apply(operands.getFirst()));
        }

        private Tensor apply(Tensor input) {
            if (suffix) return NormalizationOps.softmaxSuffix(input, axis, logarithm);
            return logarithm ? input.logSoftmax(axis) : input.softmax(axis);
        }
    }

    record PrefixPlan(String kind, boolean exclusive, boolean reverse, long opset, boolean foldedAxis)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            return List.of(apply(operands.getFirst(), operands.getLast(), regions.constants));
        }

        private Tensor apply(Tensor input, Tensor axis, Constants constants) {
            var known = constants.scalars.get(axis);
            if (known == null) constants.runtimeDependent = true;
            var encoded = OnnxNumericFormats.format(input);
            if (encoded == null) return OnnxOrdering.cumulative(kind, input, axis, known, exclusive, reverse, opset);
            require(encoded.unsigned(), kind + " does not admit low floating formats");
            return OnnxNumericFormats.encode(OnnxOrdering.cumulative(kind, OnnxNumericFormats.decode(input, DataType.INT64),
                    axis, known, exclusive, reverse, opset), encoded);
        }
    }

    private static BiFunction<Tensor, Tensor, Tensor> binaryOperation(String kind, DataType type, DataType rightType,
                                                                    long opset, Map<String, AttributeProto> attributes) {
        return switch (kind) {
            case "Add" -> Tensor::add;
            case "Sub" -> Tensor::sub;
            case "Mul" -> Tensor::mul;
            case "Div" -> type.isIntegral()
                    ? (a, b) -> pointwise(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, a, b) : Tensor::div;
            case "Pow" -> type.isFloating() && type == rightType
                    ? Tensor::pow : (a, b) -> pointwise(ElementwiseOperation.NumericBinary.POWER, a, b);
            case "Mod" -> {
                boolean fmod = OnnxReduction.flag(attributes, "fmod", 0);
                require(opset >= 28 || (type.isFloating() ? fmod : !fmod || opset < 13),
                        "Unsupported Mod fmod mode for " + type + " in opset " + opset);
                yield fmod ? (a, b) -> pointwise(ElementwiseOperation.NumericBinary.FMOD, a, b)
                        : (a, b) -> pointwise(ElementwiseOperation.NumericBinary.MOD, a, b);
            }
            case "BitShift" -> switch (stringAttribute(attributes.get("direction"), "")) {
                case "LEFT" -> (a, b) -> pointwise(ElementwiseOperation.NumericBinary.SHIFT_LEFT, a, b);
                case "RIGHT" -> (a, b) -> pointwise(ElementwiseOperation.NumericBinary.SHIFT_RIGHT, a, b);
                default -> throw new IllegalArgumentException("BitShift direction must be LEFT or RIGHT");
            };
            case "Less" -> Tensor::lessThan;
            case "Greater" -> Tensor::greaterThan;
            case "LessOrEqual" -> Tensor::lessOrEqual;
            case "GreaterOrEqual" -> Tensor::greaterOrEqual;
            case "And" -> Tensor::logicalAnd;
            case "Or" -> Tensor::logicalOr;
            case "Xor" -> (a, b) -> a.logicalOr(b).logicalAnd(a.logicalAnd(b).logicalNot());
            case "BitwiseAnd" -> (a, b) -> pointwise(ElementwiseOperation.Bitwise.AND, a, b);
            case "BitwiseOr" -> (a, b) -> pointwise(ElementwiseOperation.Bitwise.OR, a, b);
            case "BitwiseXor" -> (a, b) -> pointwise(ElementwiseOperation.Bitwise.XOR, a, b);
            case "Equal" -> type == DataType.BOOL
                    ? (a, b) -> a.logicalAnd(b).logicalOr(a.logicalNot().logicalAnd(b.logicalNot())) : Tensor::equalTo;
            default -> throw new AssertionError(kind);
        };
    }

    private record BinaryPlan(BiFunction<Tensor, Tensor, Tensor> operation, LegacyBroadcast broadcast, NarrowInteger format,
                              boolean foldDivisor) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, Regions regions) {
            return List.of(applyBinary(inputs.getFirst(), inputs.get(1), operation, broadcast, format,
                    foldDivisor ? regions.constants.shapes : null));
        }
    }

    private static void retainBinary(NodeProto node, Constants constants, BiFunction<Tensor, Tensor, Tensor> operation,
                                     LegacyBroadcast broadcast, NarrowInteger format, boolean foldDivisor) {
        constants.retainedInvocations.put(node, new NativeInvocation(node.getInputList(), node.getOutputList(),
                new BinaryPlan(operation, broadcast, format, foldDivisor)));
    }

    private static Tensor lowerBinary(NodeProto node, Tensor left, Tensor right, Constants constants,
                                      BiFunction<Tensor, Tensor, Tensor> operation, LegacyBroadcast broadcast,
                                      NarrowInteger format, boolean foldDivisor) {
        if (constants.retainedInvocations != null) retainBinary(node, constants, operation, broadcast, format, foldDivisor);
        return applyBinary(left, right, operation, broadcast, format, foldDivisor ? constants.shapes : null);
    }

    private static Tensor applyBinary(Tensor left, Tensor right, BiFunction<Tensor, Tensor, Tensor> operation,
                                      LegacyBroadcast broadcast, NarrowInteger format, ShapeValues divisorShapes) {
        if (divisorShapes != null) {
            // Fold the current operand, never the divisor from the original gradient point.
            var folded = foldPositiveDivide(left, right, divisorShapes);
            if (folded != null) return folded;
        }
        if (format != null) {
            left = left.cast(DataType.INT32);
            right = right.cast(DataType.INT32);
        }
        int[] order = broadcastOrder(left, right, broadcast);
        var result = restoreBroadcastOrder(operation.apply(order == null ? left : left.permute(order), right), order);
        return format == null || result.descriptor().dataType() == DataType.BOOL ? result : narrow(result, format);
    }

    private static Tensor foldPositiveDivide(Tensor left, Tensor right, ShapeValues shapes) {
        var leftShape = left.descriptor().shape();
        var rightShape = right.descriptor().shape();
        if (!leftShape.isRanked() || !rightShape.isRanked()) return null;
        var divisors = shapes.constants(right);
        if (divisors == null || divisors.length == 0 || divisors[0] <= 0) return null;
        long divisor = divisors[0];
        for (int i = 1; i < divisors.length; i++) if (divisors[i] != divisor) return null;
        var output = ShapeBroadcast.broadcast(leftShape, rightShape);
        var dividend = leftShape.equals(output) ? left : left.expand(output);
        return new TensorProducer(new ElementwiseOperation.PositiveIntDivide(divisor), List.of(dividend)).output(0);
    }

    private static Tensor restoreBroadcastOrder(Tensor result, int[] order) {
        if (order == null) return result;
        int[] inverse = new int[order.length];
        for (int i = 0; i < order.length; i++) inverse[order[i]] = i;
        return result.permute(inverse);
    }

    private record LegacyBroadcast(boolean enabled, boolean hasAxis, long axis) {}

    private static LegacyBroadcast legacyBroadcast(Map<String, AttributeProto> attributes) {
        var axis = attributes.get("axis");
        long broadcast = integerAttribute(attributes.get("broadcast"), 0);
        require(broadcast == 0 || broadcast == 1, "Expected broadcast to be 0 or 1");
        return new LegacyBroadcast(broadcast == 1, axis != null, integerAttribute(axis, 0));
    }

    private static int[] broadcastOrder(Tensor left, Tensor right, LegacyBroadcast broadcast) {
        if (broadcast == null) return null;
        var leftShape = left.descriptor().shape();
        var rightShape = right.descriptor().shape();
        int suffix = leftShape.rank() - rightShape.rank();
        if (!broadcast.enabled()) {
            require(leftShape.equals(rightShape), "Legacy operands need equal shapes without broadcast=1");
            return null;
        }
        require(suffix >= 0, "Legacy broadcast cannot expand the left operand");
        if (rightShape.knownElementCount().orElse(-1) == 1) return null;
        long axis = broadcast.hasAxis() ? broadcast.axis() : suffix;

        require(axis >= 0 && axis <= suffix, "Legacy broadcast axis is outside the operand ranks: " + axis);
        int start = (int) axis;
        int end = start + rightShape.rank();
        for (int i = 0; i < rightShape.rank(); i++) {
            var extent = rightShape.dimension(i);
            require(extent.equals(new StaticDimension(1)) || leftShape.dimension(start + i).equals(extent),
                    "Legacy broadcast needs equal dimensions or a singleton right operand at axis " + (start + i));
        }
        if (start == suffix) return null;

        // Standard broadcasting aligns trailing axes. The legacy slice can start anywhere.
        int[] order = new int[leftShape.rank()];
        int next = 0;
        for (int i = 0; i < order.length; i++) if (i < start || i >= end) order[next++] = i;
        for (int i = start; i < end; i++) order[next++] = i;
        return order;
    }

    record GemmPlan(boolean transA, boolean transB, float alpha, float beta, boolean exactBias)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, Regions regions) {
            var a = operands.get(0);
            var b = operands.get(1);
            sameType(a, b);
            return List.of(gemm(a, b, operands.size() == 3 ? operands.getLast() : null, this));
        }
    }

    private static Tensor gemm(Tensor a, Tensor b, Tensor c, GemmPlan plan) {
        require(a.descriptor().shape().rank() == 2 && b.descriptor().shape().rank() == 2,
                "Gemm requires two matrix inputs");
        if (plan.transA()) a = a.transpose();
        if (plan.transB()) b = b.transpose();
        float alpha = plan.alpha(), beta = plan.beta();
        var result = a.matmul(b);
        var type = result.descriptor().dataType();
        if (c != null) {
            sameType(result, c);
            var target = result.descriptor().shape();
            var bias = c.descriptor().shape();
            if (plan.exactBias()) {
                require(bias.rank() == 2, "Legacy Gemm bias needs the output shape without broadcasting");
                var checked = new Dimension[2];
                for (int axis = 0; axis < 2; axis++) {
                    var extent = target.dimension(axis);
                    var supplied = bias.dimension(axis);
                    checked[axis] = DimensionExpressions.add(extent, DimensionExpressions.equalityCheck(extent, supplied));
                }
                c = c.reshape(Shape.ofDimensions(checked));
            }
            c = c.expand(target);
        }
        // Preserve integral products and sums exactly for integral coefficients. Fractional scaling
        // uses a floating accumulator and truncates only after adding the two scaled terms.
        var work = type;
        if (type.isIntegral() && (!integralCoefficient(alpha, type)
                || c != null && !integralCoefficient(beta, type))) {
            require(Float.isFinite(alpha) && (c == null || Float.isFinite(beta)),
                    "Integral Gemm requires finite coefficients");
            work = DataType.FLOAT64;
            result = result.cast(work);
        }
        if (alpha != 1) result = result.mul(multiplier(alpha, work));
        // A zero beta suppresses the bias, even if it contains NaNs.
        if (c != null && beta != 0) {
            if (work != type) c = c.cast(work);
            result = result.add(beta == 1 ? c : c.mul(multiplier(beta, work)));
        }
        return work == type ? result : result.cast(type);
    }

    private static boolean integralCoefficient(float value, DataType type) {
        double limit = type == DataType.INT32 ? 0x1p31 : 0x1p63;
        return value >= -limit && value < limit && value == Math.rint(value);
    }

    private static ScalarValue multiplier(float value, DataType type) {
        return switch (type) {
            case FLOAT32 -> ScalarValue.float32(value);
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT16 -> ScalarValue.float16(value);
            case BFLOAT16 -> ScalarValue.bfloat16(value);
            case INT32 -> ScalarValue.int32((int) value);
            case INT64 -> ScalarValue.int64((long) value);
            default -> throw new IllegalArgumentException("Unsupported Gemm multiplier dtype: " + type);
        };
    }

    static long integerAttribute(AttributeProto attribute, long fallback) {
        if (attribute == null) return fallback;
        require(attribute.getType() == AttributeType.INT && attribute.hasI(), attribute.getName() + " must be INT");
        return attribute.getI();
    }

    static String stringAttribute(AttributeProto attribute, String fallback) {
        if (attribute == null) return fallback;
        require(attribute.getType() == AttributeType.STRING && attribute.hasS(), attribute.getName() + " must be STRING");
        return attribute.getS().toStringUtf8();
    }

    private static float coefficient(AttributeProto coefficient) {
        return floatAttribute(coefficient, 1);
    }

    static float floatAttribute(AttributeProto attribute, float fallback) {
        if (attribute == null) return fallback;
        require(attribute.getType() == AttributeType.FLOAT && attribute.hasF(), attribute.getName() + " must be FLOAT");
        return attribute.getF();
    }

    private static final class RebindShapes extends RuntimeException {
        private static final long serialVersionUID = 1L;
    }

    private static final class ShapeConstraints {
        private final Map<Dimension, Dimension> aliases = new HashMap<>();
        private final Map<ValueInfoProto, Dimension[]> anonymousAxes = new IdentityHashMap<>();
        private final Set<Dimension> bindableAnonymous = new HashSet<>();
        private final Map<NodeProto, Dimension> sliceExtents = new IdentityHashMap<>();
        private final Map<Dimension, Long> sliceWidths = new HashMap<>();
        private int passes;

        Dimension anonymous(ValueInfoProto port, int axis, int rank) {
            var dimensions = anonymousAxes.computeIfAbsent(port, ignored -> new Dimension[rank]);
            if (dimensions[axis] == null) {
                dimensions[axis] = DimensionExpressions.unknown(0, Optional.empty());
                bindableAnonymous.add(dimensions[axis]);
            }
            return dimensions[axis];
        }

        private boolean bindable(Dimension dimension) {
            return dimension instanceof DynamicDimension || bindableAnonymous.contains(dimension);
        }

        Dimension sliceExtent(NodeProto node, long width) {
            var extent = sliceExtents.computeIfAbsent(node,
                    unused -> DimensionExpressions.unknown(0, Optional.of(new StaticDimension(width))));
            sliceWidths.putIfAbsent(extent, width);
            return extent;
        }

        boolean proveSlice(Dimension source, StaticDimension expected) {
            var width = sliceWidths.get(source);
            if (width == null || expected.size() != width) return false;
            aliases.put(source, expected);
            return true;
        }

        Dimension resolve(Dimension dimension) {
            var current = dimension;
            while (aliases.containsKey(current)) current = aliases.get(current);
            if (!current.equals(dimension)) aliases.put(dimension, current);
            return current;
        }

        boolean equal(Dimension a, Dimension b) {
            a = resolve(a);
            b = resolve(b);
            if (a.equals(b)) return false;
            if (!bindable(a) && bindable(b)) return equal(b, a);
            if (!bindable(a) || !(bindable(b) || b instanceof StaticDimension)) return false;
            require(passes++ < Onnx.MAX_NODES, "Too many symbolic shape constraints");
            if (bindable(b) && (bindableAnonymous.contains(b)
                    || !bindableAnonymous.contains(a) && a.toString().compareTo(b.toString()) < 0)) aliases.put(b, a);
            else aliases.put(a, b);
            return true;
        }
    }
}
