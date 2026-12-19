package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.GradientPublication;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.RankBinding;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.ExecutionResult;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.ToIntFunction;
import java.util.stream.IntStream;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;

/** Splits a captured graph only where the host must decide which native computation to run. */
final class DynamicRegions implements AutoCloseable {
    private static final TensorDescriptor INDEX = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor CONDITION = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    private final DeviceRuntime runtime;
    private final Graph graph;
    private final StatefulGraph stateful;
    private final ShapeBindings fixed;
    private final TraceContext trace;
    private final int maximum;
    private final int[] stateSlots;
    private final List<TensorDescriptor> inputDescriptors;
    private final List<Step> steps = new ArrayList<>();
    private final List<List<ValueId>> deadAfter = new ArrayList<>();
    private final Slice tail;
    private final Variants<StageSignature, PolymorphicFunction> statelessTail;
    private final Variants<StageSignature, StatefulSpecializations> statefulTail;
    private final List<ValueId> transientTailInputs;

    static boolean required(CapturedGraph captured) {
        var graph = captured.graph();
        return graph.values().stream().anyMatch(value -> !value.descriptor().shape().isRanked())
                || graph.nodes().stream().anyMatch(node -> isControl(node.operation())
                || node.operation() instanceof GraphOperation.Primitive primitive
                && requiresRankStage(primitive.operation()) || stagedScan(node.operation()));
    }

    private static boolean stagedScan(GraphOperation operation) {
        // The native runtime preserves the decision boundary of an unbounded loop,
        // including the replay loops inside a compiled Scan pullback.
        return operation instanceof GraphOperation.Scan scan && containsWhile(scan.body().graph());
    }

    private static boolean containsWhile(Graph graph) {
        for (var node : graph.nodes()) {
            switch (node.operation()) {
                case GraphOperation.While _ -> { return true; }
                case GraphOperation.If branch -> {
                    if (containsWhile(branch.whenTrue().graph()) || containsWhile(branch.whenFalse().graph())) return true;
                }
                case GraphOperation.Scan scan -> {
                    if (containsWhile(scan.body().graph())) return true;
                }
                default -> { }
            }
        }
        return false;
    }

    DynamicRegions(DeviceRuntime runtime, CapturedGraph graph, ShapeBindings fixed, TraceContext trace, int maximum) {
        this(runtime, graph, null, fixed, trace, maximum);
    }

    DynamicRegions(DeviceRuntime runtime, StatefulGraph graph, ShapeBindings fixed, TraceContext trace, int maximum) {
        this(runtime, graph.graph(), graph, fixed, trace, maximum);
    }

    private DynamicRegions(DeviceRuntime runtime, CapturedGraph captured, StatefulGraph stateful,
                           ShapeBindings fixed, TraceContext trace, int maximum) {
        this.runtime = runtime;
        this.graph = captured.graph();
        this.stateful = stateful;
        this.fixed = fixed;
        this.trace = trace;
        this.maximum = maximum;
        this.inputDescriptors = descriptors(graph, graph.inputs());
        stateSlots = new int[graph.values().size()];
        Arrays.fill(stateSlots, -1);
        if (stateful != null) {
            for (int i = 0; i < stateful.bindings().size(); i++) {
                var binding = stateful.bindings().get(i);
                stateSlots[graph.inputs().get(binding.inputIndex()).value()] = i;
            }
        }

        var producer = new int[graph.values().size()];
        var lastRead = new int[producer.length];
        Arrays.fill(producer, -1);
        Arrays.fill(lastRead, -1);
        for (var node : graph.nodes()) {
            int index = node.id().value();
            for (var id : node.inputs()) lastRead[id.value()] = index;
            for (var id : node.outputs()) producer[id.value()] = index;
        }
        int end = graph.nodes().size();
        for (var id : graph.outputs()) lastRead[id.value()] = end;
        for (var gradient : captured.gradients()) gradient.primal().ifPresent(id -> lastRead[id.value()] = end);

        int start = 0;
        for (var node : graph.nodes()) {
            boolean stagedScan = stagedScan(node.operation());
            if (!stagedScan && !isControl(node.operation()) && !isRankCut(graph, node)) {
                if (!(node.operation() instanceof GraphOperation.Primitive) && hasUnrankedEdges(graph, node)) {
                    throw new IllegalArgumentException("Unranked control boundaries require runtime regions: " + node.id());
                }
                continue;
            }
            int index = node.id().value();
            if (start < index) {
                var crossing = new ArrayList<ValueId>();
                for (var nativeNode : graph.nodes().subList(start, index)) {
                    for (var id : nativeNode.outputs()) if (lastRead[id.value()] >= index) crossing.add(id);
                }
                // A manually constructed graph can contain checked nodes whose results are unused.
                if (crossing.isEmpty()) crossing.add(graph.nodes().get(index - 1).outputs().getFirst());
                steps.add(new NativeStep(slice(captured, producer, start, index, crossing, false)));
            }
            if (node.operation() instanceof GraphOperation.RuntimeIf conditional) steps.add(new IfStep(node, conditional));
            else if (node.operation() instanceof GraphOperation.RuntimeLoop loop) steps.add(new LoopStep(node, loop));
            else if (stagedScan) {
                var ids = new ArrayList<ValueId>();
                var selected = new ArrayList<Integer>();
                for (int i = 0; i < node.outputs().size(); i++) {
                    var id = node.outputs().get(i);
                    if (lastRead[id.value()] >= 0) { ids.add(id); selected.add(i); }
                }
                if (ids.isEmpty()) { ids.add(node.outputs().getFirst()); selected.add(0); }
                var stage = StructuredOps.stageScan((GraphOperation.Scan) node.operation(), descriptors(graph, node.inputs()), selected);
                steps.add(new NativeStep(new Slice(stage, node.inputs(), ids, List.of())));
            } else steps.add(new RankStep(node, ((GraphOperation.Primitive) node.operation()).operation()));
            start = index + 1;
        }

        tail = slice(captured, producer, start, end, graph.outputs(), true);
        if (stateful == null) {
            statelessTail = sliceVariants(tail);
            statefulTail = null;
            transientTailInputs = tail.inputs();
        } else {
            // All original formals lead the new ABI; state input and update ordinals are unchanged.
            statefulTail = new Variants<>(key -> new StatefulSpecializations(runtime,
                    new StatefulGraph(tail.bind(key), stateful.schema(), stateful.bindings(), stateful.forwardOutputCount()),
                    key.bindings(), trace, maximum),
                    StatefulSpecializations::specializationCount);
            statelessTail = null;
            transientTailInputs = tail.inputs().stream().filter(id -> stateSlots[id.value()] < 0).toList();
        }

        var lastStep = new int[producer.length];
        Arrays.fill(lastStep, -1);
        for (int i = 0; i < steps.size(); i++) {
            for (var id : steps.get(i).outputs()) lastStep[id.value()] = i;
            for (var id : steps.get(i).inputs()) lastStep[id.value()] = i;
            deadAfter.add(new ArrayList<>());
        }
        for (var id : transientTailInputs) lastStep[id.value()] = steps.size();
        for (var value : graph.values()) {
            int index = lastStep[value.id().value()];
            if ((producer[value.id().value()] >= 0 || stateSlots[value.id().value()] >= 0)
                    && index >= 0 && index < steps.size()) deadAfter.get(index).add(value.id());
        }
    }

    int specializationCount() {
        return statelessTail == null ? statefulTail.count() : statelessTail.count();
    }

    ExecutionResult execute(List<DeviceBuffer> arguments) {
        ExecutionResult result = null;
        try (var frame = new Frame()) {
            frame.initialize(arguments, null);
            runSteps(frame);
            result = statelessTail.use(tail.key(frame), function -> function.execute(frame.arguments(tail.inputs())));
            return result;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    StatefulResult execute(List<DeviceBuffer> arguments, DeviceState current, boolean project) {
        StatefulResult result = null;
        try (var view = project ? current.project(stateful.schema()) : null; var frame = new Frame()) {
            var state = project ? view : current;
            if (state.isClosed()) throw new IllegalStateException("Device state is closed");
            if (state.device() != runtime.device() || !state.schema().equals(stateful.schema())) {
                throw new IllegalArgumentException("Current state must match the transition schema and device");
            }
            frame.initialize(arguments, state);
            runSteps(frame);
            result = statefulTail.use(tail.key(frame),
                    function -> function.execute(frame.arguments(transientTailInputs), state));
            return result;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    private void runSteps(Frame frame) {
        for (int i = 0; i < steps.size(); i++) {
            steps.get(i).execute(frame);
            for (var id : deadAfter.get(i)) frame.drop(id);
        }
    }

    @Override public void close() {
        Throwable failure = null;
        for (var step : steps) failure = release(step, failure);
        failure = release(statelessTail == null ? statefulTail : statelessTail, failure);
        rethrow(failure);
    }

    private static boolean isControl(GraphOperation operation) {
        return operation instanceof GraphOperation.RuntimeIf || operation instanceof GraphOperation.RuntimeLoop;
    }

    private static boolean isRankCut(Graph graph, GraphNode node) {
        return node.operation() instanceof GraphOperation.Primitive primitive
                && (requiresRankStage(primitive.operation()) || hasUnrankedEdges(graph, node));
    }

    private static boolean requiresRankStage(Operation operation) {
        return operation instanceof Operation.RuntimeGridSample || operation instanceof Operation.RuntimeGridSampleVjp
                || RuntimeRanks.hasUnrankedTarget(operation);
    }

    private static boolean hasUnrankedEdges(Graph graph, GraphNode node) {
        return node.inputs().stream().anyMatch(id -> !graph.value(id).descriptor().shape().isRanked())
                || node.outputs().stream().anyMatch(id -> !graph.value(id).descriptor().shape().isRanked());
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }

    private record StageSignature(ShapeBindings bindings, List<TensorDescriptor> descriptors) {}

    private record Slice(CapturedGraph captured, List<ValueId> inputs, List<ValueId> outputs,
                         List<Integer> unrankedInputs) {
        StageSignature key(Frame frame) {
            return new StageSignature(frame.bindings,
                    unrankedInputs.stream().map(i -> frame.get(inputs.get(i)).descriptor()).toList());
        }

        CapturedGraph bind(StageSignature key) {
            if (unrankedInputs.isEmpty()) return captured;
            var graph = captured.graph();
            var values = new ArrayList<>(graph.values());
            for (int i = 0; i < unrankedInputs.size(); i++) {
                var id = graph.inputs().get(unrankedInputs.get(i));
                values.set(id.value(), new GraphValue(id, key.descriptors().get(i)));
            }
            // A publication which aliases an input uses the same graph-local ID and descriptor.
            var gradients = captured.gradients().stream().map(publication -> publication.targetDescriptor().shape().isRanked()
                    ? publication : new GradientPublication(publication.requestIndex(), publication.targetIndex(),
                    values.get(publication.value().value()).descriptor(), publication.primal(), publication.value())).toList();
            return new CapturedGraph(new Graph(values, graph.nodes(), graph.inputs(), graph.outputs()),
                    captured.forwardOutputs(), gradients);
        }
    }

    private static Slice slice(CapturedGraph source, int[] producers, int start, int end, List<ValueId> outputs, boolean tail) {
        var graph = source.graph();
        var formals = new LinkedHashSet<ValueId>();
        if (tail) formals.addAll(graph.inputs());
        var selected = graph.nodes().subList(start, end);
        for (var node : selected) for (var id : node.inputs()) if (producers[id.value()] < start) formals.add(id);
        for (var id : outputs) if (producers[id.value()] < start) formals.add(id);
        if (tail) {
            for (var gradient : source.gradients()) {
                gradient.primal().filter(id -> producers[id.value()] < start).ifPresent(formals::add);
            }
        }
        return rebase(graph, selected, formals, outputs, tail ? source : null);
    }

    private static Slice rebase(Graph graph, List<GraphNode> selected, LinkedHashSet<ValueId> formals,
                                List<ValueId> outputs, CapturedGraph publications) {
        var ids = new ValueId[graph.values().size()];
        var builder = new GraphBuilder();
        for (var id : formals) ids[id.value()] = builder.input(graph.value(id).descriptor());
        for (var node : selected) {
            var results = new ArrayList<ValueId>(node.outputs().size());
            for (var old : node.outputs()) {
                var id = builder.value(graph.value(old).descriptor());
                ids[old.value()] = id;
                results.add(id);
            }
            builder.node(node.operation(), remap(node.inputs(), ids), results);
        }
        var physical = remap(outputs, ids);
        var forwards = publications == null ? physical : remap(publications.forwardOutputs(), ids);
        var gradients = publications != null ? publications.gradients().stream().map(publication -> new GradientPublication(
                publication.requestIndex(), publication.targetIndex(), publication.targetDescriptor(),
                publication.primal().map(id -> ids[id.value()]), ids[publication.value().value()])).toList()
                : List.<GradientPublication>of();
        var unrankedInputs = IntStream.range(0, formals.size())
                .filter(i -> !builder.values.get(i).descriptor().shape().isRanked()).boxed().toList();
        return new Slice(new CapturedGraph(builder.graph(physical), forwards, gradients),
                List.copyOf(formals), List.copyOf(outputs), unrankedInputs);
    }

    private static List<ValueId> remap(List<ValueId> values, ValueId[] ids) {
        return values.stream().map(id -> ids[id.value()]).toList();
    }

    private static final class GraphBuilder {
        private final List<GraphValue> values = new ArrayList<>();
        private final List<ValueId> inputs = new ArrayList<>();
        private final List<GraphNode> nodes = new ArrayList<>();

        ValueId input(TensorDescriptor descriptor) {
            var id = value(descriptor);
            inputs.add(id);
            return id;
        }

        ValueId value(TensorDescriptor descriptor) {
            var id = new ValueId(values.size());
            values.add(new GraphValue(id, descriptor));
            return id;
        }

        void node(GraphOperation operation, List<ValueId> arguments, List<ValueId> results) {
            nodes.add(new GraphNode(new NodeId(nodes.size()), operation, arguments, results));
        }

        ValueId primitive(Operation operation, List<ValueId> arguments, TensorDescriptor descriptor) {
            var id = value(descriptor);
            node(new GraphOperation.Primitive(operation), arguments, List.of(id));
            return id;
        }

        Graph graph(List<ValueId> publications) { return new Graph(values, nodes, inputs, publications); }

        CapturedGraph capture(List<ValueId> publications) { return new CapturedGraph(graph(publications), publications, List.of()); }
    }

    private final class Frame implements AutoCloseable {
        private final DeviceBuffer[] values = new DeviceBuffer[graph.values().size()];
        private final boolean[] owned = new boolean[values.length];
        private ShapeBindings bindings;
        private DeviceState state;

        void initialize(List<DeviceBuffer> actual, DeviceState state) {
            this.state = state;
            int expected = graph.inputs().size() - (state == null ? 0 : stateful.bindings().size());
            if (actual.size() != expected) throw new IllegalArgumentException("Expected " + expected + " arguments, got " + actual.size());
            var descriptors = new ArrayList<TensorDescriptor>(graph.inputs().size());
            int argument = 0;
            for (var id : graph.inputs()) {
                int slot = id.value();
                int stateIndex = stateSlots[slot];
                if (stateIndex < 0) {
                    var value = actual.get(argument++);
                    if (value.isClosed()) throw new IllegalStateException("Device buffer is closed");
                    if (value.device() != runtime.device()) throw new IllegalArgumentException("Device buffer belongs to a different device");
                    values[slot] = value;
                    descriptors.add(value.descriptor());
                } else {
                    descriptors.add(stateful.schema().entries().get(stateIndex).descriptor());
                }
            }
            bindings = ShapeBindings.infer(inputDescriptors, descriptors, fixed);
        }

        DeviceBuffer get(ValueId id) {
            int slot = id.value();
            if (values[slot] == null) {
                int stateIndex = stateSlots[slot];
                if (stateIndex < 0) throw new IllegalStateException("Missing staged value: " + id);
                values[slot] = state.retain(stateful.schema().entries().get(stateIndex).name());
                owned[slot] = true;
            }
            return values[slot];
        }

        List<DeviceBuffer> arguments(List<ValueId> ids) {
            var args = new ArrayList<DeviceBuffer>(ids.size());
            for (var id : ids) args.add(get(id));
            return args;
        }

        void publish(List<ValueId> ids, List<DeviceBuffer> outputs) {
            if (ids.size() != outputs.size()) throw new IllegalArgumentException("Dynamic stage result count mismatch");
            Map<Dimension, Long> extended = null;
            boolean hasDerivedExtent = false;
            for (int i = 0; i < ids.size(); i++) {
                var id = ids.get(i);
                var value = outputs.get(i);
                var logical = graph.value(id).descriptor();
                requireKind(logical, value.descriptor(), "Dynamic stage result");
                if (!logical.shape().isRanked()) continue;
                for (int axis = 0; axis < logical.shape().rank(); axis++) {
                    var dimension = logical.shape().dimension(axis);
                    long size = ((StaticDimension) value.descriptor().shape().dimension(axis)).size();
                    if (dimension instanceof StaticDimension stat) {
                        if (stat.size() != size)
                            throw new IllegalArgumentException("Dynamic result " + id + " violates its static extent at axis " + axis);
                    } else if (dimension instanceof DynamicDimension || dimension instanceof ExpressionDimension expression
                            && expression.expression() instanceof DimensionExpression.Unknown) {
                        // Reuse the runtime extent even if the next stage only needs the shape, not the value.
                        Long bound = (extended == null ? bindings.dimensions() : extended).get(dimension);
                        if (bound == null) {
                            if (extended == null) extended = new HashMap<>(bindings.dimensions());
                            extended.put(dimension, size);
                        } else if (bound != size) {
                            throw new IllegalArgumentException("Inconsistent dynamic result dimension: " + dimension);
                        }
                    } else {
                        hasDerivedExtent = true;
                    }
                }
            }
            var resolved = extended == null ? bindings : new ShapeBindings(extended);
            if (hasDerivedExtent) resolved = bindDerivedExtents(ids, outputs, resolved);
            for (int i = 0; i < ids.size(); i++) {
                int slot = ids.get(i).value();
                values[slot] = outputs.get(i).retain();
                owned[slot] = true;
            }
            bindings = resolved;
        }

        private ShapeBindings bindDerivedExtents(List<ValueId> ids, List<DeviceBuffer> outputs, ShapeBindings bindings) {
            var logical = descriptors(graph, ids);
            return ShapeBindings.inferResults(logical, outputs.stream().map(DeviceBuffer::descriptor).toList(), bindings);
        }

        void drop(ValueId id) {
            int slot = id.value();
            var value = values[slot];
            values[slot] = null;
            if (owned[slot]) {
                owned[slot] = false;
                value.close();
            }
        }

        @Override public void close() {
            Throwable failure = null;
            for (int i = 0; i < values.length; i++) if (owned[i]) failure = release(values[i], failure);
            rethrow(failure);
        }
    }

    private static void requireKind(TensorDescriptor expected, TensorDescriptor actual, String label) {
        if (!actual.shape().isFullyStatic() || !compatibleKind(expected, actual)) {
            throw new IllegalArgumentException(label + " has the wrong dtype/rank or a non-concrete shape");
        }
    }

    private static boolean compatibleKind(TensorDescriptor expected, TensorDescriptor actual) {
        return expected.hasSameElementType(actual)
                && (!expected.shape().isRanked()
                || actual.shape().isRanked() && expected.shape().rank() == actual.shape().rank());
    }

    private interface Step extends AutoCloseable {
        List<ValueId> inputs();
        List<ValueId> outputs();
        void execute(Frame frame);
        @Override void close();
    }

    private final class NativeStep implements Step {
        private final Slice slice;
        private final Variants<StageSignature, PolymorphicFunction> variants;

        NativeStep(Slice slice) { this.slice = slice; variants = sliceVariants(slice); }
        @Override public List<ValueId> inputs() { return slice.inputs(); }
        @Override public List<ValueId> outputs() { return slice.outputs(); }

        @Override public void execute(Frame frame) {
            try (var result = variants.use(slice.key(frame), function -> function.execute(frame.arguments(inputs())))) {
                frame.publish(outputs(), result.outputs());
            }
        }

        @Override public void close() { variants.close(); }
    }

    private final class RankStep implements Step {
        private final GraphNode node;
        private final Operation operation;
        private final boolean unrankedData;
        private final Variants<StageSignature, PolymorphicFunction> variants;

        RankStep(GraphNode node, Operation operation) {
            this.node = node;
            this.operation = operation;
            unrankedData = !node.inputs().isEmpty() && !graph.value(node.inputs().getFirst()).descriptor().shape().isRanked();
            variants = new Variants<>(this::specialize, PolymorphicFunction::specializationCount);
        }

        @Override public List<ValueId> inputs() { return node.inputs(); }
        @Override public List<ValueId> outputs() { return node.outputs(); }

        @Override public void execute(Frame frame) {
            var arguments = frame.arguments(inputs());
            var key = new StageSignature(frame.bindings, arguments.stream().map(DeviceBuffer::descriptor).toList());
            try (var result = variants.use(key, function -> function.execute(arguments))) {
                frame.publish(outputs(), result.outputs());
            }
        }

        private PolymorphicFunction specialize(StageSignature key) {
            var arguments = key.descriptors();
            if (operation instanceof Operation.RuntimeGridSample || operation instanceof Operation.RuntimeGridSampleVjp) {
                var sample = operation instanceof Operation.RuntimeGridSample forward ? forward
                        : ((Operation.RuntimeGridSampleVjp) operation).sampling();
                var formals = arguments.stream().map(Tensor::input).toList();
                var data = formals.getFirst();
                var grid = formals.get(1);
                List<Tensor> results;
                if (operation instanceof Operation.RuntimeGridSampleVjp) {
                    if (arguments.getFirst().shape().knownElementCount().orElse(1) == 0
                            || arguments.getLast().shape().knownElementCount().orElse(1) == 0) {
                        // Validate even an empty cotangent, without constructing a window or
                        // multiplying zero contributions by a degenerate coordinate scale.
                        OperationInference.infer(operation, arguments);
                        results = List.of(CreationOps.zerosLike(data), CreationOps.zerosLike(grid));
                    } else {
                        var value = GridSampleOps.sample(data, grid, sample.mode(), sample.padding(), sample.alignCorners());
                        var pullback = Autograd.vjp(value, formals.getLast());
                        results = List.of(pullback.get(data), pullback.get(grid));
                    }
                } else {
                    results = List.of(GridSampleOps.sample(data, grid, sample.mode(), sample.padding(), sample.alignCorners()));
                }
                var ranked = GraphCapture.capture(CaptureRequest.forward(results).withInputs(formals));
                return new PolymorphicFunction(runtime, ranked, key.bindings(), trace, maximum);
            }
            var ranked = RankBinding.bind(operation, arguments, unrankedData);
            var inferred = OperationInference.infer(ranked, arguments);
            if (inferred.size() != outputs().size())
                throw new IllegalArgumentException("Rank-dependent operation result count mismatch at " + node.id());
            var builder = new GraphBuilder();
            var ports = arguments.stream().map(builder::input).toList();
            var results = new ArrayList<ValueId>(inferred.size());
            for (int i = 0; i < inferred.size(); i++) {
                var declared = graph.value(outputs().get(i)).descriptor();
                var result = inferred.get(i);
                if (!result.shape().isRanked() || !compatibleKind(declared, result))
                    throw new IllegalArgumentException("Rank-dependent operation violates its result dtype/rank at " + node.id());
                // Preserve extent constraints from the logical graph when there was a ranked declaration.
                results.add(builder.value(declared.shape().isRanked() ? declared : result));
            }
            builder.node(new GraphOperation.Primitive(ranked), ports, results);
            return new PolymorphicFunction(runtime, builder.capture(results), key.bindings(), trace, maximum);
        }

        @Override public void close() { variants.close(); }
    }

    private final class Region implements AutoCloseable {
        private final GraphRegion region;
        private final int[] slots;
        private final int[] residualSlots;
        private final Variants<ShapeBindings, PolymorphicFunction> variants;

        Region(GraphRegion region) {
            this.region = region;
            var graph = region.graph();
            var physicalSlots = new int[graph.values().size()];
            for (int i = 0; i < graph.outputs().size(); i++) physicalSlots[graph.outputs().get(i).value()] = i;
            slots = region.results().stream().mapToInt(id -> physicalSlots[id.value()]).toArray();
            residualSlots = region.residuals().stream().mapToInt(id -> physicalSlots[id.value()]).toArray();
            variants = functionVariants(new CapturedGraph(graph, graph.outputs(), List.of()));
        }

        ExecutionResult execute(ShapeBindings bindings, List<DeviceBuffer> arguments) {
            return variants.use(bindings, function -> function.execute(arguments));
        }

        DeviceBuffer value(List<DeviceBuffer> outputs, int role) { return outputs.get(slots[role]); }
        DeviceBuffer residual(List<DeviceBuffer> outputs, int role) { return outputs.get(residualSlots[role]); }
        @Override public void close() { variants.close(); }
    }

    private final class IfStep implements Step {
        private final GraphNode node;
        private final Region yes;
        private final Region no;

        IfStep(GraphNode node, GraphOperation.RuntimeIf operation) {
            this.node = node;
            yes = new Region(operation.whenTrue());
            no = new Region(operation.whenFalse());
        }

        @Override public List<ValueId> inputs() { return node.inputs(); }
        @Override public List<ValueId> outputs() { return node.outputs(); }

        @Override public void execute(Frame frame) {
            var selected = condition(frame.get(inputs().getFirst())) ? yes : no;
            var actual = frame.arguments(inputs().subList(1, inputs().size()));
            try (var result = selected.execute(frame.bindings, actual)) {
                var values = result.outputs();
                var selectedOutputs = new ArrayList<DeviceBuffer>(outputs().size());
                for (int i = 0; i < outputs().size(); i++) selectedOutputs.add(selected.value(values, i));
                frame.publish(outputs(), selectedOutputs);
            }
        }

        @Override public void close() { rethrow(release(no, release(yes, null))); }
    }

    private record HistorySignature(int length, List<TensorDescriptor> elements) {}

    private final class LoopStep implements Step {
        private final GraphNode node;
        private final GraphOperation.RuntimeLoop loop;
        private final Region body;
        private final int histories;
        private final int packed;
        private final Variants<HistorySignature, PolymorphicFunction> stacks = new Variants<>(
                signature -> new PolymorphicFunction(runtime, stackGraph(signature), ShapeBindings.empty(), trace, 1),
                PolymorphicFunction::specializationCount);

        LoopStep(GraphNode node, GraphOperation.RuntimeLoop operation) {
            this.node = node;
            loop = operation;
            body = new Region(loop.body());
            histories = loop.body().results().size() - 1 - loop.carryCount();
            packed = loop.body().residuals().size();
        }

        @Override public List<ValueId> inputs() { return node.inputs(); }
        @Override public List<ValueId> outputs() { return node.outputs(); }

        @Override public void execute(Frame frame) {
            var arguments = frame.arguments(inputs());
            var index = MemorySegment.ofArray(new byte[Long.BYTES]);
            long limit = loop.hasLimit() ? iterationLimit(arguments.getFirst(), index) : Long.MAX_VALUE;
            var predicateBytes = loop.usesCondition() ? index.asSlice(0, 1) : null;
            boolean keepGoing = limit > 0 && (!loop.usesCondition() || condition(arguments.get(1), predicateBytes));
            var history = new ArrayList<List<DeviceBuffer>>(histories + packed);
            for (int h = 0; h < histories + packed; h++) history.add(new ArrayList<>());
            ExecutionResult previous = null;
            Throwable failure = null;
            try {
                long iteration = 0;
                while (keepGoing && (!loop.hasLimit() || iteration < limit)) {
                    index.set(JAVA_LONG_UNALIGNED, 0, iteration);
                    try (var counter = runtime.upload(INDEX, index)) {
                        arguments.set(0, counter);
                        var next = body.execute(frame.bindings, arguments);
                        var old = previous;
                        previous = next;
                        if (old != null) old.close();
                        var values = next.outputs();
                        var predicate = body.value(values, 0);
                        requireKind(CONDITION, predicate.descriptor(), "Loop body condition");
                        // Omission disables termination checks, not the body condition's dataflow.
                        arguments.set(1, predicate);
                        for (int c = 0; c < loop.carryCount(); c++) {
                            var carry = body.value(values, c + 1);
                            var regionGraph = body.region.graph();
                            requireKind(regionGraph.value(regionGraph.inputs().get(c + 2)).descriptor(),
                                    carry.descriptor(), "Loop carry");
                            arguments.set(c + 2, carry);
                        }
                        for (int h = 0; h < histories; h++) {
                            var emission = body.value(values, 1 + loop.carryCount() + h);
                            requireKind(body.region.graph().value(body.region.results().get(1 + loop.carryCount() + h)).descriptor(),
                                    emission.descriptor(), "Loop history element");
                            var entries = history.get(h);
                            if (!entries.isEmpty() && !entries.getFirst().descriptor().equals(emission.descriptor())) {
                                throw new IllegalArgumentException("Loop history " + h + " changes its element descriptor across iterations");
                            }
                            entries.add(null);
                            entries.set(entries.size() - 1, emission.retain());
                        }
                        for (int h = 0; h < packed; h++) {
                            var emission = body.residual(values, h);
                            requireKind(body.region.graph().value(body.region.residuals().get(h)).descriptor(),
                                    emission.descriptor(), "Loop tape element");
                            var entries = history.get(histories + h);
                            entries.add(null);
                            entries.set(entries.size() - 1, emission.retain());
                        }
                        if (loop.hasLimit() && iteration == limit - 1) break;
                        keepGoing = !loop.usesCondition() || condition(predicate, predicateBytes);
                    }
                    if (keepGoing) iteration = Math.incrementExact(iteration);
                }
                frame.publish(outputs().subList(0, loop.carryCount()), arguments.subList(2, 2 + loop.carryCount()));
                if (histories > 0) publishHistories(frame, arguments, history);
                for (int h = 0; h < packed; h++)
                    publishPacked(frame, loop.carryCount() + histories + RuntimeRandomResiduals.PACKED_WIDTH * h,
                            history.get(histories + h), loop.body().graph().value(loop.body().residuals().get(h)).descriptor().dataType());
            } catch (RuntimeException | Error error) {
                failure = error;
                throw error;
            } finally {
                Throwable cleanup = release(previous, failure);
                for (var entries : history) for (var entry : entries) cleanup = release(entry, cleanup);
                if (failure == null) rethrow(cleanup);
            }
        }

        private void publishHistories(Frame frame, List<DeviceBuffer> arguments, List<List<DeviceBuffer>> history) {
            int count = history.getFirst().size();
            var elements = count == 0 ? emptyElements(frame.bindings, arguments)
                    : history.subList(0, histories).stream().map(entries -> entries.getFirst().descriptor()).toList();
            var signature = new HistorySignature(count, elements);
            var items = new ArrayList<DeviceBuffer>(Math.multiplyExact(histories, count));
            for (int i = 0; i < histories; i++) items.addAll(history.get(i));
            try (var result = stacks.use(signature, function -> function.execute(items))) {
                frame.publish(outputs().subList(loop.carryCount(), loop.carryCount() + histories), result.outputs());
            }
        }

        private void publishPacked(Frame frame, int first, List<DeviceBuffer> rows, DataType type) {
            var laneOffsets = new long[Math.addExact(rows.size(), 1)];
            var dimensionOffsets = new long[laneOffsets.length];
            long bytes = 0;
            for (int i = 0; i < rows.size(); i++) {
                var row = rows.get(i);
                var shape = row.descriptor().shape();
                laneOffsets[i + 1] = Math.addExact(laneOffsets[i], shape.elementCount());
                dimensionOffsets[i + 1] = Math.addExact(dimensionOffsets[i], shape.rank());
                bytes = Math.addExact(bytes, row.byteSize());
            }
            var dimensions = new long[Math.toIntExact(dimensionOffsets[rows.size()])];
            try (var arena = Arena.ofConfined()) {
                var lanes = arena.allocate(bytes, Long.BYTES);
                long offset = 0;
                int dimension = 0;
                for (var row : rows) {
                    long width = row.byteSize();
                    if (width != 0) {
                        row.copyTo(lanes.asSlice(offset, width));
                        offset += width;
                    }
                    var shape = row.descriptor().shape();
                    for (int axis = 0; axis < shape.rank(); axis++)
                        dimensions[dimension++] = shape.dimension(axis).staticSize().orElseThrow();
                }
                var values = new TensorDescriptor(type, Shape.of(laneOffsets[rows.size()]));
                try (var flat = runtime.upload(values, lanes);
                     var positions = uploadVector(laneOffsets);
                     var extents = uploadVector(dimensions);
                     var shapePositions = uploadVector(dimensionOffsets)) {
                    frame.publish(outputs().subList(first, first + RuntimeRandomResiduals.PACKED_WIDTH),
                            List.of(flat, positions, extents, shapePositions));
                }
            }
        }

        private DeviceBuffer uploadVector(long[] values) {
            return runtime.upload(new TensorDescriptor(DataType.INT64, Shape.of(values.length)), MemorySegment.ofArray(values));
        }

        private List<TensorDescriptor> emptyElements(ShapeBindings parent, List<DeviceBuffer> initial) {
            var bodyGraph = body.region.graph();
            var emissionIds = body.region.results().subList(1 + loop.carryCount(), body.region.results().size());
            var declared = new ArrayList<TensorDescriptor>(histories);
            for (int h = 0; h < histories; h++) {
                var history = graph.value(outputs().get(loop.carryCount() + h)).descriptor();
                var emission = emissionIds.get(h);
                if (history.shape().isRanked()) {
                    var tail = history.withShape(Shape.ofDimensions(history.shape().dimensions().stream()
                            .skip(1).toArray(Dimension[]::new)));
                    if (tail.shape().isFullyStatic()) {
                        declared.add(tail);
                        continue;
                    }
                }
                int formal = bodyGraph.inputs().indexOf(emission);
                declared.add(formal == 0 ? INDEX : formal > 0 ? initial.get(formal).descriptor()
                        : bodyGraph.value(emission).descriptor());
            }
            if (declared.stream().allMatch(value -> value.shape().isFullyStatic())) return List.copyOf(declared);
            var actual = new ArrayList<TensorDescriptor>(initial.size());
            actual.add(INDEX);
            for (int i = 1; i < initial.size(); i++) actual.add(initial.get(i).descriptor());
            var bindings = ShapeBindings.infer(descriptors(bodyGraph, bodyGraph.inputs()), actual, parent);
            try {
                // An input-only graph resolves just the declared shape expressions; the body is never executed.
                var shapes = new GraphBuilder();
                var ports = declared.stream().map(shapes::input).toList();
                var resolved = GraphSpecializer.specialize(shapes.capture(ports), bindings).graph();
                return descriptors(resolved, resolved.outputs());
            } catch (IllegalArgumentException unresolved) {
                try {
                    // Resolve the shape dependencies without requiring unrelated body computations.
                    return inferEmissions(bodyGraph, emissionIds, bindings);
                } catch (IllegalArgumentException failure) {
                    failure.addSuppressed(unresolved);
                    throw new IllegalArgumentException("Cannot infer the element shape of a zero-iteration loop history", failure);
                }
            }
        }

        private List<TensorDescriptor> inferEmissions(Graph source, List<ValueId> emissions, ShapeBindings bindings) {
            var roots = new LinkedHashSet<>(emissions);
            var formals = new LinkedHashSet<>(source.inputs());
            var selected = new ArrayList<GraphNode>();
            for (var node : source.nodes().reversed()) {
                if (node.outputs().stream().noneMatch(roots::contains)) continue;
                if (isControl(node.operation())) {
                    for (var id : node.outputs()) if (roots.contains(id)) formals.add(id);
                } else {
                    selected.add(node);
                    roots.addAll(node.inputs());
                }
            }
            var physical = List.copyOf(new LinkedHashSet<>(emissions));
            var shapeGraph = rebase(source, selected.reversed(), formals, physical, null).captured();
            var resolved = GraphSpecializer.specialize(shapeGraph, bindings).graph();
            var descriptors = new HashMap<ValueId, TensorDescriptor>();
            for (int i = 0; i < physical.size(); i++) {
                descriptors.put(physical.get(i), resolved.value(resolved.outputs().get(i)).descriptor());
            }
            return emissions.stream().map(descriptors::get).toList();
        }

        @Override public void close() { rethrow(release(stacks, release(body, null))); }
    }

    private static CapturedGraph stackGraph(HistorySignature signature) {
        var builder = new GraphBuilder();
        var outputs = new ArrayList<ValueId>(signature.elements().size());
        for (var element : signature.elements()) {
            int length = signature.length();
            if (length == 0) {
                var empty = prepend(0, element);
                var carrier = empty.hasLogicalFormat() ? new TensorDescriptor(empty.dataType(), empty.shape()) : empty;
                var constant = builder.primitive(new Operation.Full(empty.shape(), ScalarValue.zero(empty.dataType())), List.of(), carrier);
                var encoded = empty.encodedDataType().orElse(null);
                var narrow = empty.narrowInteger().orElse(null);
                outputs.add(encoded != null ? builder.primitive(new IndexOperation.EncodedCast(null, encoded, null,
                        true, IndexOperation.CastRounding.NEAREST), List.of(constant), empty)
                        : narrow != null ? builder.primitive(new IndexOperation.NarrowIntegerCast(narrow), List.of(constant), empty)
                        : constant);
                continue;
            }
            var row = prepend(1, element);
            var rows = new ArrayList<ValueId>(length);
            for (int i = 0; i < length; i++) {
                var item = builder.input(element);
                rows.add(builder.primitive(new Operation.Reshape(row.shape()), List.of(item), row));
            }
            outputs.add(length == 1 ? rows.getFirst()
                    : builder.primitive(new IndexOperation.Concat(0), rows, prepend(length, element)));
        }
        return builder.capture(outputs);
    }

    private static TensorDescriptor prepend(long size, TensorDescriptor element) {
        var dimensions = new Dimension[element.shape().rank() + 1];
        dimensions[0] = new StaticDimension(size);
        for (int i = 1; i < dimensions.length; i++) dimensions[i] = element.shape().dimension(i - 1);
        return element.withShape(Shape.ofDimensions(dimensions));
    }

    private static boolean condition(DeviceBuffer buffer) {
        requireKind(CONDITION, buffer.descriptor(), "Control condition");
        return buffer.toHost()[0] != 0;
    }

    private static boolean condition(DeviceBuffer buffer, MemorySegment bytes) {
        requireKind(CONDITION, buffer.descriptor(), "Control condition");
        buffer.copyTo(bytes);
        return bytes.get(JAVA_BYTE, 0) != 0;
    }

    private static long iterationLimit(DeviceBuffer buffer, MemorySegment bytes) {
        requireKind(INDEX, buffer.descriptor(), "Loop trip count");
        buffer.copyTo(bytes);
        return bytes.get(JAVA_LONG_UNALIGNED, 0);
    }

    private Variants<StageSignature, PolymorphicFunction> sliceVariants(Slice slice) {
        return new Variants<>(key -> new PolymorphicFunction(runtime, slice.bind(key), key.bindings(), trace, maximum),
                PolymorphicFunction::specializationCount);
    }

    private Variants<ShapeBindings, PolymorphicFunction> functionVariants(CapturedGraph captured) {
        return new Variants<>(bindings -> new PolymorphicFunction(runtime, captured, bindings, trace, maximum),
                PolymorphicFunction::specializationCount);
    }

    /** Bounded outer keys around each stage's descriptor and runtime-shape-value cache. */
    private final class Variants<K, T extends AutoCloseable> implements AutoCloseable {
        private final LinkedHashMap<K, T> contexts = new LinkedHashMap<>(8, .75f, true);
        private final Function<K, T> factory;
        private final ToIntFunction<T> count;

        Variants(Function<K, T> factory, ToIntFunction<T> count) {
            this.factory = factory;
            this.count = count;
        }

        <R extends AutoCloseable> R use(K key, Function<T, R> execute) {
            var selected = contexts.computeIfAbsent(key, factory);
            R result = null;
            try {
                result = execute.apply(selected);
                var cleanup = trim(null);
                rethrow(cleanup);
                return result;
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(result, failure);
                if (count.applyAsInt(selected) == 0) release(contexts.remove(key), failure);
                trim(failure);
                throw failure;
            }
        }

        private Throwable trim(Throwable failure) {
            if (contexts.size() < 2) return failure;
            int entries = count();
            while (contexts.size() > maximum || entries > maximum && contexts.size() > 1) {
                var stale = contexts.pollFirstEntry().getValue();
                entries -= count.applyAsInt(stale);
                failure = release(stale, failure);
            }
            return failure;
        }

        int count() {
            int total = 0;
            for (var context : contexts.values()) total += count.applyAsInt(context);
            return total;
        }

        @Override public void close() {
            Throwable failure = null;
            for (var context : contexts.values()) failure = release(context, failure);
            contexts.clear();
            rethrow(failure);
        }
    }

    private static Throwable release(AutoCloseable resource, Throwable failure) {
        if (resource == null) return failure;
        if (failure != null) {
            Execution.closeOnFailure(resource, failure);
            return failure;
        }
        try {
            resource.close();
            return null;
        } catch (Throwable cleanup) {
            return cleanup;
        }
    }

    private static void rethrow(Throwable failure) {
        if (failure instanceof Error error) throw error;
        if (failure instanceof RuntimeException exception) throw exception;
        if (failure != null) throw new IllegalStateException(failure);
    }
}
