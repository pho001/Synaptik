package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.StoredInput;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueConstant;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/** Lexical host orchestration of typed values; tensor kernels retain ordinary runtime executables. */
final class StructuredExecution implements AutoCloseable {
    private final DeviceRuntime runtime;
    private final StructuredGraph graph;
    private final TraceContext trace;
    private final int maximum;
    private final Map<Kernel, KernelPlan> kernels = new IdentityHashMap<>();
    private final Map<String, String> defaultSources = new HashMap<>();
    private final Map<String, ValueType> overrideTypes = new HashMap<>();

    StructuredExecution(DeviceRuntime runtime, StructuredGraph graph, TraceContext trace, int maximum) {
        this.runtime = runtime;
        this.graph = graph;
        this.trace = trace;
        this.maximum = maximum;
        register(graph.root());
        var types = new HashMap<String, ValueType>();
        for (var step : graph.root().steps()) {
            if (step instanceof StructuredGraph.Annotated annotation) step = annotation.operation();
            if (step instanceof Builtin input && input.kind() == StructuredGraph.Kind.DEFAULT_INPUT) {
                var output = input.outputs().getFirst();
                String source = input.inputs().getFirst();
                var type = inputType(output, types.get(source));
                defaultSources.put(source, output.name());
                overrideTypes.put(output.name(), type);
            } else if (step instanceof StoredInput input && input.position() >= 0) {
                overrideTypes.put(input.output().name(), inputType(input.output(), input.storageType()));
            }
            for (var port : step.outputs()) types.put(port.name(), port.type());
        }
    }

    private static ValueType inputType(Port output, ValueType storageType) {
        if (!(output.type() instanceof ValueType.SparseTensor)) {
            if (storageType instanceof ValueType.Sparse numeric) return new ValueType.Tensor(numeric.descriptor());
            if (storageType instanceof ValueType.SparseSpecial special) return special.tensor();
        }
        return storageType;
    }

    private void register(Block block) {
        for (var declared : block.steps()) {
            var step = declared instanceof StructuredGraph.Annotated annotation ? annotation.operation() : declared;
            switch (step) {
                case Kernel kernel when executable(kernel) -> kernels.computeIfAbsent(kernel, KernelPlan::new);
                case Kernel ignored -> { } // Export-only provenance has no executable results.
                case If choose -> {
                    register(choose.whenTrue());
                    register(choose.whenFalse());
                }
                case Loop loop -> register(loop.body());
                case Scan scan -> register(scan.body());
                case SequenceMap map -> register(map.body());
                case Builtin ignored -> { }
                case StoredInput ignored -> { }
                case ValueConstant ignored -> { }
                case ValueOperation ignored -> { }
                case StructuredGraph.Annotated ignored -> throw new AssertionError("Nested instruction annotations");
            }
        }
    }

    private static boolean executable(Kernel kernel) {
        return kernel.outputs().size() == kernel.graph().forwardOutputCount();
    }

    Result run(List<? extends Value> arguments, Map<String, ? extends Value> overrides, DeviceState state,
               Function<String, Value> storedValues) {
        Map<String, Value> replacements = Map.of();
        if (!overrides.isEmpty()) {
            replacements = HashMap.newHashMap(overrides.size());
            for (var entry : overrides.entrySet()) {
                var name = entry.getKey();
                var expected = overrideTypes.get(name);
                if (expected == null) throw new IllegalArgumentException("Inference input is not overridable: " + name);
                var value = entry.getValue();
                if (value == null || !expected.equals(value.type()))
                    throw new IllegalArgumentException("Inference override type or shape mismatch: " + name);
                if (replacements.putIfAbsent(name, value) != null)
                    throw new IllegalArgumentException("Duplicate inference override: " + name);
            }
        }
        Result result = null;
        try (var run = new Run(state, replacements, storedValues)) {
            var outputs = List.copyOf(evaluate(graph.root(), null, arguments, run));
            result = run.finish(outputs);
            return result;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    private List<Value> evaluate(Block block, Frame outer, List<? extends Value> arguments, Run run) {
        if (arguments.size() != block.inputs().size()) throw new IllegalArgumentException("Inference or region input count mismatch");
        var frame = new Frame(outer);
        for (int i = 0; i < arguments.size(); i++) frame.put(block.inputs().get(i), arguments.get(i));
        for (var declared : block.steps()) {
            var step = declared instanceof StructuredGraph.Annotated annotation ? annotation.operation() : declared;
            if (step instanceof Builtin builtin) {
                frame.put(builtin.outputs().getFirst(), builtin(builtin, frame, run));
                continue;
            }
            if (step instanceof ValueConstant literal) {
                if (outer == null && !run.overrides.isEmpty()
                        && run.overrides.containsKey(defaultSources.get(literal.output().name()))) continue;
                frame.put(literal.output(), run.constant(literal));
                continue;
            }
            if (step instanceof StoredInput input) {
                frame.put(input.output(), run.stored(input));
                continue;
            }
            if (step instanceof Kernel kernel && !executable(kernel)) continue;
            List<? extends Value> result = switch (step) {
                case Kernel kernel -> kernels.get(kernel).execute(frame, run);
                case If choose -> {
                    boolean test = StructuredTensors.condition(frame.get(choose.condition()), "If condition");
                    yield evaluate(test ? choose.whenTrue() : choose.whenFalse(), frame, List.of(), run);
                }
                case Loop loop -> loop(loop, frame, run);
                case Scan scan -> StructuredScan.run(scan, frame.getAll(scan.inputs()), scan.lengths().map(frame::get).orElse(null),
                        bodyInputs -> evaluate(scan.body(), frame, bodyInputs, run), frame::find);
                case SequenceMap map -> sequenceMap(map, frame, run);
                case ValueOperation operation -> valueOperation(operation, frame);
                case StoredInput ignored -> throw new AssertionError("Stored input already handled");
                case ValueConstant ignored -> throw new AssertionError("Literal already handled");
                case Builtin ignored -> throw new AssertionError("Builtin already handled");
                case StructuredGraph.Annotated ignored -> throw new AssertionError("Nested instruction annotations");
            };
            if (result.size() != step.outputs().size()) throw new IllegalStateException("Structured operation result arity differs");
            for (int i = 0; i < result.size(); i++) frame.put(step.outputs().get(i), result.get(i));
        }
        var results = new ArrayList<Value>(block.outputs().size());
        for (var port : block.outputs()) results.add(align(port.type(), frame.get(port.name()), port.name()));
        return results;
    }

    private static List<? extends Value> valueOperation(ValueOperation step, Frame frame) {
        var inputs = frame.getAll(step.inputs());
        return switch (step.kind()) {
            case TEXT_CONCAT, TEXT_SPLIT, TEXT_REGEX_FULL_MATCH, TEXT_EQUAL, TEXT_NORMALIZER,
                 ML_ZIP_MAP, ML_DICT_VECTORIZER, ML_CAST_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER, ML_TEXT_ONE_HOT_ENCODER,
                 MAP_PACK, MAP_PROJECTION_INDICES, MAP_UNPACK_GRADIENT ->
                    StructuredText.execute(step, inputs);
            case SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT ->
                    StructuredSequenceAdjoints.execute(step, sequence(inputs.getFirst(), step.kind().name()), inputs);
            case VALUE_SLICE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE,
                 VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> NativeIndexing.execute(step, inputs);
            case VALUE_CAST, VALUE_CAST_LIKE, VALUE_BITCAST, ML_TEXT_FEATURE_EXTRACTOR, TEXT_TF_IDF ->
                    NativeConversions.execute(step, inputs);
            case VALUE_SPLIT, VALUE_PAD, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_TRILU, VALUE_ONE_HOT ->
                    NativeUpdates.execute(step, inputs);
            case VALUE_UNIQUE -> NativeUnique.execute(step, inputs);
            case VALUE_RESIZE -> NativeResize.execute(step, inputs);
            case VALUE_GRID_SAMPLE -> NativeGridSample.execute(step, inputs);
            case IMAGE_DECODE -> List.of(StructuredImage.decode(step.text().getFirst(), inputs.getFirst()));
            default -> StructuredNumericalValues.execute(step, inputs);
        };
    }

    private static Value builtin(Builtin step, Frame frame, Run run) {
        var inputs = step.inputs();
        var output = step.outputs().getFirst();
        return switch (step.kind()) {
            case IDENTITY -> frame.get(inputs.getFirst());
            case DEFAULT_INPUT, STATE_VALUE -> {
                var override = step.kind() == StructuredGraph.Kind.DEFAULT_INPUT ? run.overrides.get(output.name()) : null;
                if (override != null) yield override;
                yield view(output, frame.get(inputs.getFirst()));
            }
            case SEQUENCE_EMPTY -> SequenceValue.of(sequenceType(output).element(), List.of());
            case SEQUENCE_CONSTRUCT -> SequenceValue.of(sequenceType(output).element(), frame.getAll(inputs));
            case SEQUENCE_INSERT -> {
                var source = sequence(frame.get(inputs.getFirst()), "SequenceInsert");
                int index = position(inputs, 2, frame, source.size(), true, "SequenceInsert");
                yield source.insert(sequenceType(output), index, frame.get(inputs.get(1)));
            }
            case SEQUENCE_ERASE -> {
                var source = sequence(frame.get(inputs.getFirst()), "SequenceErase");
                int index = position(inputs, 1, frame, source.size(), false, "SequenceErase");
                yield source.erase(sequenceType(output), index);
            }
            case SEQUENCE_AT -> {
                var source = sequence(frame.get(inputs.getFirst()), "SequenceAt");
                yield source.get(position(inputs, 1, frame, source.size(), false, "SequenceAt"));
            }
            case SEQUENCE_LENGTH -> StructuredTensors.index(sequence(frame.get(inputs.getFirst()), "SequenceLength").size());
            case OPTIONAL -> {
                var element = ((ValueType.OptionalValue) output.type()).element();
                yield inputs.isEmpty() ? OptionalValue.empty(element)
                        : OptionalValue.of(element, align(element, frame.get(inputs.getFirst()), output.name()));
            }
            case OPTIONAL_HAS_ELEMENT -> StructuredTensors.bool(!inputs.isEmpty()
                    && (!(frame.get(inputs.getFirst()) instanceof OptionalValue optional) || optional.value().isPresent()));
            case OPTIONAL_GET_ELEMENT -> unwrap(frame.get(inputs.getFirst()), "OptionalGetElement");
            case CONCAT_FROM_SEQUENCE -> {
                var source = sequence(frame.get(inputs.getFirst()), "ConcatFromSequence");
                yield source.type().element() instanceof ValueType.Tensor
                        ? StructuredTensors.concatenate(source, step.axis(), step.flag())
                        : StructuredNumericalValues.concat(source, step.axis(), step.flag());
            }
            case SPLIT_TO_SEQUENCE -> {
                var source = frame.get(inputs.getFirst());
                var split = inputs.size() == 1 ? null : StructuredTensors.tensor(frame.get(inputs.get(1)), "SplitToSequence");
                var element = sequenceType(output).element();
                yield source instanceof HostValue dense ? StructuredTensors.split(dense, split, step.axis(), step.flag(), element)
                        : StructuredNumericalValues.split(source, split, step.axis(), step.flag(), element);
            }
        };
    }

    private static Value view(Port port, Value value) {
        return value instanceof SparseTensorValue sparse && !(port.type() instanceof ValueType.SparseTensor)
                ? sparse.toDenseValue() : value;
    }

    private List<Value> loop(Loop loop, Frame frame, Run run) {
        long limit = loop.tripCount().isPresent()
                ? StructuredTensors.integer(frame.get(loop.tripCount().get()), "Loop trip count") : Long.MAX_VALUE;
        boolean conditional = loop.condition().isPresent();
        var arguments = new Value[loop.initial().size() + 2];
        arguments[0] = StructuredTensors.index(0);
        arguments[1] = conditional ? frame.get(loop.condition().get()) : StructuredTensors.bool(true);
        for (int i = 0; i < loop.initial().size(); i++) arguments[i + 2] = frame.get(loop.initial().get(i));
        var actual = Arrays.asList(arguments);
        int carried = loop.initial().size();
        var scans = StructuredExecution.<Value>columns(loop.outputs().size() - carried, 0);
        boolean keepGoing = StructuredTensors.condition(arguments[1], "Loop initial condition");
        for (long i = 0; i < limit && (!conditional || keepGoing); i++) {
            if (i != 0) arguments[0] = StructuredTensors.index(i);
            var result = evaluate(loop.body(), frame, actual, run);
            arguments[1] = result.getFirst();
            keepGoing = StructuredTensors.condition(arguments[1], "Loop body condition");
            for (int c = 0; c < carried; c++) arguments[c + 2] = result.get(c + 1);
            for (int s = 0; s < scans.size(); s++) {
                var scan = scans.get(s);
                var emission = result.get(carried + 1 + s);
                if (!scan.isEmpty() && !scan.getFirst().type().equals(emission.type())) {
                    throw new IllegalArgumentException("Loop scan changes its element type or shape across iterations");
                }
                scan.add(emission);
            }
        }
        var result = new ArrayList<Value>(loop.outputs().size());
        for (int c = 0; c < carried; c++) {
            var port = loop.outputs().get(c);
            var value = arguments[c + 2];
            result.add(port.type() instanceof ValueType.OptionalValue ? value : unwrap(value, "Loop output " + port.name()));
        }
        for (int s = 0; s < scans.size(); s++) {
            var scan = scans.get(s);
            result.add(scan.isEmpty() ? emptyScan(loop, carried + s, frame, actual)
                    : scan.getFirst() instanceof HostValue ? HostValue.stackTensors(scan)
                    : StructuredNumericalValues.concat(scan, 0, true));
        }
        return result;
    }

    private Value emptyScan(Loop loop, int index, Frame outer, List<Value> arguments) {
        var output = loop.outputs().get(index).type();
        var shape = tensorShape(output);
        if (shape.isRanked() && shape.rank() > 0 && shape.dimensions().subList(1, shape.rank()).stream()
                .allMatch(StaticDimension.class::isInstance)) return emptyWithLeadingAxis(output, shape, false);

        var body = loop.body();
        var emission = body.outputs().get(index + 1);
        var element = emission.type();
        var elementShape = tensorShape(element);
        if (elementShape.isFullyStatic()) return emptyWithLeadingAxis(output, elementShape, true);
        for (int i = 0; i < body.inputs().size(); i++) {
            if (body.inputs().get(i).name().equals(emission.name())) {
                return emptyWithLeadingAxis(output, tensorShape(arguments.get(i).type()), true);
            }
        }
        if (body.steps().stream().noneMatch(step -> step.outputs().stream().anyMatch(p -> p.name().equals(emission.name())))) {
            var captured = outer.find(emission.name());
            if (captured != null) return emptyWithLeadingAxis(output, tensorShape(captured.type()), true);
        }
        if (!(output instanceof ValueType.Tensor numeric) || !(element instanceof ValueType.Tensor emitted)) {
            throw new IllegalArgumentException("Cannot infer the element shape of zero-iteration Loop scan " + emission.name());
        }
        try {
            var declarations = new ArrayList<TensorDescriptor>();
            var concrete = new ArrayList<TensorDescriptor>();
            for (int i = 0; i < body.inputs().size(); i++) {
                if (body.inputs().get(i).type() instanceof ValueType.Tensor tensor && arguments.get(i) instanceof HostValue value) {
                    declarations.add(tensor.descriptor());
                    concrete.add(value.descriptor());
                }
            }
            var bindings = ShapeBindings.infer(declarations, concrete, ShapeBindings.empty());
            var unknown = shape.isRanked() && shape.rank() > 0
                    ? numeric.descriptor().withShape(Shape.ofDimensions(shape.dimensions().subList(1, shape.rank()).toArray(Dimension[]::new)))
                    : emitted.descriptor();
            // Resolve declarations only; never run the body to find an empty scan's shape.
            var captured = GraphCapture.capture(CaptureRequest.forward(List.of(Tensor.input(unknown))));
            var resolved = GraphSpecializer.specialize(captured, bindings);
            var descriptor = resolved.graph().value(resolved.forwardOutputs().getFirst()).descriptor();
            return emptyWithLeadingAxis(output, descriptor.shape(), true);
        } catch (IllegalArgumentException | IllegalStateException failure) {
            throw new IllegalArgumentException("Cannot infer the element shape of zero-iteration Loop scan " + emission.name(), failure);
        }
    }

    private static Shape tensorShape(ValueType type) {
        return switch (type) {
            case ValueType.Tensor value -> value.descriptor().shape();
            case ValueType.Text text -> text.shape();
            case ValueType.Complex complex -> complex.shape();
            default -> throw new IllegalArgumentException("Expected a dense scan tensor, got " + type);
        };
    }

    private static Value emptyWithLeadingAxis(ValueType output, Shape shape, boolean prepend) {
        var axes = new Dimension[shape.rank() + (prepend ? 1 : 0)];
        axes[0] = new StaticDimension(0);
        for (int i = 1; i < axes.length; i++) axes[i] = shape.dimension(prepend ? i - 1 : i);
        var target = Shape.ofDimensions(axes);
        return switch (output) {
            case ValueType.Tensor tensor -> HostValue.adoptCanonical(tensor.descriptor().withShape(target), new byte[0]);
            case ValueType.Text ignored -> StringTensorValue.adoptCanonical(target, new String[0]);
            case ValueType.Complex complex -> ComplexTensorValue.of(complex.precision(), target,
                    HostValue.adoptCanonical(ComplexTensorValue.storage(complex.precision(), 0), new byte[0]));
            default -> throw new AssertionError("Invalid Loop scan tensor type");
        };
    }

    private List<Value> sequenceMap(SequenceMap map, Frame frame, Run run) {
        var arguments = frame.getAll(map.inputs());
        int count = sequence(arguments.getFirst(), "SequenceMap").size();
        var cursors = new ArrayList<Iterator<Value>>(arguments.size());
        for (var argument : arguments) {
            if (argument instanceof SequenceValue sequence) {
                if (sequence.size() != count) throw new IllegalArgumentException("SequenceMap input sequences must have equal lengths");
                cursors.add(sequence.elements().iterator());
            } else cursors.add(null);
        }
        var columns = StructuredExecution.<Value>columns(map.outputs().size(), count);
        for (int i = 0; i < count; i++) {
            for (int a = 0; a < cursors.size(); a++) {
                var cursor = cursors.get(a);
                if (cursor != null) arguments.set(a, cursor.next());
            }
            var result = evaluate(map.body(), frame, arguments, run);
            for (int c = 0; c < result.size(); c++) columns.get(c).add(result.get(c));
        }
        var result = new ArrayList<Value>(columns.size());
        for (int c = 0; c < columns.size(); c++) {
            result.add(SequenceValue.of(sequenceType(map.outputs().get(c)).element(), columns.get(c)));
        }
        return result;
    }

    private static <T> ArrayList<ArrayList<T>> columns(int count, int capacity) {
        var result = new ArrayList<ArrayList<T>>(count);
        for (int i = 0; i < count; i++) result.add(new ArrayList<>(capacity));
        return result;
    }

    private static int position(List<String> inputs, int index, Frame frame, int size, boolean insert, String operation) {
        long position = inputs.size() == index ? size - (insert ? 0 : 1)
                : StructuredTensors.position(frame.get(inputs.get(index)), operation + " position");
        if (position < 0 && inputs.size() != index) position += size;
        if (position < 0 || position > size || !insert && position == size) {
            throw new IllegalArgumentException(operation + " position is out of bounds for sequence length " + size);
        }
        return (int) position;
    }

    private static ValueType.Sequence sequenceType(Port port) { return (ValueType.Sequence) port.type(); }

    private static SequenceValue sequence(Value value, String operation) {
        if (value instanceof SequenceValue sequence) return sequence;
        throw new IllegalArgumentException(operation + " requires a sequence, got " + value.type());
    }

    private static Value unwrap(Value value, String operation) {
        return value instanceof OptionalValue optional
                ? optional.value().orElseThrow(() -> new IllegalArgumentException(operation + " requires a present optional value"))
                : value;
    }

    private static Value align(ValueType expected, Value value, String name) {
        if (value == null) throw new IllegalArgumentException("Missing inference value: " + name);
        var actual = value.type();
        if (ValueShapes.covers(expected, actual)) return value;
        if (expected instanceof ValueType.Sequence sequence && value instanceof SequenceValue values) {
            return values.withType(sequence);
        }
        if (expected instanceof ValueType.Associative && value instanceof MapValue)
            return ValueShapes.require(expected, value, name);
        if (expected instanceof ValueType.OptionalValue optional) {
            if (!(value instanceof OptionalValue other)) {
                return OptionalValue.of(optional.element(), align(optional.element(), value, name));
            }
            if (other.value().isPresent()) {
                return OptionalValue.of(optional.element(), align(optional.element(), other.value().get(), name));
            }
            if (expected.accepts(actual)) return OptionalValue.empty(optional.element());
        }
        throw new IllegalArgumentException("Inference value " + name + " has type " + actual + "; expected " + expected);
    }

    private static final class Frame {
        private final Frame outer;
        private final Map<String, Value> local = new HashMap<>();

        Frame(Frame outer) { this.outer = outer; }

        void put(Port port, Value value) { local.put(port.name(), align(port.type(), value, port.name())); }

        Value find(String name) {
            for (Frame frame = this; frame != null; frame = frame.outer) {
                var value = frame.local.get(name);
                if (value != null) return value;
            }
            return null;
        }

        Value get(String name) {
            var value = find(name);
            if (value == null) throw new IllegalArgumentException("Unbound inference value: " + name);
            return value;
        }

        ArrayList<Value> getAll(List<String> names) {
            var result = new ArrayList<Value>(names.size());
            for (String name : names) result.add(get(name));
            return result;
        }
    }

    private final class KernelPlan {
        private final Kernel kernel;
        private final boolean identityStateNames;
        private final boolean directState;
        private final boolean usesRng;
        private final Map<String, String> rngWrites;
        private StatefulSpecializations variants;

        KernelPlan(Kernel kernel) {
            this.kernel = kernel;
            var entries = kernel.graph().schema().entries();
            var writes = new HashMap<String, String>();
            for (int i = 0; i < entries.size(); i++) {
                if (kernel.graph().bindings().get(i).updateIndex().isEmpty()) continue;
                var entry = entries.get(i);
                if (entry.role() != StateRole.RNG) {
                    throw new IllegalArgumentException("Structured tensor kernels may only update private RNG state");
                }
                writes.put(entry.name(), kernel.stateNames().get(entry.name()));
            }
            rngWrites = Map.copyOf(writes);
            usesRng = entries.stream().anyMatch(entry -> entry.role() == StateRole.RNG);
            var local = kernel.graph().schema();
            identityStateNames = local.entries().stream().allMatch(entry -> {
                String global = kernel.stateNames().get(entry.name());
                return entry.name().equals(global) && entry.equals(graph.schema().entry(global));
            });
            directState = identityStateNames && local.equals(graph.schema());
        }

        List<HostValue> execute(Frame frame, Run run) {
            if (variants == null) {
                variants = new StatefulSpecializations(runtime, kernel.graph(), new ShapeBindings(kernel.dimensions()), trace, maximum);
            }
            List<HostValue> shapeArguments = null;
            StatefulFunction selected = null;
            if (variants.requiresShapeValues() && !variants.needsComputedShapeValues()) {
                shapeArguments = kernel.inputs().stream().map(name -> argument(frame, name)).toList();
                selected = variants.selectHost(shapeArguments);
            }
            // A cached projection contains the entry-state leases, not any staged successors.
            try (var projection = usesRng && run.hasUpdates() ? project(run) : null) {
                var current = projection == null ? run.state(this) : projection;
                return execute(frame, run, current, shapeArguments, selected);
            }
        }

        private List<HostValue> execute(Frame frame, Run run, DeviceState current,
                                        List<HostValue> shapeArguments, StatefulFunction selected) {
            var arguments = new ArrayList<DeviceBuffer>(kernel.inputs().size());
            Throwable primary = null;
            try {
                if (shapeArguments == null) {
                    for (String name : kernel.inputs()) arguments.add(upload(argument(frame, name), current));
                } else {
                    for (var value : shapeArguments) arguments.add(upload(value, current));
                }
                try (var result = selected == null ? variants.execute(arguments, current) : selected.execute(current, arguments)) {
                    if (result.outputs().isEmpty()) {
                        if (!rngWrites.isEmpty()) run.stage(result, rngWrites);
                        return List.of();
                    }
                    var values = new ArrayList<HostValue>(result.outputs().size());
                    for (var output : result.outputs()) values.add(HostValue.adopt(output.descriptor(), output.toHost()));
                    if (!rngWrites.isEmpty()) run.stage(result, rngWrites);
                    return values;
                }
            } catch (RuntimeException | Error failure) {
                primary = failure;
                throw failure;
            } finally {
                Execution.closeInputs(arguments, primary);
            }
        }

        private HostValue argument(Frame frame, String name) {
            return StructuredTensors.tensor(frame.get(name), "Structured tensor kernel");
        }

        private DeviceBuffer upload(HostValue value, DeviceState current) {
            return runtime.upload(current.device(), value.descriptor(), value.data());
        }

        DeviceState project(Run run) {
            StateSchema local = kernel.graph().schema();
            if (identityStateNames && (!usesRng || !run.hasUpdates())) return run.current.project(local);
            var values = new HashMap<String, DeviceBuffer>(local.entries().size());
            var leases = new ArrayList<DeviceBuffer>(local.entries().size());
            DeviceState retained = null;
            Throwable primary = null;
            try {
                for (var entry : local.entries()) {
                    var lease = run.retain(kernel.stateNames().get(entry.name()));
                    leases.add(lease);
                    values.put(entry.name(), lease);
                }
                retained = runtime.retainState(run.current.device(), local, values);
                return retained;
            } catch (RuntimeException | Error failure) {
                primary = failure;
                throw failure;
            } finally {
                try { Execution.closeInputs(leases, primary); }
                catch (RuntimeException | Error failure) {
                    Execution.closeOnFailure(retained, failure);
                    throw failure;
                }
            }
        }
    }

    /** Owns only changed RNG leases; materialize a full device version at most once per call. */
    record Result(List<Value> outputs, Map<String, DeviceBuffer> rngUpdates) implements AutoCloseable {
        DeviceState next(DeviceState current) {
            return rngUpdates.isEmpty() ? null : current.withValues(rngUpdates);
        }

        @Override public void close() { rethrow(releaseUpdates(rngUpdates, null)); }
    }

    private static final class Run implements AutoCloseable {
        private final DeviceState current;
        private final Map<String, ? extends Value> overrides;
        private final Function<String, Value> storedValues;
        private Map<KernelPlan, DeviceState> projections;
        private Map<ValueConstant, Value> constants;
        private Map<String, DeviceBuffer> rngUpdates;

        Run(DeviceState current, Map<String, ? extends Value> overrides, Function<String, Value> storedValues) {
            this.current = current;
            this.overrides = overrides;
            this.storedValues = storedValues;
        }

        DeviceState state(KernelPlan plan) {
            if (plan.directState && current.schema().equals(plan.kernel.graph().schema())) return current;
            if (projections == null) projections = new IdentityHashMap<>();
            return projections.computeIfAbsent(plan, kernel -> kernel.project(this));
        }

        boolean hasUpdates() { return rngUpdates != null; }

        DeviceBuffer retain(String name) {
            var staged = rngUpdates == null ? null : rngUpdates.get(name);
            return staged == null ? current.retain(name) : staged.retain();
        }

        void stage(StatefulResult result, Map<String, String> writes) {
            if (rngUpdates == null) rngUpdates = new HashMap<>();
            var next = result.nextState();
            for (var write : writes.entrySet()) {
                var previous = rngUpdates.put(write.getValue(), next.retain(write.getKey()));
                if (previous != null) previous.close();
            }
        }

        Result finish(List<Value> outputs) {
            var result = new Result(outputs, rngUpdates == null ? Map.of() : rngUpdates);
            rngUpdates = null;
            return result;
        }

        Value stored(StoredInput input) {
            var override = input.position() < 0 ? null : overrides.get(input.output().name());
            if (override != null) return override;
            var value = storedValues.apply(input.stateName());
            if (value == null || !input.storageType().equals(value.type())) {
                throw new IllegalArgumentException("Missing or incompatible stored input: " + input.stateName());
            }
            return view(input.output(), value);
        }

        Value constant(ValueConstant literal) {
            if (constants == null) constants = new IdentityHashMap<>();
            return constants.computeIfAbsent(literal, this::readConstant);
        }

        private Value readConstant(ValueConstant literal) {
            var names = literal.stateNames();
            return switch (literal.output().type()) {
                case ValueType.Tensor ignored -> buffer(names.getFirst());
                case ValueType.Text text -> StringTensorValue.of(text.shape(), literal.text());
                case ValueType.Complex complex -> ComplexTensorValue.of(complex.precision(), complex.shape(), buffer(names.getFirst()));
                case ValueType.Sparse sparse -> SparseTensorValue.of(sparse.descriptor(), buffer(names.getFirst()), buffer(names.get(1)));
                case ValueType.SparseSpecial special -> {
                    var indices = buffer(names.getFirst());
                    var packed = indices.descriptor().shape();
                    var stored = switch (special.tensor()) {
                        case ValueType.Text ignored -> StringTensorValue.of(packed, literal.text());
                        case ValueType.Complex complex -> ComplexTensorValue.of(complex.precision(), packed, buffer(names.get(1)));
                        default -> throw new AssertionError("Invalid sparse element type");
                    };
                    yield SparseTensorValue.of(special, indices, stored);
                }
                default -> throw new IllegalStateException("Unsupported structured literal");
            };
        }

        private HostValue buffer(String name) {
            try (var lease = current.retain(name)) {
                return HostValue.adopt(lease.descriptor(), lease.toHost());
            }
        }

        @Override public void close() {
            Throwable failure = null;
            if (projections != null) for (var state : projections.values()) failure = release(state, failure);
            failure = releaseUpdates(rngUpdates, failure);
            rethrow(failure);
        }
    }

    @Override public void close() {
        Throwable failure = null;
        for (var kernel : kernels.values()) failure = release(kernel.variants, failure);
        kernels.clear();
        rethrow(failure);
    }

    private static Throwable releaseUpdates(Map<String, DeviceBuffer> updates, Throwable failure) {
        if (updates != null) for (var buffer : updates.values()) failure = release(buffer, failure);
        return failure;
    }

    private static Throwable release(AutoCloseable resource, Throwable failure) {
        if (resource == null) return failure;
        if (failure != null) Execution.closeOnFailure(resource, failure);
        else {
            try { resource.close(); }
            catch (RuntimeException | Error cleanup) { return cleanup; }
            catch (Exception impossible) { return new AssertionError(impossible); }
        }
        return failure;
    }

    private static void rethrow(Throwable failure) {
        if (failure instanceof Error error) throw error;
        if (failure != null) throw (RuntimeException) failure;
    }
}
