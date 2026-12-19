package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.internal.ProgramValidation;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

/** Typed factories for constructing instructions in a {@link StructuredGraph}. Block and program admission
 * additionally validate lexical references and state bindings. */
public final class StructuredOps {
    private static final ValueType.Tensor BOOLEAN = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar()));
    private static final ValueType.Tensor INDEX = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar()));
    private static final StateSchema EMPTY_STATE = new StateSchema(List.of());

    private StructuredOps() {}

    /**
     * Rebinds a captured Scan to a staged kernel for runtime execution.
     * Input descriptors follow the scan's operand order. The returned graph publishes
     * the requested zero-based Scan output ports in the order supplied, including
     * saved history ports when selected.
     */
    public static CapturedGraph stageScan(GraphOperation.Scan scan, List<TensorDescriptor> inputs, List<Integer> outputs) {
        return DenseRowReplay.stageScan(scan, inputs, outputs);
    }

    /** Captures a stateless tensor fragment with ordered inputs and independently named results, which may alias. */
    public static Kernel kernel(List<Port> inputs, List<String> results, Function<List<Tensor>, List<Tensor>> expression) {
        var formals = inputs.stream().map(port -> Tensor.input(tensorType(port.type()).descriptor())).toList();
        var outputs = List.copyOf(expression.apply(formals));
        require(outputs.size() == results.size() && !outputs.isEmpty(), "Kernel result arity mismatch");
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(formals), EMPTY_STATE, Map.of(), Map.of());
        var ports = new ArrayList<Port>(results.size());
        for (int i = 0; i < results.size(); i++) ports.add(new Port(results.get(i), new ValueType.Tensor(outputs.get(i).descriptor())));
        return new Kernel(names(inputs), ports, graph, Map.of(), Map.of());
    }

    /** Reads the current transaction's RNG token into a lexical port without advancing it. */
    public static Kernel randomState(StateEntry entry, String result) {
        require(entry.role() == StateRole.RNG && StructuredInference.state().equals(entry.descriptor()),
                "Random state requires a private INT64[2] RNG slot");
        return readState(List.of(entry), () -> result);
    }

    /**
     * Reads dense slots from the current transaction without updating them.
     * The kernel publishes one value per entry, in the supplied order, and
     * links each binding to the original slot name.
     *
     * @param entries nonempty list of distinct state slots
     * @param outputs supplies a distinct lexical name for each publication
     * @return the read-only kernel
     */
    public static Kernel readState(List<StateEntry> entries, Supplier<String> outputs) {
        var formals = new ArrayList<Tensor>(entries.size());
        var ports = new ArrayList<Port>(entries.size());
        var state = new HashMap<String, Tensor>();
        var links = new HashMap<String, String>();
        for (var entry : entries) {
            var value = Tensor.input(entry.descriptor());
            formals.add(value);
            ports.add(new Port(outputs.get(), new ValueType.Tensor(entry.descriptor())));
            state.put(entry.name(), value);
            links.put(entry.name(), entry.name());
        }
        var graph = StateCapture.capture(CaptureRequest.forward(formals).withInputs(formals),
                new StateSchema(entries), state, Map.of());
        return new Kernel(List.of(), ports, graph, Map.of(), links);
    }

    /** Whether any executable instruction in this region or its descendants may advance a private RNG slot. */
    public static boolean hasRandomUpdates(Block region) {
        return hasRandomUpdates(region.steps());
    }

    /** Whether an instruction or one of its executable descendants may advance a private RNG slot. */
    public static boolean hasRandomUpdates(Step instruction) {
        var step = instruction instanceof StructuredGraph.Annotated a ? a.operation() : instruction;
        return switch (step) {
            case Kernel kernel -> advancesRandom(kernel);
            case If _, Loop _, Scan _, SequenceMap _ -> hasRandomUpdates(List.of(step));
            default -> false;
        };
    }

    private static boolean hasRandomUpdates(List<Step> root) {
        var pending = new ArrayDeque<List<Step>>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<List<Step>, Boolean>());
        pending.push(root);
        while (!pending.isEmpty()) {
            var steps = pending.pop();
            if (!seen.add(steps)) continue;
            for (var declared : steps) {
                var step = declared instanceof StructuredGraph.Annotated a ? a.operation() : declared;
                switch (step) {
                    case Kernel kernel -> {
                        if (advancesRandom(kernel)) return true;
                    }
                    case If branch -> {
                        pending.push(branch.whenTrue().steps());
                        pending.push(branch.whenFalse().steps());
                    }
                    case Loop loop -> pending.push(loop.body().steps());
                    case Scan scan -> pending.push(scan.body().steps());
                    case SequenceMap map -> pending.push(map.body().steps());
                    default -> { }
                }
            }
        }
        return false;
    }

    private static boolean advancesRandom(Kernel kernel) {
        var graph = kernel.graph();
        if (kernel.outputs().size() != graph.forwardOutputCount()) return false;
        var entries = graph.schema().entries();
        for (int i = 0; i < entries.size(); i++)
            if (entries.get(i).role() == StateRole.RNG && graph.bindings().get(i).updateIndex().isPresent()) return true;
        return false;
    }

    /**
     * Builds a stateless lexical region over distinct formal inputs and an explicit visible outer scope.
     * References, operation types and ordered results are checked immediately. A region used in an
     * artifact is checked again at its actual placement scope.
     */
    public static Block region(List<Port> formals, List<Port> captures, List<StructuredGraph.Step> steps,
                               List<Port> results) {
        var block = new Block(formals, steps, results);
        ProgramValidation.validateRegion(block, captures, EMPTY_STATE);
        return block;
    }

    /**
     * Joins enclosing lexical prefixes in outer-to-inner order, renaming definitions
     * so that a local formal cannot capture an earlier use of the same name.
     * The returned inputs are the requested cuts, in order; the result uses the
     * innermost binding. Unlisted lexical inputs stay unbound for the consumer's
     * closure check. No instruction is executed or re-inferred here.
     */
    public static Optional<Block> lexicalPrefix(List<Block> scopes, List<Port> cuts, Port result, Supplier<String> temporary) {
        var unresolved = new HashMap<String, String>();
        var rename = new StructuredRandom.Renaming(temporary, name -> unresolved.computeIfAbsent(name, _ -> temporary.get()));
        var visible = new HashMap<String, String>();
        var steps = new ArrayList<StructuredGraph.Step>();
        for (var scope : scopes) {
            var bindings = new ArrayList<>(scope.inputs());
            for (var step : scope.steps()) bindings.addAll(step.outputs());
            var rebound = rename.block(new Block(scope.inputs(), scope.steps(), bindings), visible);
            steps.addAll(rebound.steps());
            for (int i = 0; i < bindings.size(); i++)
                visible.put(bindings.get(i).name(), rebound.outputs().get(i).name());
        }
        var inputs = new ArrayList<Port>(cuts.size());
        for (var cut : cuts) {
            var name = visible.get(cut.name());
            if (name == null) return Optional.empty();
            inputs.add(new Port(name, cut.type()));
        }
        var output = visible.get(result.name());
        if (output == null) return Optional.empty();
        int end = steps.size();
        while (end > 0 && steps.get(end - 1).outputs().stream().noneMatch(port -> port.name().equals(output))) end--;
        return Optional.of(new Block(inputs, steps.subList(0, end), List.of(new Port(output, result.type()))));
    }

    /** Selects a lexical branch and joins corresponding result types without narrowing either branch. */
    public static If conditional(Port condition, Block whenTrue, Block whenFalse, List<String> results) {
        check(BOOLEAN, condition.type(), "If condition");
        require(whenTrue.inputs().isEmpty() && whenFalse.inputs().isEmpty(), "If branches cannot declare formal inputs");
        require(!results.isEmpty() && whenTrue.outputs().size() == results.size() && whenFalse.outputs().size() == results.size(),
                "If branch result arity mismatch");
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < results.size(); i++)
            outputs.add(new Port(results.get(i), ValueTypes.join(whenTrue.outputs().get(i).type(), whenFalse.outputs().get(i).type())));
        return new If(condition.name(), whenTrue, whenFalse, outputs);
    }

    /** Maps matching sequence rows and unchanged nonsequence operands to typed result sequences. */
    public static SequenceMap sequenceMap(List<Port> inputs, Block body, List<String> results) {
        require(!inputs.isEmpty() && inputs.getFirst().type() instanceof ValueType.Sequence,
                "SequenceMap first input must be a sequence");
        require(!results.isEmpty() && inputs.size() == body.inputs().size() && results.size() == body.outputs().size(),
                "SequenceMap body ABI arity mismatch");
        for (int i = 0; i < inputs.size(); i++) {
            var type = inputs.get(i).type();
            check(body.inputs().get(i).type(), type instanceof ValueType.Sequence sequence ? sequence.element() : type,
                    "SequenceMap formal");
        }
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < results.size(); i++)
            outputs.add(new Port(results.get(i), new ValueType.Sequence(body.outputs().get(i).type())));
        return new SequenceMap(names(inputs), body, outputs);
    }

    /** Iterates a lexical body, joining the initial and returned carry types and stacking the remaining results. */
    public static Loop loop(Optional<Port> limit, Optional<Port> condition, List<Port> initial, Block body, List<String> results) {
        return loop(limit, condition, initial, body, results, null);
    }

    static Loop loop(Optional<Port> limit, Optional<Port> condition, List<Port> initial, Block body, List<String> results,
                     List<Port> declarations) {
        require(limit.isPresent() || condition.isPresent(), "Loop needs a trip count or condition");
        limit.ifPresent(port -> check(INDEX, port.type(), "Loop trip count"));
        condition.ifPresent(port -> check(BOOLEAN, port.type(), "Loop initial condition"));
        int count = initial.size();
        require(body.inputs().size() == count + 2 && results.size() >= count && body.outputs().size() == results.size() + 1,
                "Loop body ABI arity mismatch");
        check(INDEX, body.inputs().get(0).type(), "Loop iteration formal");
        check(BOOLEAN, body.inputs().get(1).type(), "Loop condition formal");
        check(BOOLEAN, body.outputs().getFirst().type(), "Loop body condition");
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < results.size(); i++) {
            var next = body.outputs().get(i + 1).type();
            ValueType output;
            if (i < count) {
                var formal = body.inputs().get(i + 2).type();
                var start = promote(formal, initial.get(i).type());
                next = promote(formal, next);
                check(formal, start, "Loop initial carried value");
                check(formal, next, "Loop body carried result");
                output = ValueTypes.join(start, next);
            } else if (declarations != null && declarations.get(i).type() instanceof ValueType.Sequence sequence) {
                check(sequence.element(), next, "Loop sequence emission");
                output = sequence;
            } else {
                output = stackedHistoryType(next);
            }
            outputs.add(new Port(results.get(i), output));
        }
        return new Loop(limit.map(Port::name), condition.map(Port::name), names(initial), body, outputs);
    }

    static ValueType stackedHistoryType(ValueType item) {
        var shape = ValueTypes.shape(item);
        if (!shape.isRanked()) return item;
        var dimensions = new Dimension[shape.rank() + 1];
        dimensions[0] = unknown();
        for (int i = 0; i < shape.rank(); i++) dimensions[i + 1] = shape.dimension(i);
        return ValueTypes.withShape(item, Shape.ofDimensions(dimensions));
    }

    /** Creates an empty sequence with a declared member type. */
    public static Builtin sequenceEmpty(String result, ValueType element) {
        return simple(Kind.SEQUENCE_EMPTY, result, List.of(), new ValueType.Sequence(element));
    }

    /** Creates an ordered sequence, joining the types of its members. */
    public static Builtin sequence(String result, List<Port> members) {
        require(!members.isEmpty(), "An empty sequence needs a declared member type");
        ValueType type = members.getFirst().type();
        for (int i = 1; i < members.size(); i++) type = ValueTypes.join(type, members.get(i).type());
        return simple(Kind.SEQUENCE_CONSTRUCT, result, members, new ValueType.Sequence(type));
    }

    /** Inserts a member at a supplied index or appends it when the index is omitted. */
    public static Builtin sequenceInsert(String result, Port source, Port value, Optional<Port> index) {
        var type = new ValueType.Sequence(ValueTypes.join(element(source), value.type()));
        var inputs = index.isPresent() ? List.of(source, value, index.orElseThrow()) : List.of(source, value);
        return simple(Kind.SEQUENCE_INSERT, result, inputs, type);
    }

    /** Erases the member at the supplied index or the last member when the index is omitted. */
    public static Builtin sequenceErase(String result, Port source, Optional<Port> index) {
        element(source);
        return simple(Kind.SEQUENCE_ERASE, result, index.map(p -> List.of(source, p)).orElseGet(() -> List.of(source)), source.type());
    }

    /** Selects one member by index. */
    public static Builtin sequenceAt(String result, Port source, Port index) {
        return simple(Kind.SEQUENCE_AT, result, List.of(source, index), element(source));
    }

    /** Counts the members of a sequence as an INT64 scalar. */
    public static Builtin sequenceLength(String result, Port source) {
        element(source);
        return simple(Kind.SEQUENCE_LENGTH, result, List.of(source), INDEX);
    }

    /** Creates a present optional. */
    public static Builtin optional(String result, Port value) {
        return simple(Kind.OPTIONAL, result, List.of(value), new ValueType.OptionalValue(value.type()));
    }

    /** Creates an absent optional, distinct from a present empty collection. */
    public static Builtin absent(String result, ValueType element) {
        return simple(Kind.OPTIONAL, result, List.of(), new ValueType.OptionalValue(element));
    }

    /** Tests presence: absent operands are false and bare values are present. */
    public static Builtin hasElement(String result, Optional<Port> value) {
        return simple(Kind.OPTIONAL_HAS_ELEMENT, result, value.stream().toList(), BOOLEAN);
    }

    /** Obtains a present element; evaluation fails on absence. Bare values pass unchanged. */
    public static Builtin getElement(String result, Port value) {
        var type = value.type() instanceof ValueType.OptionalValue optional ? optional.element() : value.type();
        return simple(Kind.OPTIONAL_GET_ELEMENT, result, List.of(value), type);
    }

    /** Concatenates members along an existing axis or stacks them on a new axis. */
    public static Builtin concatenate(String result, Port source, int axis, boolean stack) {
        var element = element(source);
        var shape = ValueTypes.shape(element);
        if (shape.isRanked()) {
            int rank = shape.rank() + (stack ? 1 : 0);
            int at = axis < 0 ? rank + axis : axis;
            require(at >= 0 && at < rank, "Concatenation axis is out of range");
            var dimensions = new Dimension[rank];
            for (int i = 0, from = 0; i < rank; i++) {
                if (i == at) {
                    dimensions[i] = unknown();
                    if (!stack) from++;
                } else dimensions[i] = shape.dimension(from++);
            }
            element = ValueTypes.withShape(element, Shape.ofDimensions(dimensions));
        }
        return new Builtin(Kind.CONCAT_FROM_SEQUENCE, List.of(source.name()), List.of(new Port(result, element)), axis, stack);
    }

    /** Splits along an axis. Without sizes, produces unit slices, optionally removing the split axis. */
    public static Builtin split(String result, Port source, Optional<Port> sizes, int axis, boolean keepDimensions) {
        var element = source.type();
        var shape = ValueTypes.shape(element);
        if (shape.isRanked()) {
            int at = shape.normalizeAxis(axis);
            boolean remove = sizes.isEmpty() && !keepDimensions;
            var dimensions = new Dimension[shape.rank() - (remove ? 1 : 0)];
            for (int i = 0, to = 0; i < shape.rank(); i++) {
                if (i != at) dimensions[to++] = shape.dimension(i);
                else if (!remove) dimensions[to++] = sizes.isEmpty() ? new StaticDimension(1) : unknown();
            }
            element = ValueTypes.withShape(element, Shape.ofDimensions(dimensions));
        }
        var inputs = sizes.isPresent() ? List.of(source.name(), sizes.orElseThrow().name()) : List.of(source.name());
        return new Builtin(Kind.SPLIT_TO_SEQUENCE, inputs, List.of(new Port(result, new ValueType.Sequence(element))),
                axis, keepDimensions);
    }

    /** Re-infers a pure host instruction at a replacement point, retaining its operation and geometry. */
    public static Builtin rebindCollection(Builtin operation, List<Port> inputs, String result) {
        require(inputs.size() == operation.inputs().size(), "Replacement collection input arity differs");
        var first = argument(inputs, 0);
        return switch (operation.kind()) {
            case IDENTITY -> simple(Kind.IDENTITY, result, inputs, inputs.getFirst().type());
            case SEQUENCE_EMPTY -> sequenceEmpty(result, element(operation.outputs().getFirst()));
            case SEQUENCE_CONSTRUCT -> sequence(result, inputs);
            case SEQUENCE_INSERT -> sequenceInsert(result, inputs.getFirst(), inputs.get(1), argument(inputs, 2));
            case SEQUENCE_ERASE -> sequenceErase(result, inputs.getFirst(), argument(inputs, 1));
            case SEQUENCE_AT -> sequenceAt(result, inputs.getFirst(), inputs.get(1));
            case SEQUENCE_LENGTH -> sequenceLength(result, inputs.getFirst());
            case OPTIONAL -> first.isPresent() ? optional(result, first.orElseThrow())
                    : absent(result, ((ValueType.OptionalValue) operation.outputs().getFirst().type()).element());
            case OPTIONAL_HAS_ELEMENT -> hasElement(result, first);
            case OPTIONAL_GET_ELEMENT -> getElement(result, inputs.getFirst());
            case CONCAT_FROM_SEQUENCE -> concatenate(result, inputs.getFirst(), operation.axis(), operation.flag());
            case SPLIT_TO_SEQUENCE -> split(result, inputs.getFirst(), argument(inputs, 1), operation.axis(), operation.flag());
            case DEFAULT_INPUT, STATE_VALUE -> throw new IllegalArgumentException("Cannot replay a model input binding");
        };
    }

    private static Optional<Port> argument(List<Port> inputs, int index) {
        return index < inputs.size() ? Optional.of(inputs.get(index)) : Optional.empty();
    }

    /** Maps streams through a recurrence with leading carried values. Batched streams visit each row's valid prefix. */
    public static Scan scan(Optional<Port> lengths, boolean batched, List<Port> inputs, List<Integer> inputAxes,
                            List<Boolean> reverseInputs, List<Integer> outputAxes, List<Boolean> reverseOutputs,
                            Block body, List<String> results) {
        return scan(lengths, batched, inputs, inputAxes, reverseInputs, outputAxes, reverseOutputs, body, results, null);
    }

    static Scan scan(Optional<Port> lengths, boolean batched, List<Port> inputs, List<Integer> inputAxes,
                     List<Boolean> reverseInputs, List<Integer> outputAxes, List<Boolean> reverseOutputs,
                     Block body, List<String> results, List<Port> declarations) {
        int streams = inputAxes.size(), carried = inputs.size() - streams;
        require(carried >= 0 && streams > 0 && !results.isEmpty() && results.size() == carried + outputAxes.size()
                        && body.inputs().size() == inputs.size() && body.outputs().size() == results.size()
                        && reverseInputs.size() == streams && reverseOutputs.size() == outputAxes.size(),
                "Scan body ABI arity mismatch");
        require(batched ? inputAxes.stream().allMatch(axis -> axis == 1) && outputAxes.stream().allMatch(axis -> axis == 1)
                        && !reverseOutputs.contains(true) : lengths.isEmpty(), "Invalid batched Scan layout or lengths");
        Dimension time = unknown(), batch = unknown();
        for (int i = 0; i < inputs.size(); i++) {
            var shape = ValueTypes.shape(inputs.get(i).type());
            if (!shape.isRanked()) continue;
            if (batched) {
                require(shape.rank() > 0, "Batched Scan values must have a row axis");
                batch = commonExtent(batch, shape.dimension(0));
            }
            if (i >= carried) time = commonExtent(time, shape.dimension(shape.normalizeAxis(inputAxes.get(i - carried))));
        }
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < results.size(); i++) {
            if (declarations != null && declarations.get(i).type() instanceof ValueType.Sequence sequence) {
                outputs.add(new Port(results.get(i), sequence));
                continue;
            }
            var member = body.outputs().get(i).type();
            var shape = ValueTypes.shape(member);
            if (i < carried) {
                var input = inputs.get(i).type();
                if (ValueTypes.shape(input).isRanked()) member = input;
                else if (batched) member = ValueTypes.withShape(member, ValueTypes.insertAxis(shape, 0, batch));
            } else if (batched) {
                member = ValueTypes.withShape(member, ValueTypes.insertAxis(ValueTypes.insertAxis(shape, 0, time), 0, batch));
            } else member = ValueTypes.withShape(member, ValueTypes.insertAxis(shape, outputAxes.get(i - carried), time));
            outputs.add(new Port(results.get(i), member));
        }
        return new Scan(lengths.map(Port::name), batched, names(inputs), inputAxes, reverseInputs, outputAxes, reverseOutputs, body, outputs);
    }

    /** Lowers a batch-major scan into two ordinary scans over rows and valid prefixes.
     * The source body's lexical captures stay in the enclosing region. */
    public static Block lowerBatchedScan(Scan scan, List<Port> inputs, Supplier<String> temporary) {
        require(scan.batched(), "Expected a batch-major Scan");
        var scope = new HashMap<String, Port>();
        for (var input : inputs)
            require(scope.putIfAbsent(input.name(), input) == null, "Duplicate batch-major Scan input " + input.name());
        var lowered = StructuredBatchScan.lower(scan, scan.body(), null, scope, temporary);
        var steps = lowered.before();
        steps.add(lowered.scan());
        return new Block(inputs, steps, scan.outputs());
    }

    /** Returns an INT64[1] zero only when all batch-major streams have the same time extent. */
    public static Block scanTimeAgreement(List<Port> streams, String result, Supplier<String> temporary) {
        require(streams.size() > 1, "Scan time agreement requires multiple batch-major streams");
        var steps = new ArrayList<Step>(streams.size() + 1);
        var shapes = new ArrayList<Port>(streams.size());
        for (var stream : streams) {
            String name = temporary.get();
            Step extent = stream.type() instanceof ValueType.Tensor
                    ? kernel(List.of(stream), List.of(name), args -> List.of(RuntimeShapeOps.extent(args.getFirst(), 1)))
                    : ValueLayoutOps.shapeOf(stream, 1, 2, name);
            steps.add(extent);
            shapes.add(extent.outputs().getFirst());
        }
        var check = kernel(shapes, List.of(result), operands -> {
            var zero = Tensor.scalar(ScalarValue.int64(0));
            return List.of(equalExtentWitness(operands.stream().map(extent ->
                    extent.descriptor().shape().rank() == 0 ? extent : extent.gather(zero, 0)).toList()).expandDims(0));
        });
        steps.add(check);
        return new Block(streams, steps, check.outputs());
    }

    static Tensor equalExtentWitness(List<Tensor> extents) {
        var first = extents.getFirst();
        var mismatch = first.notEqualTo(extents.get(1));
        for (int i = 2; i < extents.size(); i++) mismatch = mismatch.logicalOr(first.notEqualTo(extents.get(i)));
        return PackedSequenceOps.checkedZero(mismatch);
    }

    /** Channel layout for host image decoding. */
    public enum PixelFormat { RGB, BGR, GRAYSCALE }

    /** Decodes a UINT8 stream into an H×W×C UINT8 image; invalid encoded content produces an empty image. */
    public static ValueOperation decodeImage(String result, Port bytes, PixelFormat format) {
        var descriptor = tensorType(bytes.type()).descriptor();
        require(descriptor.narrowInteger().orElse(null) == NarrowInteger.UINT8
                && (!descriptor.shape().isRanked() || descriptor.shape().rank() == 1), "Image decode needs a UINT8 vector");
        var shape = Shape.ofDimensions(unknown(), unknown(), new StaticDimension(format == PixelFormat.GRAYSCALE ? 1 : 3));
        var type = new ValueType.Tensor(descriptor.withShape(shape));
        return new ValueOperation(ValueKind.IMAGE_DECODE, List.of(bytes.name()), List.of(new Port(result, type)),
                List.of(), List.of(format == PixelFormat.GRAYSCALE ? "Grayscale" : format.name()));
    }

    /** Centers dense text or complex values in runtime sizes. Omitted axes select every axis. */
    public static ValueOperation centerCropPad(Port input, Port sizes, Optional<List<Long>> axes, String result) {
        var type = input.type();
        require(type instanceof ValueType.Text || type instanceof ValueType.Complex,
                "Structured center crop/pad requires text or complex values");
        var target = tensorType(sizes.type()).descriptor();
        var targetShape = target.shape();
        require(!target.hasLogicalFormat() && (target.dataType() == DataType.INT32 || target.dataType() == DataType.INT64)
                        && (!targetShape.isRanked() || targetShape.rank() == 1),
                "Center crop/pad sizes must be an INT32 or INT64 vector");
        long count = targetShape.isRanked() ? targetShape.dimension(0).staticSize().orElse(-1) : -1;
        var source = ValueTypes.shape(type);
        var output = source;
        List<Long> parameters = List.of();
        if (axes.isEmpty()) {
            require(count <= 32 && (!source.isRanked() || count < 0 || count == source.rank()),
                    "Center crop/pad size count differs from the input rank");
            int rank = source.isRanked() ? source.rank() : (int) count;
            if (rank >= 0) {
                var dimensions = new Dimension[rank];
                for (int i = 0; i < rank; i++) dimensions[i] = unknown();
                output = Shape.ofDimensions(dimensions);
            }
        } else {
            var selected = axes.orElseThrow();
            require(selected.size() <= 32 && (count < 0 || count == selected.size()),
                    "Center crop/pad needs one size per selected axis");
            var encoded = new ArrayList<Long>(selected.size() + 1);
            encoded.add(1L); // An explicit empty selection is distinct from omitted axes.
            encoded.addAll(selected);
            parameters = encoded;
            if (source.isRanked()) {
                int rank = source.rank();
                var dimensions = source.dimensions().toArray(Dimension[]::new);
                var seen = new boolean[rank];
                for (long position : selected) {
                    require(position >= -rank && position < rank, "Center crop/pad axis out of range: " + position);
                    int axis = source.normalizeAxis((int) position);
                    require(!seen[axis], "Center crop/pad repeats axis " + position);
                    seen[axis] = true;
                    dimensions[axis] = unknown();
                }
                output = Shape.ofDimensions(dimensions);
            }
        }
        return new ValueOperation(ValueKind.VALUE_CENTER_CROP_PAD, List.of(input.name(), sizes.name()),
                List.of(new Port(result, ValueTypes.withShape(type, output))), parameters, List.of());
    }

    private static Dimension commonExtent(Dimension left, Dimension right) {
        if (left instanceof StaticDimension a && right instanceof StaticDimension b)
            require(a.equals(b), "Scan axis extents differ");
        return left instanceof StaticDimension || left instanceof DynamicDimension && !(right instanceof StaticDimension) ? left : right;
    }

    private static ValueType promote(ValueType formal, ValueType actual) {
        return formal instanceof ValueType.OptionalValue && !(actual instanceof ValueType.OptionalValue)
                ? new ValueType.OptionalValue(actual) : actual;
    }

    private static Builtin simple(Kind kind, String result, List<Port> inputs, ValueType output) {
        return new Builtin(kind, names(inputs), List.of(new Port(result, output)), 0, false);
    }

    private static List<String> names(List<Port> ports) { return ports.stream().map(Port::name).toList(); }

    private static ValueType element(Port port) {
        if (port.type() instanceof ValueType.Sequence sequence) return sequence.element();
        throw new IllegalArgumentException("Expected sequence at " + port.name());
    }

    private static ValueType.Tensor tensorType(ValueType type) {
        if (type instanceof ValueType.Tensor tensor) return tensor;
        throw new IllegalArgumentException("Expected a device tensor, got " + type);
    }

    private static Dimension unknown() { return DimensionExpressions.unknown(0, Optional.empty()); }

    private static void check(ValueType expected, ValueType actual, String what) {
        require(expected.accepts(actual), what + " type mismatch: expected " + expected + ", got " + actual);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
