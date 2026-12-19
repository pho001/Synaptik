package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints.Packed;
import io.github.pho001.synaptik.artifact.StructuredAdjoints.DenseRow;
import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.tensor.Scan.fromTimeMajor;

/** Replaces sequence values with the native packed fields before closing the dense region. */
final class PackedRowReplay {
    private int next;
    private final Function<String, ValueType> lexicalType;
    private final Map<String, Group> captures = new HashMap<>();
    private final Map<String, Field> fields = new HashMap<>();

    private PackedRowReplay(Function<String, ValueType> lexicalType) { this.lexicalType = lexicalType; }

    static Optional<DenseRow> close(Block row, Function<String, ValueType> lexicalType,
                                    Function<String, List<String>> resolve) {
        if (StructuredOps.hasRandomUpdates(row)) return Optional.empty();
        var compiler = new PackedRowReplay(lexicalType);
        try {
            var lowered = compiler.block(PackedReplaySlice.close(row, lexicalType), Map.of(), row.outputs().stream().map(Port::type).toList());
            return DenseRowReplay.close(lowered, lowered.inputs().stream().map(Port::name).toList())
                    .map(recipe -> {
                        var resolved = new HashMap<String, List<String>>();
                        var names = recipe.captures().stream().map(name -> {
                            var field = compiler.fields.get(name);
                            var actual = resolved.computeIfAbsent(field.source(), resolve);
                            if (actual.size() != compiler.captures.get(field.source()).fields().size())
                                throw new IllegalArgumentException("Packed row capture count differs: " + field.source());
                            return actual.get(field.slot());
                        }).toList();
                        return new Bound(recipe, names);
                    });
        } catch (Unsupported ignored) {
            return Optional.empty();
        }
    }

    private record Bound(DenseRow recipe, List<String> captures) implements DenseRow {
        @Override public Optional<Kernel> readState(Supplier<String> name) { return recipe.readState(name); }
        @Override public FunctionBody bind(List<TensorDescriptor> arguments) { return recipe.bind(arguments); }
    }

    private record Field(String source, int slot) {}

    private record Group(ValueType type, List<Port> fields) {
        String only() {
            if (!(type instanceof ValueType.Tensor)) throw new Unsupported();
            return fields.getFirst().name();
        }
    }

    private Block block(Block original, Map<String, Group> inherited, List<ValueType> resultTypes) {
        var scope = new HashMap<>(inherited);
        var inputs = new ArrayList<Port>();
        for (var port : original.inputs()) {
            var group = fresh(port.type());
            scope.put(port.name(), group);
            inputs.addAll(group.fields());
        }
        var steps = new ArrayList<Step>(original.steps().size());
        for (var declaration : original.steps()) {
            var step = declaration instanceof Annotated annotated ? annotated.operation() : declaration;
            var outputs = switch (step) {
                case Kernel kernel -> kernel(kernel, scope, steps);
                case Builtin builtin -> List.of(builtin(builtin, scope, steps));
                case ValueOperation value when DenseRowReplay.shapeQuery(value) -> List.of(shapeQuery(value, scope, steps));
                case If branch -> conditional(branch, scope, steps);
                case Loop loop -> loop(loop, scope, steps);
                case Scan scan -> scan(scan, scope, steps);
                case SequenceMap map -> map(map, scope, steps);
                default -> throw new Unsupported();
            };
            for (int i = 0; i < outputs.size(); i++) scope.put(step.outputs().get(i).name(), outputs.get(i));
        }
        var outputs = new ArrayList<Port>();
        for (int i = 0; i < original.outputs().size(); i++) {
            var declared = original.outputs().get(i);
            var actual = get(scope, declared.name());
            requireSequenceCoverage(declared.type(), actual.type());
            outputs.addAll(promote(actual, resultTypes.get(i), steps).fields());
        }
        return new Block(inputs, steps, outputs);
    }

    private Group shapeQuery(ValueOperation value, Map<String, Group> scope, List<Step> steps) {
        var input = get(scope, value.inputs().getFirst()).only();
        var output = fresh(value.outputs().getFirst().type());
        steps.add(new ValueOperation(value.kind(), List.of(input), output.fields(), value.integers(), value.text()));
        return output;
    }

    private List<Group> kernel(Kernel kernel, Map<String, Group> scope, List<Step> steps) {
        var outputs = kernel.outputs().stream().map(port -> fresh(port.type())).toList();
        outputs.forEach(Group::only);
        steps.add(new Kernel(kernel.inputs().stream().map(name -> get(scope, name).only()).toList(), ports(outputs),
                kernel.graph(), kernel.dimensions(), kernel.stateNames()));
        return outputs;
    }

    private Group builtin(Builtin step, Map<String, Group> scope, List<Step> steps) {
        var values = step.inputs().stream().map(name -> get(scope, name)).toList();
        var type = step.outputs().getFirst().type();
        if (step.kind() == StructuredGraph.Kind.IDENTITY) {
            var value = values.getFirst();
            requireSequenceCoverage(type, value.type());
            if (!(type instanceof ValueType.Tensor target)) return value;
            value.only();
            var source = value.fields().getFirst();
            var actual = ((ValueType.Tensor) source.type()).descriptor();
            if (!target.descriptor().hasSameElementType(actual)) throw new Unsupported();
            if (coversShape(target.descriptor().shape(), actual.shape())) return value;
            var checked = checkPort(steps, source, type, this::name);
            return new Group(checked.type(), List.of(checked));
        }
        if (step.kind() == StructuredGraph.Kind.OPTIONAL && !values.isEmpty()) return promote(values.getFirst(), type, steps);
        if (step.kind() == StructuredGraph.Kind.OPTIONAL_GET_ELEMENT) {
            var value = values.getFirst();
            requireSequenceCoverage(type, value.type());
            if (!(value.type() instanceof ValueType.OptionalValue)) return value;
        }
        if (step.kind() == StructuredGraph.Kind.OPTIONAL_HAS_ELEMENT && !values.isEmpty()
                && values.getFirst().type() instanceof ValueType.OptionalValue) return new Group(type, List.of(values.getFirst().fields().getLast()));
        var args = ports(values);
        var output = fresh(type);
        var source = values.isEmpty() ? null : values.getFirst().type();
        boolean nested = CollectionAdjoints.sequenceDepth(source) > 1;
        if (nested || CollectionAdjoints.sequenceDepth(type) > 1) {
            switch (step.kind()) {
                case SEQUENCE_AT -> {
                    // A fixed narrowed selection can be checked by host replay.
                    // Packed lenses must not drop a leaf constraint if only length is live.
                    if (!(source instanceof ValueType.Sequence sequence) || !coversLeaves(type, sequence.element()))
                        throw new Unsupported();
                }
                case SEQUENCE_LENGTH -> {}
                default -> throw new Unsupported();
            }
        }
        Function<List<Tensor>, List<Tensor>> expression = switch (step.kind()) {
            case SEQUENCE_EMPTY -> ignored -> fields(PackedSequenceOps.empty(member(type).descriptor()));
            case SEQUENCE_CONSTRUCT -> in -> fields(PackedSequenceOps.construct(member(type).descriptor(), in));
            case SEQUENCE_INSERT -> in -> fields(PackedSequenceOps.insert(packed(in), in.get(4), optional(in, 5)));
            case SEQUENCE_ERASE -> {
                requireSequenceCoverage(type, source);
                yield in -> fields(PackedSequenceOps.erase(packed(in), optional(in, 4)));
            }
            case SEQUENCE_AT -> {
                if (nested) yield in -> PackedSequenceOps.selectSequence(in.subList(0, in.size() - 1), in.getLast());
                var member = ((ValueType.Sequence) source).element();
                boolean proven = coversLeaves(type, member);
                yield in -> {
                    var value = PackedSequenceOps.at(packed(in), in.get(4), rank(type));
                    return List.of(proven ? value : checkedRow(value, type));
                };
            }
            case SEQUENCE_LENGTH -> in -> List.of(PackedSequenceOps.length(nested ? in.getLast() : in.get(1)));
            case CONCAT_FROM_SEQUENCE -> in -> List.of(PackedSequenceOps.concat(packed(in), step.axis(), step.flag()));
            case SPLIT_TO_SEQUENCE -> in -> fields(SplitSequenceAdjoints.pack(in.getFirst(), optional(in, 1), step.axis(), step.flag()));
            case OPTIONAL -> ignored -> withPresence(PackedSequenceOps.empty(member(type).descriptor()), false);
            case OPTIONAL_HAS_ELEMENT -> ignored -> List.of(Tensor.scalar(ScalarValue.bool(!values.isEmpty())));
            case OPTIONAL_GET_ELEMENT -> in -> {
                var present = PackedSequenceOps.requirePresent(packed(in), in.get(4));
                return type instanceof ValueType.Tensor
                        ? List.of(PackedSequenceOps.at(present, Tensor.scalar(ScalarValue.int64(0)), rank(type))) : fields(present);
            };
            default -> throw new Unsupported();
        };
        if (step.kind() == StructuredGraph.Kind.OPTIONAL_HAS_ELEMENT) args = List.of();
        var compiled = StructuredOps.kernel(args, output.fields().stream().map(Port::name).toList(), expression);
        steps.add(compiled);
        return new Group(type, compiled.outputs());
    }

    private List<Group> conditional(If branch, Map<String, Group> scope, List<Step> steps) {
        var types = branch.outputs().stream().map(Port::type).toList();
        var yes = block(branch.whenTrue(), scope, types);
        var no = block(branch.whenFalse(), scope, types);
        var groups = types.stream().map(this::fresh).toList();
        steps.add(new If(get(scope, branch.condition()).only(), yes, no, ports(groups)));
        return groups;
    }

    private List<Group> loop(Loop loop, Map<String, Group> scope, List<Step> steps) {
        var initial = new ArrayList<String>();
        var types = new ArrayList<ValueType>();
        types.add(loop.body().outputs().getFirst().type());
        for (int i = 0; i < loop.initial().size(); i++) {
            var carried = loop.body().inputs().get(i + 2).type();
            var start = promote(get(scope, loop.initial().get(i)), carried, steps);
            var published = loop.outputs().get(i).type();
            if (arity(carried) != arity(published)) throw new Unsupported();
            requireSequenceCoverage(published, carried);
            start.fields().forEach(p -> initial.add(p.name()));
            types.add(carried);
        }
        for (int i = types.size(); i < loop.body().outputs().size(); i++) {
            var type = loop.body().outputs().get(i).type();
            if (!(type instanceof ValueType.Tensor) || loop.outputs().get(i - 1).type() instanceof ValueType.Sequence)
                throw new Unsupported();
            types.add(type);
        }
        var body = block(loop.body(), scope, types);
        var outputs = loop.outputs().stream().map(port -> fresh(port.type())).toList();
        steps.add(new Loop(loop.tripCount().map(name -> get(scope, name).only()),
                loop.condition().map(name -> get(scope, name).only()), initial, body, ports(outputs)));
        return outputs;
    }

    private List<Group> scan(Scan scan, Map<String, Group> scope, List<Step> steps) {
        if (scan.outputs().stream().anyMatch(port -> port.type() instanceof ValueType.Sequence))
            return sequenceScan(scan, scope, steps);
        var inputs = scan.inputs().stream().map(name -> get(scope, name).only()).toList();
        if (scan.body().inputs().stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor))) throw new Unsupported();
        var types = scan.body().outputs().stream().map(Port::type).toList();
        var outputs = scan.outputs().stream().map(port -> fresh(port.type())).toList();
        outputs.forEach(Group::only);
        steps.add(new Scan(scan.lengths().map(name -> get(scope, name).only()), scan.batched(), inputs,
                scan.inputAxes(), scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(), block(scan.body(), scope, types), ports(outputs)));
        return outputs;
    }

    private List<Group> sequenceScan(Scan scan, Map<String, Group> scope, List<Step> steps) {
        if (scan.batched()) throw new Unsupported();
        var original = scan.body();
        int carries = scan.carried();
        var outside = new ArrayList<Step>();
        var local = new ArrayList<Step>();
        var locals = RecordedLoopMasks.localNames(original);
        var used = new HashSet<>(locals);
        used.addAll(scope.keySet());
        used.addAll(scan.inputs());
        scan.outputs().forEach(port -> used.add(port.name()));
        var fresh = RecordedLoopMasks.freshNames(used, () -> {
            String candidate;
            do { candidate = name(); } while (lexicalType.apply(candidate) != null);
            return candidate;
        });
        var formals = new ArrayList<Port>();
        var initial = new ArrayList<Port>();
        var produced = new ArrayList<Port>();
        var emitted = new ArrayList<Port>();
        var resultNames = new ArrayList<String>();
        var index = new Port(fresh.get(), new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar())));
        var alive = new Port(fresh.get(), new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar())));
        formals.add(index);
        formals.add(alive);
        produced.add(alive);
        var operands = scan.inputs().stream().map(port -> new Port(port, get(scope, port).type())).toList();
        var streams = operands.subList(carries, operands.size());
        var axes = new int[streams.size()];
        for (int i = 0; i < streams.size(); i++) {
            var shape = tensorShape(streams.get(i));
            axes[i] = shape.normalizeAxis(scan.inputAxes().get(i));
        }
        var limit = append(outside, StructuredOps.kernel(streams, List.of(fresh.get()), args -> {
            var extent = RuntimeShapeOps.shape(args.getFirst(), axes[0], axes[0] + 1);
            for (int i = 1; i < args.size(); i++)
                extent = RuntimeShapeOps.requireMatchingExtents(extent, RuntimeShapeOps.shape(args.get(i), axes[i], axes[i] + 1));
            var count = extent.squeeze(0);
            Tensor mismatch = null;
            for (int i = 0; i < args.size(); i++) {
                var stream = args.get(i);
                var actual = stream.descriptor().shape();
                if (!(original.inputs().get(carries + i).type() instanceof ValueType.Tensor row)) throw new Unsupported();
                var formal = row.descriptor().shape();
                if (!formal.isRanked()) continue;
                for (int j = 0; j < formal.rank(); j++) {
                    int axis = j < axes[i] ? j : j + 1;
                    if (!(formal.dimension(j) instanceof StaticDimension fixed) || fixed.equals(actual.dimension(axis))) continue;
                    var wrong = RuntimeShapeOps.extent(stream, axis).equalTo(Tensor.scalar(ScalarValue.int64(fixed.size()))).logicalNot();
                    mismatch = mismatch == null ? wrong : mismatch.logicalOr(wrong);
                }
            }
            // A stream's row shape is invariant, including streams unused by
            // the objective. Native Scan checks it only if the body executes.
            if (mismatch != null)
                count = count.add(PackedSequenceOps.checkedZero(count.greaterThan(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(mismatch)));
            return List.of(count);
        }));
        var aliases = new HashMap<String, Port>();
        for (int i = 0; i < streams.size(); i++) {
            var stream = streams.get(i);
            var source = locals.contains(stream.name()) ? aliases.computeIfAbsent(stream.name(), _ ->
                    append(outside, StructuredOps.kernel(List.of(stream), List.of(fresh.get()), List::copyOf))) : stream;
            int axis = axes[i];
            boolean reverse = scan.reverseInputs().get(i);
            var row = original.inputs().get(i + carries);
            var arguments = reverse ? List.of(source, index, limit) : List.of(source, index);
            local.add(StructuredOps.kernel(arguments, List.of(row.name()), args -> {
                var at = args.get(1);
                if (reverse) at = args.get(2).sub(Tensor.scalar(ScalarValue.int64(1))).sub(at);
                return List.of(checkedRow(args.getFirst().gather(at, axis), row.type()));
            }));
        }
        local.addAll(original.steps());
        var declarations = new HashMap<String, ValueType>();
        original.inputs().forEach(port -> declarations.put(port.name(), port.type()));
        original.steps().forEach(step -> step.outputs().forEach(port -> declarations.put(port.name(), port.type())));
        var rows = new ArrayList<Port>(original.outputs().size());
        for (var output : original.outputs()) {
            var type = declarations.get(output.name());
            if (type == null) type = get(scope, output.name()).type();
            rows.add(checkPort(local, new Port(output.name(), type), output.type(), fresh));
        }
        for (int i = 0; i < carries; i++) {
            var operand = operands.get(i);
            var form = original.inputs().get(i);
            var next = rows.get(i);
            var expected = tensorShape(form);
            var nextShape = tensorShape(next);
            if (!expected.isFullyStatic() || !expected.equals(nextShape)) {
                next = append(local, StructuredOps.kernel(List.of(form, next), List.of(fresh.get()), args -> {
                    var before = RuntimeShapeOps.shape(args.getFirst());
                    var after = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(args.getLast()), before);
                    return List.of(RuntimeShapeOps.reshape(args.getLast(), after, true, expected));
                }));
            }
            formals.add(form);
            initial.add(operand);
            produced.add(next);
            resultNames.add(fresh.get());
        }
        var remaining = new ArrayList<Integer>();
        for (int i = carries; i < scan.outputs().size(); i++) {
            var result = scan.outputs().get(i);
            var row = rows.get(i);
            if (result.type() instanceof ValueType.Sequence sequence) {
                var previous = new Port(fresh.get(), sequence);
                formals.add(previous);
                initial.add(append(outside, StructuredOps.sequenceEmpty(fresh.get(), sequence.element())));
                var checked = checkPort(local, row, sequence.element(), fresh);
                produced.add(append(local, StructuredOps.sequenceInsert(fresh.get(), previous, checked, Optional.empty())));
                resultNames.add(result.name());
            } else {
                remaining.add(i);
                emitted.add(row);
            }
        }
        produced.addAll(emitted);
        for (int i = 0; i < remaining.size(); i++) resultNames.add(fresh.get());
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), initial, new Block(formals, local, produced), resultNames);
        outside.add(loop);
        for (int i = 0; i < carries; i++) {
            var result = scan.outputs().get(i);
            outside.add(StructuredOps.kernel(List.of(loop.outputs().get(i)), List.of(result.name()),
                    args -> List.of(checkedRow(args.getFirst(), result.type()))));
        }
        for (int i = 0; i < remaining.size(); i++) {
            int slot = remaining.get(i);
            var result = scan.outputs().get(slot);
            var raw = loop.outputs().get(initial.size() + i);
            int axis = scan.outputAxes().get(slot - carries);
            boolean reverse = scan.reverseOutputs().get(slot - carries);
            outside.add(StructuredOps.kernel(List.of(raw), List.of(result.name()), args ->
                    List.of(checkedRow(fromTimeMajor(args.getFirst(), axis, reverse), result.type()))));
        }
        var types = scan.outputs().stream().map(Port::type).toList();
        var lowered = block(new Block(List.of(), outside, scan.outputs()), scope, types);
        steps.addAll(lowered.steps());
        var result = new ArrayList<Group>(types.size());
        for (int i = 0, offset = 0; i < types.size(); i++) {
            var type = types.get(i);
            int end = offset + arity(type);
            result.add(new Group(type, lowered.outputs().subList(offset, end)));
            offset = end;
        }
        return result;
    }

    private static Port checkPort(List<Step> steps, Port source, ValueType type, Supplier<String> name) {
        if (!(source.type() instanceof ValueType.Tensor) || !(type instanceof ValueType.Tensor)) throw new Unsupported();
        return source.type().equals(type) ? source : append(steps,
                StructuredOps.kernel(List.of(source), List.of(name.get()), args -> List.of(checkedRow(args.getFirst(), type))));
    }

    private static Tensor checkedRow(Tensor value, ValueType type) {
        if (!(type instanceof ValueType.Tensor tensor) || !tensor.descriptor().hasSameElementType(value.descriptor()))
            throw new Unsupported();
        var expected = tensor.descriptor().shape();
        if (coversShape(expected, value.descriptor().shape())) return value;
        // Reshape to the value's own extents: the declaration is a runtime
        // assertion, not a way to coerce a row of the wrong shape.
        return RuntimeShapeOps.reshape(value, RuntimeShapeOps.shape(value), true, expected);
    }

    private static void requireSequenceCoverage(ValueType expected, ValueType actual) {
        var target = expected instanceof ValueType.OptionalValue optional ? optional.element() : expected;
        var source = actual instanceof ValueType.OptionalValue optional ? optional.element() : actual;
        if ((target instanceof ValueType.Sequence || source instanceof ValueType.Sequence) && !coversLeaves(target, source))
            throw new Unsupported();
    }

    private static boolean coversLeaves(ValueType expected, ValueType actual) {
        while (expected instanceof ValueType.Sequence left && actual instanceof ValueType.Sequence right) {
            expected = left.element();
            actual = right.element();
        }
        return expected instanceof ValueType.Tensor left && actual instanceof ValueType.Tensor right
                && left.descriptor().hasSameElementType(right.descriptor())
                && coversShape(left.descriptor().shape(), right.descriptor().shape());
    }

    private static boolean coversShape(Shape expected, Shape actual) {
        if (!expected.isRanked()) return true;
        if (!actual.isRanked() || actual.rank() != expected.rank()) return false;
        for (int i = 0; i < expected.rank(); i++) {
            var dim = expected.dimension(i);
            if (dim.isStatic() && !dim.equals(actual.dimension(i))) return false;
        }
        return true;
    }

    private static Shape tensorShape(Port port) {
        if (port.type() instanceof ValueType.Tensor tensor && tensor.descriptor().shape().isRanked())
            return tensor.descriptor().shape();
        throw new Unsupported();
    }

    private static Port append(List<Step> steps, Step step) {
        steps.add(step);
        return step.outputs().getFirst();
    }

    private List<Group> map(SequenceMap map, Map<String, Group> scope, List<Step> steps) {
        var resultTypes = map.body().outputs().stream().map(Port::type).toList();
        if (map.body().inputs().stream().anyMatch(p -> !(p.type() instanceof ValueType.Tensor))
                || resultTypes.stream().anyMatch(type -> !(type instanceof ValueType.Tensor))) throw new Unsupported();
        var body = block(map.body(), scope, resultTypes);
        var columns = new ArrayList<Port>();
        var invariants = new ArrayList<Port>();
        var members = new ArrayList<TensorDescriptor>();
        var rowOrder = new ArrayList<String>();
        var invariantOrder = new ArrayList<String>();
        for (int i = 0; i < map.inputs().size(); i++) {
            var input = get(scope, map.inputs().get(i));
            var formal = body.inputs().get(i);
            if (input.type() instanceof ValueType.Sequence) {
                columns.addAll(input.fields());
                members.add(((ValueType.Tensor) formal.type()).descriptor());
                rowOrder.add(formal.name());
            } else {
                input.only();
                invariants.add(input.fields().getFirst());
                invariantOrder.add(formal.name());
            }
        }
        if (columns.isEmpty()) throw new Unsupported();
        rowOrder.addAll(invariantOrder);
        var row = DenseRowReplay.close(body, rowOrder).orElseThrow(Unsupported::new);
        int invariantCount = invariants.size();
        if (!row.captures().isEmpty()) {
            var visible = new HashMap<String, Port>();
            for (var group : scope.values()) for (var field : group.fields()) visible.put(field.name(), field);
            for (var group : captures.values()) for (var field : group.fields()) visible.put(field.name(), field);
            for (var capture : row.captures()) invariants.add(visible.get(capture));
        }
        row.readState(this::name).ifPresent(read -> {
            steps.add(read);
            invariants.addAll(read.outputs());
        });
        var outputs = map.outputs().stream().map(port -> fresh(port.type())).toList();
        var resultNames = ports(outputs).stream().map(Port::name).toList();
        int fieldsEnd = columns.size();
        columns.addAll(invariants);
        var kernel = StructuredOps.kernel(columns, resultNames, actual -> {
            var inputs = new ArrayList<Packed>(members.size());
            for (int i = 0; i < fieldsEnd; i += 4)
                inputs.add(new Packed(actual.get(i), actual.get(i + 1), actual.get(i + 2), actual.get(i + 3)));
            var shared = actual.subList(fieldsEnd, actual.size());
            var bound = StructuredAdjoints.bindSequenceMapRow(row, members, shared, invariantCount, false);
            return PackedSequenceOps.map(inputs, shared, bound).stream().flatMap(column -> fields(column).stream()).toList();
        });
        steps.add(kernel);
        var result = new ArrayList<Group>(outputs.size());
        for (int i = 0; i < outputs.size(); i++)
            result.add(new Group(outputs.get(i).type(), kernel.outputs().subList(i * 4, i * 4 + 4)));
        return result;
    }

    private Group promote(Group value, ValueType target, List<Step> steps) {
        requireSequenceCoverage(target, value.type());
        var from = value.type() instanceof ValueType.Tensor dense ? dense : member(value.type());
        var to = target instanceof ValueType.Tensor dense ? dense : member(target);
        if (!from.descriptor().hasSameElementType(to.descriptor())) throw new Unsupported();
        if (arity(value.type()) == arity(target)) {
            if (optionalTensor(value.type()) != optionalTensor(target)
                    || (value.type() instanceof ValueType.OptionalValue) != (target instanceof ValueType.OptionalValue))
                throw new Unsupported();
            return new Group(target, value.fields());
        }
        if (optionalTensor(target) && value.type() instanceof ValueType.Tensor) {
            var output = fresh(target);
            var pack = StructuredOps.kernel(value.fields(), output.fields().stream().map(Port::name).toList(),
                    in -> withPresence(PackedSequenceOps.construct(to.descriptor(), in), true));
            steps.add(pack);
            return new Group(target, pack.outputs());
        }
        if (!(target instanceof ValueType.OptionalValue) || optionalTensor(target) || !(value.type() instanceof ValueType.Sequence))
            throw new Unsupported();
        var flag = StructuredOps.kernel(List.of(), List.of(name()), ignored -> List.of(Tensor.scalar(ScalarValue.bool(true))));
        steps.add(flag);
        var fields = new ArrayList<>(value.fields());
        fields.add(flag.outputs().getFirst());
        return new Group(target, List.copyOf(fields));
    }

    private Group fresh(ValueType type) {
        if (type instanceof ValueType.Tensor tensor) return new Group(type, List.of(new Port(name(), tensor)));
        var data = member(type).descriptor();
        var index = new TensorDescriptor(DataType.INT64, Shape.scalar());
        int count = arity(type);
        var fields = new ArrayList<Port>(count);
        boolean optional = type instanceof ValueType.OptionalValue;
        fields.add(vector(data));
        for (int i = 1, limit = optional ? count - 1 : count; i < limit; i++) fields.add(vector(index));
        if (optional) fields.add(new Port(name(), new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar()))));
        return new Group(type, List.copyOf(fields));
    }

    private String name() { return "packed_row_" + next++; }

    private Port vector(TensorDescriptor element) {
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        return new Port(name(), new ValueType.Tensor(element.withShape(shape)));
    }

    private static ValueType.Tensor member(ValueType type) {
        var payload = type instanceof ValueType.OptionalValue optional ? optional.element() : type;
        while (payload instanceof ValueType.Sequence sequence) payload = sequence.element();
        if (payload instanceof ValueType.Tensor member) return member;
        throw new Unsupported();
    }

    private static boolean optionalTensor(ValueType type) {
        return type instanceof ValueType.OptionalValue optional && optional.element() instanceof ValueType.Tensor;
    }

    private static List<Tensor> withPresence(Packed payload, boolean present) {
        return List.of(payload.data(), payload.offsets(), payload.dimensions(), payload.shapeOffsets(),
                Tensor.scalar(ScalarValue.bool(present)));
    }

    private static int arity(ValueType type) {
        if (type instanceof ValueType.Tensor) return 1;
        if (type instanceof ValueType.OptionalValue optional) {
            int depth = CollectionAdjoints.sequenceDepth(optional.element());
            if (depth < 0 || depth > 1) throw new Unsupported();
            return 5;
        }
        int depth = CollectionAdjoints.sequenceDepth(type);
        if (depth < 1) throw new Unsupported();
        return 3 + depth;
    }

    private static int rank(ValueType type) {
        var shape = ((ValueType.Tensor) type).descriptor().shape();
        return shape.isRanked() ? shape.rank() : -1;
    }

    private Group get(Map<String, Group> scope, String name) {
        var group = scope.get(name);
        if (group != null) return group;
        return captures.computeIfAbsent(name, source -> {
            var type = lexicalType.apply(source);
            if (type == null) throw new Unsupported();
            var capture = fresh(type);
            for (int i = 0; i < capture.fields().size(); i++)
                fields.put(capture.fields().get(i).name(), new Field(source, i));
            return capture;
        });
    }

    private static List<Port> ports(List<Group> values) { return values.stream().flatMap(value -> value.fields().stream()).toList(); }
    private static Packed packed(List<Tensor> args) { return new Packed(args.get(0), args.get(1), args.get(2), args.get(3)); }
    private static List<Tensor> fields(Packed value) { return List.of(value.data(), value.offsets(), value.dimensions(), value.shapeOffsets()); }
    private static Optional<Tensor> optional(List<Tensor> args, int index) {
        return index < args.size() ? Optional.of(args.get(index)) : Optional.empty();
    }
    private static final class Unsupported extends RuntimeException {
        Unsupported() { super(null, null, false, false); }
    }
}
