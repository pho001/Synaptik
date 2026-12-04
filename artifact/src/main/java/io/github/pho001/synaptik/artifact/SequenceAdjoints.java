package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

/** Fixed membership routing for adjoints of edited runtime sequences. */
public final class SequenceAdjoints {
    private SequenceAdjoints() {}

    /** The topology of an insertion or erasure, independent of the inserted tensor's computation. */
    public record Edit(Kind kind, Optional<Port> position) {
        public Edit {
            if (kind != Kind.SEQUENCE_INSERT && kind != Kind.SEQUENCE_ERASE)
                throw new IllegalArgumentException("Expected a sequence insertion or erasure");
        }
    }

    /**
     * Fixed inputs to lazy dense dispatch. For an original member, {@code origin} is its
     * nonnegative ordinal, and {@code coordinates} and {@code shape} describe its slice of
     * the packed cut. Insertions have origins -1, -2, etc. in edit order, with empty metadata.
     * The {@code original} branch condition is omitted when there are no insertions.
     */
    public record Selection(List<Step> steps, Port origin, Port coordinates, Port shape, Optional<Port> original) {
        public Selection { steps = List.copyOf(steps); }
    }

    /**
     * Replays membership edits and a checked selection at the replacement point. The shadow has
     * one scalar ID per member, including empty members. No inserted tensor is inspected, so its
     * primal computation and pullback can both be confined to the selected dense branch.
     */
    public static Selection selectEdited(Port point, List<Edit> edits, Port position, Supplier<String> temporary) {
        if (!(point.type() instanceof ValueType.Sequence sequence) || !CollectionAdjoints.hasFloatingMembers(sequence))
            throw new IllegalArgumentException("Sequence selection adjoint requires a floating tensor sequence");
        var length = StructuredOps.sequenceLength(temporary.get(), point);
        var ids = StructuredOps.kernel(length.outputs(), List.of(temporary.get()), operands ->
                List.of(RuntimeShapeOps.iota(operands.getFirst())));
        var split = StructuredOps.split(temporary.get(), ids.outputs().getFirst(), Optional.empty(), 0, false);
        var steps = new ArrayList<Step>(List.of(length, ids, split));
        var shadow = split.outputs().getFirst();
        long insertion = 0;
        for (var edit : edits) {
            var next = switch (edit.kind()) {
                case SEQUENCE_INSERT -> {
                    long tag = --insertion;
                    var id = StructuredOps.kernel(List.of(), List.of(temporary.get()), _ -> List.of(integer(tag)));
                    steps.add(id);
                    yield StructuredOps.sequenceInsert(temporary.get(), shadow, id.outputs().getFirst(), edit.position());
                }
                case SEQUENCE_ERASE -> StructuredOps.sequenceErase(temporary.get(), shadow, edit.position());
                default -> throw new AssertionError(edit.kind());
            };
            steps.add(next);
            shadow = next.outputs().getFirst();
        }
        var selected = StructuredOps.sequenceAt(temporary.get(), shadow, position);
        steps.add(selected);
        var origin = selected.outputs().getFirst();
        var layout = CollectionAdjoints.sequenceLayout(point.name(), sequence,
                List.of(temporary.get(), temporary.get(), temporary.get()));
        var member = StructuredOps.sequenceAt(temporary.get(), point, origin);
        var offsets = layout.outputs().getFirst();
        var metadata = StructuredOps.kernel(List.of(member.outputs().getFirst(), offsets, origin),
                List.of(temporary.get(), temporary.get()), operands -> {
                    var row = operands.getFirst();
                    var start = operands.get(1).gather(operands.getLast(), 0);
                    return List.of(RuntimeShapeOps.iota(RuntimeAutograd.elements(row)).add(start).expandDims(1),
                            RuntimeShapeOps.shape(row));
                });
        if (insertion == 0) {
            steps.addAll(List.of(layout, member, metadata));
            return new Selection(steps, origin, metadata.outputs().getFirst(), metadata.outputs().getLast(), Optional.empty());
        }
        var original = StructuredOps.kernel(List.of(origin), List.of(temporary.get()), operands ->
                List.of(operands.getFirst().greaterOrEqual(integer(0))));
        var empty = StructuredOps.kernel(List.of(), List.of(temporary.get(), temporary.get()), _ -> List.of(
                Tensor.full(Shape.of(0, 1), ScalarValue.int64(0)), Tensor.full(Shape.of(0), ScalarValue.int64(0))));
        var branch = StructuredOps.conditional(original.outputs().getFirst(),
                StructuredOps.region(List.of(), List.of(point, origin), List.of(layout, member, metadata), metadata.outputs()),
                StructuredOps.region(List.of(), List.of(), List.of(empty), empty.outputs()),
                List.of(temporary.get(), temporary.get()));
        steps.addAll(List.of(original, branch));
        return new Selection(steps, origin, branch.outputs().getFirst(), branch.outputs().getLast(),
                Optional.of(original.outputs().getFirst()));
    }

    /** A half-open interval of packed lane addresses and its closed, lazily evaluated flattened values. */
    public record Segment(Tensor start, Tensor end, List<Tensor> operands, FunctionBody lanes) {
        public Segment {
            operands = List.copyOf(operands);
            if (lanes.outputs().size() != 1 || !lanes.inputDescriptors().equals(operands.stream().map(Tensor::descriptor).toList())
                    || !lanes.outputs().getFirst().descriptor().shape().isRanked()
                    || lanes.outputs().getFirst().descriptor().shape().rank() != 1)
                throw new IllegalArgumentException("A packed segment needs a closed vector computation");
        }
    }

    /** Computes the exclusive end of a member's lane interval, rejecting negative starts and signed overflow. */
    public static Tensor segmentEnd(Tensor member, Tensor start) {
        var descriptor = start.descriptor();
        if (descriptor.dataType() != DataType.INT64 || descriptor.hasLogicalFormat() || !descriptor.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException("Packed address prefix must be a scalar INT64");
        var zero = integer(0);
        var count = RuntimeAutograd.elements(member);
        var invalid = start.lessThan(zero).logicalOr(count.greaterThan(integer(Long.MAX_VALUE).sub(start.maximum(zero))));
        return start.add(count).add(Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0));
    }

    /** Builds lane addresses in member order using a checked exclusive end from {@link #segmentEnd}. */
    public static Tensor segmentAddresses(Tensor member, Tensor start, Tensor end) {
        var addresses = RuntimeShapeOps.iota(end.sub(start)).add(start);
        return RuntimeShapeOps.reshape(addresses, RuntimeShapeOps.shape(member), true, member.descriptor().shape());
    }

    /** Selects global lane addresses and restores the exact address tensor geometry. */
    public static Tensor projectAddresses(Tensor values, Tensor addresses) {
        var data = PackedSequenceOps.flatten(values);
        var selected = data.gatherNd(PackedSequenceOps.flatten(addresses).expandDims(1));
        return RuntimeShapeOps.reshape(selected, RuntimeShapeOps.shape(addresses), true, addresses.descriptor().shape());
    }

    /**
     * Restores the address tensor's shape with lanes from adjacent, ordered source intervals.
     * Only sources contributing at least one address enter the primal or pullback. For a selection
     * known to come from a single member, all addresses belong to the same interval.
     */
    public static Tensor projectSegments(Tensor addresses, List<Segment> sources, boolean singleMember) {
        if (sources.isEmpty()) throw new IllegalArgumentException("Packed projection needs at least one source");
        var shape = RuntimeShapeOps.shape(addresses);
        var indices = PackedSequenceOps.flatten(addresses);
        var type = sources.getFirst().lanes().outputDescriptors().getFirst().dataType();
        if (singleMember) {
            var deps = selectionOperands(indices, null, sources, Function.identity());
            var selected = branch(RuntimeAutograd.elements(indices).greaterThan(integer(0)), deps, bindings -> {
                var local = bindings.apply(indices);
                return choose(local, local.max(0), sources, bindings);
            }, _ -> Tensor.full(Shape.of(0), ScalarValue.zero(type)));
            return RuntimeShapeOps.reshape(selected, shape, true);
        }
        var parts = new Tensor[sources.size()];
        for (int i = 0; i < parts.length; i++) {
            var source = sources.get(i);
            var mask = indices.greaterOrEqual(source.start()).logicalAnd(indices.lessThan(source.end()));
            var live = mask.cast(DataType.INT64).sum(0).greaterThan(integer(0));
            var deps = new LinkedHashSet<>(source.operands());
            deps.add(source.start());
            deps.add(source.end());
            parts[i] = branch(live, deps, bindings -> lanes(source, bindings), bindings ->
                    RuntimeShapeOps.full(bindings.apply(source.end()).sub(bindings.apply(source.start())).expandDims(0),
                            ScalarValue.zero(type)));
        }
        return PackedSequenceOps.gatherMember(parts.length == 1 ? parts[0] : Tensor.concat(0, parts),
                indices.expandDims(1), shape);
    }

    private static Tensor choose(Tensor indices, Tensor representative, List<Segment> sources, Function<Tensor, Tensor> scope) {
        if (sources.size() == 1) {
            var source = sources.getFirst();
            return lanes(source, scope).gatherNd(indices.sub(scope.apply(source.start())).expandDims(1));
        }
        int middle = sources.size() / 2;
        var operands = selectionOperands(indices, representative, sources, scope);
        return branch(representative.lessThan(scope.apply(sources.get(middle).start())), operands,
                bindings -> choose(bindings.apply(indices), bindings.apply(representative), sources.subList(0, middle),
                        scope.andThen(bindings)),
                bindings -> choose(bindings.apply(indices), bindings.apply(representative), sources.subList(middle, sources.size()),
                        scope.andThen(bindings)));
    }

    private static LinkedHashSet<Tensor> selectionOperands(Tensor indices, Tensor representative,
                                                            List<Segment> sources, Function<Tensor, Tensor> scope) {
        var operands = new LinkedHashSet<Tensor>();
        operands.add(indices);
        if (representative != null) operands.add(representative);
        for (var source : sources) {
            operands.add(scope.apply(source.start()));
            for (var capture : source.operands()) operands.add(scope.apply(capture));
        }
        return operands;
    }

    private static Tensor lanes(Segment source, Function<Tensor, Tensor> scope) {
        return TensorExpressions.inline(source.lanes(), source.operands().stream().map(scope).toList()).getFirst();
    }

    /** A closed sequence member computation and its lexical bindings. */
    public record Member(List<Tensor> operands, FunctionBody member) {
        public Member {
            operands = List.copyOf(operands);
            if (member.outputs().size() != 1 || !member.inputDescriptors().equals(operands.stream().map(Tensor::descriptor).toList()))
                throw new IllegalArgumentException("A sequence member needs one closed result");
        }
    }

    /** Lazily chooses the checked original member or a negative insertion ID produced by {@link #selectEdited}. */
    public static Tensor projectEdited(Tensor original, Tensor origin, Tensor packed, Tensor coordinates, Tensor shape,
                                       List<Member> inserted) {
        if (inserted.isEmpty()) return PackedSequenceOps.gatherMember(packed, coordinates, shape);
        var operands = memberOperands(origin, inserted, Function.identity());
        operands.add(packed);
        operands.add(coordinates);
        operands.add(shape);
        return branch(original, operands,
                bindings -> PackedSequenceOps.gatherMember(bindings.apply(packed), bindings.apply(coordinates), bindings.apply(shape)),
                bindings -> select(integer(-1).sub(bindings.apply(origin)), inserted, 0, bindings));
    }

    /** Evaluates the member at an already checked zero-based candidate ID. */
    public static Tensor selectMember(Tensor candidate, List<Member> members) {
        if (members.isEmpty()) throw new IllegalArgumentException("Native member selection needs candidates");
        return select(candidate, members, 0, Function.identity());
    }

    private static Tensor select(Tensor candidate, List<Member> values, int offset, Function<Tensor, Tensor> scope) {
        if (values.size() == 1) {
            var value = values.getFirst();
            return TensorExpressions.inline(value.member(), value.operands().stream().map(scope).toList()).getFirst();
        }
        int middle = values.size() / 2;
        return branch(candidate.lessThan(integer(offset + middle)), memberOperands(candidate, values, scope),
                bindings -> select(bindings.apply(candidate), values.subList(0, middle), offset, scope.andThen(bindings)),
                bindings -> select(bindings.apply(candidate), values.subList(middle, values.size()), offset + middle, scope.andThen(bindings)));
    }

    private static LinkedHashSet<Tensor> memberOperands(Tensor candidate, List<Member> values, Function<Tensor, Tensor> scope) {
        var operands = new LinkedHashSet<Tensor>();
        operands.add(candidate);
        for (var value : values)
            for (var capture : value.operands()) operands.add(scope.apply(capture));
        return operands;
    }

    private static Tensor branch(Tensor predicate, LinkedHashSet<Tensor> operands,
                                 Function<Function<Tensor, Tensor>, Tensor> yes, Function<Function<Tensor, Tensor>, Tensor> no) {
        var actuals = List.copyOf(operands);
        return RuntimeControlOps.conditional(predicate, actuals, branch(actuals, yes), branch(actuals, no)).getFirst();
    }

    private static FunctionBody branch(List<Tensor> actuals, Function<Function<Tensor, Tensor>, Tensor> build) {
        var formals = new ArrayList<Tensor>(actuals.size());
        var byIdentity = new IdentityHashMap<Tensor, Tensor>(actuals.size());
        for (var actual : actuals) {
            var formal = Tensor.input(actual.descriptor());
            byIdentity.put(actual, formal);
            formals.add(formal);
        }
        return FunctionBody.recomputing(formals, List.of(build.apply(byIdentity::get)));
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
