package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints.Packed;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/** Tensor expressions for the member-major sequence layout used by {@link CollectionAdjoints}. */
public final class PackedSequenceOps {
    private PackedSequenceOps() {}

    private record Member(Tensor lanes, Tensor size, Tensor dimensions, Tensor rank) {}
    private record Column(Tensor values, Tensor offsets) {}

    /** Packs an empty sequence of the given lane type. */
    public static Packed empty(DataType type) {
        return empty(new TensorDescriptor(type, Shape.scalar()));
    }

    /** Packs an empty sequence while keeping the descriptor's logical element type; its shape is ignored. */
    public static Packed empty(TensorDescriptor element) {
        var origin = integer(0).expandDims(0);
        return new Packed(filledLane(element, Shape.of(0)), origin, emptyShape(), origin);
    }

    /** Packs members in order, retaining each member's actual shape, including scalars and empty tensors. */
    public static Packed construct(DataType type, List<Tensor> members) {
        return construct(new TensorDescriptor(type, Shape.scalar()), members);
    }

    /** Packs identically typed members, preserving logical element formats and concrete member shapes. */
    public static Packed construct(TensorDescriptor element, List<Tensor> members) {
        int count = members.size();
        if (count == 0) return empty(element);
        var lanes = new Tensor[count];
        var sizes = new Tensor[count];
        var shapes = new Tensor[count];
        var ranks = new Tensor[count];
        for (int i = 0; i < count; i++) {
            var value = members.get(i);
            if (!element.hasSameElementType(value.descriptor()))
                throw new IllegalArgumentException("Packed sequence members must share an element type");
            var member = member(value);
            lanes[i] = member.lanes();
            sizes[i] = member.size().expandDims(0);
            shapes[i] = member.dimensions();
            ranks[i] = member.rank().expandDims(0);
        }
        return new Packed(join(lanes), prefix(sizes), join(shapes), prefix(ranks));
    }

    /** Returns the number of members from the lane prefix offsets, including members with no lanes. */
    public static Tensor length(Tensor offsets) { return elements(offsets).sub(integer(1)); }

    /** Returns the common member count of packed columns, rejecting unequal lengths before any row is selected. */
    public static Tensor commonLength(List<Tensor> offsets) {
        var count = length(offsets.getFirst());
        if (offsets.size() == 1) return count;
        var mismatch = count.notEqualTo(length(offsets.get(1)));
        for (int i = 2; i < offsets.size(); i++) mismatch = mismatch.logicalOr(count.notEqualTo(length(offsets.get(i))));
        return count.add(checkedZero(mismatch));
    }

    /**
     * Maps a closed dense function over equally long packed columns. The row formals are
     * the selected members followed by unchanged captures. Each result has its own packed
     * column; neither the row function nor its members are evaluated for empty input.
     */
    public static List<Packed> map(List<Packed> columns, List<Tensor> captures, FunctionBody row) {
        return List.copyOf(columns(mapFields(columns, captures, row, null), row.outputs().size()));
    }

    /** Mapped columns followed by the RNG state after exactly the executed rows. */
    public record RandomMap(List<Packed> columns, GraphRngState nextState) {
        public RandomMap {
            columns = List.copyOf(columns);
            Objects.requireNonNull(nextState, "nextState");
        }

        /** Ordered result and tape ports for a separate same-point adjoint; excludes the final RNG update. */
        public List<Tensor> recordedPrimals() {
            var source = nextState.tensor().provenance().orElseThrow(
                    () -> new IllegalStateException("Recorded map requires the next token of a packed loop"));
            var invocation = source.producer();
            if (!(invocation.operation() instanceof StructuredOperation.RuntimeLoop)
                    || columns.stream().anyMatch(column -> column.data().provenance().orElseThrow().producer() != invocation))
                throw new IllegalStateException("Recorded map tensors must come from one packed loop");
            var values = new ArrayList<>(invocation.outputs());
            values.remove(source.outputIndex());
            return Collections.unmodifiableList(values);
        }

        /** Routes values published by the same map invocation to the native derivative. */
        public Map<Tensor, Tensor> bindRecordedPrimals(List<Tensor> values) {
            var sources = recordedPrimals();
            if (values.size() != sources.size())
                throw new IllegalArgumentException("Recorded packed map primal has a different port count");
            var result = new IdentityHashMap<Tensor, Tensor>(sources.size());
            for (int i = 0; i < sources.size(); i++) result.put(sources.get(i), Objects.requireNonNull(values.get(i), "primal"));
            return Collections.unmodifiableMap(result);
        }
    }

    /**
     * Maps ragged rows with an explicit RNG carry. The last row formal and result are
     * the incoming and outgoing RNG token. Reverse mode reuses the concrete loop tape;
     * neither a cotangent nor an empty input advances the state.
     */
    public static RandomMap mapWithRandom(List<Packed> columns, List<Tensor> captures, FunctionBody row, GraphRngState start) {
        var fields = mapFields(columns, captures, row, start.tensor());
        return new RandomMap(columns(fields, row.outputs().size() - 1), GraphRngState.fromTensor(fields.getLast()));
    }

    private static List<Tensor> mapFields(List<Packed> columns, List<Tensor> captures, FunctionBody row, Tensor start) {
        int count = columns.size();
        int rngSlots = start == null ? 0 : 1;
        int outputCount = row.outputs().size() - rngSlots;
        if (count == 0 || row.formals().size() != count + captures.size() + rngSlots || outputCount < 1)
            throw new IllegalArgumentException("Packed map requires at least one sequence and matching row formals and results");
        if (start != null && (!start.descriptor().equals(row.inputDescriptors().getLast())
                || !start.descriptor().equals(row.outputDescriptors().getLast())))
            throw new IllegalArgumentException("Packed map body must thread its INT64[2] RNG token");
        var iteration = Tensor.input(DataType.INT64, Shape.scalar());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var formals = new ArrayList<Tensor>(List.of(iteration, condition));
        var initial = new ArrayList<Tensor>(4 * outputCount + rngSlots);
        for (int i = 0; i < outputCount; i++) addFields(initial, empty(row.outputs().get(i).descriptor()));
        for (var value : initial)
            formals.add(Tensor.input(value.descriptor().withShape(
                    Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())))));
        Tensor counter = null;
        if (start != null) {
            counter = Tensor.input(start.descriptor());
            initial.add(start);
            formals.add(counter);
        }
        var actuals = new ArrayList<Tensor>(4 * count + captures.size());
        columns.forEach(column -> addFields(actuals, column));
        actuals.addAll(captures);
        var locals = actuals.stream().map(value -> Tensor.input(value.descriptor())).toList();
        formals.addAll(locals);
        var arguments = new ArrayList<Tensor>(row.formals().size());
        for (int i = 0; i < count; i++) {
            var formal = row.formals().get(i);
            var type = formal.descriptor();
            var column = fields(locals, i * 4);
            if (!type.hasSameElementType(column.data().descriptor()))
                throw new IllegalArgumentException("Packed map member type differs from its row formal at " + i);
            var lanes = row(column.data(), column.offsets(), iteration);
            var shape = row(column.dimensions(), column.shapeOffsets(), iteration);
            if (type.shape().isRanked()) shape = rankVector(shape, type.shape().rank());
            arguments.add(RuntimeShapeOps.reshape(lanes, shape, true, type.shape()));
        }
        for (int i = 0; i < captures.size(); i++) {
            var capture = locals.get(4 * count + i);
            if (!capture.descriptor().equals(row.inputDescriptors().get(count + i)))
                throw new IllegalArgumentException("Packed map capture descriptor differs from its row formal at " + i);
            arguments.add(capture);
        }
        if (counter != null) arguments.add(counter);
        var outputs = TensorExpressions.inline(row, arguments);
        var next = new ArrayList<Tensor>(initial.size() + 1);
        next.add(condition);
        for (int i = 0; i < outputCount; i++)
            addFields(next, insert(fields(formals, 2 + i * 4), outputs.get(i), Optional.empty()));
        if (counter != null) next.add(outputs.getLast());
        var body = FunctionBody.recomputing(formals, next);
        var limit = commonLength(columns.stream().map(Packed::offsets).toList());
        return RuntimeControlOps.loop(limit, Tensor.scalar(ScalarValue.bool(true)), initial, actuals, body, true, false);
    }

    private static List<Packed> columns(List<Tensor> fields, int count) {
        var result = new ArrayList<Packed>(count);
        for (int i = 0; i < count; i++) result.add(fields(fields, i * 4));
        return result;
    }

    private static void addFields(List<Tensor> fields, Packed column) {
        fields.add(column.data());
        fields.add(column.offsets());
        fields.add(column.dimensions());
        fields.add(column.shapeOffsets());
    }

    private static Packed fields(List<Tensor> fields, int start) {
        return new Packed(fields.get(start), fields.get(start + 1), fields.get(start + 2), fields.get(start + 3));
    }

    /** Unwraps a packed optional sequence. Even a shape-only consumer must reject an absent value. */
    public static Packed requirePresent(Packed packed, Tensor present) {
        if (present.descriptor().dataType() != DataType.BOOL || !present.descriptor().shape().equals(Shape.scalar()))
            throw new IllegalArgumentException("Sequence presence must be a scalar BOOL");
        var check = checkedZero(present.logicalNot());
        return new Packed(presentField(packed.data(), check), presentField(packed.offsets(), check),
                presentField(packed.dimensions(), check), presentField(packed.shapeOffsets(), check));
    }

    private static Tensor presentField(Tensor field, Tensor check) {
        // A known extent would let a shape-only consumer bypass the runtime presence check.
        var vector = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        return RuntimeShapeOps.reshape(field, RuntimeShapeOps.shape(field).add(check), true, vector);
    }

    /** Selects a member, with {@code -1} for unknown expected rank or a nonnegative expected rank. */
    public static Tensor at(Packed packed, Tensor position, int expectedRank) {
        var index = position(position, length(packed.offsets()), false);
        var lanes = row(packed.data(), packed.offsets(), index);
        var shape = row(packed.dimensions(), packed.shapeOffsets(), index);
        if (expectedRank >= 0) shape = rankVector(shape, expectedRank);
        return RuntimeShapeOps.reshape(lanes, shape, true);
    }

    static List<Tensor> selectSequence(List<Tensor> fields, Tensor position) {
        var index = position(position, length(fields.getLast()), false);
        var one = integer(1);
        var result = new ArrayList<Tensor>(fields.subList(0, fields.size() - 1));
        var first = index;
        var last = index.add(one);
        for (int level = fields.size() - 1; level >= 4; level--) {
            var offsets = fields.get(level);
            var begin = offsets.gather(first, 0);
            var end = offsets.gather(last, 0);
            if (level != fields.size() - 1) result.set(level, slice(offsets, first, last.add(one)).sub(begin));
            first = begin;
            last = end;
        }
        for (int column = 0; column <= 2; column += 2) {
            var offsets = fields.get(column + 1);
            var begin = offsets.gather(first, 0);
            result.set(column, slice(fields.get(column), begin, offsets.gather(last, 0)));
            result.set(column + 1, slice(offsets, first, last.add(one)).sub(begin));
        }
        return result;
    }

    /** Flattens a member in logical row-major order, preserving empty and scalar members. */
    public static Tensor flatten(Tensor member) {
        return flatten(member, null);
    }

    /** Gathers packed lanes by one-column INT64 coordinates and restores the actual output shape. */
    public static Tensor gatherMember(Tensor lanes, Tensor coordinates, Tensor shape) {
        return RuntimeShapeOps.reshape(lanes.gatherNd(coordinates), shape, true);
    }

    private static Tensor rankVector(Tensor shape, int rank) {
        return RuntimeShapeOps.reshape(shape, integer(rank).expandDims(0), true, Shape.of(rank));
    }

    /** Inserts before the supplied position, or appends when no position is given. */
    public static Packed insert(Packed packed, Tensor value, Optional<Tensor> position) {
        if (!value.descriptor().hasSameElementType(packed.data().descriptor()))
            throw new IllegalArgumentException("Packed sequence members must share an element type");
        var member = member(value);
        if (position.isEmpty()) return columns(
                append(packed.data(), packed.offsets(), member.lanes(), member.size()),
                append(packed.dimensions(), packed.shapeOffsets(), member.dimensions(), member.rank()));
        var at = position(position.orElseThrow(), length(packed.offsets()), true);
        return columns(insert(packed.data(), packed.offsets(), member.lanes(), member.size(), at),
                insert(packed.dimensions(), packed.shapeOffsets(), member.dimensions(), member.rank(), at));
    }

    /** Erases the supplied position, or the final member when no position is given. */
    public static Packed erase(Packed packed, Optional<Tensor> position) {
        var at = position(position.orElseGet(() -> integer(-1)), length(packed.offsets()), false);
        return columns(erase(packed.data(), packed.offsets(), at), erase(packed.dimensions(), packed.shapeOffsets(), at));
    }

    /** Concatenates or stacks a nonempty sequence along an axis, allowing runtime member ranks and extents. */
    public static Tensor concat(Packed packed, int axis, boolean stack) {
        var zero = integer(0);
        var one = integer(1);
        var count = length(packed.offsets());
        var nonempty = checkedZero(count.lessThan(one));
        var rank = packed.shapeOffsets().gather(one.add(nonempty), 0);
        var resultRank = stack ? rank.add(one) : rank;
        var selected = axis < 0 ? resultRank.add(integer(axis)) : integer(axis);
        var check = checkedZero(selected.lessThan(zero).logicalOr(selected.greaterOrEqual(resultRank)));
        var shapeStarts = slice(packed.shapeOffsets(), zero, count);
        var ranks = slice(packed.shapeOffsets(), one, integer(Long.MAX_VALUE)).sub(shapeStarts);
        check = check.add(checkedZero(ranks.notEqualTo(rank).any()));
        // Gather dimension columns without slicing out an empty prefix or suffix.
        // The sentinel keeps the gather admissible for a sequence of scalars.
        var dimensions = join(packed.dimensions(), one.expandDims(0));
        var dimensionCount = elements(packed.dimensions());
        var shapeLanes = RuntimeShapeOps.iota(dimensionCount.add(one).add(check));
        var safeRank = rank.maximum(one);
        var dimension = shapeLanes.sub(divide(shapeLanes, safeRank).mul(safeRank));
        var mismatch = dimensions.notEqualTo(dimensions.gather(dimension, 0)).logicalAnd(shapeLanes.lessThan(dimensionCount));
        if (!stack) mismatch = mismatch.logicalAnd(dimension.notEqualTo(selected));
        check = check.add(checkedZero(mismatch.any()));

        Tensor starts = null;
        Tensor ends = null;
        Tensor extent = count;
        if (!stack) {
            var widths = packed.dimensions().gather(shapeStarts.add(selected).add(check), 0);
            ends = widths.cumSum(0);
            extent = ends.gather(count.sub(one), 0);
            if (axis != 0) {
                var members = RuntimeShapeOps.iota(count);
                starts = Tensor.where(members.equalTo(zero), zero, ends.gather(members.sub(one).maximum(zero), 0));
            }
        }
        var axes = RuntimeShapeOps.iota(resultRank.add(check));
        var inputAxes = stack ? axes.sub(axes.greaterOrEqual(selected).cast(DataType.INT64)).maximum(zero) : axes;
        var shape = Tensor.where(axes.equalTo(selected), extent, dimensions.gather(inputAxes, 0));
        Tensor lanes;
        if (axis == 0) {
            lanes = Tensor.where(check.equalTo(zero), packed.data(),
                    filledLane(packed.data().descriptor(), Shape.scalar()));
        } else {
            var size = elements(packed.data());
            var inner = Tensor.where(axes.greaterThan(selected), shape, one).prod().maximum(one);
            var rowWidth = extent.mul(inner).maximum(one);
            var result = RuntimeShapeOps.iota(size.add(check));
            var row = divide(result, rowWidth);
            var inRow = result.sub(row.mul(rowWidth));
            var onAxis = divide(inRow, inner);
            Tensor member;
            Tensor widthInLanes;
            Tensor memberStart;
            if (stack) {
                member = onAxis;
                widthInLanes = inner;
                memberStart = member.mul(inner);
            } else {
                // Empty members may share a start; summing their markers skips all of them.
                // When the tensor has no lanes, do not allocate even one full axis of markers.
                var activeExtent = Tensor.where(size.equalTo(zero), zero, extent);
                var flags = RuntimeShapeOps.full(activeExtent.add(one).expandDims(0), ScalarValue.int64(0))
                        .scatterNd(starts.minimum(activeExtent).expandDims(1),
                                RuntimeShapeOps.full(count.expandDims(0), ScalarValue.int64(1)), ScatterReduction.ADD);
                member = slice(flags, zero, activeExtent).cumSum(0).sub(one).gather(onAxis, 0);
                memberStart = starts.gather(member, 0).mul(inner);
                var memberEnd = ends.gather(member, 0).mul(inner);
                widthInLanes = memberEnd.sub(memberStart);
            }
            var addresses = packed.offsets().gather(member, 0).add(row.mul(widthInLanes)).add(inRow.sub(memberStart));
            lanes = packed.data().gatherNd(addresses.expandDims(1));
        }
        return RuntimeShapeOps.reshape(lanes, shape, true);
    }

    // Padding values are never observed. In particular E8M0 has no zero code.
    static Tensor filledLane(TensorDescriptor element, Shape shape) {
        var narrow = element.narrowInteger().orElse(null);
        if (narrow != null)
            return new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow),
                    List.of(Tensor.full(shape, ScalarValue.int32(0)))).output(0);
        var encoded = element.encodedDataType().orElse(null);
        if (encoded != null) {
            var value = encoded.unsigned() ? ScalarValue.int64(0) : ScalarValue.float32(1);
            return EncodedOps.cast(Tensor.full(shape, value), encoded, null, true, CastRounding.UP);
        }
        return Tensor.full(shape, ScalarValue.zero(element.dataType()));
    }

    private static Member member(Tensor value) {
        var size = elements(value);
        var shape = RuntimeShapeOps.shape(value);
        return new Member(flatten(value, size), size, shape, elements(shape));
    }

    private static Tensor flatten(Tensor value, Tensor size) {
        var shape = value.descriptor().shape();
        if (shape.isRanked() && shape.rank() == 1) return value;
        var count = shape.knownElementCount();
        if (count.isPresent()) return value.reshape(Shape.of(count.getAsLong()));
        return RuntimeShapeOps.reshape(value, (size == null ? elements(value) : size).expandDims(0), true);
    }

    private static Packed columns(Column lanes, Column shapes) {
        return new Packed(lanes.values(), lanes.offsets(), shapes.values(), shapes.offsets());
    }

    private static Column append(Tensor values, Tensor offsets, Tensor member, Tensor size) {
        return new Column(join(values, member), join(offsets, elements(values).add(size).expandDims(0)));
    }

    private static Column insert(Tensor values, Tensor offsets, Tensor member, Tensor size, Tensor at) {
        var start = offsets.gather(at, 0);
        return new Column(join(slice(values, integer(0), start), member, slice(values, start, integer(Long.MAX_VALUE))),
                join(slice(offsets, integer(0), at), start.expandDims(0), start.add(size).expandDims(0),
                        slice(offsets, at.add(integer(1)), integer(Long.MAX_VALUE)).add(size)));
    }

    private static Column erase(Tensor values, Tensor offsets, Tensor at) {
        var start = offsets.gather(at, 0);
        var end = offsets.gather(at.add(integer(1)), 0);
        return new Column(join(slice(values, integer(0), start), slice(values, end, integer(Long.MAX_VALUE))),
                join(slice(offsets, integer(0), at), start.expandDims(0),
                        slice(offsets, at.add(integer(2)), integer(Long.MAX_VALUE)).sub(end.sub(start))));
    }

    private static Tensor row(Tensor values, Tensor offsets, Tensor index) {
        return slice(values, offsets.gather(index, 0), offsets.gather(index.add(integer(1)), 0));
    }

    static Tensor position(Tensor value, Tensor count, boolean insert) {
        var descriptor = value.descriptor();
        var dtype = descriptor.dataType();
        if (descriptor.hasLogicalFormat() || dtype != DataType.INT32 && dtype != DataType.INT64)
            throw new IllegalArgumentException("Sequence position must be INT32 or INT64");
        var shape = descriptor.shape();
        var unit = Shape.of(1);
        if (shape.isRanked() && (shape.rank() > 1 || shape.rank() == 1 && shape.dimension(0).staticSize().orElse(1) != 1))
            throw new IllegalArgumentException("Sequence position must be scalar or a one-element vector");
        var index = shape.equals(Shape.scalar()) ? value : shape.equals(unit) ? value.squeeze(0)
                : RuntimeShapeOps.reshape(value, emptyShape(), true);
        if (dtype != DataType.INT64) index = index.cast(DataType.INT64);
        var zero = integer(0);
        var normalized = Tensor.where(index.lessThan(zero), index.add(count), index);
        var invalid = normalized.lessThan(zero).logicalOr(insert ? normalized.greaterThan(count) : normalized.greaterOrEqual(count));
        if (!shape.isRanked()) invalid = invalid.logicalOr(elements(RuntimeShapeOps.shape(value)).greaterThan(integer(1)));
        return normalized.add(checkedZero(invalid));
    }

    private static Tensor prefix(Tensor[] extents) {
        var sizes = join(extents);
        return join(integer(0).expandDims(0), extents.length == 1 ? sizes : sizes.cumSum(0));
    }

    private static Tensor slice(Tensor input, Tensor start, Tensor end) {
        return RuntimeShapeOps.slice(input, start.expandDims(0), end.expandDims(0), null, null);
    }

    private static Tensor join(Tensor... tensors) { return tensors.length == 1 ? tensors[0] : Tensor.concat(0, tensors); }
    private static Tensor elements(Tensor value) { return RuntimeAutograd.elements(value); }
    private static Tensor emptyShape() { return Tensor.full(Shape.of(0), ScalarValue.int64(0)); }
    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    static Tensor checkedZero(Tensor invalid) {
        return integer(0).expandDims(0).gather(invalid.cast(DataType.INT64), 0);
    }
    private static Tensor divide(Tensor a, Tensor b) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(a, b)).output(0);
    }
}
