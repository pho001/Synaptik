package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TopKResult;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.function.Function;

/**
 * Tensor operations whose bounds, result shape, or selection parameters can be supplied as data.
 * Descriptors describe what is known before execution; actual parameters are checked during
 * specialization, even when a consumer only observes a result's shape.
 */
public final class RuntimeShapeOps {
    private RuntimeShapeOps() {}

    /** Returns a rank-one INT64 tensor of the actual extents, including an empty vector for a scalar. */
    public static Tensor shape(Tensor input) {
        var source = input.provenance().orElse(null);
        if (source != null && source.producer().operation() instanceof Operation.RuntimeGridSample sample) {
            // Cotangent validation and shape-only consumers do not need a forward sample.
            var operands = source.producer().inputs();
            return GridSampleOps.sampleExtents(operands.getFirst(), operands.getLast(), sample.padding());
        }
        return shape(input, 0, Integer.MAX_VALUE);
    }

    /** Returns the selected extent interval, with negative bounds relative to rank and clamping to {@code [0, rank]}. */
    public static Tensor shape(Tensor input, int start, int end) {
        var shape = input.descriptor().shape();
        if (shape.isRanked()) {
            start = clamp(start, shape.rank());
            end = Math.max(start, clamp(end, shape.rank()));
        }
        return output(new IndexOperation.ShapeOf(start, end), input);
    }

    /** Returns one actual extent as an INT64 scalar; negative axes count from the end. */
    public static Tensor extent(Tensor input, int axis) {
        var descriptor = input.descriptor().shape();
        if (descriptor.isRanked()) {
            int at = descriptor.normalizeAxis(axis);
            var fixed = descriptor.dimension(at).staticSize();
            return fixed.isPresent() ? Tensor.scalar(ScalarValue.int64(fixed.getAsLong())) : shape(input, at, at + 1).squeeze(0);
        }
        var extents = shape(input);
        var requested = ScalarValue.int64(axis);
        if (axis >= 0) return extents.gather(Tensor.scalar(requested), 0);
        var rank = extent(extents, 0);
        var relative = rank.add(requested);
        // A too-negative axis must still fail in a reader that accepts negative Gather coordinates.
        var at = Tensor.where(relative.lessThan(Tensor.scalar(ScalarValue.int64(0))), rank, relative);
        return extents.gather(at, 0);
    }

    /**
     * Flattens to a matrix by multiplying the extents before and from a split axis.
     * Negative axes are relative to the actual rank; a split at that rank gives one column.
     * @param input source tensor
     * @param axis split position
     * @return matrix in the original element order and dtype
     */
    public static Tensor flatten(Tensor input, int axis) {
        return flatten(input, axis, true);
    }

    static Tensor flatten(Tensor input, int axis, boolean allowEnd) {
        var source = input.descriptor().shape();
        if (source.isRanked()) {
            int rank = source.rank();
            long split = axis < 0 ? (long) rank + axis : axis;
            if (split < 0 || split > rank || (!allowEnd && split == rank)) {
                throw new IndexOutOfBoundsException("Flatten axis " + axis + " is invalid for rank " + rank);
            }
            Dimension outer = new StaticDimension(1), inner = outer;
            for (int i = 0; i < rank; i++) {
                if (i < split) outer = DimensionExpressions.multiply(outer, source.dimension(i));
                else inner = DimensionExpressions.multiply(inner, source.dimension(i));
            }
            return input.reshape(Shape.ofDimensions(outer, inner));
        }
        if (axis == 0 && allowEnd) {
            // The empty prefix has extent one for every actual rank, including a scalar.
            var sizes = Tensor.stack(0, Tensor.scalar(ScalarValue.int64(1)), shape(input).prod());
            return reshape(input, sizes, true, Shape.ofDimensions(new StaticDimension(1),
                    DimensionExpressions.unknown(0, Optional.empty())));
        }
        var rank = extent(shape(input), 0);
        var scalarAxis = Tensor.scalar(ScalarValue.int64(axis));
        var split = axis < 0 ? rank.add(scalarAxis) : scalarAxis;
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var invalid = split.lessThan(zero).logicalOr(allowEnd ? split.greaterThan(rank) : split.greaterOrEqual(rank));
        var outer = shape(input, 0, axis).prod().add(IndexOps.checkedZero(invalid));
        var inner = shape(input, axis, Integer.MAX_VALUE).prod();
        return reshape(input, Tensor.stack(0, outer, inner), true);
    }

    /** Returns every axis from the signed start through the actual last axis, rejecting an empty suffix. */
    static Tensor suffixAxes(Tensor input, long axis) {
        var rank = extent(shape(input), 0);
        var requested = ScalarValue.int64(axis);
        var first = axis < 0 ? rank.add(requested) : Tensor.scalar(requested);
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var invalid = first.lessThan(zero).logicalOr(first.greaterOrEqual(rank));
        return iota(rank.sub(first).add(IndexOps.checkedZero(invalid))).add(first);
    }

    /** Splits around an existing axis without assuming that its signed position was normalized. */
    static AxisPartition partition(Tensor input, int axis) {
        if (axis == Integer.MAX_VALUE) throw new IndexOutOfBoundsException("Axis exceeds every supported tensor rank");
        return new AxisPartition(shape(input, 0, axis), extent(input, axis),
                axis == -1 ? null : shape(input, axis + 1, Integer.MAX_VALUE));
    }

    record AxisPartition(Tensor prefix, Tensor width, Tensor suffix) {
        Tensor outer() { return prefix.prod(); }
        Tensor inner() { return suffix == null ? Tensor.scalar(ScalarValue.int64(1)) : suffix.prod(); }
        Tensor matrixSizes() { return Tensor.stack(0, outer(), width, inner()); }
        Tensor excludingAxis() { return suffix == null ? prefix : Tensor.concat(0, prefix, suffix); }
        Tensor replacingAxis(Tensor size) {
            return suffix == null ? Tensor.concat(0, prefix, size) : Tensor.concat(0, prefix, size, suffix);
        }
    }

    private static int clamp(int bound, int rank) {
        return Math.clamp(bound < 0 ? bound + rank : bound, 0, rank);
    }

    /**
     * Reshapes to the sizes in a rank-one INT64 tensor. One {@code -1} may infer an extent;
     * when {@code allowZero} is false a zero copies the source extent at that axis. A
     * variable-length size vector produces an unranked descriptor, not a scalar descriptor.
     */
    public static Tensor reshape(Tensor input, Tensor sizes, boolean allowZero) {
        return reshape(input, sizes, allowZero, unknownShape(vectorLength(sizes)));
    }

    /** Reshapes with a known result descriptor; specialization must still validate the actual sizes. */
    public static Tensor reshape(Tensor input, Tensor sizes, boolean allowZero, Shape result) {
        return output(new Operation.ReshapeFromShape(result, allowZero), input, sizes);
    }

    /** Reshapes to descriptor-derived extents, with a single {@code null} entry denoting an inferred size. */
    public static Tensor descriptorReshape(Tensor input, Dimension[] requested, boolean allowZero) {
        var source = input.descriptor().shape();
        if (requested.length > 32) throw new IllegalArgumentException("Reshape rank must not exceed 32");
        var target = requested.clone();
        var zero = new StaticDimension(0);
        int inferred = -1;
        for (int axis = 0; axis < target.length; axis++) {
            var dimension = target[axis];
            if (dimension == null) {
                if (inferred >= 0) throw new IllegalArgumentException("Reshape accepts at most one inferred extent");
                inferred = axis;
                continue;
            }
            long minimum = DimensionExpressions.minimum(dimension);
            if (minimum < 0) throw new IllegalArgumentException("Symbolic Reshape extents must be nonnegative");
            if (allowZero || minimum > 0) continue;
            if (!source.isRanked())
                throw new IllegalArgumentException("Reshape zero-copy dimensions require a known source rank");
            if (dimension.equals(zero)) {
                if (axis >= source.rank())
                    throw new IllegalArgumentException("Reshape zero must name an existing source axis");
                target[axis] = source.dimension(axis);
            } else if (axis >= source.rank()) {
                // Outside the input rank the requested extent must be positive.
                target[axis] = DimensionExpressions.multiply(dimension, DimensionExpressions.exactDivide(dimension, dimension));
            } else {
                var copied = source.dimension(axis);
                if (!dimension.equals(copied) && !copied.equals(zero)) {
                    // The range has length one only when the requested extent is zero.
                    var copy = DimensionExpressions.rangeLength(dimension, 0, new StaticDimension(1), 0, 1);
                    target[axis] = DimensionExpressions.add(dimension, DimensionExpressions.multiply(copy, copied));
                }
            }
        }
        if (inferred < 0) return input.reshape(Shape.ofDimensions(target));
        if (!source.isRanked()) throw new IllegalArgumentException("Cannot infer a descriptor reshape extent from an unknown rank");
        var divisor = elementCount(Arrays.asList(target));
        target[inferred] = DimensionExpressions.exactDivide(elementCount(source), divisor);
        var shape = Shape.ofDimensions(target);
        return shape.isFullyStatic() ? input.reshape(shape) : output(new IndexOperation.ReshapeChecked(shape, inferred), input);
    }

    /** Returns the symbolic product of the extents of a ranked shape. */
    public static Dimension elementCount(Shape shape) {
        return elementCount(shape.dimensions());
    }

    private static Dimension elementCount(List<Dimension> dimensions) {
        var zero = new StaticDimension(0);
        if (dimensions.contains(zero)) return zero;
        Dimension count = new StaticDimension(1);
        for (var dimension : dimensions)
            if (dimension != null) count = DimensionExpressions.multiply(count, dimension);
        return count;
    }

    /**
     * Slices in the given axes without changing rank. Starts, ends, and any present axes
     * and steps must be equally long integer vectors. A null axes vector selects leading
     * axes in order; a null steps vector uses unit steps. All supplied steps must be nonzero.
     */
    public static Tensor slice(Tensor input, Tensor starts, Tensor ends, Tensor axes, Tensor steps) {
        var shape = input.descriptor().shape();
        Shape result = Shape.unranked();
        if (shape.isRanked()) {
            int count = vectorLength(starts);
            var dimensions = shape.dimensions().toArray(Dimension[]::new);
            int affected = count == 0 ? 0 : axes == null && count >= 0 ? Math.min(count, dimensions.length) : dimensions.length;
            for (int i = 0; i < affected; i++) dimensions[i] = sliceExtent(dimensions[i]);
            result = Shape.ofDimensions(dimensions);
        }
        return slice(input, starts, ends, axes, steps, result);
    }

    /** Slices with a known result descriptor instead of deriving one conservatively from the input descriptors. */
    public static Tensor slice(Tensor input, Tensor starts, Tensor ends, Tensor axes, Tensor steps, Shape result) {
        var op = new Operation.SliceFromBounds(result, axes != null, steps != null);
        var wideStarts = indices(starts);
        var wideEnds = indices(ends);
        var operands = axes == null
                ? steps == null ? List.of(input, wideStarts, wideEnds) : List.of(input, wideStarts, wideEnds, indices(steps))
                : steps == null ? List.of(input, wideStarts, wideEnds, indices(axes))
                        : List.of(input, wideStarts, wideEnds, indices(axes), indices(steps));
        return new TensorProducer(op, operands).output(0);
    }

    /** Tiles each actual axis by its corresponding nonnegative INT64 count. */
    public static Tensor tile(Tensor input, Tensor repeats) {
        var shape = input.descriptor().shape();
        int rank = shape.isRanked() ? shape.rank() : vectorLength(repeats);
        return output(new Operation.ShapeTransformFrom(unknownShape(rank), Operation.ShapeTransform.TILE), input, repeats);
    }

    /** Slices at boundaries described by extent expressions rather than by arbitrary runtime data. */
    public static Tensor descriptorSlice(Tensor input, List<Operation.SliceAxis> axes, Tensor starts, Tensor ends) {
        var dimensions = input.descriptor().shape().dimensions().toArray(Dimension[]::new);
        for (var selected : axes) {
            int axis = selected.axis();
            if (axis >= dimensions.length) throw new IllegalArgumentException("Slice axis is outside the input rank: " + axis);
            dimensions[axis] = sliceLength(dimensions[axis], selected);
        }
        var op = new Operation.SliceByDescriptor(Shape.ofDimensions(dimensions), axes);
        return op.hasBoundOperands() ? output(op, input, indices(starts), indices(ends)) : output(op, input);
    }

    /** Fills the actual extents in a rank-one INT64 tensor with an exact typed scalar. */
    public static Tensor full(Tensor sizes, ScalarValue value) {
        return full(sizes, value, unknownShape(vectorLength(sizes)));
    }

    /** Fills the actual sizes with a checked, known result descriptor. */
    public static Tensor full(Tensor sizes, ScalarValue value, Shape result) {
        return output(new Operation.FullFromShape(result, value), sizes);
    }

    /** Returns the zero-based INT64 indices below a nonnegative scalar INT64 length. */
    public static Tensor iota(Tensor length) {
        return iota(length, unknownShape(1));
    }

    /** Generates indices with a checked, known result descriptor. */
    public static Tensor iota(Tensor length, Shape result) {
        return output(new Operation.IotaFromSize(result), scalarVector(length));
    }

    /** Returns a scalar INT64 iota length, retaining the error on negative input in a portable range composition. */
    public static Tensor checkedIotaLength(Tensor length) {
        requireInt64Scalar(length);
        var invalid = length.lessThan(Tensor.scalar(ScalarValue.int64(0)));
        return length.add(IndexOps.checkedZero(invalid));
    }

    /**
     * Reduces along the axes in a rank-one INT64 tensor. Empty axes either select all axes or
     * skip the reduction step; a composite such as sum of squares still applies its pointwise steps.
     */
    public static Tensor reduce(Tensor input, Tensor axes, Operation.ReduceKind kind, boolean keepDimensions,
                                boolean noopWithEmptyAxes) {
        var shape = input.descriptor().shape();
        int count = vectorLength(axes, 64);
        int rank = shape.isRanked() ? shape.rank() : -1;
        var result = count == 0 && noopWithEmptyAxes ? shape
                : keepDimensions ? unknownShape(rank)
                : count == 0 ? Shape.scalar() : rank < 0 || count < 0 ? Shape.unranked() : unknownShape(rank - count);
        return reduce(input, axes, kind, keepDimensions, noopWithEmptyAxes, result);
    }

    /** Reduces using runtime axes and an explicitly declared result descriptor. */
    public static Tensor reduce(Tensor input, Tensor axes, Operation.ReduceKind kind, boolean keepDimensions,
                                boolean noopWithEmptyAxes, Shape result) {
        if (kind == Operation.ReduceKind.MEAN && EncodedOps.isUnsigned(input)) {
            var axisCount = vectorLength(axes, 64);
            if (axes.descriptor().hasLogicalFormat() || axes.descriptor().dataType() != DataType.INT64)
                throw new IllegalArgumentException("Reduction axes must be an INT64 vector");
            if (axisCount == 0 && noopWithEmptyAxes) return input;
            var extents = shape(input);
            Tensor count;
            if (axisCount == 0) count = extents.prod();
            else {
                var normalized = IndexOps.normalizeNegativeIndices(axes, extent(extents, 0));
                count = extents.gather(normalized, 0).prod();
                if (axisCount < 0 && !noopWithEmptyAxes)
                    count = Tensor.where(extent(axes, 0).equalTo(Tensor.scalar(ScalarValue.int64(0))), extents.prod(), count);
            }
            var sum = new Operation.ReduceWithAxes(result, Operation.ReduceKind.SUM, keepDimensions, noopWithEmptyAxes);
            return EncodedOps.unsignedMean(input, count, value -> output(sum, value, axes));
        }
        return output(new Operation.ReduceWithAxes(result, kind, keepDimensions, noopWithEmptyAxes), input, axes);
    }

    /**
     * Computes the retained dimensions from an INT64 shape vector and runtime reduction axes.
     * Signed axes are checked and duplicates rejected. Empty axes select all dimensions unless
     * configured as a no-op.
     */
    public static Tensor reductionKeepShape(Tensor extents, Tensor axes, boolean noopWithEmptyAxes) {
        if (extents.descriptor().dataType() != DataType.INT64 || extents.descriptor().hasLogicalFormat()
                || !extents.descriptor().shape().isRanked() || extents.descriptor().shape().rank() != 1)
            throw new IllegalArgumentException("Reduction shape must be a ranked INT64 vector");
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var axisCount = vectorLength(axes, 64);
        if (axes.descriptor().dataType() != DataType.INT64 || axes.descriptor().hasLogicalFormat()
                || !axes.descriptor().shape().isRanked())
            throw new IllegalArgumentException("Reduction axes must be a ranked INT64 vector");
        if (axisCount == 0) return noopWithEmptyAxes ? extents : extents.mul(zero).add(one);
        var rank = extent(extents, 0);
        var signed = Tensor.where(axes.lessThan(zero), axes.add(rank), axes);
        // An invalid negative axis must not be wrapped a second time by an ONNX scatter.
        var normalized = Tensor.where(signed.lessThan(zero), rank, signed);
        var counts = extents.mul(zero).scatterElements(normalized, axes.mul(zero).add(one), 0, ScatterReduction.ADD);
        var selected = counts.greaterThan(zero);
        if (!noopWithEmptyAxes && axisCount < 0)
            selected = selected.logicalOr(extent(axes, 0).equalTo(zero));
        var duplicated = counts.greaterThan(one).cast(DataType.INT64).sum().greaterThan(zero);
        return Tensor.where(selected, one, extents).add(IndexOps.checkedZero(duplicated));
    }

    /**
     * Sums leading and broadcast axes to a runtime target shape. Each right-aligned target
     * extent must be one or equal its source extent, even when the input has no data lanes.
     */
    public static Tensor sumToShape(Tensor input, Tensor sizes) {
        return sumToShape(input, sizes, unknownShape(vectorLength(sizes)));
    }

    /** Sums to actual target sizes and verifies a known result descriptor at specialization. */
    public static Tensor sumToShape(Tensor input, Tensor sizes, Shape result) {
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        int targetRank = vectorLength(sizes);
        var source = input.descriptor().shape();
        if (sizes.descriptor().dataType() != DataType.INT64 || sizes.descriptor().hasLogicalFormat()
                || targetRank < 0 || !source.isRanked() || source.rank() < targetRank)
            throw new IllegalArgumentException("Runtime SumToShape requires ranked data and a fixed-length INT64 shape vector");
        if (result.isRanked() && result.rank() != targetRank)
            throw new IllegalArgumentException("Runtime SumToShape target rank differs from the shape vector length");
        if (targetRank == 0) return source.rank() == 0 ? input : input.sum();
        int prefix = source.rank() - targetRank;
        var one = Tensor.scalar(ScalarValue.int64(1));
        var aligned = prefix == 0 ? sizes : Tensor.concat(0, Tensor.full(Shape.of(prefix), ScalarValue.int64(1)), sizes);
        var changed = shape(input).notEqualTo(aligned);
        var invalid = changed.logicalAnd(aligned.notEqualTo(one)).cast(DataType.INT64).sum()
                .greaterThan(Tensor.scalar(ScalarValue.int64(0)));
        var flags = changed.cast(DataType.INT64);
        // Only shape-vector lanes are sorted; selected axes retain their original order.
        var candidates = flags.argsort(0, true);
        var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
        var axes = slice(candidates, zero, flags.sum().expandDims(0), null, null);
        var reduced = reduce(input, axes, Operation.ReduceKind.SUM, true, true);
        return reshape(reduced, sizes.add(IndexOps.checkedZero(invalid)), true, result);
    }

    /** Returns the observed INT64 shape vector, rejecting values that contradict its expected extents. */
    public static Tensor requireMatchingExtents(Tensor observed, Tensor expected) {
        var descriptor = observed.descriptor();
        var shape = descriptor.shape();
        if (!descriptor.equals(expected.descriptor()) || descriptor.dataType() != DataType.INT64
                || descriptor.hasLogicalFormat() || !shape.isRanked() || shape.rank() != 1
                || !shape.dimension(0).isStatic())
            throw new IllegalArgumentException("Expected two plain INT64 shape vectors of the same fixed length");
        long length = shape.dimension(0).staticSize().orElseThrow();
        if (length == 0 || observed == expected) return observed;
        var different = observed.notEqualTo(expected);
        var mismatch = length == 1 ? different.squeeze(0) : different.cast(DataType.INT64).sum()
                .greaterThan(Tensor.scalar(ScalarValue.int64(0)));
        return observed.add(IndexOps.checkedZero(mismatch));
    }

    /** Portable checked view with a fixed final tuple extent; preceding axes keep their actual sizes. */
    public static Tensor tupleWidthByReshape(Tensor input, long width) {
        var descriptor = input.descriptor();
        var source = descriptor.shape();
        var result = IndexInference.infer(new IndexOperation.TupleWidth(width), List.of(descriptor)).getFirst().shape();
        if (source.isRanked() && source.dimension(-1).isStatic()) return input;
        var actual = extent(input, -1).expandDims(0);
        var expected = Tensor.full(Shape.of(1), ScalarValue.int64(width));
        var last = requireMatchingExtents(actual, expected);
        var sizes = source.isRanked() && source.rank() == 1 ? last : Tensor.concat(0, shape(input, 0, -1), last);
        return reshape(input, sizes, true, result);
    }

    /** Computes cumulative sums or products along a scalar INT64 axis, optionally exclusive or reversed. */
    public static Tensor cumulative(Tensor input, Tensor axis, boolean product, boolean exclusive, boolean reverse) {
        return output(new Operation.CumulativeWithAxis(product, exclusive, reverse), input, scalarVector(axis));
    }

    /** Selects values and indices for a positive INT64[1] count, even when the rank is only known at runtime. */
    public static TopKResult topK(Tensor input, Tensor k, int axis, boolean largest, boolean sorted) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) return topK(input, k, axis, largest, sorted, Shape.unranked());
        int selected = shape.normalizeAxis(axis);
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        dimensions[selected] = sliceExtent(dimensions[selected]);
        return topK(input, k, selected, largest, sorted, Shape.ofDimensions(dimensions));
    }

    /** Selects values and indices with a checked, known result descriptor. */
    public static TopKResult topK(Tensor input, Tensor k, int axis, boolean largest, boolean sorted, Shape result) {
        if (!input.descriptor().shape().isRanked())
            return selectAlongRuntimeRank(input, k, axis, result, view -> topK(view, k, 1, largest, sorted));
        int selected = input.descriptor().shape().normalizeAxis(axis);
        var keys = input.descriptor().encodedDataType().isEmpty() ? input : ReductionOps.orderedKey(input, false, true);
        var producer = new TensorProducer(new Operation.TopKFromK(result, selected, largest, sorted), List.of(keys, k));
        return ReductionOps.selectedValues(input, keys, producer, selected);
    }

    static TopKResult selectAlongRuntimeRank(Tensor input, Tensor k, int axis, Shape result, Function<Tensor, TopKResult> select) {
        var layout = partition(input, axis);
        var chosen = select.apply(reshape(input, layout.matrixSizes(), true));
        var sizes = layout.replacingAxis(k);
        return new TopKResult(reshape(chosen.values(), sizes, true, result), reshape(chosen.indices(), sizes, true, result));
    }

    private static Tensor output(Operation operation, Tensor... inputs) {
        return new TensorProducer(operation, List.of(inputs)).output(0);
    }

    private static Tensor scalarVector(Tensor input) {
        requireInt64Scalar(input);
        return input.expandDims(0);
    }

    private static void requireInt64Scalar(Tensor input) {
        var descriptor = input.descriptor();
        if (descriptor.dataType() != DataType.INT64 || !descriptor.shape().equals(Shape.scalar()) || descriptor.hasLogicalFormat())
            throw new IllegalArgumentException("Expected a scalar INT64 tensor");
    }

    private static int vectorLength(Tensor input) {
        return vectorLength(input, 32);
    }

    private static int vectorLength(Tensor input, int maximum) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) return -1;
        if (shape.rank() != 1) throw new IllegalArgumentException("Expected a rank-one tensor");
        long length = shape.dimension(0).staticSize().orElse(-1);
        if (length > maximum) throw new IllegalArgumentException("Shape vector length must not exceed " + maximum);
        return (int) length;
    }

    private static Tensor indices(Tensor input) {
        var descriptor = input.descriptor();
        return descriptor.dataType() == DataType.INT32 && !descriptor.hasLogicalFormat() ? input.cast(DataType.INT64) : input;
    }

    private static Shape unknownShape(int rank) {
        if (rank < 0) return Shape.unranked();
        var dimensions = new Dimension[rank];
        for (int i = 0; i < rank; i++) dimensions[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(dimensions);
    }

    private static Dimension sliceExtent(Dimension source) {
        // A symbolic upper bound could refer to values no longer present across a staged cut.
        return DimensionExpressions.unknown(0, source instanceof StaticDimension ? Optional.of(source) : Optional.empty());
    }

    private static Dimension sliceLength(Dimension source, Operation.SliceAxis slice) {
        var start = slice.start();
        var end = slice.end();
        long step = slice.step();
        if (source instanceof StaticDimension fixed) {
            if (fixed.size() == 0) return source;
            if (start.extent().isEmpty() && end.extent().isEmpty()) {
                var spec = IndexInference.slice(Shape.of(fixed.size()), new long[]{start.offset()}, new long[]{end.offset()},
                        new int[]{0}, new long[]{step});
                return new StaticDimension(spec.lengths().getFirst());
            }
        }
        if (step > 0 && (literal(start, 0) || literal(start, Long.MIN_VALUE))
                && (literal(end, Long.MAX_VALUE) || sourceBound(end, source, 0)))
            return DimensionExpressions.ceilingDivide(source, step);
        if (step < 0 && literal(end, Long.MIN_VALUE)
                && (literal(start, Long.MAX_VALUE) || literal(start, -1)
                    || sourceBound(start, source, -1) || sourceBound(start, source, 0)))
            return DimensionExpressions.ceilingDivide(source, step == Long.MIN_VALUE ? Long.MAX_VALUE : -step);
        return sliceExtent(source);
    }

    private static boolean literal(Operation.SliceBound bound, long value) {
        return bound.offset() == value && bound.extent().isEmpty();
    }

    private static boolean sourceBound(Operation.SliceBound bound, Dimension source, long offset) {
        return bound.offset() == offset && bound.extent().filter(source::equals).isPresent();
    }
}
