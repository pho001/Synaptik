package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.Objects;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;

/** A clipped unit-stride slice with shape and mask views that do not materialize its dynamic extents. */
public final class RuntimeSliceWindow {
    private final Tensor data;
    private final Axis[] windows;
    private final Supplier<Tensor> fixedWindow;
    private Tensor materialized;
    private Tensor mask;

    private record Axis(Tensor start, Tensor end, Tensor length, boolean reverse) {}

    /** Builds a ranked window with fixed axes and steps of 1 or -1. Bounds may be runtime values. */
    public RuntimeSliceWindow(Tensor data, Tensor starts, Tensor ends, long[] axes, long[] steps, Supplier<Tensor> fixedWindow) {
        var shape = data.descriptor().shape();
        int rank = shape.rank();
        if (axes.length > rank || steps.length != axes.length)
            throw new IllegalArgumentException("Slice bounds, axes and steps must have the same length");
        for (var bounds : new Tensor[]{starts, ends}) {
            var descriptor = bounds.descriptor();
            if (descriptor.hasLogicalFormat() || (descriptor.dataType() != DataType.INT32 && descriptor.dataType() != DataType.INT64)
                    || !descriptor.shape().equals(Shape.of(axes.length)))
                throw new IllegalArgumentException("Slice bounds must be fixed-length INT32 or INT64 vectors");
        }
        this.data = data;
        this.fixedWindow = Objects.requireNonNull(fixedWindow, "fixedWindow");
        windows = new Axis[rank];
        for (int i = 0; i < axes.length; i++) {
            int axis = shape.normalizeAxis(Math.toIntExact(axes[i]));
            if (windows[axis] != null) throw new IllegalArgumentException("Duplicate slice axis " + axis);
            var extent = sourceExtent(axis);
            long stride = steps[i];
            if (stride != 1 && stride != -1) throw new IllegalArgumentException("A unit slice step must be 1 or -1");
            boolean reverse = stride == -1;
            var upper = reverse ? extent.sub(ScalarValue.int64(1)) : extent;
            var start = bound(starts.select(0, i).cast(DataType.INT64), extent, 0, upper);
            var end = bound(ends.select(0, i).cast(DataType.INT64), extent, reverse ? -1 : 0, upper);
            var length = reverse ? start.sub(end) : end.sub(start);
            windows[axis] = new Axis(start, end, length.maximum(ScalarValue.int64(0)), reverse);
        }
    }

    /** Keeps selected lanes in their original positions and replaces every other lane with {@code neutral}. */
    public Tensor masked(ScalarValue neutral) {
        if (mask == null) mask = inclusion();
        return Tensor.where(mask, data, Tensor.scalar(neutral));
    }

    private Tensor inclusion() {
        var shape = data.descriptor().shape();
        Tensor included = Tensor.scalar(ScalarValue.bool(true));
        for (int axis = 0; axis < windows.length; axis++) {
            var window = windows[axis];
            if (window == null) continue;
            var coordinates = Tensor.iota(Shape.ofDimensions(shape.dimension(axis)), 0, DataType.INT64);
            var selected = window.reverse()
                    ? coordinates.lessOrEqual(window.start()).logicalAnd(coordinates.greaterThan(window.end()))
                    : coordinates.greaterOrEqual(window.start()).logicalAnd(coordinates.lessThan(window.end()));
            for (int dimension = 0; dimension < windows.length; dimension++)
                if (dimension != axis) selected = selected.expandDims(dimension);
            included = included.logicalAnd(selected);
        }
        return included;
    }

    /** Tests whether the given reduction axes eliminate every sliced dimension. */
    public boolean removesWindowAxes(int[] axes) {
        var removed = new boolean[windows.length];
        for (int axis : axes) removed[data.descriptor().shape().normalizeAxis(axis)] = true;
        for (int axis = 0; axis < windows.length; axis++)
            if (windows[axis] != null && !removed[axis]) return false;
        return true;
    }

    /** Returns the actual slice, building the payload expression only when a consumer needs it. */
    public Tensor materialize() {
        if (materialized == null) materialized = fixedWindow.get();
        return materialized;
    }

    /**
     * Applies a reduction with fixed axes. The supplied expression defines the ordinary reduction.
     * The window uses neutral lanes if every sliced axis is reduced and that law preserves the
     * element format; otherwise the expression receives the actual slice.
     */
    public Tensor reduce(Operation.ReduceKind kind, int[] axes, boolean keep, UnaryOperator<Tensor> ordinary) {
        var descriptor = data.descriptor();
        var type = descriptor.dataType();
        if (!removesWindowAxes(axes) || descriptor.hasLogicalFormat() || type == DataType.FLOAT8_E4M3
                || (kind == Operation.ReduceKind.MEAN || kind == Operation.ReduceKind.LOG_SUM_EXP) && !type.isFloating())
            return ordinary.apply(materialize());
        var neutral = switch (kind) {
            case PROD -> ScalarValue.one(type);
            case MAX, LOG_SUM_EXP -> extremum(type, false);
            case MIN -> extremum(type, true);
            default -> ScalarValue.zero(type);
        };
        var selected = masked(neutral);
        if (kind == Operation.ReduceKind.MEAN) {
            var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
            return selected.cast(work).sum(axes, keep).div(count(axes).cast(work)).cast(type);
        }
        var reduced = ordinary.apply(selected);
        if (kind == Operation.ReduceKind.LOG_SUM_EXP) {
            var maximum = selected.max(axes, keep);
            // In particular an empty logical window reduces to -infinity, not infinity minus itself.
            return Tensor.where(maximum.isInf(), maximum, reduced);
        }
        return reduced;
    }

    private static ScalarValue extremum(DataType type, boolean high) {
        return switch (type) {
            case BOOL -> ScalarValue.bool(high);
            case INT32 -> ScalarValue.int32(high ? Integer.MAX_VALUE : Integer.MIN_VALUE);
            case INT64 -> ScalarValue.int64(high ? Long.MAX_VALUE : Long.MIN_VALUE);
            default -> CastValueConversions.convert(ScalarValue.float64(high ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY), type);
        };
    }

    /** Returns the product of the selected logical slice extents. */
    public Tensor count(int[] axes) {
        Tensor count = Tensor.scalar(ScalarValue.int64(1));
        for (int axis : axes) count = count.mul(extent(data.descriptor().shape().normalizeAxis(axis)));
        return count;
    }

    /** Returns the total number of logical slice elements. */
    public Tensor size() {
        Tensor size = Tensor.scalar(ScalarValue.int64(1));
        for (int axis = 0; axis < windows.length; axis++) size = size.mul(extent(axis));
        return size;
    }

    /** Returns the canonical half-open interval of logical slice extents. */
    public Tensor shape(int start, int end) {
        if (start < 0 || end < start || end > windows.length)
            throw new IndexOutOfBoundsException("Slice shape interval [" + start + "," + end + ") is outside rank " + windows.length);
        if (start == end) return Tensor.full(Shape.of(0), ScalarValue.int64(0));
        var pieces = new Tensor[end - start];
        Arrays.setAll(pieces, i -> extent(start + i).expandDims(0));
        return pieces.length == 1 ? pieces[0] : Tensor.concat(0, pieces);
    }

    private Tensor extent(int axis) {
        var window = windows[axis];
        return window == null ? sourceExtent(axis) : window.length();
    }

    private Tensor sourceExtent(int axis) {
        return RuntimeShapeOps.extent(data, axis);
    }

    private static Tensor bound(Tensor raw, Tensor extent, long lower, Tensor upper) {
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var relative = Tensor.where(raw.lessThan(zero), raw.add(extent), raw);
        return relative.maximum(ScalarValue.int64(lower)).minimum(upper);
    }
}
