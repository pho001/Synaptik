package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Separable image resampling built from index selection and a bounded filter lattice. */
public final class ResizeOps {
    private ResizeOps() {}

    /** Policies for rounding source coordinates. */
    public enum Nearest { FLOOR, CEIL, ROUND_PREFER_FLOOR, ROUND_PREFER_CEIL }

    /** Compact interpolation filters and their unstretched support radii. */
    public enum Filter {
        LINEAR(1), CUBIC(2);

        private final int radius;

        Filter(int radius) { this.radius = radius; }

        public int radius() { return radius; }
    }

    /**
     * Selects one sample at each source coordinate, replicating boundary values outside the input.
     * The coordinate vector is floating point; the input's type and sample bits are preserved.
     * {@code lastIndex} is the scalar INT64 index of the input axis's final sample.
     */
    public static Tensor nearest(Tensor input, int axis, Tensor coordinates, Tensor lastIndex, Nearest mode) {
        return input.gather(nearestIndices(coordinates, lastIndex, mode), input.descriptor().shape().normalizeAxis(axis));
    }

    /** Index vector for edge-replicating nearest sampling, independent of the value's element type. */
    public static Tensor nearestIndices(Tensor coordinates, Tensor lastIndex, Nearest mode) {
        checkCoordinates(coordinates, lastIndex);
        var rounded = switch (mode) {
            case FLOOR -> coordinates.floor();
            case CEIL -> coordinates.ceil();
            case ROUND_PREFER_FLOOR, ROUND_PREFER_CEIL -> {
                var lower = coordinates.floor();
                var fraction = coordinates.sub(lower);
                var half = Tensor.scalar(ScalarValue.float64(0.5)).cast(coordinates.descriptor().dataType());
                var up = mode == Nearest.ROUND_PREFER_FLOOR ? fraction.greaterThan(half) : fraction.greaterOrEqual(half);
                yield lower.add(up.cast(coordinates.descriptor().dataType()));
            }
        };
        return clamp(rounded.cast(DataType.INT64), lastIndex);
    }

    /**
     * Interpolates a floating input along one axis without changing its other dimensions. Each row
     * of the sampling lattice uses the same INT64 {@code taps} relative to the floored coordinate.
     * The caller supplies enough consecutive taps to cover the chosen filter's support, and may
     * stretch the support by supplying a floating scalar {@code filterScale} in (0, 1] instead
     * of null. Without {@code excludeOutside}, boundaries use edge replication.
     */
    public static Tensor interpolate(Tensor input, int axis, Tensor coordinates, Tensor lastIndex,
                                     Tensor taps, Filter filter, double cubicCoefficient, Tensor filterScale,
                                     boolean excludeOutside) {
        axis = checkAxis(input, axis, coordinates, lastIndex);
        var type = input.descriptor().dataType();
        var coordinateType = coordinates.descriptor().dataType();
        if (!type.isFloating() || taps.descriptor().dataType() != DataType.INT64
                || taps.descriptor().shape().rank() != 1 || filterScale != null
                && (filterScale.descriptor().shape().rank() != 0 || filterScale.descriptor().dataType() != coordinateType)) {
            throw new IllegalArgumentException("Resize interpolation needs floating data and a rank-one INT64 tap lattice");
        }
        var base = coordinates.floor();
        var indices = base.cast(DataType.INT64).expandDims(1).add(taps);
        var distances = coordinates.sub(base).expandDims(1).sub(taps.cast(coordinateType)).abs();
        if (filterScale != null) distances = distances.mul(filterScale);
        var zero = Tensor.scalar(ScalarValue.zero(coordinateType));
        var weights = switch (filter) {
            case LINEAR -> distances.neg().add(1.0).maximum(zero);
            case CUBIC -> cubicWeights(distances, cubicCoefficient, zero);
        };
        if (excludeOutside) {
            var outside = indices.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalOr(indices.greaterThan(lastIndex));
            weights = Tensor.where(outside, zero, weights);
        }
        if (excludeOutside || filterScale != null) {
            var total = weights.sum(1, true);
            var one = Tensor.scalar(ScalarValue.one(coordinateType));
            weights = weights.div(Tensor.where(total.equalTo(zero), one, total));
        }
        var gathered = input.gather(clamp(indices, lastIndex), axis);
        var aligned = align(weights.cast(type), axis, input.descriptor().shape().rank() + 1);
        return gathered.mul(aligned).sum(axis + 1);
    }

    /** Adds leading and trailing singleton dimensions around an axis-local vector or lattice. */
    public static Tensor align(Tensor value, int axis, int rank) {
        var axes = value.descriptor().shape().rank();
        if (axis < 0 || axis + axes > rank) throw new IllegalArgumentException("Cannot align resize lattice");
        for (int i = 0; i < axis; i++) value = value.expandDims(0);
        for (int i = axis + axes; i < rank; i++) value = value.expandDims(i);
        return value;
    }

    private static int checkAxis(Tensor input, int axis, Tensor coordinates, Tensor lastIndex) {
        checkCoordinates(coordinates, lastIndex);
        return input.descriptor().shape().normalizeAxis(axis);
    }

    private static void checkCoordinates(Tensor coordinates, Tensor lastIndex) {
        if (coordinates.descriptor().shape().rank() != 1 || !coordinates.descriptor().dataType().isFloating()
                || lastIndex.descriptor().dataType() != DataType.INT64 || !lastIndex.descriptor().shape().equals(Shape.scalar())) {
            throw new IllegalArgumentException("Resize needs floating source coordinates and a scalar INT64 last index");
        }
    }

    private static Tensor clamp(Tensor indices, Tensor lastIndex) {
        return indices.minimum(lastIndex).maximum(ScalarValue.int64(0));
    }

    private static Tensor cubicWeights(Tensor x, double a, Tensor zero) {
        var type = x.descriptor().dataType();
        var one = Tensor.scalar(ScalarValue.one(type));
        var two = one.add(1.0);
        var inner = x.mul(a + 2.0).sub(a + 3.0).mul(x).mul(x).add(1.0);
        var delta = x.sub(two);
        var outer = x.sub(one).mul(delta).mul(delta).mul(a);
        return Tensor.where(x.lessOrEqual(one), inner, Tensor.where(x.lessThan(two), outer, zero));
    }
}
