package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Arrays;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** General signal preprocessing and local filters. */
public final class SignalProcessing {
    private SignalProcessing() {}

    public enum Trend { CONSTANT, LINEAR }

    /** Removes the mean or least-squares line from each segment of the selected axis. */
    public static Tensor detrend(Tensor input, int axis, Trend trend, long... breakpoints) {
        var dims = Convolution.dimensions(input);
        int selected = input.descriptor().shape().normalizeAxis(axis);
        long length = dims[selected];
        long[] breaks = Arrays.copyOf(breakpoints, breakpoints.length + 2);
        breaks[breaks.length - 1] = length;
        Arrays.sort(breaks);
        if (breaks[0] != 0 || breaks[breaks.length - 1] != length) throw new IllegalArgumentException("Breakpoint outside the signal");
        var work = input.cast(DataType.FLOAT64);
        var pieces = new ArrayList<Tensor>();
        for (int i = 1; i < breaks.length; i++) {
            long n = breaks[i] - breaks[i - 1];
            if (n == 0) continue;
            pieces.add(detrendSegment(work.sliceAxis(selected, breaks[i - 1], breaks[i]), selected, n, trend));
        }
        return Tensor.concat(selected, pieces.toArray(Tensor[]::new)).cast(input.descriptor().dataType());
    }

    static Tensor detrendSegment(Tensor input, int axis, long length, Trend trend) {
        var work = input.cast(DataType.FLOAT64);
        var centered = work.sub(work.sum(axis, true).div(length));
        if (trend == Trend.LINEAR && length > 1) {
            var shape = input.descriptor().shape();
            var axisShape = new long[shape.rank()];
            Arrays.fill(axisShape, 1);
            axisShape[shape.normalizeAxis(axis)] = length;
            var position = Tensor.iota(Shape.of(length), 0, DataType.INT64).cast(DataType.FLOAT64)
                    .sub((length - 1) * .5).reshape(axisShape);
            double norm = length * ((double) length * length - 1) / 12;
            var slope = centered.mul(position).sum(axis, true).div(norm);
            centered = centered.sub(position.mul(slope));
        }
        return centered.cast(input.descriptor().dataType());
    }

    /** Median from an odd, centered rectangular neighborhood with zero extension. */
    public static Tensor medianFilter(Tensor input, long... kernelShape) {
        long count = size(kernelShape, true);
        return patches(input, kernelShape).sort(-1).select(-1, count / 2);
    }

    /** 2-D convenience for the centered median filter. */
    public static Tensor medianFilter2d(Tensor input, long height, long width) {
        return medianFilter(input, height, width);
    }

    /** Selects a zero-based order statistic in a masked, odd neighborhood with zero extension. */
    public static Tensor orderFilter(Tensor input, long[] kernelShape, boolean[] domain, int rank) {
        if (size(kernelShape, true) != domain.length) throw new IllegalArgumentException("Domain size does not match the kernel shape");
        var selected = new ArrayList<Tensor>();
        for (int i = 0; i < domain.length; i++) if (domain[i]) selected.add(integer(i));
        if (rank < 0 || rank >= selected.size()) throw new IllegalArgumentException("Order statistic is outside the domain");
        var indices = Tensor.stack(0, selected.toArray(Tensor[]::new));
        return patches(input, kernelShape).gather(indices, -1).sort(-1).select(-1, rank);
    }

    /** Local-variance Wiener filtering. Pass NaN to estimate noise as the mean local variance. */
    public static Tensor localWiener(Tensor input, double noisePower, long... kernelShape) {
        long count = size(kernelShape, true);
        if (!Double.isNaN(noisePower) && (!Double.isFinite(noisePower) || noisePower < 0))
            throw new IllegalArgumentException("Noise power must be nonnegative and finite, or NaN for estimation");
        var work = input.cast(DataType.FLOAT64);
        var neighborhoods = patches(work, kernelShape);
        var mean = neighborhoods.sum(-1).div(count);
        var deviations = neighborhoods.sub(mean.expandDims(-1));
        var variance = deviations.mul(deviations).sum(-1).div(count);
        var noise = Double.isNaN(noisePower) ? variance.mean() : Tensor.scalar(ScalarValue.float64(noisePower));
        var result = work.sub(mean).mul(noise.div(variance).neg().add(1)).add(mean);
        return Tensor.where(variance.greaterThan(noise), result, mean).cast(input.descriptor().dataType());
    }

    /** Applies the two-dimensional analytic-signal mask on the given axes. */
    public static Tensor hilbert2(Tensor input, int firstAxis, int secondAxis) {
        var dimensions = Convolution.dimensions(input);
        int[] axes = Fourier.selectedAxes(input.descriptor().shape(), new int[]{firstAxis, secondAxis}, false);
        var packed = input.cast(DataType.FLOAT64).expandDims(-1);
        var spectrum = Fourier.transformNd(packed, Fourier.Mode.FORWARD, axes);
        for (int axis : axes) {
            long n = dimensions[axis];
            var index = Tensor.iota(Shape.of(n), 0, DataType.INT64);
            var positive = index.greaterThan(integer(0)).logicalAnd(index.lessOrEqual(integer((n - 1) / 2)));
            var dc = index.equalTo(integer(0));
            if (n % 2 == 0) dc = dc.logicalOr(index.equalTo(integer(n / 2)));
            var weights = Tensor.where(positive, real(2), Tensor.where(dc, real(1), real(0)));
            var shape = new long[dimensions.length + 1];
            Arrays.fill(shape, 1);
            shape[axis] = n;
            spectrum = spectrum.mul(weights.reshape(shape));
        }
        return Fourier.transformNd(spectrum, Fourier.Mode.INVERSE, axes).cast(input.descriptor().dataType());
    }

    private static Tensor patches(Tensor input, long[] kernelShape) {
        var dims = Convolution.dimensions(input);
        int rank = dims.length;
        if (rank != kernelShape.length) throw new IllegalArgumentException("Expected one kernel extent per axis");
        long count = size(kernelShape, true);
        long[] padding = Arrays.stream(kernelShape).map(k -> k / 2).toArray();
        var patches = input.pad(padding, padding, ScalarValue.zero(input.descriptor().dataType()));
        var order = new int[2 * rank];
        for (int axis = 0; axis < rank; axis++) {
            var shape = Shape.of(dims[axis], kernelShape[axis]);
            var positions = Tensor.iota(shape, 0, DataType.INT64).add(Tensor.iota(shape, 1, DataType.INT64));
            patches = patches.gather(positions, 2 * axis);
            order[axis] = 2 * axis;
            order[rank + axis] = 2 * axis + 1;
        }
        var shape = Arrays.copyOf(dims, rank + 1);
        shape[rank] = count;
        return patches.permute(order).reshape(shape);
    }

    private static long size(long[] kernelShape, boolean odd) {
        long count = 1;
        for (long length : kernelShape) {
            if (length < 1 || odd && length % 2 != 1) throw new IllegalArgumentException("Expected positive odd kernel extents");
            count = Math.multiplyExact(count, length);
        }
        return count;
    }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }

    static Tensor history(Tensor vector, long count) {
        var shape = vector.descriptor().shape();
        long length = shape.isRanked() && shape.rank() == 1 ? shape.dimension(0).staticSize().orElse(-1) : -1;
        if (length < 0) throw new IllegalArgumentException("Expected a static sample history vector");
        return length >= count ? vector.sliceAxis(0, 0, count)
                : vector.pad(new long[]{0}, new long[]{count - length}, ScalarValue.zero(vector.descriptor().dataType()));
    }
}
