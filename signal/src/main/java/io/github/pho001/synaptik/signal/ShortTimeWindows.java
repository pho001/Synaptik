package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Overlap and dual-window calculations for real short-time Fourier transforms. */
public final class ShortTimeWindows {
    private ShortTimeWindows() {}

    /** Checks whether the periodic sum of overlapping window copies is constant. */
    public static Tensor checkCola(Tensor window, long hop, double tolerance) {
        var sums = sums(window.cast(DataType.FLOAT64), size(window, hop), hop);
        var sorted = sums.sort(0);
        var median = sorted.select(0, (hop - 1) / 2).add(sorted.select(0, hop / 2)).mul(.5);
        return sums.sub(median).abs().max().lessThan(tolerance(tolerance));
    }

    /** Checks whether the periodic sum of the squared window weights is nonzero everywhere. */
    public static Tensor checkNola(Tensor window, long hop, double tolerance) {
        long length = size(window, hop);
        var work = window.cast(DataType.FLOAT64);
        return sums(work.mul(work), length, hop).min().greaterThan(tolerance(tolerance));
    }

    /** Orthogonally projects the desired real window onto the perfect-reconstruction duals. */
    public static Tensor closestDualWindow(Tensor window, long hop, Tensor desired) {
        return closestDualWindow(window, hop, desired, false).window();
    }

    public record Dual(Tensor window, Tensor scale) {}

    /** Finds the dual closest to the desired window, optionally scaling the target optimally. */
    public static Dual closestDualWindow(Tensor window, long hop, Tensor desired, boolean scaled) {
        long length = size(window, hop);
        if (desired != null && !window.descriptor().equals(desired.descriptor()))
            throw new IllegalArgumentException("Analysis and desired windows must have equal shape and dtype");
        var type = window.descriptor().dataType();
        var w = window.cast(DataType.FLOAT64);
        var d = desired == null ? Tensor.full(Shape.of(length), ScalarValue.float64(1)) : desired.cast(DataType.FLOAT64);
        // Normalize before projecting so the energy test is relative to the target amplitude.
        var targetMagnitude = scaled ? d.abs().max() : tolerance(1);
        if (scaled) d = d.div(targetMagnitude);
        var denominator = sums(w.mul(w), length, hop);
        var canonical = w.div(tile(denominator, length, hop));
        var projection = canonical.mul(tile(sums(w.mul(d), length, hop), length, hop));
        var valid = denominator.min().greaterThan(tolerance(0));
        var alpha = tolerance(1);
        if (scaled) {
            var inner = projection.mul(canonical).sum();
            var energy = projection.mul(projection).sum();
            alpha = inner.div(energy);
            valid = valid.logicalAnd(inner.abs().greaterThan(tolerance(0))).logicalAnd(energy.greaterThan(tolerance(1e-15)));
        }
        var nan = Tensor.scalar(ScalarValue.float64(Double.NaN));
        var scale = scaled ? alpha.div(targetMagnitude) : alpha;
        return new Dual(Tensor.where(valid, canonical.add(d.sub(projection).mul(alpha)), nan).cast(type),
                Tensor.where(valid, scale, nan));
    }

    private static Tensor tile(Tensor input, long length, long hop) {
        return input.expandDims(0).expand(Shape.of(blocks(length, hop), hop)).reshape(-1).sliceAxis(0, 0, length);
    }

    private static Tensor sums(Tensor input, long length, long hop) {
        long count = blocks(length, hop);
        return input.pad(new long[]{0}, new long[]{Math.multiplyExact(count, hop) - length}, 0).reshape(count, hop).sum(0);
    }

    private static long blocks(long length, long hop) { return 1 + (length - 1) / hop; }
    private static long size(Tensor window, long hop) {
        var dimensions = Convolution.dimensions(window);
        if (dimensions.length != 1 || hop < 1 || hop > dimensions[0])
            throw new IllegalArgumentException("Expected a vector window and a hop from one to its length");
        return dimensions[0];
    }
    private static Tensor tolerance(double value) {
        if (!Double.isFinite(value) || value < 0) throw new IllegalArgumentException("Tolerance must be finite and nonnegative");
        return Tensor.scalar(ScalarValue.float64(value));
    }
}
