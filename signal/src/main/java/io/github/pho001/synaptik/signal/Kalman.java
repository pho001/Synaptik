package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import java.util.List;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;

/** Scalar Kalman estimation for a random-walk state observed in additive measurement noise. */
public final class Kalman {
    private Kalman() {}

    /** State estimates and posterior variances in the original sample layout, both FLOAT64. */
    public record Estimate(Tensor state, Tensor variance) {}

    /**
     * Causal estimation along one axis of a static floating-point sample tensor. Each other axis is independent.
     * The first measurement supplies the initial state with the given posterior variance. Process and measurement
     * variances are per sample and in squared input units.
     */
    public static Estimate filter(Tensor measurements, int axis, double processVariance,
                                  double measurementVariance, double initialVariance) {
        return estimate(measurements, axis, processVariance, measurementVariance, initialVariance, false);
    }

    /** Fixed-interval Rauch–Tung–Striebel smoothing for the same model and initialization as {@link #filter}. */
    public static Estimate smooth(Tensor measurements, int axis, double processVariance,
                                  double measurementVariance, double initialVariance) {
        return estimate(measurements, axis, processVariance, measurementVariance, initialVariance, true);
    }

    private static Estimate estimate(Tensor samples, int axis, double process, double measurement, double initial,
                                     boolean smooth) {
        if (!(process >= 0 && measurement > 0 && initial >= 0)
                || !Double.isFinite(process + Math.max(initial, measurement) + measurement))
            throw new IllegalArgumentException("Expected finite nonnegative process and initial variances and positive measurement variance.");
        var type = samples.descriptor().dataType();
        if (samples.descriptor().hasLogicalFormat() || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Kalman estimation requires real FLOAT32 or FLOAT64 samples.");
        var timeFirst = moveAxis(samples, axis, 0).cast(DataType.FLOAT64);
        long length = Convolution.dimensions(timeFirst)[0];
        if (length == 0) throw new IllegalArgumentException("Kalman estimation requires at least one measurement.");
        var first = timeFirst.select(0, 0);
        var initialVariance = Tensor.full(first.descriptor().shape(), ScalarValue.float64(initial));
        if (length == 1)
            return new Estimate(samples.cast(DataType.FLOAT64), moveAxis(initialVariance.expandDims(0), 0, axis));
        var filtered = forward(timeFirst, length, first, initialVariance, process, measurement);
        var result = smooth ? backward(filtered, length, process) : filtered;
        return new Estimate(moveAxis(result.state(), 0, axis), moveAxis(result.variance(), 0, axis));
    }

    private static Estimate forward(Tensor signal, long length, Tensor first, Tensor initial, double process,
                                    double measurement) {
        var shape = first.descriptor().shape();
        var mean = Tensor.input(DataType.FLOAT64, shape);
        var variance = Tensor.input(DataType.FLOAT64, shape);
        var sample = Tensor.input(DataType.FLOAT64, shape);
        var predicted = variance.add(process);
        var total = predicted.add(measurement);
        var keep = Tensor.scalar(ScalarValue.float64(measurement)).div(total);
        var estimate = mean.mul(keep).add(sample.mul(predicted.div(total)));
        var uncertainty = predicted.mul(keep);
        var updated = List.of(estimate, uncertainty);
        var body = new ScanBody(List.of(mean, variance), List.of(sample), List.of(), updated, updated);
        var output = ScanOps.apply(List.of(first, initial), List.of(signal.sliceAxis(0, 1, length)), List.of(), body, false)
                .outputs();
        return new Estimate(Tensor.concat(0, first.expandDims(0), output.getFirst()),
                Tensor.concat(0, initial.expandDims(0), output.getLast()));
    }

    private static Estimate backward(Estimate filtered, long length, double process) {
        var lastMean = filtered.state().select(0, length - 1);
        var lastVariance = filtered.variance().select(0, length - 1);
        var shape = lastMean.descriptor().shape();
        var nextMean = Tensor.input(DataType.FLOAT64, shape);
        var nextVariance = Tensor.input(DataType.FLOAT64, shape);
        var mean = Tensor.input(DataType.FLOAT64, shape);
        var variance = Tensor.input(DataType.FLOAT64, shape);
        var predicted = variance.add(process);
        var zero = Tensor.scalar(ScalarValue.float64(0));
        var one = Tensor.scalar(ScalarValue.float64(1));
        var gain = variance.div(Tensor.where(predicted.equalTo(zero), one, predicted));
        var estimate = mean.mul(one.sub(gain)).add(nextMean.mul(gain));
        var uncertainty = gain.mul(nextVariance.mul(gain).add(process));
        var updated = List.of(estimate, uncertainty);
        var body = new ScanBody(List.of(nextMean, nextVariance), List.of(mean, variance), List.of(), updated, updated);
        var output = ScanOps.apply(List.of(lastMean, lastVariance),
                List.of(filtered.state().sliceAxis(0, 0, length - 1), filtered.variance().sliceAxis(0, 0, length - 1)),
                List.of(), body, true).outputs();
        return new Estimate(Tensor.concat(0, output.getFirst(), lastMean.expandDims(0)),
                Tensor.concat(0, output.getLast(), lastVariance.expandDims(0)));
    }
}
