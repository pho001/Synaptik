package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;

/** Polyphase FIR resampling of real signals along their last axis. */
public final class Resampling {
    private Resampling() {}

    /** Domain of packed input to Fourier resampling. */
    public enum Domain { TIME, FREQUENCY }
    public enum DecimationFilter { FIR, IIR }

    /** Fourier resampling of a periodic real signal along the last axis. */
    public static Tensor fourier(Tensor signal, long outputLength) { return fourier(signal, -1, outputLength); }

    /** Fourier resampling of a periodic real signal along the given axis, preserving its amplitude. */
    public static Tensor fourier(Tensor signal, int axis, long outputLength) {
        return fourier(signal, axis, outputLength, null);
    }

    /** Fourier resampling with optional full-length spectral weights in FFT bin order. */
    public static Tensor fourier(Tensor signal, int axis, long outputLength, Tensor frequencyWindow) {
        var shape = signal.descriptor().shape();
        var type = signal.descriptor().dataType();
        if (!shape.isRanked() || shape.rank() == 0 || signal.descriptor().hasLogicalFormat()
                || !type.isFloating() || type.bitWidth() < 16 || outputLength < 1)
            throw new IllegalArgumentException("Expected a real signal and a positive output length");
        int selected = shape.normalizeAxis(axis);
        long length = shape.dimension(selected).staticSize().orElse(0);
        if (length < 1) throw new IllegalArgumentException("Expected a positive static input length");
        if (length == outputLength && frequencyWindow == null) return signal;
        var spectrum = Fourier.transform(signal.cast(DataType.FLOAT64).expandDims(-1), selected, Fourier.Mode.RFFT);
        if (frequencyWindow != null) {
            var weights = window(frequencyWindow, length);
            var positions = range(length / 2 + 1);
            var mirror = Tensor.where(positions.equalTo(SignalShapes.integer(0)), positions, SignalShapes.integer(length).sub(positions));
            var folded = weights.gather(positions, 0).add(weights.gather(mirror, 0)).mul(.5);
            spectrum = multiplyBins(spectrum, selected, folded);
        }
        if (length == outputLength)
            return Fourier.transform(spectrum, selected, length, Fourier.Mode.IRFFT).squeeze(-1).cast(type);
        long retained = Math.min(length, outputLength);
        long bins = retained / 2 + 1;
        spectrum = spectrum.sliceAxis(selected, 0, bins);
        if (retained % 2 == 0) {
            var beforeNyquist = spectrum.sliceAxis(selected, 0, bins - 1);
            var nyquist = spectrum.sliceAxis(selected, bins - 1, bins).mul(outputLength < length ? 2 : .5);
            spectrum = Tensor.concat(selected, beforeNyquist, nyquist);
        }
        return Fourier.transform(spectrum, selected, outputLength, Fourier.Mode.IRFFT).squeeze(-1)
                .mul((double) outputLength / length).cast(type);
    }

    /** Fourier resampling of packed complex samples or a full complex FFT in natural bin order. */
    public static Tensor fourierComplex(Tensor input, int axis, long outputLength, Domain domain, Tensor frequencyWindow) {
        long[] shape = Convolution.dimensions(input);
        int selected = input.descriptor().shape().normalizeAxis(axis);
        if (shape.length < 2 || shape[shape.length - 1] > 2 || selected == shape.length - 1 || outputLength < 1)
            throw new IllegalArgumentException("Expected a time or frequency axis distinct from the packed component axis.");
        long n = shape[selected];
        if (outputLength == n && frequencyWindow == null && domain == Domain.TIME && shape[shape.length - 1] == 2)
            return input;
        var spectrum = switch (domain) {
            case TIME -> Fourier.transform(input, selected, Fourier.Mode.FORWARD);
            case FREQUENCY -> shape[shape.length - 1] == 2 ? input : SignalShapes.padAxis(input, -1, 0, 1);
        };
        if (frequencyWindow != null) spectrum = multiplyBins(spectrum, selected, window(frequencyWindow, n));
        if (outputLength != n) {
            long retained = Math.min(n, outputLength);
            long positive = (retained + 1) / 2;
            long negative = retained / 2;
            var lower = spectrum.sliceAxis(selected, 0, positive);
            var upper = spectrum.sliceAxis(selected, n - negative, n);
            if (retained % 2 == 0) {
                var nyquist = spectrum.sliceAxis(selected, positive, positive + 1);
                if (outputLength < n) {
                    upper = Tensor.concat(selected,
                            upper.sliceAxis(selected, 0, 1).add(nyquist),
                            upper.sliceAxis(selected, 1, negative));
                } else {
                    var half = Tensor.scalar(ScalarValue.float64(.5)).cast(input.descriptor().dataType());
                    var split = upper.sliceAxis(selected, 0, 1).mul(half);
                    lower = Tensor.concat(selected, lower, split);
                    upper = Tensor.concat(selected, split, upper.sliceAxis(selected, 1, negative));
                    positive++;
                }
            }
            spectrum = Tensor.concat(selected, SignalShapes.padAxis(lower, selected, 0, outputLength - positive - negative), upper);
        }
        var scale = Tensor.scalar(ScalarValue.float64((double) outputLength / n)).cast(input.descriptor().dataType());
        return Fourier.transform(spectrum, selected, Fourier.Mode.INVERSE).mul(scale);
    }

    private static Tensor window(Tensor weights, long length) {
        if (!weights.descriptor().shape().equals(Shape.of(length)) || weights.descriptor().hasLogicalFormat()
                || !weights.descriptor().dataType().isFloating())
            throw new IllegalArgumentException("Expected a real spectral window vector matching the input length.");
        return weights.cast(DataType.FLOAT64);
    }

    private static Tensor multiplyBins(Tensor spectrum, int axis, Tensor weights) {
        long[] shape = new long[spectrum.descriptor().shape().rank()];
        java.util.Arrays.fill(shape, 1);
        shape[axis] = weights.descriptor().shape().dimension(0).staticSize().orElseThrow();
        return spectrum.mul(weights.cast(spectrum.descriptor().dataType()).reshape(shape));
    }

    /** Anti-aliased integer decimation with the default FIR or Chebyshev-I design. */
    public static Tensor decimate(Tensor input, int axis, int factor, DecimationFilter filter, boolean zeroPhase) {
        Objects.requireNonNull(filter, "filter");
        int order = filter == DecimationFilter.FIR ? Math.multiplyExact(20, factor) : 8;
        return decimate(input, axis, factor, order, filter, zeroPhase);
    }

    /** Decimates with an explicit FIR or IIR order. */
    public static Tensor decimate(Tensor input, int axis, int factor, int order, DecimationFilter filter, boolean zeroPhase) {
        Objects.requireNonNull(filter, "filter");
        if (factor < 1 || order < 1) throw new IllegalArgumentException("Decimation factor and order must be positive.");
        var signal = moveAxis(input, axis, -1);
        long n = positiveLength(signal);
        if (factor == 1) return input;
        var type = signal.descriptor().dataType();
        if (filter == DecimationFilter.FIR) {
            int count = Math.addExact(order, 1);
            var taps = Filters.firLowPass(count, 1, 2.0 * factor, WindowFunction.HAMMING, type);
            return moveAxis(apply(signal, taps, n, count, 1, factor, zeroPhase ? order / 2L : 0,
                    1 + (n - 1) / factor, SignalBoundary.CONSTANT, 0), -1, axis);
        }
        var design = IirDesign.digital(IirDesign.chebyshev1Prototype(order, .05), IirDesign.Band.LOW_PASS, 2, .8 / factor);
        var sections = design.toSos().cast(type);
        return decimate(input, axis, factor, sections, zeroPhase, 3L * (order + 1L));
    }

    /** Decimates after applying a caller-supplied IIR cascade. */
    public static Tensor decimate(Tensor input, int axis, int factor, Tensor sections, boolean zeroPhase, long padLength) {
        if (factor < 1) throw new IllegalArgumentException("Decimation factor must be positive.");
        var signal = moveAxis(input, axis, -1);
        long n = positiveLength(signal);
        var filtered = zeroPhase ? Iir.sosFilterZeroPhase(signal, sections, -1, SignalBoundary.ANTISYMMETRIC_REFLECT, padLength)
                : Iir.sosFilter(signal, sections, -1);
        var indices = range(1 + (n - 1) / factor).mul(ScalarValue.int64(factor));
        return moveAxis(filtered.gather(indices, -1), -1, axis);
    }

    /** Resamples by {@code up/down}, using a Kaiser(5) anti-aliasing filter and zero boundary extension. */
    public static Tensor polyphase(Tensor signal, int up, int down) {
        return polyphase(signal, up, down, WindowFunction.kaiser(5));
    }

    /** Resamples by {@code up/down} with a chosen window for the centered anti-aliasing FIR. */
    public static Tensor polyphase(Tensor signal, int up, int down, WindowFunction window) {
        return polyphase(signal, -1, up, down, window, SignalBoundary.CONSTANT, 0);
    }

    /** Centered polyphase resampling with explicit time axis and boundary extension. */
    public static Tensor polyphase(Tensor signal, int axis, int up, int down, WindowFunction window,
                                   SignalBoundary boundary, double constant) {
        validateFactors(up, down);
        Objects.requireNonNull(window, "window");
        var input = moveAxis(signal, axis, -1);
        long length = positiveLength(input);
        int divisor = gcd(up, down);
        up /= divisor;
        down /= divisor;
        if (up == 1 && down == 1) return signal;

        int maxFactor = Math.max(up, down);
        int half = Math.multiplyExact(10, maxFactor);
        int taps = Math.addExact(Math.multiplyExact(2, half), 1);
        var type = signal.descriptor().dataType();
        var coefficients = Filters.firLowPass(taps, 1, 2.0 * maxFactor, window).mul((double) up).cast(type);
        long out = 1 + (Math.multiplyExact(length, up) - 1) / down;
        return moveAxis(apply(input, coefficients, length, taps, up, down, half, out, boundary, constant), -1, axis);
    }

    /** Upsamples, applies the supplied FIR, then downsamples, including the convolution tail. */
    public static Tensor upFirDown(Tensor signal, Tensor coefficients, int up, int down) {
        return upFirDown(signal, coefficients, -1, up, down, SignalBoundary.CONSTANT, 0);
    }

    /** Centers a user-supplied FIR on the zeroth output sample while resampling by up/down. */
    public static Tensor polyphase(Tensor signal, int axis, int up, int down, Tensor coefficients,
                                   SignalBoundary boundary, double constant) {
        validateFactors(up, down);
        var input = moveAxis(signal, axis, -1);
        long length = positiveLength(input);
        long taps = positiveLength(coefficients);
        int divisor = gcd(up, down);
        up /= divisor;
        down /= divisor;
        if (up == 1 && down == 1) return signal;
        requireCoefficients(input, coefficients);
        var gain = Tensor.scalar(ScalarValue.int64(up)).cast(input.descriptor().dataType());
        return moveAxis(apply(input, coefficients.mul(gain), length, taps, up, down, (taps - 1) / 2,
                1 + (Math.multiplyExact(length, up) - 1) / down, boundary, constant), -1, axis);
    }

    /** Applies a polyphase FIR along a selected axis with an explicit boundary extension. */
    public static Tensor upFirDown(Tensor signal, Tensor coefficients, int axis, int up, int down,
                                   SignalBoundary boundary, double constant) {
        validateFactors(up, down);
        var input = moveAxis(signal, axis, -1);
        long length = positiveLength(input);
        long taps = positiveLength(coefficients);
        requireCoefficients(input, coefficients);
        long last = Math.addExact(Math.multiplyExact(length - 1, up), taps - 1);
        long out = Math.addExact(last / down, 1);
        var result = up == 1 && boundary == SignalBoundary.CONSTANT && constant == 0
                ? downsampleFir(input, coefficients, length, taps, down, out)
                : apply(input, coefficients, length, taps, up, down, 0, out, boundary, constant);
        return moveAxis(result, -1, axis);
    }

    private static Tensor downsampleFir(Tensor input, Tensor coefficients, long length, long taps, int down, long out) {
        var dimensions = input.descriptor().shape().dimensions().toArray(Dimension[]::new);
        var rows = dimensions.length == 1 ? input.expandDims(0) : TransformOps.flattenRange(input, 0, -2);
        // End the padded input at the last sampled time, including exactly one window when out == 1.
        long lastTime = (out - 1) * down;
        if (lastTime < length - 1) rows = rows.sliceAxis(-1, 0, lastTime + 1);
        var padded = SignalShapes.padAxis(rows, -1, taps - 1, Math.max(0, lastTime - (length - 1))).expandDims(1);
        // conv1d computes correlation, so reverse the taps for a causal FIR.
        var kernel = coefficients.flip(0).reshape(1, 1, taps);
        var geometry = new Conv1dAttrs(down, 0, 1, 1);
        var filtered = Autocast.disabled().call(() -> padded.conv1d(kernel, geometry));
        dimensions[dimensions.length - 1] = filtered.descriptor().shape().dimension(-1);
        return filtered.reshape(Shape.ofDimensions(dimensions));
    }

    private static void requireCoefficients(Tensor signal, Tensor coefficients) {
        if (coefficients.descriptor().shape().rank() != 1 || coefficients.descriptor().dataType() != signal.descriptor().dataType())
            throw new IllegalArgumentException("FIR coefficients must be a vector of the signal dtype.");
    }

    private static Tensor apply(Tensor signal, Tensor coefficients, long length, long taps,
                                int up, int down, long offset, long outputLength, SignalBoundary boundary, double constant) {
        Math.addExact(Math.multiplyExact(outputLength - 1, down), offset);
        var position = range(outputLength).mul(ScalarValue.int64(down)).add(ScalarValue.int64(offset));
        var base = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(up), List.of(position)).output(0);
        var phase = position.sub(base.mul(ScalarValue.int64(up)));
        // Only taps in the output's own phase multiply an original sample.
        var delay = range((taps - 1) / up + 1);
        var tap = phase.expandDims(-1).add(delay.mul(ScalarValue.int64(up)));
        var sample = base.expandDims(-1).sub(delay);
        var zero = ScalarValue.zero(signal.descriptor().dataType());
        var valid = tap.lessThan(SignalShapes.integer(taps));
        var picked = boundary.gather(signal, sample, length, constant);
        var weights = coefficients.gather(tap.minimum(ScalarValue.int64(taps - 1)), 0);
        return Tensor.where(valid, picked.mul(weights), Tensor.scalar(zero)).sum(-1);
    }

    private static Tensor range(long length) { return Tensor.iota(Shape.of(length), 0, DataType.INT64); }

    private static long positiveLength(Tensor signal) {
        var descriptor = signal.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() < 1 || descriptor.hasLogicalFormat()
                || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a ranked real FLOAT32 or FLOAT64 tensor.");
        long length = shape.dimension(-1).staticSize().orElse(0);
        if (length <= 0) throw new IllegalArgumentException("The resampled axis must have a positive static length.");
        return length;
    }

    private static void validateFactors(int up, int down) {
        if (up < 1 || down < 1) throw new IllegalArgumentException("Resampling factors must be positive.");
    }

    private static int gcd(int a, int b) {
        while (b != 0) {
            int remainder = a % b;
            a = b;
            b = remainder;
        }
        return a;
    }
}
