package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Objects;
import java.util.function.BiFunction;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;
import static io.github.pho001.synaptik.signal.SignalShapes.padAxis;

/** Spectral estimators for real and packed complex signals. */
public final class Spectral {
    private Spectral() {}

    /** Frequency bins to retain for real input. */
    public enum Sides { ONE_SIDED, TWO_SIDED }

    /** Aggregation across complete segments. MEDIAN uses the finite-segment bias correction. */
    public enum Average { MEAN, MEDIAN }

    /** DENSITY is normalized per hertz. SPECTRUM is normalized by the squared sum of the window. */
    public enum Scaling { DENSITY, SPECTRUM }

    /** Legacy complete-frame spectrogram products. */
    public enum SpectrogramMode { POWER, COMPLEX, MAGNITUDE, ANGLE, PHASE }

    /** Trend removed independently from each segment before applying its window. */
    public enum Detrend { NONE, CONSTANT, LINEAR }

    /** A frequency grid in Hz and values on that grid, with leading batch axes preserved. */
    public record Estimate(Tensor frequencyHz, Tensor values) {}

    /** Power values with a layout of [batch..., frames, frequencies]. */
    public record Spectrogram(Tensor timeSeconds, Tensor frequencyHz, Tensor values) {}

    /** Complete segments of {@code size} samples, starting every {@code hop} samples. */
    public record Segments(long size, long hop, long fftSize, WindowFunction window, Detrend detrend) {
        public Segments {
            if (size < 1 || hop < 1 || hop > size || fftSize < size)
                throw new IllegalArgumentException("Expected 1 <= hop <= segment size <= FFT size.");
            Objects.requireNonNull(window, "window");
            Objects.requireNonNull(detrend, "detrend");
        }

        /** Pass true to remove each segment's mean, or false to leave it undetrended. */
        public Segments(long size, long hop, long fftSize, WindowFunction window, boolean removeMean) {
            this(size, hop, fftSize, window, removeMean ? Detrend.CONSTANT : Detrend.NONE);
        }

        /** Uses the segment size for the FFT and removes the mean of each segment. */
        public Segments(long size, long hop, WindowFunction window) {
            this(size, hop, size, window, Detrend.CONSTANT);
        }

        /** Returns whether the configured detrending includes removal of the segment mean. */
        public boolean removeMean() { return detrend != Detrend.NONE; }
    }

    /** Computes a mean-removed rectangular periodogram in sample units squared per Hz. */
    public static Estimate periodogram(Tensor signal, double sampleRateHz) {
        long length = length(signal, false);
        return welch(signal, sampleRateHz, new Segments(length, length, WindowFunction.RECTANGULAR));
    }

    /** Computes a periodogram with optional zero-padding, windowing and mean removal. */
    public static Estimate periodogram(Tensor signal, double sampleRateHz, WindowFunction window,
                                       long fftSize, boolean removeMean) {
        return periodogram(signal, sampleRateHz, -1, window, fftSize,
                removeMean ? Detrend.CONSTANT : Detrend.NONE, Sides.ONE_SIDED, Scaling.DENSITY);
    }

    /** Computes a configurable periodogram along the given real time axis. */
    public static Estimate periodogram(Tensor signal, double sampleRateHz, int axis, WindowFunction window,
                                       long fftSize, Detrend detrend, Sides sides, Scaling scaling) {
        return periodogram(signal, sampleRateHz, axis, window, fftSize, detrend, sides, scaling, false);
    }

    /** Computes a two-sided periodogram of packed complex input. */
    public static Estimate periodogramComplex(Tensor signal, double sampleRateHz, int axis, WindowFunction window,
                                              long fftSize, Detrend detrend, Scaling scaling) {
        return periodogram(signal, sampleRateHz, axis, window, fftSize, detrend, Sides.TWO_SIDED, scaling, true);
    }

    private static Estimate periodogram(Tensor signal, double sampleRateHz, int axis, WindowFunction window,
                                        long fftSize, Detrend detrend, Sides sides, Scaling scaling, boolean packed) {
        int selected = timeAxis(signal, axis, packed);
        int time = packed ? -2 : -1;
        signal = moveAxis(signal, selected, time);
        long length = length(signal, packed);
        if (fftSize < 1) throw new IllegalArgumentException("FFT size must be positive.");
        long size = Math.min(length, fftSize);
        signal = signal.sliceAxis(time, 0, size);
        var segments = new Segments(size, size, fftSize, window, detrend);
        return relocate(welch(signal, prepare(signal, sampleRateHz, segments, sides, packed), Average.MEAN, scaling), selected, -1);
    }

    /** Returns the power of each complete segment without averaging. */
    public static Spectrogram spectrogram(Tensor signal, double sampleRateHz, int axis, Segments segments,
                                          Sides sides, Scaling scaling, boolean packed) {
        return spectrogram(signal, sampleRateHz, axis, segments, sides, scaling, packed, SpectrogramMode.POWER, null);
    }

    /** Computes a complete-frame spectrogram with optional custom detrending and output mode. */
    public static Spectrogram spectrogram(Tensor signal, double sampleRateHz, int axis, Segments segments,
                                          Sides sides, Scaling scaling, boolean packed, SpectrogramMode mode,
                                          BiFunction<Tensor, Integer, Tensor> detrend) {
        signal = moveAxis(signal, timeAxis(signal, axis, packed), packed ? -2 : -1);
        var transform = prepare(signal, sampleRateHz, segments, sides, packed, detrend);
        var centers = indices(transform.frameCount()).cast(DataType.FLOAT64).mul((double) segments.hop())
                .add(segments.size() / 2.0).div(sampleRateHz);
        var coefficients = transform.fft(signal);
        var values = switch (mode) {
            case POWER -> binPower(coefficients).mul(transform.scale(scaling));
            case COMPLEX -> coefficients.mul(transform.scale(scaling, false).sqrt());
            case MAGNITUDE -> binPower(coefficients).sqrt().mul(transform.scale(scaling, false).sqrt());
            case ANGLE -> angle(coefficients);
            case PHASE -> unwrap(angle(coefficients));
        };
        return new Spectrogram(centers, transform.frequencyHz(), values);
    }

    private static Tensor angle(Tensor coefficients) {
        var real = coefficients.select(-1, 0);
        var imag = coefficients.select(-1, 1);
        var type = type(real);
        var zero = Tensor.scalar(ScalarValue.zero(type));
        var one = Tensor.scalar(ScalarValue.one(type));
        var pi = Tensor.scalar(ScalarValue.float64(Math.PI)).cast(type);
        var vertical = real.equalTo(zero);
        var argument = imag.div(Tensor.where(vertical, one, real)).atan();
        var upper = imag.greaterOrEqual(zero);
        var correction = Tensor.where(real.lessThan(zero), Tensor.where(upper, pi, pi.neg()), zero);
        var axis = Tensor.where(imag.equalTo(zero), zero, Tensor.where(upper, pi.mul(.5), pi.mul(-.5)));
        return Tensor.where(vertical, axis, argument.add(correction));
    }

    private static Tensor unwrap(Tensor angle) {
        long bins = angle.descriptor().shape().dimension(-1).staticSize().orElseThrow();
        if (bins == 1) return angle;
        var diff = angle.sliceAxis(-1, 1, bins).sub(angle.sliceAxis(-1, 0, bins - 1));
        var pi = Tensor.scalar(ScalarValue.float64(Math.PI)).cast(type(angle));
        var zero = Tensor.scalar(ScalarValue.zero(type(angle)));
        var offsets = Tensor.where(diff.greaterThan(pi), pi.mul(-2),
                Tensor.where(diff.lessThan(pi.neg()), pi.mul(2), zero));
        return angle.add(padAxis(offsets.cumSum(-1), -1, 1, 0));
    }

    /** Computes the mean one-sided Welch density of a real signal in sample units squared per Hz. */
    public static Estimate welch(Tensor signal, double sampleRateHz, Segments segments) {
        return welch(signal, sampleRateHz, segments, Sides.ONE_SIDED, Average.MEAN);
    }

    /** Computes the Welch density of a real signal with time along its last axis. */
    public static Estimate welch(Tensor signal, double sampleRateHz, Segments segments, Sides sides, Average average) {
        return welch(signal, sampleRateHz, segments, sides, average, Scaling.DENSITY);
    }

    /** Computes a Welch density or power spectrum of a real signal with time along its last axis. */
    public static Estimate welch(Tensor signal, double sampleRateHz, Segments segments,
                                 Sides sides, Average average, Scaling scaling) {
        return welch(signal, prepare(signal, sampleRateHz, segments, sides, false), average, scaling);
    }

    /** Computes the mean two-sided Welch density of a packed complex signal. */
    public static Estimate welchComplex(Tensor signal, double sampleRateHz, Segments segments) {
        return welchComplex(signal, sampleRateHz, segments, Average.MEAN);
    }

    /**
     * Computes a two-sided Welch density. Input has shape [batch..., time, components],
     * with real and imaginary values in the final axis, or one real component.
     */
    public static Estimate welchComplex(Tensor signal, double sampleRateHz, Segments segments, Average average) {
        return welchComplex(signal, sampleRateHz, segments, average, Scaling.DENSITY);
    }

    /** Computes a two-sided Welch density or power spectrum of a packed complex signal. */
    public static Estimate welchComplex(Tensor signal, double sampleRateHz, Segments segments, Average average, Scaling scaling) {
        return welch(signal, prepare(signal, sampleRateHz, segments, Sides.TWO_SIDED, true), average, scaling);
    }

    /**
     * Welch estimate along the given time axis. The optional callback receives the
     * stack of unwindowed frames and its within-frame time axis, and returns matching frames.
     */
    public static Estimate welch(Tensor signal, double sampleRateHz, int axis, Segments segments,
                                 Sides sides, Average average, Scaling scaling, boolean packed,
                                 BiFunction<Tensor, Integer, Tensor> detrend) {
        int selected = timeAxis(signal, axis, packed);
        signal = moveAxis(signal, selected, packed ? -2 : -1);
        return relocate(welch(signal, prepare(signal, sampleRateHz, segments, sides, packed, detrend), average, scaling),
                selected, -1);
    }

    private static Estimate welch(Tensor signal, Transform transform, Average average, Scaling scaling) {
        var power = aggregate(binPower(transform.fft(signal)), -2, transform.frameCount(), average);
        return new Estimate(transform.frequencyHz(), power.mul(transform.scale(scaling)));
    }

    /** Spectral density of two signals, packed as real/imaginary pairs for {@code conj(X) * Y}. */
    public static Estimate crossSpectralDensity(Tensor x, Tensor y, double sampleRateHz, Segments segments) {
        return crossSpectralDensity(x, y, sampleRateHz, segments, Sides.ONE_SIDED, Average.MEAN);
    }

    /** Cross-spectral density of real signals with configurable frequency sides and aggregation. */
    public static Estimate crossSpectralDensity(Tensor x, Tensor y, double sampleRateHz, Segments segments,
                                                Sides sides, Average average) {
        return crossSpectralDensity(x, y, sampleRateHz, segments, sides, average, Scaling.DENSITY);
    }

    /** Computes a cross-spectral density or cross power spectrum of real signals. */
    public static Estimate crossSpectralDensity(Tensor x, Tensor y, double sampleRateHz, Segments segments,
                                                Sides sides, Average average, Scaling scaling) {
        return crossSpectralDensity(x, y, sampleRateHz, -1, segments, sides, average, scaling, false, null);
    }

    /** Computes the mean two-sided cross-spectral density of packed signals. */
    public static Estimate crossSpectralDensityComplex(Tensor x, Tensor y, double sampleRateHz, Segments segments) {
        return crossSpectralDensityComplex(x, y, sampleRateHz, segments, Average.MEAN);
    }

    /**
     * Two-sided cross-spectral density of packed signals. A one-component operand
     * is real. The shorter time axis is zero-padded. In median mode, real and
     * imaginary parts are aggregated independently.
     */
    public static Estimate crossSpectralDensityComplex(Tensor x, Tensor y, double sampleRateHz, Segments segments, Average average) {
        return crossSpectralDensityComplex(x, y, sampleRateHz, segments, average, Scaling.DENSITY);
    }

    /** Computes a two-sided cross-spectral density or cross power spectrum of packed signals. */
    public static Estimate crossSpectralDensityComplex(Tensor x, Tensor y, double sampleRateHz, Segments segments,
                                                       Average average, Scaling scaling) {
        return crossSpectralDensity(x, y, sampleRateHz, -2, segments, Sides.TWO_SIDED, average, scaling, true, null);
    }

    /** Cross spectrum along the given axis, zero-extending whichever input is shorter.
     * The packed values use the wider input dtype and the frequency grid uses FLOAT64. */
    public static Estimate crossSpectralDensity(Tensor x, Tensor y, double sampleRateHz, int axis, Segments segments,
                                                Sides sides, Average average, Scaling scaling, boolean packed,
                                                BiFunction<Tensor, Integer, Tensor> detrend) {
        int selected = timeAxis(x, axis, packed);
        int time = packed ? -2 : -1;
        x = moveAxis(x, selected, time);
        y = moveAxis(y, timeAxis(y, axis, packed), time);
        int batchRank = x.descriptor().shape().rank() + time;
        long nx = length(x, packed);
        long ny = length(y, packed);
        var a = x.descriptor().shape().dimensions();
        var b = y.descriptor().shape().dimensions();
        if (a.size() != b.size())
            throw new IllegalArgumentException("Cross-spectrum inputs must have equal rank.");
        for (int i = 0; i < batchRank; i++) {
            if (!a.get(i).equals(b.get(i)) && a.get(i).staticSize().orElse(0) != 1 && b.get(i).staticSize().orElse(0) != 1)
                throw new IllegalArgumentException("Cross-spectrum batch dimensions must broadcast.");
        }
        var type = type(x) == DataType.FLOAT64 || type(y) == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        x = padAxis(x.cast(type), time, 0, Math.max(0, ny - nx));
        y = padAxis(y.cast(type), time, 0, Math.max(0, nx - ny));
        var transform = prepare(x, sampleRateHz, segments, sides, packed, detrend);
        return relocate(crossSpectralDensity(x, y, transform, average, scaling), selected, -2);
    }

    private static int timeAxis(Tensor input, int axis, boolean packed) {
        var shape = input.descriptor().shape();
        int selected = shape.normalizeAxis(axis);
        if (packed && selected == shape.rank() - 1)
            throw new IllegalArgumentException("The selected time axis cannot be the packed component axis.");
        return selected;
    }

    private static Estimate relocate(Estimate estimate, int destination, int binsAxis) {
        return new Estimate(estimate.frequencyHz(), moveAxis(estimate.values(), binsAxis, destination));
    }

    private static Estimate crossSpectralDensity(Tensor x, Tensor y, Transform transform, Average average, Scaling scaling) {
        var cross = aggregate(crossPower(transform.fft(x), transform.fft(y)), -3, transform.frameCount(), average);
        return new Estimate(transform.frequencyHz(), cross.mul(transform.scale(scaling).expandDims(-1)));
    }

    /** Magnitude-squared coherence of two matching signals. Bins with zero power are undefined (NaN). */
    public static Estimate coherence(Tensor x, Tensor y, double sampleRateHz, Segments segments) {
        requireMatching(x, y, false);
        var transform = prepare(x, sampleRateHz, segments, Sides.ONE_SIDED, false);
        var a = transform.fft(x);
        var b = transform.fft(y);
        var normalized = crossPower(a, b).mean(-3).div(binPower(a).mean(-2).sqrt().expandDims(-1))
                .div(binPower(b).mean(-2).sqrt().expandDims(-1));
        return new Estimate(transform.frequencyHz(), binPower(normalized).minimum(ScalarValue.one(type(x))));
    }

    private record Transform(Segments segments, Tensor indices, Tensor weights, Tensor bins, double sampleRateHz,
                             long frameCount, Sides sides, boolean packed, BiFunction<Tensor, Integer, Tensor> detrend) {
        Tensor fft(Tensor signal) {
            int time = packed ? -2 : -1;
            var frames = signal.gather(indices, time);
            var detrended = detrend != null ? detrend.apply(frames, time) : switch (segments.detrend()) {
                case NONE -> frames;
                case CONSTANT -> frames.sub(frames.mean(time, true));
                case LINEAR -> SignalProcessing.detrendSegment(frames, time, segments.size(), SignalProcessing.Trend.LINEAR);
            };
            if (!frames.descriptor().equals(detrended.descriptor()))
                throw new IllegalArgumentException("Detrending must preserve frame shape and dtype.");
            var tapered = packed ? detrended.mul(weights.expandDims(-1)) : detrended.mul(weights).expandDims(-1);
            var mode = sides == Sides.ONE_SIDED ? Fourier.Mode.RFFT : Fourier.Mode.FORWARD;
            return Fourier.transform(tapered, -2, segments.fftSize(), mode);
        }

        Tensor frequencyHz() {
            long n = segments.fftSize();
            var signed = sides == Sides.ONE_SIDED ? bins
                    : Tensor.where(bins.lessThan(SignalShapes.integer(n - n / 2)), bins, bins.sub(ScalarValue.int64(n)));
            return signed.cast(DataType.FLOAT64).mul(sampleRateHz / n);
        }

        Tensor scale(Scaling scaling) { return scale(scaling, true); }

        Tensor scale(Scaling scaling, boolean foldOneSided) {
            var type = weights.descriptor().dataType();
            var fold = Tensor.scalar(ScalarValue.one(type));
            if (sides == Sides.ONE_SIDED && foldOneSided) {
                var endpoint = bins.equalTo(SignalShapes.integer(0));
                if (segments.fftSize() % 2 == 0)
                    endpoint = endpoint.logicalOr(bins.equalTo(SignalShapes.integer(segments.fftSize() / 2)));
                fold = fold.add(endpoint.logicalNot().cast(type));
            }
            // A neutral zero keeps IREE from folding a converted uniform window's sum to a single weight.
            // https://github.com/iree-org/iree/issues/25454
            var window = padAxis(weights, 0, 0, 1);
            return switch (scaling) {
                case DENSITY -> fold.div(window.mul(window).sum()).div(Tensor.scalar(ScalarValue.float64(sampleRateHz)).cast(type));
                case SPECTRUM -> {
                    var sum = window.sum();
                    yield fold.div(sum.mul(sum));
                }
            };
        }
    }

    private static Transform prepare(Tensor signal, double sampleRateHz, Segments segments, Sides sides, boolean packed) {
        return prepare(signal, sampleRateHz, segments, sides, packed, null);
    }

    private static Transform prepare(Tensor signal, double sampleRateHz, Segments segments, Sides sides, boolean packed,
                                     BiFunction<Tensor, Integer, Tensor> detrend) {
        Objects.requireNonNull(sides, "sides");
        if (packed && sides == Sides.ONE_SIDED && signal.descriptor().shape().dimension(-1).staticSize().orElse(0) != 1)
            throw new IllegalArgumentException("A one-sided spectrum requires real input.");
        long length = length(signal, packed);
        if (!Double.isFinite(sampleRateHz) || sampleRateHz <= 0)
            throw new IllegalArgumentException("Sampling rate must be finite and positive.");
        if (segments.size() > length) throw new IllegalArgumentException("The signal must contain a complete segment.");
        long frames = 1 + (length - segments.size()) / segments.hop();
        var lanes = indices(segments.size());
        var starts = indices(frames).mul(ScalarValue.int64(segments.hop())).expandDims(-1);
        var weights = segments.window().samples(segments.size(), true, type(signal));
        long binCount = sides == Sides.ONE_SIDED ? segments.fftSize() / 2 + 1 : segments.fftSize();
        return new Transform(segments, starts.add(lanes), weights, indices(binCount), sampleRateHz, frames, sides, packed, detrend);
    }

    private static Tensor binPower(Tensor complex) { return complex.mul(complex).sum(-1); }

    private static Tensor crossPower(Tensor x, Tensor y) {
        var xr = x.select(-1, 0);
        var xi = x.select(-1, 1);
        var yr = y.select(-1, 0);
        var yi = y.select(-1, 1);
        return Tensor.stack(-1, x.mul(y).sum(-1), xr.mul(yi).sub(xi.mul(yr)));
    }

    private static Tensor aggregate(Tensor power, int axis, long count, Average average) {
        return switch (average) {
            case MEAN -> power.mean(axis);
            case MEDIAN -> {
                if (count == 1) yield power.select(axis, 0);
                var sorted = power.sort(axis);
                var middle = sorted.select(axis, count / 2);
                if (count % 2 == 0) {
                    var half = Tensor.scalar(ScalarValue.float64(.5)).cast(type(power));
                    middle = middle.mul(half).add(sorted.select(axis, count / 2 - 1).mul(half));
                }
                // Correct the median's finite-segment bias relative to the mean periodogram.
                double bias = 1;
                for (long i = 1; i <= (count - 1) / 2; i++) bias += 1. / (2 * i + 1) - 1. / (2 * i);
                var nan = Tensor.scalar(ScalarValue.float64(Double.NaN)).cast(type(power));
                var correction = Tensor.scalar(ScalarValue.float64(bias)).cast(type(power));
                yield Tensor.where(power.isNaN().any(axis), nan, middle.div(correction));
            }
        };
    }

    private static Tensor indices(long length) { return Tensor.iota(Shape.of(length), 0, DataType.INT64); }

    private static DataType type(Tensor signal) { return signal.descriptor().dataType(); }

    private static long length(Tensor signal, boolean packed) {
        var descriptor = signal.descriptor();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.rank() < (packed ? 2 : 1) || descriptor.hasLogicalFormat()
                || type(signal) != DataType.FLOAT32 && type(signal) != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a ranked FLOAT32 or FLOAT64 signal with the requested layout.");
        if (packed) {
            long components = shape.dimension(-1).staticSize().orElse(0);
            if (components != 1 && components != 2)
                throw new IllegalArgumentException("Expected one or two static packed components.");
        }
        long length = shape.dimension(packed ? -2 : -1).staticSize().orElse(0);
        if (length <= 0) throw new IllegalArgumentException("The time axis must have a positive static length.");
        return length;
    }

    private static void requireMatching(Tensor x, Tensor y, boolean packed) {
        if (packed) {
            length(x, true);
            length(y, true);
            var a = x.descriptor().shape().dimensions();
            var b = y.descriptor().shape().dimensions();
            if (type(x) == type(y) && a.subList(0, a.size() - 1).equals(b.subList(0, b.size() - 1))) return;
        } else if (x.descriptor().equals(y.descriptor())) return;
        throw new IllegalArgumentException(packed
                ? "Packed cross-spectrum inputs must match in batch shape, time length and dtype."
                : "Cross-spectrum inputs must have matching shapes and dtypes.");
    }
}
