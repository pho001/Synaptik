package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.Objects;
import java.util.function.BiFunction;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;
import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;

/** Reusable centered short-time Fourier transform with explicit scaling and boundary extension. */
public final class ShortTimeFFT {
    public enum Mode { ONE_SIDED, ONE_SIDED_DOUBLED, TWO_SIDED, CENTERED }
    public enum Scaling { RAW, MAGNITUDE, PSD }

    /** Packed spectrum in [batch..., frames, frequencies, 2] order with absolute frame indices. */
    public record Frames(Tensor timeSeconds, Tensor frequencyHz, Tensor values, long firstFrame) {}

    private final Tensor window;
    private final long size;
    private final long hop;
    private final long fftLength;
    private final double sampleRate;
    private final Mode mode;
    private final Scaling scaling;
    private final long rotation;

    /** Uses natural one-sided bins and centers the phase on the window midpoint. */
    public ShortTimeFFT(Tensor window, long hop, long fftLength, double sampleRate) {
        this(window, hop, fftLength, sampleRate, Mode.ONE_SIDED, Scaling.RAW, 0L);
    }

    /** A null phase shift leaves sample zero of each analysis window as the phase origin. */
    public ShortTimeFFT(Tensor window, long hop, long fftLength, double sampleRate, Mode mode, Scaling scaling, Long phaseShift) {
        long[] shape = Convolution.dimensions(window);
        this.mode = Objects.requireNonNull(mode);
        this.scaling = Objects.requireNonNull(scaling);
        if (shape.length != 1 || hop < 1 || hop > shape[0] || fftLength < shape[0]
                || !Double.isFinite(sampleRate) || sampleRate <= 0
                || mode == Mode.ONE_SIDED_DOUBLED && scaling == Scaling.RAW)
            throw new IllegalArgumentException("Invalid window, hop, FFT length, sample rate or scaling.");
        this.size = shape[0];
        this.window = window;
        this.hop = hop;
        this.fftLength = fftLength;
        this.sampleRate = sampleRate;
        this.rotation = phaseShift == null ? 0 : Math.floorMod(Math.floorMod(phaseShift, size) + size / 2, size);
    }

    /** First frame whose window can overlap sample zero. */
    public long firstFrame() { return Math.floorDiv(size / 2 - size, hop) + 1; }

    /** Exclusive upper frame bound for the given signal length. */
    public long endFrame(long samples) {
        if (samples < 1) throw new IllegalArgumentException("Expected a positive signal length.");
        return 1 + Math.floorDiv(Math.addExact(samples - 1, size / 2), hop);
    }

    public Tensor frequencies() {
        var bins = oneSided() ? Fourier.rfftfreq(fftLength, 1 / sampleRate) : Fourier.fftfreq(fftLength, 1 / sampleRate);
        return mode == Mode.CENTERED ? Fourier.fftshift(bins) : bins;
    }

    /** Transforms all window positions overlapping a real input, with zero padding. */
    public Frames transform(Tensor signal, int axis) {
        long samples = signal.descriptor().shape().dimension(axis).staticSize().orElse(0);
        return transform(signal, axis, false, firstFrame(), endFrame(samples), 0, SignalBoundary.CONSTANT, null);
    }

    /**
     * Transforms an explicit frame range. The sample offset is the absolute position
     * of the input's first sample. Detrending, when provided, precedes windowing.
     */
    public Frames transform(Tensor signal, int axis, boolean packed, long first, long end, long sampleOffset,
                            SignalBoundary padding, BiFunction<Tensor, Integer, Tensor> detrend) {
        long[] dims = Convolution.dimensions(signal);
        int selected = signal.descriptor().shape().normalizeAxis(axis);
        if (end <= first || packed && (dims.length < 2 || selected == dims.length - 1 || dims[dims.length - 1] > 2
                || oneSided() && dims[dims.length - 1] != 1))
            throw new IllegalArgumentException("Invalid frame range or packed signal layout.");
        long n = dims[selected];
        var type = signal.descriptor().dataType();
        var times = range(Math.subtractExact(end, first)).add(integer(first));
        var origin = Math.subtractExact(Math.subtractExact(Math.multiplyExact(first, hop), size / 2), sampleOffset);
        Math.addExact(Math.addExact(origin, Math.multiplyExact(end - first - 1, hop)), size - 1);
        var start = range(end - first).mul(integer(hop)).add(integer(origin));
        var indices = start.expandDims(-1).add(range(size));
        var input = moveAxis(signal, selected, -1);
        var frames = padding.gather(input, indices, n, 0);
        if (packed) frames = moveAxis(frames, -3, -1);
        else frames = frames.expandDims(-1);
        if (detrend != null) {
            var next = detrend.apply(frames, -2);
            if (!frames.descriptor().equals(next.descriptor()))
                throw new IllegalArgumentException("Detrending must preserve frame shape and dtype.");
            frames = next;
        }
        var tapered = frames.mul(window.cast(type).expandDims(-1));
        tapered = SignalShapes.padAxis(tapered, -2, 0, fftLength - size);
        var transform = Fourier.transform(roll(tapered, rotation), -2, oneSided() ? Fourier.Mode.RFFT : Fourier.Mode.FORWARD);
        if (mode == Mode.CENTERED) transform = Fourier.fftshift(transform, -2);
        transform = transform.mul(factor(type));
        return new Frames(times.cast(DataType.FLOAT64).mul(hop / sampleRate), frequencies(), transform, first);
    }

    /** Returns the squared magnitude of each frame in [batch..., frames, frequencies] order. */
    public Spectral.Spectrogram spectrogram(Frames frames) {
        var x = frames.values();
        return new Spectral.Spectrogram(frames.timeSeconds(), frames.frequencyHz(), x.mul(x).sum(-1));
    }

    /** Reconstructs [batch..., time, components] for the requested absolute sample interval. */
    public Tensor inverse(Frames frames, long fromSample, long toSample) {
        var spectrum = frames.values();
        long[] dims = Convolution.dimensions(spectrum);
        int rank = dims.length;
        long bins = oneSided() ? fftLength / 2 + 1 : fftLength;
        if (rank < 3 || dims[rank - 1] != 2 || dims[rank - 2] != bins)
            throw new IllegalArgumentException("Spectrum shape does not match the transform.");
        long count = dims[rank - 3];
        long start = Math.subtractExact(Math.multiplyExact(frames.firstFrame(), hop), size / 2);
        long length = Math.addExact(Math.multiplyExact(count - 1, hop), size);
        if (toSample <= fromSample || fromSample < start || toSample > Math.addExact(start, length))
            throw new IllegalArgumentException("Requested samples are outside the frame interval.");
        var unscaled = spectrum.div(factor(spectrum.descriptor().dataType()));
        if (mode == Mode.CENTERED) unscaled = Fourier.ifftshift(unscaled, -2);
        var transform = Fourier.transform(unscaled, -2, fftLength, oneSided() ? Fourier.Mode.IRFFT : Fourier.Mode.INVERSE);
        var analysisFrames = roll(transform, rotation == 0 ? 0 : fftLength - rotation).sliceAxis(-2, 0, size);
        int components = oneSided() ? 1 : 2;
        var waveform = Signal.overlapFrames(analysisFrames.reshape(-1, count, size, components), hop, window)
                .sliceAxis(1, fromSample - start, toSample - start);
        var out = Arrays.copyOf(dims, rank - 1);
        out[rank - 3] = toSample - fromSample;
        out[rank - 2] = components;
        return waveform.reshape(out);
    }

    /** Whether the analysis window and hop cover every sample. */
    public Tensor invertible() { return ShortTimeWindows.checkNola(window, hop, 0); }

    private boolean oneSided() { return mode == Mode.ONE_SIDED || mode == Mode.ONE_SIDED_DOUBLED; }

    private Tensor factor(DataType type) {
        var weights = window.cast(type);
        var scale = switch (scaling) {
            case RAW -> Tensor.scalar(ScalarValue.one(type));
            case MAGNITUDE -> weights.sum().abs().reciprocal();
            case PSD -> weights.mul(weights).sum().mul(sampleRate).rsqrt();
        };
        if (mode != Mode.ONE_SIDED_DOUBLED) return scale;
        var bins = range(fftLength / 2 + 1);
        var paired = bins.greaterThan(integer(0)).logicalAnd(bins.lessOrEqual(integer((fftLength - 1) / 2)));
        double factor = scaling == Scaling.PSD ? Math.sqrt(2) : 2;
        return scale.mul(paired.cast(type).mul(factor - 1).add(1)).expandDims(-1);
    }

    private Tensor roll(Tensor signal, long split) {
        return split == 0 ? signal : Tensor.concat(-2, signal.sliceAxis(-2, split, fftLength), signal.sliceAxis(-2, 0, split));
    }

    private static Tensor range(long size) { return Tensor.iota(Shape.of(size), 0, DataType.INT64); }
}
