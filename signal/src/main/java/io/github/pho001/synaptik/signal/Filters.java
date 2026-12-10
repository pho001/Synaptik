package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;

/**
 * Symbolic design and application of digital filters for real, one-dimensional signals.
 * The windowed FIR kernel must have finite, nonzero gain at its normalization frequency.
 * A two-tap design with a known zero-ended window is rejected at construction.
 * If evaluated window weights give zero or nonfinite reference gain, every tap is NaN.
 * The four windowed FIR designs normalize in FLOAT64. They return FLOAT64 by default
 * and accept FLOAT32 or FLOAT64 as the output type.
 */
public final class Filters {
    private Filters() {}

    /** Returns symmetric FLOAT64 FIR low-pass taps with gain one at DC. */
    public static Tensor firLowPass(int taps, double cutoffHz, double sampleRateHz) {
        return firLowPass(taps, cutoffHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Returns symmetric low-pass taps using the selected window, with gain one at DC. */
    public static Tensor firLowPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window) {
        return firLowPass(taps, cutoffHz, sampleRateHz, window, DataType.FLOAT64);
    }

    /** Returns low-pass taps in the requested type, with gain normalized at DC. */
    public static Tensor firLowPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window,
                                    DataType outputType) {
        return fir(taps, 0, cutoffHz, sampleRateHz, false, 0, window, outputType);
    }

    /** Returns symmetric FLOAT64 FIR high-pass taps with gain one at Nyquist. */
    public static Tensor firHighPass(int taps, double cutoffHz, double sampleRateHz) {
        return firHighPass(taps, cutoffHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Returns symmetric high-pass taps using the selected window, with gain one at Nyquist. */
    public static Tensor firHighPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window) {
        return firHighPass(taps, cutoffHz, sampleRateHz, window, DataType.FLOAT64);
    }

    /** Returns high-pass taps in the requested type, with gain normalized at Nyquist. */
    public static Tensor firHighPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window,
                                     DataType outputType) {
        return fir(taps, 0, cutoffHz, sampleRateHz, true, 0.5, window, outputType);
    }

    /** Returns symmetric FLOAT64 FIR band-pass taps with gain one at the band center. */
    public static Tensor firBandPass(int taps, double lowerHz, double upperHz, double sampleRateHz) {
        return firBandPass(taps, lowerHz, upperHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Returns symmetric band-pass taps using the selected window, with gain one at the band center. */
    public static Tensor firBandPass(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window) {
        return firBandPass(taps, lowerHz, upperHz, sampleRateHz, window, DataType.FLOAT64);
    }

    /** Returns band-pass taps in the requested type, with gain normalized at the band center. */
    public static Tensor firBandPass(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window,
                                     DataType outputType) {
        requirePositiveLowerEdge(lowerHz);
        double center = (lowerHz / sampleRateHz + upperHz / sampleRateHz) / 2;
        return fir(taps, lowerHz, upperHz, sampleRateHz, false, center, window, outputType);
    }

    /** Returns symmetric FLOAT64 FIR band-stop taps with gain one at DC. */
    public static Tensor firBandStop(int taps, double lowerHz, double upperHz, double sampleRateHz) {
        return firBandStop(taps, lowerHz, upperHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Returns symmetric band-stop taps using the selected window, with gain one at DC. */
    public static Tensor firBandStop(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window) {
        return firBandStop(taps, lowerHz, upperHz, sampleRateHz, window, DataType.FLOAT64);
    }

    /** Returns band-stop taps in the requested type, with gain normalized at DC. */
    public static Tensor firBandStop(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window,
                                     DataType outputType) {
        requirePositiveLowerEdge(lowerHz);
        return fir(taps, lowerHz, upperHz, sampleRateHz, true, 0, window, outputType);
    }

    private static void requirePositiveLowerEdge(double lowerHz) {
        if (!(lowerHz > 0)) throw new IllegalArgumentException("The lower band edge must be above zero.");
    }

    private static Tensor fir(int taps, double lowerHz, double upperHz, double sampleRateHz,
                              boolean invert, double reference, WindowFunction window, DataType outputType) {
        if (outputType != DataType.FLOAT32 && outputType != DataType.FLOAT64)
            throw new IllegalArgumentException("FIR coefficients require FLOAT32 or FLOAT64 output.");
        if (!Double.isFinite(sampleRateHz) || !(sampleRateHz > 0))
            throw new IllegalArgumentException("Sampling rate must be finite and positive.");
        if (taps < 1 || invert && taps % 2 == 0)
            throw new IllegalArgumentException("Use positive taps, with an odd count when passing Nyquist.");
        if (!(lowerHz < upperHz && upperHz < sampleRateHz / 2))
            throw new IllegalArgumentException("Cutoff frequencies must increase and stay strictly below Nyquist.");

        if (taps == 2 && window.knownZeroEndpoints)
            throw new IllegalArgumentException("The symmetric two-sample " + window + " window is zero at both taps and cannot give unit gain.");

        var indices = Tensor.iota(Shape.of(taps), 0, DataType.INT64).cast(DataType.FLOAT64);
        var offset = indices.sub((taps - 1) / 2.0);
        var center = offset.equalTo(Tensor.scalar(ScalarValue.float64(0)));
        var safeOffset = offset.add(center.cast(DataType.FLOAT64));
        var pass = lowPassKernel(upperHz / sampleRateHz, offset, safeOffset, center);
        if (lowerHz > 0) pass = pass.sub(lowPassKernel(lowerHz / sampleRateHz, offset, safeOffset, center));
        if (invert) pass = center.cast(DataType.FLOAT64).sub(pass);
        var windowed = pass.mul(window.samples(taps, false));
        var referenceTurns = offset.mul(reference);
        var zeroPhaseResponse = reference == 0 ? windowed
                : windowed.mul(SignalPhase.ofTurns(referenceTurns.sub(referenceTurns.floor())).cosine());
        var gain = zeroPhaseResponse.sum();
        var valid = gain.isFinite().logicalAnd(gain.notEqualTo(Tensor.scalar(ScalarValue.float64(0))));
        var normalized = windowed.div(Tensor.where(valid, gain, Tensor.scalar(ScalarValue.float64(Double.NaN))));
        return outputType == DataType.FLOAT64 ? normalized : normalized.cast(outputType);
    }

    private static Tensor lowPassKernel(double cutoff, Tensor offset, Tensor safeOffset, Tensor center) {
        var turns = offset.mul(cutoff);
        var sine = SignalPhase.ofTurns(turns.sub(turns.floor())).sine();
        return Tensor.where(center, Tensor.scalar(ScalarValue.float64(2 * cutoff)), sine.div(safeOffset.mul(Math.PI)));
    }

    /**
     * Applies a causal FIR with zero initial history and returns one sample per input sample.
     * Both vectors must have the same FLOAT32 or FLOAT64 dtype, which is preserved under autocast.
     * Taps need a positive static length.
     */
    public static Tensor applyFir(Tensor signal, Tensor coefficients) {
        var type = realVector(signal);
        requireSameType(type, coefficients);
        long taps = fixedLength(coefficients);
        // The convolution primitive performs correlation, so the kernel must be reversed.
        var padded = signal.expandDims(0).expandDims(0).pad(new long[]{0, 0, taps - 1}, new long[3], ScalarValue.zero(type));
        var kernel = coefficients.flip(0).reshape(1, 1, taps);
        return Autocast.disabled().call(() -> padded.conv1d(kernel, Conv1dAttrs.defaults())).squeeze(0).squeeze(0);
    }

    /** Returns the one-sided linear magnitude response of a FIR for a transform at least as long as its taps. */
    public static Tensor firMagnitudeResponse(Tensor coefficients, long fftSize) {
        realVector(coefficients);
        if (fftSize < fixedLength(coefficients))
            throw new IllegalArgumentException("FFT size must be at least the number of taps.");
        return binPower(realFft(coefficients, fftSize)).sqrt();
    }

    /**
     * Reduces additive white noise with a frequency-domain Wiener filter estimated from noise-only samples.
     * Both real vectors need positive static lengths, matching FLOAT32 or FLOAT64 dtypes and the same sampling rate.
     * The vectors may differ in length. A silent reference yields unity gain.
     */
    public static WienerResult wienerDenoise(Tensor signal, Tensor referenceNoise) {
        var type = realVector(signal);
        requireSameType(type, referenceNoise);
        long length = fixedLength(signal);
        long noiseLength = fixedLength(referenceNoise);
        var observation = realFft(signal, length);
        var observedPower = binPower(observation);
        // White-noise power per unnormalized FFT bin is N times the mean square of the reference.
        var noisePower = referenceNoise.mul(referenceNoise).sum();
        if (noiseLength != length) {
            noisePower = noisePower.mul(Tensor.scalar(ScalarValue.float64((double) length / noiseLength)).cast(type));
        }
        var signalPower = observedPower.sub(noisePower).maximum(ScalarValue.zero(type));
        var totalPower = signalPower.add(noisePower);
        var silentBin = totalPower.equalTo(Tensor.scalar(ScalarValue.zero(type))).cast(type);
        var gain = signalPower.add(silentBin).div(totalPower.add(silentBin));
        var filtered = observation.mul(gain.expandDims(-1));
        var restored = Fourier.transform(filtered, 0, length, Fourier.Mode.IRFFT).squeeze(-1);
        return new WienerResult(restored, gain);
    }

    /** The restored signal and one gain per nonnegative FFT bin, starting at DC. */
    public record WienerResult(Tensor signal, Tensor gain) {}

    private static Tensor realFft(Tensor signal, long length) {
        return Fourier.transform(signal.expandDims(-1), 0, length, Fourier.Mode.RFFT);
    }

    private static Tensor binPower(Tensor fft) { return fft.mul(fft).sum(-1); }

    private static DataType realVector(Tensor value) {
        var descriptor = value.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat()
                || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a real FLOAT32 or FLOAT64 vector.");
        return type;
    }

    private static void requireSameType(DataType type, Tensor value) {
        if (realVector(value) != type) throw new IllegalArgumentException("Filter inputs must have the same dtype.");
    }

    private static long fixedLength(Tensor vector) {
        long length = vector.descriptor().shape().dimension(0).staticSize().orElse(0);
        if (length <= 0) throw new IllegalArgumentException("Expected a positive static vector length.");
        return length;
    }
}
