package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.signal.Filters;
import io.github.pho001.synaptik.signal.WindowFunction;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Map;

/** A real, causal finite impulse response filter. */
public final class Fir {
    private final Tensor coefficients;
    private final int taps;
    private final double sampleRateHz;

    private Fir(Tensor coefficients, int taps, double sampleRateHz) {
        this.coefficients = coefficients;
        this.taps = taps;
        this.sampleRateHz = sampleRateHz;
    }

    /** Designs a unit-DC-gain low-pass FIR with an odd number of taps and a symmetric Hamming window. */
    public static Fir lowPass(int taps, double cutoffHz, double sampleRateHz) {
        return lowPass(taps, cutoffHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Designs a low-pass FIR with the selected symmetric window. */
    public static Fir lowPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window) {
        return new Fir(Filters.firLowPass(taps, cutoffHz, sampleRateHz, window), taps, sampleRateHz);
    }

    /** Designs a symmetric Hamming-window high-pass FIR with gain one at Nyquist. */
    public static Fir highPass(int taps, double cutoffHz, double sampleRateHz) {
        return highPass(taps, cutoffHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Designs a high-pass FIR with the selected symmetric window. */
    public static Fir highPass(int taps, double cutoffHz, double sampleRateHz, WindowFunction window) {
        return new Fir(Filters.firHighPass(taps, cutoffHz, sampleRateHz, window), taps, sampleRateHz);
    }

    /** Designs a symmetric Hamming-window band-pass FIR with gain one at the band center. */
    public static Fir bandPass(int taps, double lowerHz, double upperHz, double sampleRateHz) {
        return bandPass(taps, lowerHz, upperHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Designs a band-pass FIR with the selected symmetric window. */
    public static Fir bandPass(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window) {
        return new Fir(Filters.firBandPass(taps, lowerHz, upperHz, sampleRateHz, window), taps, sampleRateHz);
    }

    /** Designs a symmetric Hamming-window band-stop FIR with gain one at DC. */
    public static Fir bandStop(int taps, double lowerHz, double upperHz, double sampleRateHz) {
        return bandStop(taps, lowerHz, upperHz, sampleRateHz, WindowFunction.HAMMING);
    }

    /** Designs a band-stop FIR with the selected symmetric window. */
    public static Fir bandStop(int taps, double lowerHz, double upperHz, double sampleRateHz, WindowFunction window) {
        return new Fir(Filters.firBandStop(taps, lowerHz, upperHz, sampleRateHz, window), taps, sampleRateHz);
    }

    /** Applies causal filtering with zero initial history and returns one output per input sample. */
    public SampledSignal apply(SampledSignal signal) {
        if (signal.sampleRateHz() != sampleRateHz)
            throw new IllegalArgumentException("The filter and signal must have the same sampling rate.");
        var input = signal.input();
        var output = Filters.applyFir(input, coefficients);
        return SampledSignal.of(signal.evaluate(output, input), sampleRateHz);
    }

    /** Returns the group delay of this symmetric filter, in samples. */
    public int groupDelaySamples() { return (taps - 1) / 2; }

    /** Returns the filter coefficients as the response to a unit impulse at time zero. */
    public SampledSignal impulseResponse() { return SampledSignal.fromTensor(coefficients, sampleRateHz); }

    /** Returns the impulse response cropped or zero-padded to the requested number of samples. */
    public SampledSignal impulseResponse(int sampleCount) {
        if (sampleCount < 1) throw new IllegalArgumentException("Impulse response length must be positive.");
        return SampledSignal.of(impulseResponse().samples(sampleCount), sampleRateHz);
    }

    /** Computes the one-sided frequency response as linear gain, with no amplitude-spectrum scaling. */
    public SampledSignal.Spectrum frequencyResponse(int fftSize) {
        var gain = SampledSignal.compute(Filters.firMagnitudeResponse(coefficients, fftSize), Map.of());
        return new SampledSignal.Spectrum(gain, sampleRateHz / fftSize);
    }

    @Override public String toString() { return "FIR · " + taps + " taps · " + sampleRateHz + " Hz"; }
}
