package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Filters;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.signal.WindowFunction;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/** An immutable, uniformly sampled real signal. Analysis runs on the default Synaptik backend. */
public final class SampledSignal {
    private final double[] samples;
    private final double sampleRateHz;

    private SampledSignal(double[] samples, double sampleRateHz) {
        requireSampleRate(sampleRateHz);
        if (samples.length == 0) throw new IllegalArgumentException("A signal needs at least one sample.");
        for (double sample : samples) {
            if (!Double.isFinite(sample)) throw new IllegalArgumentException("Samples must be finite.");
        }
        this.samples = samples;
        this.sampleRateHz = sampleRateHz;
    }

    /** Copies real samples taken at a positive sampling rate in Hz. The first sample is at time zero. */
    public static SampledSignal of(double[] samples, double sampleRateHz) {
        return new SampledSignal(samples.clone(), sampleRateHz);
    }

    /** Evaluates a rank-one numeric tensor with no unbound inputs and uses its values as samples. */
    public static SampledSignal fromTensor(Tensor samples, double sampleRateHz) {
        requireSampleRate(sampleRateHz);
        var shape = samples.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != 1)
            throw new IllegalArgumentException("Signal samples must be a rank-one tensor.");
        return new SampledSignal(compute(samples.cast(DataType.FLOAT64), Map.of()), sampleRateHz);
    }

    /** Returns a copy of the samples in chronological order. */
    public double[] samples() { return samples.clone(); }

    /** Returns the number of samples. */
    public int sampleCount() { return samples.length; }

    /** Returns the sampling rate in Hz. */
    public double sampleRateHz() { return sampleRateHz; }

    /** Returns one time coordinate in milliseconds per sample, starting at zero. */
    public double[] timeMilliseconds() { return timeMilliseconds(sampleCount()); }

    /** Computes the one-sided FFT amplitude spectrum using a rectangular window. */
    public Spectrum amplitudeSpectrum() {
        return amplitudeSpectrum(WindowFunction.RECTANGULAR);
    }

    /** Computes the one-sided FFT amplitude spectrum, compensating for the sum of the periodic window weights. */
    public Spectrum amplitudeSpectrum(WindowFunction window) {
        int size = sampleCount();
        var input = input();
        var weights = window.samples(size, true);
        var result = compute(List.of(fftMagnitude(input.mul(weights), size), weights.sum()), Map.of(input, hostSamples()));
        var magnitudes = result.getFirst().toDoubleArray();
        double weightSum = result.getLast().toDoubleArray()[0];
        if (!(weightSum > 0)) throw new IllegalArgumentException("The selected window has no measurable gain at this length.");
        for (int k = 0; k < magnitudes.length; k++) {
            boolean endpoint = k == 0 || 2L * k == size;
            magnitudes[k] *= (endpoint ? 1.0 : 2.0) / weightSum;
        }
        return new Spectrum(magnitudes, sampleRateHz / size);
    }

    /** Computes one-sided STFT power with a periodic Hann window and complete, unpadded frames. */
    public Spectrogram spectrogram(int windowSize, int hopSize) {
        return spectrogram(windowSize, hopSize, WindowFunction.HANN);
    }

    /** Computes one-sided STFT power with the selected periodic window and complete, unpadded frames. */
    public Spectrogram spectrogram(int windowSize, int hopSize, WindowFunction window) {
        if (windowSize < 2 || windowSize > sampleCount())
            throw new IllegalArgumentException("Window size must be between 2 and the signal length.");
        if (hopSize < 1) throw new IllegalArgumentException("Hop size must be positive.");
        var input = input();
        var weights = window.samples(windowSize, true);
        var stft = Signal.stft(input.reshape(1, sampleCount(), 1), hopSize, weights, null, true);
        var power = evaluate(binPower(stft), input);
        return new Spectrogram(power, 500.0 * (windowSize - 1) / sampleRateHz,
                1000.0 * hopSize / sampleRateHz, sampleRateHz / windowSize, windowSize / 2 + 1);
    }

    /**
     * Reduces additive white noise with a Wiener filter estimated from a noise-only reference.
     * The reference must have the same sampling rate. Its duration may differ, and silence gives unity gain.
     * @param referenceNoise a segment containing only noise representative of the recording
     * @return the denoised signal and the linear gain applied to each FFT bin
     */
    public WienerResult wienerDenoise(SampledSignal referenceNoise) {
        if (referenceNoise.sampleRateHz() != sampleRateHz)
            throw new IllegalArgumentException("The reference noise and signal must have the same sampling rate.");
        var signalInput = input();
        var noiseInput = referenceNoise.input();
        var result = Filters.wienerDenoise(signalInput, noiseInput);
        var values = compute(List.of(result.signal(), result.gain()),
                Map.of(signalInput, hostSamples(), noiseInput, referenceNoise.hostSamples()));
        return new WienerResult(new SampledSignal(values.getFirst().toDoubleArray(), sampleRateHz),
                new Spectrum(values.getLast().toDoubleArray(), sampleRateHz / sampleCount()));
    }

    /** A denoised signal and a one-sided spectrum of the applied gains. */
    public record WienerResult(SampledSignal signal, Spectrum gain) {}

    @Override public String toString() { return "SampledSignal · " + sampleCount() + " samples · " + sampleRateHz + " Hz"; }

    double[] timeMilliseconds(int count) {
        return IntStream.range(0, count).mapToDouble(i -> 1000.0 * i / sampleRateHz).toArray();
    }

    double[] samples(int count) { return Arrays.copyOf(samples, count); }

    Tensor input() { return Tensor.input(DataType.FLOAT64, Shape.of(sampleCount())); }

    double[] evaluate(Tensor output, Tensor input) {
        return compute(output, Map.of(input, hostSamples()));
    }

    private HostValue hostSamples() { return HostValue.doubles(Shape.of(sampleCount()), samples); }

    static double[] compute(Tensor output, Map<Tensor, HostValue> bindings) {
        return compute(List.of(output), bindings).getFirst().toDoubleArray();
    }

    private static List<HostValue> compute(List<Tensor> outputs, Map<Tensor, HostValue> bindings) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
            return Execution.on(runtime).compute(outputs, bindings);
        }
    }

    private static Tensor fftMagnitude(Tensor samples, int fftSize) {
        var fft = Fourier.transform(samples.expandDims(-1), 0, fftSize, Fourier.Mode.RFFT);
        return binPower(fft).sqrt();
    }

    private static Tensor binPower(Tensor fft) { return fft.mul(fft).sum(-1); }

    static void requireSampleRate(double sampleRateHz) {
        if (!Double.isFinite(sampleRateHz) || sampleRateHz <= 0)
            throw new IllegalArgumentException("Sampling rate must be finite and positive.");
    }

    /** A one-sided spectrum with uniformly spaced frequencies starting at zero. */
    public static final class Spectrum {
        private final double[] magnitudes;
        private final double frequencyStepHz;

        Spectrum(double[] magnitudes, double frequencyStepHz) {
            this.magnitudes = magnitudes;
            this.frequencyStepHz = frequencyStepHz;
        }

        /** Returns the frequencies in Hz, starting with the DC bin. */
        public double[] frequencyHz() {
            return IntStream.range(0, magnitudes.length).mapToDouble(i -> i * frequencyStepHz).toArray();
        }

        /** Returns the linear magnitudes in ascending frequency order. */
        public double[] magnitudes() { return magnitudes.clone(); }

        /** Returns magnitude in dB relative to one, with a lower limit of −160 dB. */
        public double[] decibels() {
            return Arrays.stream(magnitudes).map(value -> 20 * Math.log10(Math.max(1e-8, value))).toArray();
        }

        @Override public String toString() { return "Spectrum · " + magnitudes.length + " frequency bins"; }
    }

    /** The squared magnitudes of a windowed STFT, with coordinates at the centers of the windows. */
    public static final class Spectrogram {
        private final double[] power;
        private final double firstTimeMs;
        private final double timeStepMs;
        private final double frequencyStepHz;
        private final int frequencyBins;

        private Spectrogram(double[] power, double firstTimeMs, double timeStepMs, double frequencyStepHz,
                            int frequencyBins) {
            this.power = power;
            this.firstTimeMs = firstTimeMs;
            this.timeStepMs = timeStepMs;
            this.frequencyStepHz = frequencyStepHz;
            this.frequencyBins = frequencyBins;
        }

        /** Returns the number of complete time frames. */
        public int frames() { return power.length / frequencyBins; }

        /** Returns the number of frequency bins per frame, including DC. */
        public int frequencyBins() { return frequencyBins; }

        /** Returns the time of each window center in milliseconds. */
        public double[] timeMilliseconds() {
            return IntStream.range(0, frames()).mapToDouble(i -> Math.fma(i, timeStepMs, firstTimeMs)).toArray();
        }

        /** Returns the frequencies of the bins in Hz, starting at zero. */
        public double[] frequencyHz() {
            return IntStream.range(0, frequencyBins).mapToDouble(i -> i * frequencyStepHz).toArray();
        }

        /** Returns linear STFT power, with ascending frequencies packed within each time frame. */
        public double[] power() { return power.clone(); }

        /** Returns dB relative to peak power, with silence and values below −60 dB shown as −60 dB. */
        public double[] relativePowerDb() {
            double peakLog = Math.log10(Arrays.stream(power).max().orElseThrow());
            return Arrays.stream(power).map(value -> value == 0 ? -60
                    : Math.max(-60, 10 * (Math.log10(value) - peakLog))).toArray();
        }

        double firstTimeMs() { return firstTimeMs; }
        double timeStepMs() { return timeStepMs; }
        double frequencyStepHz() { return frequencyStepHz; }

        @Override public String toString() { return "Spectrogram · " + frames() + " frames × " + frequencyBins + " bins"; }
    }
}
