package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.io.AtomicFiles;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Audio;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Spectrogram;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Lag;
import io.github.pho001.synaptik.signal.Convolution;
import io.github.pho001.synaptik.signal.Filters;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Iir;
import io.github.pho001.synaptik.signal.IirDesign;
import io.github.pho001.synaptik.signal.Resampling;
import io.github.pho001.synaptik.signal.SavitzkyGolay;
import io.github.pho001.synaptik.signal.SignalBoundary;
import io.github.pho001.synaptik.signal.SignalProcessing;
import io.github.pho001.synaptik.signal.Spectral;
import io.github.pho001.synaptik.signal.WindowFunction;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.stream.IntStream;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.UnsupportedAudioFileException;

final class WorkflowSignal {
    static final int MAX_STEREO_FRAMES = maxAudioFrames(2);

    private WorkflowSignal() {}

    static int maxAudioFrames(int channels) { return (Audio.MAX_BYTES - 44) / (Short.BYTES * channels); }

    /** Interleaved time-major samples and the input files protected from export overwrite. */
    record Samples(Set<Path> sources, float sampleRate, HostValue hostSamples) {
        Samples {
            sources = Set.copyOf(sources);
            var shape = hostSamples.descriptor().shape();
            if (shape.rank() != 2 || shape.elementCount() == 0 || shape.dimension(1).staticSize().orElseThrow() > 2
                    || !Float.isFinite(sampleRate) || sampleRate <= 0)
                throw new IllegalArgumentException("Expected complete mono or stereo frames and a positive sample rate.");
        }

        Samples(Set<Path> sources, float sampleRate, int channels, double[] samples) {
            this(sources, sampleRate, HostValue.doubles(frameShape(samples.length, channels), samples));
        }

        Samples(Path source, float sampleRate, double[] samples) {
            this(source == null ? Set.of() : Set.of(source), sampleRate, 2, samples);
        }

        private static Shape frameShape(int count, int channels) {
            if (channels != 1 && channels != 2) throw new IllegalArgumentException("Expected mono or stereo samples.");
            return Shape.of(count / channels, channels);
        }

        int frames() { return Math.toIntExact(shape().dimension(0).staticSize().orElseThrow()); }
        int channels() { return Math.toIntExact(shape().dimension(1).staticSize().orElseThrow()); }
        Shape shape() { return hostSamples.descriptor().shape(); }
        List<String> channelNames() { return channels() == 1 ? List.of("Mono") : List.of("Left", "Right"); }
        Workflow.Type type() { return channels() == 1 ? Workflow.Type.MONO : Workflow.Type.STEREO; }
        Tensor input() { return Tensor.input(hostSamples.descriptor()); }
        Map<Tensor, HostValue> bind(Tensor input) { return Map.of(input, hostSamples); }
        Samples withValues(HostValue values) { return new Samples(sources, sampleRate, values); }

        double sampleAt(int index) { return WorkflowSignal.sampleAt(hostSamples, index); }
        double[] samples() { return amplitudes(hostSamples); }
    }

    static double[] amplitudes(HostValue value) {
        if (value.descriptor().dataType() == DataType.FLOAT64) return value.toDoubleArray();
        int count = Math.toIntExact(value.descriptor().shape().elementCount());
        return IntStream.range(0, count).mapToDouble(i -> sampleAt(value, i)).toArray();
    }

    private static double sampleAt(HostValue value, int index) {
        var data = value.data();
        if (value.descriptor().encodedDataType().isPresent())
            throw new IllegalArgumentException("Convert encoded samples to an ordinary numeric type before displaying them.");
        return switch (value.descriptor().dataType()) {
            case FLOAT64 -> data.getAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, index);
            case FLOAT32 -> data.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, index);
            case FLOAT16 -> Float.float16ToFloat(data.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, index));
            case BFLOAT16 -> BFloat16Bits.toFloat(data.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, index));
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(data.get(ValueLayout.JAVA_BYTE, index));
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(data.get(ValueLayout.JAVA_BYTE, index));
            case INT32 -> data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, index);
            case INT64 -> data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index);
            case BOOL -> data.get(ValueLayout.JAVA_BYTE, index);
        };
    }

    static ScalarValue scalar(Tensor input, double value) {
        return CastValueConversions.convert(ScalarValue.float64(value), input.descriptor().dataType());
    }

    static Samples read(Path file) throws IOException, UnsupportedAudioFileException {
        var path = file.toRealPath();
        if (!Files.isRegularFile(path) || Files.size(path) > Audio.MAX_BYTES)
            throw new IOException("Choose a WAV up to 4 MiB.");
        if (!AudioFileFormat.Type.WAVE.equals(AudioSystem.getAudioFileFormat(path.toFile()).getType()))
            throw new IOException("Choose a WAV recording.");
        try (var source = AudioSystem.getAudioInputStream(path.toFile())) {
            var format = source.getFormat();
            float rate = format.getSampleRate();
            int channels = format.getChannels();
            if ((channels != 1 && channels != 2) || !Float.isFinite(rate) || rate <= 0)
                throw new IOException("The recording must have one or two channels and a positive sample rate.");
            try (var pcm = AudioSystem.getAudioInputStream(pcmFormat(rate, channels), source)) {
                var bytes = pcm.readNBytes(Audio.MAX_BYTES);
                if (bytes.length > Audio.MAX_BYTES - 44 || bytes.length < 2 * channels || bytes.length % (2 * channels) != 0)
                    throw new IOException("Expected complete samples that fit in a 4 MiB PCM WAV.");
                return decodePcm(Set.of(path), rate, channels, bytes);
            }
        }
    }

    static Samples resample(Execution execution, Samples source, int targetRate) {
        int sourceRate = (int) source.sampleRate();
        if (sourceRate <= 0 || (double) sourceRate != source.sampleRate())
            throw new IllegalArgumentException("Resampling requires a positive whole-number input sample rate.");
        if (targetRate <= 0) throw new IllegalArgumentException("The target sample rate must be positive.");
        if (targetRate == sourceRate) return source;
        if (Math.ceilDiv((long) source.frames() * targetRate, sourceRate) > maxAudioFrames(source.channels()))
            throw new IllegalArgumentException("Choose a target sample rate that keeps the output within the 4 MiB WAV limit.");
        int divisor = gcd(sourceRate, targetRate);
        int up = targetRate / divisor;
        int down = sourceRate / divisor;
        // The native Kaiser design needs 20 * max(up, down) + 1 coefficients.
        if (20L * Math.max(up, down) + 1 > MAX_STEREO_FRAMES)
            throw new IllegalArgumentException("This sample-rate ratio needs too many filter coefficients. Choose a nearby rate.");
        var input = source.input();
        var output = Resampling.polyphase(input, 0, up, down, WindowFunction.kaiser(5), SignalBoundary.REFLECT, 0);
        return new Samples(source.sources(), targetRate, execution.compute(output, source.bind(input)));
    }

    static Samples delay(Execution execution, Samples source, int samples) {
        if (samples == 0) return source;
        if (samples >= source.frames()) {
            var value = source.hostSamples();
            return source.withValues(HostValue.copyOf(value.descriptor(), new byte[Math.toIntExact(value.data().byteSize())]));
        }
        var input = source.input();
        var delayed = input.sliceAxis(0, 0, source.frames() - samples)
                .pad(new long[]{samples, 0}, new long[]{0, 0}, ScalarValue.zero(input.descriptor().dataType()));
        return source.withValues(execution.compute(delayed, source.bind(input)));
    }

    static Samples gain(Execution execution, Samples source, double db) {
        var input = source.input();
        return source.withValues(execution.compute(input.mul(scalar(input, Math.pow(10, db / 20))), source.bind(input)));
    }

    static Samples mix(Execution execution, Samples a, Samples b, double balance) {
        if (a.channels() != b.channels()) throw new IllegalArgumentException("Mix inputs must have the same channel count.");
        return combine(execution, a, b, (first, second) -> first.mul(scalar(first, 1 - balance)).add(second.mul(scalar(second, balance))));
    }

    static Samples difference(Execution execution, Samples a, Samples b) {
        if (a.channels() != b.channels()) throw new IllegalArgumentException("Difference inputs must have the same channel count.");
        return combine(execution, a, b, Tensor::sub);
    }

    record Correlation(Lag lag, Plot plot) {}

    static Correlation correlate(Execution execution, Samples a, Samples b, int maxLag) {
        requireSameTimeGrid(a, b);
        if (a.channels() != 1 || b.channels() != 1)
            throw new IllegalArgumentException("Cross-correlation requires two mono signals.");
        var first = a.input();
        var second = b.input();
        var x = first.select(1, 0).sub(first.mean());
        var y = second.select(1, 0).sub(second.mean());
        int zero = a.frames() - 1;
        int limit = Math.min(maxLag, zero);
        var correlation = Convolution.correlate(y, x, Convolution.Mode.FULL, Convolution.Method.AUTO)
                .sliceAxis(0, zero - limit, zero + limit + 1);
        var energy = x.mul(x).sum().mul(y.mul(y).sum()).sqrt();
        var computed = execution.compute(List.of(correlation, energy), Map.of(first, a.hostSamples(), second, b.hostSamples()));
        double scale = sampleAt(computed.getLast(), 0);
        if (!(scale > 0) || !Double.isFinite(scale))
            throw new IllegalArgumentException("Cross-correlation requires two signals with finite, nonzero variation.");
        var scores = amplitudes(computed.getFirst());
        int peak = limit;
        for (int i = 0; i < scores.length; i++) {
            double score = scores[i];
            if (score > scores[peak] || score == scores[peak] && Math.abs(i - limit) < Math.abs(peak - limit))
                peak = i;
        }
        for (int i = 0; i < scores.length; i++) scores[i] /= scale;
        var lags = IntStream.rangeClosed(-limit, limit).asDoubleStream().toArray();
        var plot = new Plot("Cross-correlation", lags, scores, "Lag (samples)", "Correlation", new int[]{peak}, false);
        return new Correlation(new Lag(peak - limit, a.sampleRate()), plot);
    }

    static List<Samples> align(Execution execution, Samples a, Samples b, Lag lag) {
        requireSameTimeGrid(a, b);
        if (a.channels() != b.channels())
            throw new IllegalArgumentException("Align Signals requires inputs with the same channel count.");
        if (a.sampleRate() != lag.sampleRate())
            throw new IllegalArgumentException("The lag must be measured at the alignment inputs' sample rate.");
        if (Math.abs((long) lag.samples()) >= a.frames())
            throw new IllegalArgumentException("The lag must be shorter than the signals.");
        return List.of(delay(execution, a, Math.max(lag.samples(), 0)), delay(execution, b, Math.max(-lag.samples(), 0)));
    }

    static Samples join(Execution execution, Samples left, Samples right) {
        if (left.channels() != 1 || right.channels() != 1)
            throw new IllegalArgumentException("Join Channels requires two mono signals.");
        return combine(execution, left, right, (first, second) -> Tensor.concat(1, first, second));
    }

    private static Samples combine(Execution execution, Samples a, Samples b,
                                   BiFunction<Tensor, Tensor, Tensor> transform) {
        requireSameTimeGrid(a, b);
        var first = a.input();
        var second = b.input();
        var files = new HashSet<>(a.sources());
        files.addAll(b.sources());
        return new Samples(files, a.sampleRate(), execution.compute(transform.apply(first, second),
                Map.of(first, a.hostSamples(), second, b.hostSamples())));
    }

    private static void requireSameTimeGrid(Samples a, Samples b) {
        if (a.sampleRate() != b.sampleRate())
            throw new IllegalArgumentException("Inputs must share a sample rate. Use Resample to align them.");
        if (a.frames() != b.frames())
            throw new IllegalArgumentException("Inputs must have the same number of frames.");
    }

    static List<Samples> split(Execution execution, Samples source) {
        var input = source.input();
        var values = execution.compute(List.of(input.sliceAxis(1, 0, 1), input.sliceAxis(1, 1, 2)), source.bind(input));
        return values.stream().map(source::withValues).toList();
    }

    private static int gcd(int a, int b) {
        while (b != 0) {
            int remainder = a % b;
            a = b;
            b = remainder;
        }
        return a;
    }

    static Samples notch(Execution execution, Samples source, double frequency, double quality) {
        var input = source.input();
        var design = IirDesign.notch(frequency, quality, source.sampleRate());
        long pad = Math.min(source.frames() - 1L, Math.round(.075 * source.sampleRate()));
        var filtered = Iir.directFilterZeroPhase(input, design.numerator().cast(input.descriptor().dataType()),
                design.denominator().cast(input.descriptor().dataType()), 0,
                SignalBoundary.ANTISYMMETRIC_REFLECT, pad);
        return source.withValues(execution.compute(filtered, source.bind(input)));
    }

    static Samples wiener(Execution execution, Samples source, Samples reference) {
        if (source.sampleRate() != reference.sampleRate())
            throw new IllegalArgumentException("The noise reference and signal must have the same sample rate.");
        if (source.channels() != reference.channels())
            throw new IllegalArgumentException("The noise reference and signal must have the same channel count.");
        var signal = source.input();
        var noise = reference.input();
        var restored = Tensor.stack(1, IntStream.range(0, source.channels()).mapToObj(channel ->
                Filters.wienerDenoise(signal.select(1, channel), noise.select(1, channel)).signal()).toArray(Tensor[]::new));
        var files = new HashSet<>(source.sources());
        files.addAll(reference.sources());
        return new Samples(files, source.sampleRate(),
                execution.compute(restored, Map.of(signal, source.hostSamples(), noise, reference.hostSamples())));
    }

    static Samples localWiener(Execution execution, Samples source, int window) {
        var input = source.input();
        var filtered = Tensor.stack(1, IntStream.range(0, source.channels()).mapToObj(channel ->
                SignalProcessing.localWiener(input.select(1, channel), Double.NaN, window)).toArray(Tensor[]::new));
        return source.withValues(execution.compute(filtered, source.bind(input)));
    }

    static Samples median(Execution execution, Samples source, int window) {
        var input = source.input();
        var filtered = SignalProcessing.medianFilter(input, window, 1);
        return source.withValues(execution.compute(filtered, source.bind(input)));
    }

    static Samples savitzkyGolay(Execution execution, Samples source, int window, int order, int derivative) {
        var input = source.input();
        var filtered = SavitzkyGolay.filter(input, 0, window, order, derivative, 1.0 / source.sampleRate(), null, 0);
        return source.withValues(execution.compute(filtered, source.bind(input)));
    }

    enum SpectrumMethod {
        WELCH("Welch PSD"), PERIODOGRAM("Periodogram"), FFT_AMPLITUDE("FFT amplitude");

        final String label;

        SpectrumMethod(String label) { this.label = label; }
    }

    static PlotLines spectrum(Execution execution, Samples source, SpectrumMethod method) {
        return spectrum(execution, source, method, WorkflowSpectrumOptions.DEFAULT);
    }

    static PlotLines spectrum(Execution execution, Samples source, SpectrumMethod method, WorkflowSpectrumOptions options) {
        var input = source.input();
        boolean amplitude = method == SpectrumMethod.FFT_AMPLITUDE;
        int fftSize;
        Spectral.Estimate spec;
        if (method == SpectrumMethod.WELCH) {
            var segments = options.segments(source.frames());
            WorkflowSpectrumOptions.requireFrameBudget(source.frames(), source.channels(), segments);
            fftSize = (int) segments.fftSize();
            spec = Spectral.welch(input, source.sampleRate(), 0, segments, Spectral.Sides.ONE_SIDED,
                    options.average(), Spectral.Scaling.DENSITY, false, null);
        } else {
            // shortcut: analyze the first 65536 samples to bound chart size, revisit when plots decimate large spectra.
            int size = Math.min(source.frames(), options.fftSize() == 0 ? 65536 : options.fftSize());
            fftSize = options.fftSize() == 0 ? (int) Fourier.nextFastLen(size) : options.fftSize();
            var detrend = options.detrend(amplitude, size);
            var scaling = amplitude ? Spectral.Scaling.SPECTRUM : Spectral.Scaling.DENSITY;
            spec = Spectral.periodogram(input.sliceAxis(0, 0, size), source.sampleRate(), 0, options.window(),
                    fftSize, detrend, Spectral.Sides.ONE_SIDED, scaling);
        }
        var power = spec.values();
        var levels = amplitude ? power.sqrt() : power.maximum(scalar(power, 1e-14)).log().mul(scalar(power, 10 / Math.log(10)));
        var plots = new ArrayList<Tensor>();
        plots.add(spec.frequencyHz());
        for (int channel = 0; channel < source.channels(); channel++) plots.add(levels.select(1, channel));
        var values = execution.compute(plots, source.bind(input));
        var channels = new double[source.channels()][];
        for (int channel = 0; channel < source.channels(); channel++) channels[channel] = amplitudes(values.get(channel + 1));
        if (amplitude) {
            // One-sided power already doubles the interior bins. Peak amplitude doubles their magnitude.
            for (var channel : channels)
                for (int bin = 1; 2 * bin < fftSize; bin++) channel[bin] *= Math.sqrt(2);
        }
        String title = method == SpectrumMethod.WELCH ? "Input spectrum" : method.label;
        return new PlotLines(title, values.getFirst().toDoubleArray(), source.channelNames(),
                channels, "Frequency (Hz)", amplitude ? "Amplitude" : "PSD (dB/Hz)");
    }

    static List<Figure> waveforms(Samples source) {
        int stride = Math.max(1, Math.ceilDiv(source.frames(), 2048));
        int perBin = stride == 1 ? 1 : 2;
        var times = new double[Math.ceilDiv(source.frames(), stride) * perBin];
        int channels = source.channels();
        var names = source.channelNames();
        var amplitudes = new double[channels][times.length];
        for (int first = 0, index = 0; first < source.frames(); first += stride, index += perBin) {
            int last = Math.min(first + stride, source.frames());
            times[index] = (first + last - 1) / (2.0 * source.sampleRate());
            if (perBin == 2) times[index + 1] = times[index];
            for (int channel = 0; channel < amplitudes.length; channel++) {
                double low = source.sampleAt(channels * first + channel);
                double high = low;
                for (int frame = first + 1; frame < last; frame++) {
                    double sample = source.sampleAt(channels * frame + channel);
                    low = Math.min(low, sample);
                    high = Math.max(high, sample);
                }
                amplitudes[channel][index] = low;
                if (perBin == 2) amplitudes[channel][index + 1] = high;
            }
        }
        return IntStream.range(0, channels).mapToObj(channel -> (Figure) new PlotLines(
                names.get(channel) + " waveform", times, List.of(names.get(channel)),
                new double[][]{amplitudes[channel]}, "Time (s)", "Amplitude")).toList();
    }

    static List<Figure> compare(Execution execution, Samples before, Samples after) {
        if (before.sampleRate() != after.sampleRate() || before.frames() != after.frames() || before.channels() != after.channels())
            throw new IllegalArgumentException("Before and after must share a sample rate, frame count and channel count.");
        var figures = new ArrayList<Figure>();
        var names = before.channelNames();
        for (int channel = 0; channel < before.channels(); channel++)
            figures.add(overlayWaveform(names.get(channel) + " waveform", channel, List.of("Before", "After"), before, after));
        if (before.frames() >= 4) {
            figures.addAll(spectrograms(execution, before, "before"));
            figures.addAll(spectrograms(execution, after, "after"));
        }
        return List.copyOf(figures);
    }

    static List<Figure> overlay(List<String> names, Samples... signals) {
        var first = signals[0];
        for (var signal : signals)
            if (signal.sampleRate() != first.sampleRate() || signal.frames() != first.frames() || signal.channels() != first.channels())
                throw new IllegalArgumentException("Match sample rates, frame counts and channel counts to overlay waveforms.");
        var channels = first.channelNames();
        return IntStream.range(0, first.channels()).<Figure>mapToObj(channel ->
                overlayWaveform(channels.get(channel) + " waveform", channel, names, signals)).toList();
    }

    private static PlotLines overlayWaveform(String title, int channel, List<String> names, Samples... signals) {
        var first = signals[0];
        double rate = first.sampleRate();
        int count = Math.min(first.frames(), Math.min(4096, Math.max(2, (int) Math.round(.032 * rate))));
        int start = (first.frames() - count) / 3;
        var times = IntStream.range(start, start + count).mapToDouble(i -> 1000 * i / rate).toArray();
        var values = new double[signals.length][count];
        for (int series = 0; series < signals.length; series++) {
            var signal = signals[series];
            for (int i = 0; i < count; i++)
                values[series][i] = signal.sampleAt(signal.channels() * (start + i) + channel);
        }
        return new PlotLines(title, times, names, values, "Time (ms)", "Amplitude");
    }

    static List<Figure> spectrograms(Execution execution, Samples source) {
        return spectrograms(execution, source, WorkflowSpectrumOptions.DEFAULT, -85, -20);
    }

    static List<Figure> spectrograms(Execution execution, Samples source, WorkflowSpectrumOptions options, double low, double high) {
        if (low >= high) throw new IllegalArgumentException("Color maximum must exceed color minimum.");
        int window = options.segmentLength(source.frames(), 512);
        return spectrograms(execution, source, "", window, options.hop(window), source.frames(), window / 2 + 1,
                options.window(), low, high);
    }

    private static List<Figure> spectrograms(Execution execution, Samples source, String stage) {
        int window = Math.min(512, Integer.highestOneBit(source.frames() / 2));
        int hop = window / 2;
        int preview = Math.min(source.frames(), window + 159 * hop);
        double hzPerBin = source.sampleRate() / (double) window;
        int bins = Math.min(window / 2 + 1, Math.max(2, (int) Math.floor(3000 / hzPerBin) + 1));
        return spectrograms(execution, source, " · " + stage, window, hop, preview, bins, WindowFunction.HANN, -85, -20);
    }

    private static List<Figure> spectrograms(Execution execution, Samples source, String suffix, int window, int hop,
                                             int samples, int bins, WindowFunction taper, double low, double high) {
        var segments = new Spectral.Segments(window, hop, window, taper, window > 1);
        WorkflowSpectrumOptions.requireFrameBudget(samples, source.channels(), segments);
        var input = source.input();
        var spectrum = Spectral.spectrogram(input.sliceAxis(0, 0, samples), source.sampleRate(), 0, segments,
                Spectral.Sides.ONE_SIDED, Spectral.Scaling.DENSITY, false);
        double hzPerBin = source.sampleRate() / (double) window;
        int frames = 1 + (samples - window) / hop;
        // shortcut: thin out display columns for long inputs to keep the heatmap responsive.
        int stride = Math.ceilDiv(frames, 512);
        var power = spectrum.values().sliceAxis(-2, 0, frames, stride).sliceAxis(-1, 0, bins);
        var levels = power.maximum(scalar(power, 1e-12)).log().mul(scalar(power, 10 / Math.log(10)))
                .clamp(scalar(power, low), scalar(power, high));
        var plots = new ArrayList<Tensor>();
        plots.add(spectrum.timeSeconds().sliceAxis(0, 0, 1));
        for (int channel = 0; channel < source.channels(); channel++) plots.add(levels.select(0, channel));
        var values = execution.compute(plots, source.bind(input));
        var names = source.channelNames();
        double start = values.getFirst().toDoubleArray()[0] * 1000;
        return IntStream.range(0, source.channels()).mapToObj(channel -> (Figure) new Spectrogram(
                names.get(channel) + suffix, start,
                1000.0 * hop * stride / source.sampleRate(), hzPerBin, bins, amplitudes(values.get(channel + 1)), "dB/Hz", low, high))
                .toList();
    }

    static byte[] encode(Samples source) throws IOException {
        int count = Math.toIntExact(source.shape().elementCount());
        var pcm = ByteBuffer.allocate(Math.multiplyExact(count, Short.BYTES)).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) {
            double sample = source.sampleAt(i);
            if (!Double.isFinite(sample)) throw new IOException("The output contains a nonfinite sample.");
            pcm.putShort((short) Math.clamp(Math.round(sample * 32768), Short.MIN_VALUE, Short.MAX_VALUE));
        }
        var result = new ByteArrayOutputStream(pcm.capacity() + 44);
        var pcmFormat = new AudioFormat(source.sampleRate(), 16, source.channels(), true, false);
        try (var input = new AudioInputStream(new ByteArrayInputStream(pcm.array()), pcmFormat, source.frames())) {
            AudioSystem.write(input, AudioFileFormat.Type.WAVE, result);
        }
        return result.toByteArray();
    }

    static void export(Path path, byte[] bytes, boolean replace) throws IOException {
        AtomicFiles.publish(path, replace, temp -> Files.write(temp, bytes));
    }

    static AudioFormat pcmFormat(float rate, int channels) { return new AudioFormat(rate, 16, channels, true, false); }

    static Samples record(int rate, int channels, int seconds) throws IOException, javax.sound.sampled.LineUnavailableException {
        var format = pcmFormat(rate, channels);
        var bytes = new byte[Math.multiplyExact(Math.multiplyExact(rate, seconds), format.getFrameSize())];
        try (var line = AudioSystem.getTargetDataLine(format)) {
            line.open(format);
            line.start();
            for (int offset = 0; offset < bytes.length;) {
                int count = line.read(bytes, offset, Math.min(8192, bytes.length - offset));
                if (count <= 0) throw new IOException("Microphone recording stopped before the selected duration.");
                offset += count;
            }
        }
        return decodePcm(Set.of(), rate, channels, bytes);
    }

    static Samples decodePcm(Set<Path> sources, float rate, int channels, byte[] bytes) {
        var data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
        var samples = new double[data.remaining()];
        for (int i = 0; i < samples.length; i++) samples[i] = data.get() / 32768.0;
        return new Samples(sources, rate, channels, samples);
    }
}
