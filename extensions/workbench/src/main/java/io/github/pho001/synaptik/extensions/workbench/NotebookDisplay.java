package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.signal.Zpk;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.function.DoubleSupplier;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/** Display commands available in notebook cells and the console. */
public final class NotebookDisplay {
    static final ThreadLocal<Consumer<Figure>> OUTPUT = new ThreadLocal<>();

    private NotebookDisplay() {}

    /** Draws a line plot of the supplied values against their zero-based indices. */
    public static void plot(String title, double... values) {
        plot(title, IntStream.range(0, values.length).asDoubleStream().toArray(), values);
    }

    /** Draws a line plot from matching arrays of horizontal and vertical coordinates. */
    public static void plot(String title, double[] x, double[] y) {
        plotWithMarkers(title, x, y);
    }

    /** Draws a line plot with a logarithmic horizontal axis and positive x coordinates. */
    public static void plotLogX(String title, String xLabel, String yLabel, double[] x, double[] y) {
        requirePlotSize(x, y);
        linePlot(title, x.clone(), y.clone(), xLabel, yLabel, new int[0], true);
    }

    /** Overlays named lines on a common horizontal axis with a legend and patterned strokes. */
    public static void plotLines(String title, String xLabel, String yLabel, double[] x, String[] names, double[][] lines) {
        publish(lines(title, xLabel, yLabel, x, names, lines));
    }

    private static PlotLines lines(String title, String xLabel, String yLabel, double[] x, String[] names, double[][] lines) {
        var labels = List.of(names);
        if (labels.isEmpty() || labels.size() != lines.length || labels.stream().distinct().count() != labels.size())
            throw new IllegalArgumentException("Each line must have its own name.");
        var coordinates = x.clone();
        var series = new double[lines.length][];
        for (int i = 0; i < lines.length; i++) {
            series[i] = lines[i].clone();
            requirePlotSize(coordinates, series[i]);
            requireFiniteCoordinates(coordinates, series[i], false);
        }
        return new PlotLines(Objects.requireNonNull(title), coordinates, labels, series, xLabel, yLabel);
    }

    /** Plots the finite zeros and poles in the complex s-plane. */
    public static void plotPoleZero(String title, Zpk.Continuous system) {
        publish(new PoleZero(Objects.requireNonNull(title), system.zeros(), system.poles(), false));
    }

    /** Plots the finite zeros and poles in the complex z-plane with the unit circle. */
    public static void plotPoleZero(String title, Zpk.Discrete system) {
        publish(new PoleZero(Objects.requireNonNull(title), system.zeros(), system.poles(), true));
    }

    /** Draws a line plot with crosses at the specified zero-based sample indices. */
    public static void plotWithMarkers(String title, double[] x, double[] y, int... markedIndices) {
        requirePlotSize(x, y);
        for (int index : markedIndices) {
            if (index < 0 || index >= x.length)
                throw new IllegalArgumentException("Plot marker index is outside the series: " + index);
        }
        linePlot(title, x.clone(), y.clone(), null, null, markedIndices.clone(), false);
    }

    /** Draws the signal against time in milliseconds. */
    public static void plot(String title, SampledSignal signal) { plot(title, signal, signal.sampleCount()); }

    /** Draws the specified number of initial samples against time in milliseconds. */
    public static void plot(String title, SampledSignal signal, int sampleCount) {
        if (sampleCount < 1 || sampleCount > signal.sampleCount())
            throw new IllegalArgumentException("Plot sample count must be between 1 and the signal length.");
        linePlot(title, signal.timeMilliseconds(sampleCount), signal.samples(sampleCount), "Time (ms)", "Amplitude");
    }

    /** Draws a one-sided spectrum on a linear magnitude scale. */
    public static void plot(String title, SampledSignal.Spectrum spectrum) {
        linePlot(title, spectrum.frequencyHz(), spectrum.magnitudes(), "Frequency (Hz)", "Magnitude");
    }

    /** Draws a spectrum or filter response in dB relative to unit magnitude. */
    public static void plotDb(String title, SampledSignal.Spectrum spectrum) {
        linePlot(title, spectrum.frequencyHz(), spectrum.decibels(), "Frequency (Hz)", "Magnitude (dB re 1)");
    }

    /** Draws an STFT power spectrogram in dB relative to its peak. */
    public static void plot(String title, SampledSignal.Spectrogram spectrogram) {
        heatmap(title, spectrogram.firstTimeMs(), spectrogram.timeStepMs(), spectrogram.frequencyStepHz(),
                spectrogram.frequencyBins(), spectrogram.relativePowerDb(), "dB re peak", -60, 0);
    }

    private static void linePlot(String title, double[] x, double[] y, String xLabel, String yLabel) {
        linePlot(title, x, y, xLabel, yLabel, new int[0], false);
    }

    private static void linePlot(String title, double[] x, double[] y, String xLabel, String yLabel, int[] markedIndices,
                                 boolean logX) {
        requireFiniteCoordinates(x, y, logX);
        publish(new Plot(Objects.requireNonNull(title), x, y, xLabel, yLabel, markedIndices, logX));
    }

    private static void requireFiniteCoordinates(double[] x, double[] y, boolean logX) {
        for (int i = 0; i < x.length; i++) {
            if (!Double.isFinite(x[i]) || !Double.isFinite(y[i]))
                throw new IllegalArgumentException("Plot coordinates must be finite.");
            if (logX && x[i] <= 0)
                throw new IllegalArgumentException("A logarithmic horizontal axis requires positive x coordinates.");
        }
    }

    private static void requirePlotSize(double[] x, double[] y) {
        if (x.length != y.length || x.length < 2)
            throw new IllegalArgumentException("A plot needs at least two matching x and y values.");
        if (x.length > 4096)
            throw new IllegalArgumentException("A prototype plot supports up to 4096 points.");
    }

    /**
     * Draws a spectrogram with regularly spaced time and frequency bins.
     * The time bounds are frame centers in milliseconds, and frequencies run from zero to
     * {@code maxFrequencyHz}. Supply the dB levels in frame-major order, from low to high
     * frequency within each frame.
     */
    public static void spectrogram(String title, double firstTimeMs, double lastTimeMs, double maxFrequencyHz,
                                   int frequencyBins, double[] levelsDb) {
        spectrogram(title, firstTimeMs, lastTimeMs, maxFrequencyHz, frequencyBins, levelsDb, Double.NaN, Double.NaN);
    }

    /** Draws a spectrogram with a shared dB scale for comparing multiple recordings. */
    public static void spectrogram(String title, double firstTimeMs, double lastTimeMs, double maxFrequencyHz,
                                   int frequencyBins, double[] levelsDb, double minDb, double maxDb) {
        if (frequencyBins < 2 || levelsDb.length % frequencyBins != 0 || levelsDb.length / frequencyBins < 2)
            throw new IllegalArgumentException("A spectrogram needs at least two complete frames and two frequency bins.");
        if (!Double.isFinite(firstTimeMs) || !Double.isFinite(lastTimeMs) || !(lastTimeMs > firstTimeMs)
                || !Double.isFinite(maxFrequencyHz) || !(maxFrequencyHz > 0))
            throw new IllegalArgumentException("Spectrogram bounds must be finite and increasing.");
        if (!(Double.isNaN(minDb) && Double.isNaN(maxDb))
                && (!Double.isFinite(minDb) || !Double.isFinite(maxDb) || minDb >= maxDb))
            throw new IllegalArgumentException("The spectrogram dB range must be finite and increasing.");
        double frameStep = (lastTimeMs - firstTimeMs) / (levelsDb.length / frequencyBins - 1);
        heatmap(title, firstTimeMs, frameStep, maxFrequencyHz / (frequencyBins - 1), frequencyBins,
                levelsDb.clone(), "dB", minDb, maxDb);
    }

    /**
     * Draws a regularly spaced grid with labeled axes. Levels are column-major: all Y coordinates
     * for the first X coordinate, then all Y coordinates for the second X coordinate, and so on.
     */
    public static void heatmap(String title, String xLabel, String yLabel, String levelLabel,
                               double[] x, double[] y, double[] levels) {
        double xStep = regularStep(x);
        double yStep = regularStep(y);
        if ((long) x.length * y.length != levels.length)
            throw new IllegalArgumentException("The grid needs one level per coordinate pair.");
        var values = levels.clone();
        requireFiniteLevels(values);
        publish(new Heatmap(Objects.requireNonNull(title), Objects.requireNonNull(xLabel), Objects.requireNonNull(yLabel),
                Objects.requireNonNull(levelLabel), x[0], y[0], xStep, yStep, y.length, values, Double.NaN, Double.NaN));
    }

    private static double regularStep(double[] coordinates) {
        if (coordinates.length < 2) throw new IllegalArgumentException("Each grid axis needs at least two coordinates.");
        double first = coordinates[0];
        double last = coordinates[coordinates.length - 1];
        double step = (last - first) / (coordinates.length - 1);
        if (!Double.isFinite(first) || !Double.isFinite(step) || !(step > 0))
            throw new IllegalArgumentException("Grid coordinates must be finite and increasing.");
        double tolerance = Math.max(step * 1e-9, 4 * Math.max(Math.ulp(first), Math.ulp(last)));
        for (int i = 1; i < coordinates.length; i++) {
            if (!Double.isFinite(coordinates[i]) || !(coordinates[i] > coordinates[i - 1])
                    || Math.abs(coordinates[i] - Math.fma(i, step, first)) > tolerance)
                throw new IllegalArgumentException("Grid coordinates must be regularly spaced.");
        }
        return step;
    }

    private static void heatmap(String title, double firstTimeMs, double timeStepMs, double frequencyStepHz,
                                int frequencyBins, double[] levelsDb, String levelLabel, double minDb, double maxDb) {
        if (!Double.isFinite(firstTimeMs) || !Double.isFinite(timeStepMs) || !(timeStepMs > 0)
                || !Double.isFinite(frequencyStepHz) || !(frequencyStepHz > 0))
            throw new IllegalArgumentException("Spectrogram coordinates must be finite and increasing.");
        requireFiniteLevels(levelsDb);
        publish(new Spectrogram(Objects.requireNonNull(title), firstTimeMs, timeStepMs, frequencyStepHz,
                frequencyBins, levelsDb, levelLabel, minDb, maxDb));
    }

    private static void requireFiniteLevels(double[] levels) {
        for (double level : levels) {
            if (!Double.isFinite(level)) throw new IllegalArgumentException("Grid levels must be finite.");
        }
    }

    /** Displays an interactive diagram of the model's layers and connections. */
    public static void show(Model model) {
        publish(new Network(model.structure()));
    }

    /** Embeds up to 4 MiB of WAV audio with a playback button in the current output. */
    public static void audio(String title, Path wav) throws IOException {
        try (var stream = Files.newInputStream(wav)) {
            publish(new Audio(title, stream.readNBytes(Audio.MAX_BYTES + 1)));
        }
    }

    /** Opens a stereo WAV chooser. Following notebook cells read the chosen path via the returned supplier. */
    public static Supplier<Path> stereoWavInput(Path initialPath) {
        var path = new AtomicReference<>(Objects.requireNonNull(initialPath, "initialPath"));
        publish(new WavInput(path));
        return path::get;
    }

    /** Plots a spectrum where clicking sets a filter frequency, which can then be applied to following cells. */
    public static DoubleSupplier frequencyInput(String title, double[] frequencyHz, String[] names, double[][] levels,
                                                double initialHz, double nyquistHz) {
        if (!(initialHz > 0 && initialHz < nyquistHz) || !Double.isFinite(nyquistHz))
            throw new IllegalArgumentException("The selected frequency must lie between DC and Nyquist.");
        var selection = new AtomicReference<>(initialHz);
        publish(new FrequencyInput(lines(title, "Frequency (Hz)", "PSD (dB/Hz)", frequencyHz, names, levels),
                nyquistHz, selection));
        return selection::get;
    }

    private static void publish(Figure figure) {
        var receiver = OUTPUT.get();
        if (receiver == null) throw new IllegalStateException("Run the display command in a Workbench cell or console.");
        receiver.accept(figure);
    }

    sealed interface Figure permits Plot, PlotLines, SpectrumComparison, SignalMetrics, Network, Spectrogram,
            Heatmap, PoleZero, ValuesTable, ImagePreview, FileOutput, Audio, WavInput, FrequencyInput {}
    record WavInput(AtomicReference<Path> selected) implements Figure {}
    record FrequencyInput(PlotLines plot, double nyquistHz, AtomicReference<Double> selected) implements Figure {}
    record Audio(String title, byte[] wav) implements Figure {
        static final int MAX_BYTES = 4 * 1024 * 1024;

        Audio {
            Objects.requireNonNull(title, "title");
            if (wav.length > MAX_BYTES) throw new IllegalArgumentException("Inline audio exceeds 4 MiB.");
            if (wav.length < 12 || wav[0] != 'R' || wav[1] != 'I' || wav[2] != 'F' || wav[3] != 'F'
                    || wav[8] != 'W' || wav[9] != 'A' || wav[10] != 'V' || wav[11] != 'E')
                throw new IllegalArgumentException("Inline audio requires a WAV recording.");
        }
    }
    record Plot(String title, double[] x, double[] y, String xLabel, String yLabel, int[] markedIndices, boolean logX) implements Figure {
        Plot(String title, double[] x, double[] y, String xLabel, String yLabel) {
            this(title, x, y, xLabel, yLabel, new int[0], false);
        }
    }
    record DomainMarker(double x, String label) {}
    record PlotLines(String title, double[] x, List<String> names, double[][] y, String xLabel, String yLabel,
                     DomainMarker marker) implements Figure {
        PlotLines(String title, double[] x, List<String> names, double[][] y, String xLabel, String yLabel) {
            this(title, x, names, y, xLabel, yLabel, null);
        }
    }
    record SpectrumComparison(PlotLines welch, PlotLines periodogram, PlotLines amplitude) implements Figure {}
    record MetricRow(String signal, double rms, double peak, double dc, long clipped, double snr) {}
    record SignalMetrics(List<MetricRow> rows, boolean detailed, boolean reference) implements Figure {
        SignalMetrics { rows = List.copyOf(rows); }
    }
    record ValuesTable(String title, List<String> columns, List<List<String>> rows, boolean horizontalScroll) implements Figure {
        ValuesTable(String title, List<String> columns, List<List<String>> rows) {
            this(title, columns, rows, false);
        }
    }
    record ImagePreview(String title, java.awt.image.BufferedImage image) implements Figure {}
    @FunctionalInterface interface FileWriter { void write(java.nio.file.Path target) throws java.io.IOException; }
    record FileOutput(String title, String fileName, FileWriter writer) implements Figure {}
    record Network(ModelStructure structure) implements Figure {}
    record PoleZero(String title, List<Zpk.Root> zeros, List<Zpk.Root> poles, boolean discrete) implements Figure {}
    record Spectrogram(String title, double firstTimeMs, double timeStepMs, double frequencyStepHz,
                       int frequencyBins, double[] levelsDb, String levelLabel, double minDb, double maxDb) implements Figure {
        int frames() { return levelsDb.length / frequencyBins; }
    }
    record Heatmap(String title, String xLabel, String yLabel, String levelLabel, double firstX, double firstY,
                   double stepX, double stepY, int rows, double[] levels, double min, double max) implements Figure {
        int columns() { return levels.length / rows; }
    }
}
