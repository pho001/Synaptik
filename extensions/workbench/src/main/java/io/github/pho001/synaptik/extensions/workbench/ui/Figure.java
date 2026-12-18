package io.github.pho001.synaptik.extensions.workbench.ui;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.signal.Zpk;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

public sealed interface Figure {
    record WavInput(AtomicReference<Path> selected) implements Figure {}
    record FrequencyInput(PlotLines plot, double nyquistHz, AtomicReference<Double> selected) implements Figure {}
    record Audio(String title, byte[] wav) implements Figure {
        public static final int MAX_BYTES = 4 * 1024 * 1024;

        public Audio {
            Objects.requireNonNull(title, "title");
            if (wav.length > MAX_BYTES) throw new IllegalArgumentException("Inline audio exceeds 4 MiB.");
            if (wav.length < 12 || wav[0] != 'R' || wav[1] != 'I' || wav[2] != 'F' || wav[3] != 'F'
                    || wav[8] != 'W' || wav[9] != 'A' || wav[10] != 'V' || wav[11] != 'E')
                throw new IllegalArgumentException("Inline audio requires a WAV recording.");
        }
    }
    record Plot(String title, double[] x, double[] y, String xLabel, String yLabel, int[] markedIndices, boolean logX) implements Figure {
        public Plot(String title, double[] x, double[] y, String xLabel, String yLabel) {
            this(title, x, y, xLabel, yLabel, new int[0], false);
        }
    }
    record DomainMarker(double x, String label) {}
    record PlotLines(String title, double[] x, List<String> names, double[][] y, String xLabel, String yLabel,
                     DomainMarker marker) implements Figure {
        public PlotLines(String title, double[] x, List<String> names, double[][] y, String xLabel, String yLabel) {
            this(title, x, names, y, xLabel, yLabel, null);
        }
    }
    record SpectrumComparison(PlotLines welch, PlotLines periodogram, PlotLines amplitude) implements Figure {}
    record MetricRow(String signal, double rms, double peak, double dc, long clipped, double snr) {}
    record SignalMetrics(List<MetricRow> rows, boolean detailed, boolean reference) implements Figure {
        public SignalMetrics { rows = List.copyOf(rows); }
    }
    record ValuesTable(String title, List<String> columns, List<List<String>> rows, boolean horizontalScroll) implements Figure {
        public ValuesTable(String title, List<String> columns, List<List<String>> rows) {
            this(title, columns, rows, false);
        }
    }
    record ImagePreview(String title, java.awt.image.BufferedImage image) implements Figure {}
    @FunctionalInterface interface FileWriter { void write(java.nio.file.Path target) throws java.io.IOException; }
    record FileOutput(String title, String fileName, FileWriter writer) implements Figure {}
    record Network(ModelStructure structure) implements Figure {}
    record AuthoredNetwork(Model.Source source) implements Figure {}

    static Figure model(Model model) {
        var source = model.source();
        return source.isPresent() ? new AuthoredNetwork(source.orElseThrow()) : new Network(model.structure());
    }
    record PoleZero(String title, List<Zpk.Root> zeros, List<Zpk.Root> poles, boolean discrete) implements Figure {}
    record Spectrogram(String title, double firstTimeMs, double timeStepMs, double frequencyStepHz,
                       int frequencyBins, double[] levelsDb, String levelLabel, double minDb, double maxDb) implements Figure {
        public int frames() { return levelsDb.length / frequencyBins; }
    }
    record Heatmap(String title, String xLabel, String yLabel, String levelLabel, double firstX, double firstY,
                   double stepX, double stepY, int rows, double[] levels, double min, double max, boolean squareCells) implements Figure {
        public Heatmap(String title, String xLabel, String yLabel, String levelLabel, double firstX, double firstY,
                       double stepX, double stepY, int rows, double[] levels, double min, double max) {
            this(title, xLabel, yLabel, levelLabel, firstX, firstY, stepX, stepY, rows, levels, min, max, false);
        }
        int columns() { return levels.length / rows; }
    }
}
