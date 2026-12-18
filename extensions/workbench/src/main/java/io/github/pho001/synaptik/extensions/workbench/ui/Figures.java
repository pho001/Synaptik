package io.github.pho001.synaptik.extensions.workbench.ui;

import io.github.pho001.synaptik.extensions.workbench.model.NetworkDiagram;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Audio;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.AuthoredNetwork;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FrequencyInput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Heatmap;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Network;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PoleZero;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.SignalMetrics;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Spectrogram;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.SpectrumComparison;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.WavInput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.signal.Zpk;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Rectangle2D;
import java.text.DecimalFormat;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import javax.swing.BorderFactory;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTable;
import javax.swing.SpinnerNumberModel;
import javax.swing.table.DefaultTableCellRenderer;
import javax.swing.table.DefaultTableModel;
import org.jfree.chart.ChartPanel;
import org.jfree.chart.JFreeChart;
import org.jfree.chart.annotations.XYShapeAnnotation;
import org.jfree.chart.axis.AxisLocation;
import org.jfree.chart.axis.AxisSpace;
import org.jfree.chart.axis.LogAxis;
import org.jfree.chart.axis.NumberAxis;
import org.jfree.chart.axis.ValueAxis;
import org.jfree.chart.labels.StandardXYToolTipGenerator;
import org.jfree.chart.labels.StandardXYZToolTipGenerator;
import org.jfree.chart.plot.SeriesRenderingOrder;
import org.jfree.chart.plot.XYPlot;
import org.jfree.chart.renderer.GrayPaintScale;
import org.jfree.chart.renderer.xy.XYBlockRenderer;
import org.jfree.chart.renderer.xy.XYItemRenderer;
import org.jfree.chart.renderer.xy.XYLineAndShapeRenderer;
import org.jfree.chart.title.LegendTitle;
import org.jfree.chart.title.PaintScaleLegend;
import org.jfree.chart.ui.RectangleEdge;
import org.jfree.chart.util.ShapeUtils;
import org.jfree.data.Range;
import org.jfree.data.xy.DefaultXYZDataset;
import org.jfree.data.xy.XYDataset;
import org.jfree.data.xy.XYSeries;
import org.jfree.data.xy.XYSeriesCollection;

public final class Figures {
    public static String number(double value) { return String.format(Locale.ROOT, "%.6g", value); }

    private Figures() {}

    public static JComponent render(Figure figure) {
        return render(figure, () -> true, () -> {});
    }

    public static JComponent render(Figure figure, BooleanSupplier ready, Runnable apply) {
        return switch (figure) {
            case Plot plot -> lineChart(plot);
            case PlotLines plot -> titled(plot.title(), linesPanel(plot));
            case SpectrumComparison comparison -> spectrumComparison(comparison);
            case SignalMetrics metrics -> signalMetrics(metrics);
            case ValuesTable table -> titled(table.title(), valuesTable(table.title(), table.columns(),
                    table.rows().stream().map(List::toArray).toArray(Object[][]::new), false, table.horizontalScroll()));
            case Figure.ImagePreview preview -> FileFigures.preview(preview);
            case Figure.FileOutput file -> FileFigures.exportButton(file, ready);
            case PoleZero poleZero -> poleZeroChart(poleZero);
            case Network network -> new NetworkDiagram(network.structure());
            case AuthoredNetwork network -> NetworkDiagram.authored(network.source());
            case Audio audio -> new AudioPlayer(audio);
            case WavInput input -> new WavPicker(input, ready, apply);
            case FrequencyInput input -> frequencyPicker(input,
                    new SpinnerNumberModel(input.selected().get().doubleValue(), 0, input.nyquistHz(), 0.1), ready, apply);
            case Spectrogram spectrogram -> spectrogram(spectrogram);
            case Heatmap heatmap -> heatmap(heatmap, "x {1} · y {2} · {3}",
                    "Heatmap with %d columns and %d rows. Brighter cells show higher values."
                            .formatted(heatmap.columns(), heatmap.rows()));
        };
    }

    public static FrequencyPicker frequencyPicker(FrequencyInput input, SpinnerNumberModel frequency, BooleanSupplier ready, Runnable apply) {
        var chart = linesPanel(input.plot());
        return new FrequencyPicker(input, chart, titled(input.plot().title(), chart), frequency, ready, apply);
    }

    public static JComponent waveform(PlotLines plot) {
        var chart = linesPanel(plot);
        chart.getChart().removeLegend();
        chart.setPreferredSize(new Dimension(chart.getPreferredSize().width, 152));
        return titled(plot.title(), chart);
    }

    private static JComponent signalMetrics(SignalMetrics metrics) {
        var rows = metrics.rows().stream().map(row -> new Object[]{
                row.signal(), String.format(Locale.ROOT, "%.6g", row.rms()), String.format(Locale.ROOT, "%.6g", row.peak())
        }).toArray(Object[][]::new);
        var levels = valuesTable("Signal metrics", List.of("Signal", "RMS", "Peak |x|"), rows, true);
        if (!metrics.detailed()) return levels;
        var details = metrics.rows().stream().map(row -> metrics.reference()
                ? new Object[]{row.signal(), number(row.dc()), row.clipped(), number(row.snr())}
                : new Object[]{row.signal(), number(row.dc()), row.clipped()}).toArray(Object[][]::new);
        var columns = metrics.reference() ? List.of("Signal", "DC", "Clipped", "SNR (dB)") : List.of("Signal", "DC", "Clipped");
        var combined = new JPanel(new GridLayout(2, 1));
        combined.add(levels);
        combined.add(valuesTable("Detailed signal metrics", columns, details, true));
        combined.setMaximumSize(new Dimension(Integer.MAX_VALUE, combined.getPreferredSize().height));
        return combined;
    }

    private static JComponent valuesTable(String title, List<String> columns, Object[][] rows, boolean widerFirst) {
        return valuesTable(title, columns, rows, widerFirst, false);
    }

    private static JComponent valuesTable(String title, List<String> columns, Object[][] rows,
                                          boolean widerFirst, boolean horizontalScroll) {
        var table = new JTable(new DefaultTableModel(rows, columns.toArray()) {
            @Override public boolean isCellEditable(int row, int column) { return false; }
        }) {
            @Override public String getToolTipText(java.awt.event.MouseEvent event) {
                if (!horizontalScroll) return super.getToolTipText(event);
                int row = rowAtPoint(event.getPoint());
                int column = columnAtPoint(event.getPoint());
                if (row < 0 || column < 0 || !(getValueAt(row, column) instanceof String text)
                        || getFontMetrics(getFont()).stringWidth(text) + 8 <= getColumnModel().getColumn(column).getWidth())
                    return null;
                return "<html><body style='width:320px'>"
                        + text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                        + "</body></html>";
            }
        };
        table.getAccessibleContext().setAccessibleName(title);
        table.setRowHeight(25);
        if (widerFirst) table.getColumnModel().getColumn(0).setPreferredWidth(170);
        var text = new DefaultTableCellRenderer();
        text.putClientProperty("html.disable", true);
        table.setDefaultRenderer(Object.class, text);
        var header = table.getTableHeader().getDefaultRenderer();
        table.getTableHeader().setDefaultRenderer((owner, value, selected, focused, row, column) -> {
            var cell = header.getTableCellRendererComponent(owner, "", selected, focused, row, column);
            if (cell instanceof JLabel label) {
                label.putClientProperty("html.disable", true);
                label.setText(String.valueOf(value));
            }
            return cell;
        });
        var numeric = new DefaultTableCellRenderer();
        numeric.putClientProperty("html.disable", true);
        numeric.setHorizontalAlignment(JLabel.RIGHT);
        for (int column = 1; column < table.getColumnCount(); column++) {
            var definition = table.getColumnModel().getColumn(column);
            definition.setPreferredWidth(70);
            definition.setCellRenderer(numeric);
        }
        var panel = new JPanel(new BorderLayout());
        panel.setBorder(BorderFactory.createEmptyBorder(8, 4, 8, 4));
        if (horizontalScroll) {
            table.setAutoResizeMode(JTable.AUTO_RESIZE_OFF);
            var metrics = table.getFontMetrics(table.getTableHeader().getFont());
            for (int i = 0; i < table.getColumnCount(); i++) {
                int width = metrics.stringWidth(columns.get(i));
                for (var row : rows) width = Math.max(width, metrics.stringWidth(String.valueOf(row[i])));
                table.getColumnModel().getColumn(i).setPreferredWidth(Math.clamp(width + 8, 44, 280));
            }
            var scroll = new JScrollPane(table, JScrollPane.VERTICAL_SCROLLBAR_NEVER, JScrollPane.HORIZONTAL_SCROLLBAR_AS_NEEDED);
            int height = table.getPreferredSize().height + table.getTableHeader().getPreferredSize().height
                    + scroll.getHorizontalScrollBar().getPreferredSize().height + 4;
            scroll.setPreferredSize(new Dimension(300, height));
            panel.add(scroll, BorderLayout.CENTER);
        } else {
            panel.add(table.getTableHeader(), BorderLayout.NORTH);
            panel.add(table, BorderLayout.CENTER);
        }
        panel.setMaximumSize(new Dimension(Integer.MAX_VALUE, panel.getPreferredSize().height));
        return panel;
    }

    private static ChartPanel linesPanel(PlotLines figure) {
        return linesPanel(figure.title(), List.of(figure), new Dimension(420, 290));
    }

    public static LiveLines liveLines(PlotLines figure) {
        var chart = linesPanel(figure);
        return new LiveLines(titled(figure.title(), chart), chart);
    }

    public record LiveLines(JComponent view, ChartPanel chart) {
        public void update(PlotLines figure) {
            var plot = chart.getChart().getXYPlot();
            var dataset = (XYSeriesCollection) plot.getDataset();
            var renderer = (XYLineAndShapeRenderer) plot.getRenderer();
            dataset.setNotify(false);
            try {
                for (int i = 0; i < dataset.getSeriesCount(); i++) {
                    var series = dataset.getSeries(i);
                    series.clear();
                    addPoints(series, figure, i);
                    renderer.setSeriesShapesVisible(i, figure.x().length == 1);
                }
            } finally {
                dataset.setNotify(true);
            }
        }
    }

    private static JComponent spectrumComparison(SpectrumComparison comparison) {
        var panel = new JPanel(new GridLayout(2, 1));
        var size = new Dimension(420, 240);
        var psdTitle = "Power spectral density";
        var psd = linesPanel(psdTitle, List.of(labelSpectrum(comparison.welch(), "Welch PSD"),
                labelSpectrum(comparison.periodogram(), "Periodogram")), size);
        var amplitude = comparison.amplitude();
        var fft = linesPanel(amplitude.title(), List.of(amplitude), size);
        if (amplitude.names().size() == 1) fft.getChart().removeLegend();
        var psdFrequency = psd.getChart().getXYPlot().getDomainAxis();
        var fftFrequency = fft.getChart().getXYPlot().getDomainAxis();
        followAxisRange(psdFrequency, fftFrequency);
        followAxisRange(fftFrequency, psdFrequency);
        panel.add(titled(psdTitle, psd));
        panel.add(titled(amplitude.title(), fft));
        return panel;
    }

    private static void followAxisRange(ValueAxis source, ValueAxis target) {
        source.addChangeListener(event -> {
            if (source.isAutoRange()) {
                if (!target.isAutoRange()) target.setAutoRange(true);
            } else if (target.isAutoRange() || !target.getRange().equals(source.getRange())) {
                target.setRange(source.getRange());
            }
        });
    }

    private static PlotLines labelSpectrum(PlotLines plot, String method) {
        var labels = plot.names().size() == 1 ? List.of(method)
                : plot.names().stream().map(channel -> method + " · " + channel).toList();
        return new PlotLines(plot.title(), plot.x(), labels, plot.y(), plot.xLabel(), plot.yLabel());
    }

    private static ChartPanel linesPanel(String title, List<PlotLines> figures, Dimension size) {
        var dataset = new XYSeriesCollection();
        var renderer = new XYLineAndShapeRenderer(true, false);
        renderer.setDrawSeriesLineAsPath(true);
        var patterns = new float[][]{null, {7, 3}, {2, 4}, {10, 4, 2, 4}, {5, 3, 5, 6}};
        for (var figure : figures) {
            for (int i = 0; i < figure.names().size(); i++) {
                var series = new XYSeries(figure.names().get(i), false, true);
                addPoints(series, figure, i);
                int index = dataset.getSeriesCount();
                dataset.addSeries(series);
                renderer.setSeriesShapesVisible(index, figure.x().length == 1);
                renderer.setSeriesStroke(index, new BasicStroke(index == 0 ? 2.3f : 1.8f,
                        BasicStroke.CAP_BUTT, BasicStroke.JOIN_ROUND, 10, patterns[index % patterns.length], 0));
            }
        }
        var format = new DecimalFormat("0.######");
        renderer.setDefaultToolTipGenerator(new StandardXYToolTipGenerator("{0} · x {1} · y {2}", format, format));
        var first = figures.getFirst();
        var plot = new XYPlot(dataset, axis(first.xLabel()), axis(first.yLabel()), renderer);
        var mark = first.marker();
        var marker = mark == null ? null : new org.jfree.chart.plot.ValueMarker(mark.x());
        if (marker != null) {
            marker.setLabel(mark.label());
            marker.setLabelAnchor(org.jfree.chart.ui.RectangleAnchor.TOP_RIGHT);
            marker.setLabelTextAnchor(org.jfree.chart.ui.TextAnchor.TOP_LEFT);
            marker.setStroke(new BasicStroke(1.5f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER, 10, new float[]{4, 3}, 0));
            plot.addDomainMarker(marker);
        }
        plot.setSeriesRenderingOrder(SeriesRenderingOrder.FORWARD);
        var chart = new JFreeChart(plot);
        var names = figures.stream().flatMap(figure -> figure.names().stream()).toList();
        var panel = chartPanel(chart, title, size, "Line chart with series " + String.join(", ", names) + ".");
        var legend = new LegendTitle(plot);
        chart.addLegend(legend);
        WorkbenchTheme.style(panel, theme -> {
            applyTheme(panel, theme);
            if (marker != null) {
                marker.setPaint(theme.muted);
                marker.setLabelPaint(theme.text);
            }
            for (int i = 0; i < dataset.getSeriesCount(); i++)
                renderer.setSeriesPaint(i, i % 2 == 0 ? theme.text : theme.accent);
            legend.setBackgroundPaint(theme.chart);
            legend.setItemPaint(theme.text);
        });
        return panel;
    }

    private static void addPoints(XYSeries series, PlotLines figure, int index) {
        for (int j = 0; j < figure.x().length; j++) series.add(figure.x()[j], figure.y()[index][j], false);
    }

    private static JComponent poleZeroChart(PoleZero figure) {
        var zeros = rootSeries("Zeros", figure.zeros());
        var poles = rootSeries("Poles", figure.poles());
        var dataset = new XYSeriesCollection(zeros);
        dataset.addSeries(poles);
        var renderer = new XYLineAndShapeRenderer(false, true);
        renderer.setSeriesShape(0, new Ellipse2D.Double(-6, -6, 12, 12));
        renderer.setSeriesShapesFilled(0, false);
        renderer.setSeriesOutlineStroke(0, new BasicStroke(2f));
        renderer.setSeriesShape(1, ShapeUtils.createDiagonalCross(5f, 1.25f));
        var format = new DecimalFormat("0.######");
        renderer.setDefaultToolTipGenerator(new StandardXYToolTipGenerator("{0} · Re {1} · Im {2}", format, format));
        var variable = figure.discrete() ? "z" : "s";
        var bounds = Range.combine(dataset.getDomainBounds(false), dataset.getRangeBounds(false));
        double limit = figure.discrete() ? 1 : 0;
        if (bounds != null) limit = Math.max(limit, Math.max(Math.abs(bounds.getLowerBound()), Math.abs(bounds.getUpperBound())));
        if (limit == 0) limit = 1;
        var extent = new Range(-limit, limit);
        var plot = new SquareCellPlot(dataset, axis("Re(" + variable + ")"), axis("Im(" + variable + ")"), renderer, 1, 1) {
            @Override public Range getDataRange(ValueAxis axis) { return extent; }
        };
        plot.setDomainZeroBaselineVisible(true);
        plot.setRangeZeroBaselineVisible(true);
        plot.setSeriesRenderingOrder(SeriesRenderingOrder.FORWARD);
        var chart = new JFreeChart(plot);
        var panel = chartPanel(chart, figure.title(), new Dimension(420, 350),
                "Pole–zero diagram with %d zeros and %d poles.".formatted(zeros.getItemCount(), poles.getItemCount()));
        var legend = new LegendTitle(plot);
        chart.addLegend(legend);
        WorkbenchTheme.style(panel, theme -> {
            applyTheme(panel, theme);
            renderer.setSeriesPaint(0, theme.accent);
            renderer.setSeriesPaint(1, theme.text);
            plot.setDomainZeroBaselinePaint(theme.muted);
            plot.setRangeZeroBaselinePaint(theme.muted);
            legend.setBackgroundPaint(theme.chart);
            legend.setItemPaint(theme.text);
            if (figure.discrete()) {
                plot.clearAnnotations();
                var dash = new BasicStroke(1f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_ROUND, 10, new float[]{5, 4}, 0);
                plot.addAnnotation(new XYShapeAnnotation(new Ellipse2D.Double(-1, -1, 2, 2), dash, theme.muted));
            }
        });
        return titled(figure.title(), panel);
    }

    private static XYSeries rootSeries(String label, List<Zpk.Root> roots) {
        var values = new XYSeries(label + " (" + roots.size() + ")", false, true);
        for (var root : roots) values.add(root.real(), root.imaginary(), false);
        return values;
    }

    private static JComponent lineChart(Plot figure) {
        var points = new XYSeries(figure.title(), false, true);
        for (int i = 0; i < figure.x().length; i++) points.add(figure.x()[i], figure.y()[i], false);
        var renderer = new XYLineAndShapeRenderer(points.getItemCount() > 1, points.getItemCount() == 1);
        renderer.setSeriesStroke(0, new BasicStroke(1.8f));
        var format = new DecimalFormat("0.######");
        renderer.setDefaultToolTipGenerator(new StandardXYToolTipGenerator("x {1} · y {2}", format, format));
        var dataset = new XYSeriesCollection(points);
        if (figure.markedIndices().length > 0) {
            var markers = new XYSeries("Marked samples", false, true);
            for (int index : figure.markedIndices()) markers.add(figure.x()[index], figure.y()[index], false);
            dataset.addSeries(markers);
            renderer.setSeriesLinesVisible(1, false);
            renderer.setSeriesShapesVisible(1, true);
            renderer.setSeriesShape(1, ShapeUtils.createDiagonalCross(5f, 1.25f));
        }
        var domain = figure.logX() ? new LogAxis(figure.xLabel()) : axis(figure.xLabel());
        var plot = new XYPlot(dataset, domain, axis(figure.yLabel()), renderer);
        plot.setSeriesRenderingOrder(SeriesRenderingOrder.FORWARD);
        var panel = chartPanel(new JFreeChart(plot), figure.title(), new Dimension(420, 230),
                "Line chart with " + points.getItemCount() + " points."
                        + (figure.markedIndices().length == 0 ? "" : " Marked samples: " + figure.markedIndices().length + "."));
        WorkbenchTheme.style(panel, theme -> {
            applyTheme(panel, theme);
            renderer.setSeriesPaint(0, theme.accent);
            renderer.setSeriesPaint(1, theme.text);
        });
        return titled(figure.title(), panel);
    }

    private static JComponent spectrogram(Spectrogram figure) {
        var grid = new Heatmap(figure.title(), "Time (ms)", "Frequency (Hz)", figure.levelLabel(),
                figure.firstTimeMs(), 0, figure.timeStepMs(), figure.frequencyStepHz(), figure.frequencyBins(),
                figure.levelsDb(), figure.minDb(), figure.maxDb());
        return heatmap(grid, "{1} ms · {2} Hz · {3} " + figure.levelLabel(),
                "Spectrogram with %d time frames and %d frequency bins. Brighter cells show higher dB levels."
                        .formatted(figure.frames(), figure.frequencyBins()));
    }

    private static JComponent heatmap(Heatmap figure, String toolTip, String description) {
        double[] levels = figure.levels();
        var x = new double[levels.length];
        var y = new double[levels.length];
        for (int i = 0; i < levels.length; i++) {
            x[i] = Math.fma(i / figure.rows(), figure.stepX(), figure.firstX());
            y[i] = Math.fma(i % figure.rows(), figure.stepY(), figure.firstY());
        }
        var dataset = new DefaultXYZDataset();
        dataset.addSeries(figure.title(), new double[][]{x, y, levels});
        double min = figure.min();
        double max = figure.max();
        if (Double.isNaN(min)) {
            var stats = Arrays.stream(levels).summaryStatistics();
            min = stats.getMin();
            max = stats.getMax();
        }
        if (min == max) {
            double padding = Math.max(0.5, Math.ulp(min));
            min = Math.max(-Double.MAX_VALUE, min - padding);
            max = Math.min(Double.MAX_VALUE, max + padding);
        }
        var scale = new GrayPaintScale(min, max);
        var renderer = new XYBlockRenderer();
        renderer.setBlockWidth(figure.stepX());
        renderer.setBlockHeight(figure.stepY());
        renderer.setPaintScale(scale);
        var format = new DecimalFormat("0.##");
        renderer.setDefaultToolTipGenerator(new StandardXYZToolTipGenerator(toolTip, format, format, format));
        var xAxis = axis(figure.xLabel());
        var yAxis = axis(figure.yLabel());
        var plot = figure.squareCells()
                ? new SquareCellPlot(dataset, xAxis, yAxis, renderer, figure.stepX(), figure.stepY())
                : new XYPlot(dataset, xAxis, yAxis, renderer);
        double frameMargin = figure.squareCells() || figure.columns() == 1 ? figure.stepX() / 2 : 0;
        plot.getDomainAxis().setRange(figure.firstX() - frameMargin,
                Math.fma(figure.columns() - 1, figure.stepX(), figure.firstX()) + frameMargin);
        double rowMargin = figure.squareCells() || figure.rows() == 1 ? figure.stepY() / 2 : 0;
        plot.getRangeAxis().setRange(figure.firstY() - rowMargin,
                Math.fma(figure.rows() - 1, figure.stepY(), figure.firstY()) + rowMargin);
        plot.setDomainGridlinesVisible(false);
        plot.setRangeGridlinesVisible(false);
        var legendAxis = axis(figure.levelLabel());
        legendAxis.setRange(min, max);
        var legend = new PaintScaleLegend(scale, legendAxis);
        legend.setPosition(RectangleEdge.RIGHT);
        legend.setAxisLocation(AxisLocation.BOTTOM_OR_RIGHT);
        legend.setStripWidth(13);
        legend.setMargin(8, 0, 8, 6);
        var chart = new JFreeChart(plot);
        chart.addSubtitle(legend);
        var panel = chartPanel(chart, figure.title(), new Dimension(520, 300), description);
        WorkbenchTheme.style(panel, theme -> {
            applyTheme(panel, theme);
            legend.setBackgroundPaint(theme.chart);
            applyAxisTheme(legendAxis, theme);
        });
        return titled(figure.title(), panel);
    }

    private static class SquareCellPlot extends XYPlot {
        private final double stepX;
        private final double stepY;

        SquareCellPlot(XYDataset dataset, ValueAxis x, ValueAxis y, XYItemRenderer renderer, double stepX, double stepY) {
            super(dataset, x, y, renderer);
            this.stepX = stepX;
            this.stepY = stepY;
        }

        @Override protected AxisSpace calculateAxisSpace(Graphics2D g, Rectangle2D area) {
            var space = super.calculateAxisSpace(g, area);
            var data = space.shrink(area, null);
            getAxisOffset().trim(data);
            double columns = getDomainAxis().getRange().getLength() / stepX;
            double rows = getRangeAxis().getRange().getLength() / stepY;
            double pixelsPerCell = Math.min(data.getWidth() / columns, data.getHeight() / rows);
            if (pixelsPerCell > 0 && Double.isFinite(pixelsPerCell)) {
                double extraX = (data.getWidth() - columns * pixelsPerCell) / 2;
                double extraY = (data.getHeight() - rows * pixelsPerCell) / 2;
                space.add(extraX, RectangleEdge.LEFT);
                space.add(extraX, RectangleEdge.RIGHT);
                space.add(extraY, RectangleEdge.TOP);
                space.add(extraY, RectangleEdge.BOTTOM);
            }
            return space;
        }
    }

    private static NumberAxis axis(String label) {
        var axis = new NumberAxis(label);
        axis.setAutoRangeIncludesZero(false);
        return axis;
    }

    private static ChartPanel chartPanel(JFreeChart chart, String title, Dimension size, String description) {
        // Figure titles use the same notebook heading component as other outputs.
        chart.removeLegend();
        var plot = chart.getXYPlot();
        plot.setDomainPannable(true);
        plot.setRangePannable(true);
        var panel = new ChartPanel(chart, false, true, false, true, true);
        panel.setMouseZoomable(true);
        panel.setMinimumDrawWidth(1);
        panel.setMinimumDrawHeight(1);
        panel.setMaximumDrawWidth(Integer.MAX_VALUE);
        panel.setMaximumDrawHeight(Integer.MAX_VALUE);
        panel.setPreferredSize(size);
        panel.getAccessibleContext().setAccessibleName(title);
        panel.getAccessibleContext().setAccessibleDescription(description);
        return panel;
    }

    private static void applyTheme(ChartPanel panel, WorkbenchTheme theme) {
        panel.setBackground(theme.chart);
        panel.setBorder(BorderFactory.createLineBorder(theme.rule));
        var chart = panel.getChart();
        chart.setBackgroundPaint(theme.chart);
        var plot = chart.getXYPlot();
        plot.setBackgroundPaint(theme.chart);
        plot.setOutlinePaint(theme.rule);
        plot.setDomainGridlinePaint(theme.rule);
        plot.setRangeGridlinePaint(theme.rule);
        applyAxisTheme(plot.getDomainAxis(), theme);
        applyAxisTheme(plot.getRangeAxis(), theme);
    }

    private static void applyAxisTheme(ValueAxis axis, WorkbenchTheme theme) {
        axis.setLabelPaint(theme.text);
        axis.setTickLabelPaint(theme.muted);
        axis.setAxisLinePaint(theme.rule);
        axis.setTickMarkPaint(theme.rule);
    }

    private static JComponent titled(String caption, JComponent chart) {
        var content = new JPanel(new BorderLayout(0, 10));
        content.setBorder(BorderFactory.createEmptyBorder(14, 14, 6, 14));
        var heading = new JLabel(caption);
        WorkbenchTheme.heading(heading, 17f);
        content.add(heading, BorderLayout.NORTH);
        content.add(chart, BorderLayout.CENTER);
        return content;
    }
}
