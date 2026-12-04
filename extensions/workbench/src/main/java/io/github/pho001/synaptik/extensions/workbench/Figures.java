package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Figure;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Network;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Plot;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Path2D;
import java.util.Arrays;
import java.util.Locale;
import javax.swing.BorderFactory;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;

final class Figures {
    private Figures() {}

    static JComponent render(Figure figure) {
        return switch (figure) {
            case Plot plot -> plot(plot);
            case Network network -> new NetworkDiagram(network.structure());
        };
    }

    private static JComponent plot(Plot plot) {
        var content = new JPanel(new BorderLayout(0, 10));
        content.setBorder(BorderFactory.createEmptyBorder(14, 14, 6, 14));
        content.add(title(plot.title()), BorderLayout.NORTH);
        var chart = new LineChart(plot);
        chart.setToolTipText(plot.title() + " · " + plot.x().length + " points");
        content.add(chart, BorderLayout.CENTER);
        return content;
    }

    private static JLabel title(String text) {
        var title = new JLabel(text);
        WorkbenchTheme.heading(title, 17f);
        return title;
    }

    @SuppressWarnings("serial")
    private static final class LineChart extends JPanel {
        private static final long serialVersionUID = 1L;
        private final Plot plot;
        private final Axis x;
        private final Axis y;

        LineChart(Plot plot) {
            this.plot = plot;
            x = Axis.of(plot.x());
            y = Axis.of(plot.y());
            WorkbenchTheme.style(this, theme -> {
                setBackground(theme.chart);
                setBorder(BorderFactory.createLineBorder(theme.rule));
            });
            setPreferredSize(new Dimension(420, 230));
            getAccessibleContext().setAccessibleName(plot.title());
            getAccessibleContext().setAccessibleDescription("Line chart with " + plot.x().length + " points.");
        }

        @Override protected void paintComponent(Graphics graphics) {
            super.paintComponent(graphics);
            var theme = WorkbenchTheme.current();
            int left = 64;
            int top = 26;
            int width = getWidth() - left - 32;
            int height = getHeight() - top - 42;
            if (width <= 0 || height <= 0) return;
            var g = (Graphics2D) graphics.create();
            try {
                g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                for (int tick = 0; tick <= 4; tick++) {
                    double ratio = tick / 4.0;
                    int px = left + (int) (ratio * width);
                    int py = top + height - (int) (ratio * height);
                    g.setColor(theme.rule);
                    g.drawLine(left, py, left + width, py);
                    g.drawLine(px, top, px, top + height);
                    g.setColor(theme.muted);
                    String yLabel = y.label(ratio);
                    g.drawString(yLabel, left - g.getFontMetrics().stringWidth(yLabel) - 7, py + 4);
                    String xLabel = x.label(ratio);
                    g.drawString(xLabel, px - g.getFontMetrics().stringWidth(xLabel) / 2, top + height + 18);
                }
                var line = new Path2D.Double();
                line.moveTo(left + width * x.ratio(plot.x()[0]), top + height * (1 - y.ratio(plot.y()[0])));
                for (int i = 1; i < plot.x().length; i++)
                    line.lineTo(left + width * x.ratio(plot.x()[i]), top + height * (1 - y.ratio(plot.y()[i])));
                g.setStroke(new BasicStroke(2.5f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g.setColor(theme.accent);
                g.draw(line);
            } finally {
                g.dispose();
            }
        }
    }

    private record Axis(double min, double max, double scale) {
        static Axis of(double[] values) {
            var stats = Arrays.stream(values).summaryStatistics();
            double scale = Math.max(Math.abs(stats.getMin()), Math.abs(stats.getMax()));
            if (scale == 0) scale = 1;
            return new Axis(stats.getMin() / scale, stats.getMax() / scale, scale);
        }

        double ratio(double value) {
            return min == max ? 0.5 : (value / scale - min) / (max - min);
        }

        String label(double ratio) {
            return String.format(Locale.ROOT, "%.3g", (min * (1 - ratio) + max * ratio) * scale);
        }
    }
}
