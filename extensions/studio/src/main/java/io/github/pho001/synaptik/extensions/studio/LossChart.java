package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.LossPoint;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.OptionalDouble;
import java.util.function.Function;

/** Two colored continuous Braille curves on the same epoch and loss scales. */
final class LossChart {
    private static final int HEIGHT = 3;
    private static final int AXIS_WIDTH = 12;
    private LossChart() {}

    static List<String> render(RunSnapshot snapshot, int columns) {
        var points = new ArrayList<>(snapshot.metrics().lossHistory());
        if (points.isEmpty() || points.getLast().epoch() < snapshot.epoch()) {
            var metrics = snapshot.metrics();
            points.add(new LossPoint(snapshot.epoch(), LossPoint.loss(metrics.training()),
                    metrics.validation().filter(value -> metrics.stage() == io.github.pho001.synaptik.execution.run.RunStage.VALIDATION)
                            .map(value -> LossPoint.loss(value.metrics())).orElseGet(OptionalDouble::empty)));
        }
        double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
        for (var point : points) for (var value : List.of(point.training(), point.validation())) {
            if (value.isPresent()) { min = Math.min(min, value.getAsDouble()); max = Math.max(max, value.getAsDouble()); }
        }
        if (!Double.isFinite(min)) return List.of("Loss / epoch: waiting for weighted loss observations.");
        if (columns < 24) return List.of("Loss chart: widen panel to 24 columns.");
        int width = Math.min(72, columns - AXIS_WIDTH - 2);
        var lines = new ArrayList<String>();
        lines.add("Loss / epoch (weighted; shared scale)");
        curve(lines, "Train", points, LossPoint::training, width, min, max);
        if (points.stream().anyMatch(point -> point.validation().isPresent()))
            curve(lines, "Valid", points, LossPoint::validation, width, min, max);
        lines.add("Epoch " + (points.getFirst().epoch() + 1) + " → " + (points.getLast().epoch() + 1) + " | current epoch is provisional");
        return List.copyOf(lines);
    }

    private static void curve(List<String> lines, String label, List<LossPoint> points,
                              Function<LossPoint, OptionalDouble> series, int width, double min, double max) {
        int[][] dots = new int[HEIGHT][width];
        long first = points.getFirst().epoch(), span = Math.max(1, points.getLast().epoch() - first);
        int previousX = -1, previousY = -1;
        long previousEpoch = -2;
        for (var point : points) {
            var value = series.apply(point);
            if (value.isEmpty()) { previousX = -1; continue; }
            int x = (int) Math.round((double) (point.epoch() - first) / span * (width * 2 - 1));
            double ratio = max == min ? 0.5 : (value.getAsDouble() - min) / (max - min);
            if (!Double.isFinite(ratio)) ratio = (value.getAsDouble() / 2 - min / 2) / (max / 2 - min / 2);
            int y = (int) Math.round((1 - Math.max(0, Math.min(1, ratio))) * (HEIGHT * 4 - 1));
            if (previousX >= 0 && point.epoch() == previousEpoch + 1) {
                int steps = Math.max(1, Math.max(x - previousX, Math.abs(y - previousY)));
                for (int step = 0; step <= steps; step++)
                    dot(dots, previousX + (int) Math.round((x - previousX) * (double) step / steps),
                            previousY + (int) Math.round((y - previousY) * (double) step / steps));
            } else dot(dots, x, y);
            previousX = x; previousY = y; previousEpoch = point.epoch();
        }
        lines.add(label + " loss");
        for (int row = 0; row < HEIGHT; row++) {
            double fraction = (double) row / (HEIGHT - 1);
            double tick = max * (1 - fraction) + min * fraction;
            var line = new StringBuilder(String.format(Locale.ROOT, "%" + AXIS_WIDTH + ".5g │", tick));
            for (int bits : dots[row]) line.append(bits == 0 ? ' ' : (char) (0x2800 + bits));
            lines.add(line.toString());
        }
        lines.add(" ".repeat(AXIS_WIDTH) + " └" + "─".repeat(width));
    }

    static TuiTheme.Role role(List<String> lines, int row) {
        for (int i = row; i >= Math.max(0, row - HEIGHT - 1); i--) {
            if (lines.get(i).equals("Train loss")) return TuiTheme.Role.ACCENT;
            if (lines.get(i).equals("Valid loss")) return TuiTheme.Role.SUCCESS;
        }
        return null;
    }

    private static void dot(int[][] dots, int x, int y) {
        int[][] bits = {{1, 2, 4, 64}, {8, 16, 32, 128}};
        dots[y / 4][x / 2] |= bits[x % 2][y % 4];
    }
}
