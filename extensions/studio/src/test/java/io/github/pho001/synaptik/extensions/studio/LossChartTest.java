package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.*;
import java.util.List;
import java.util.Optional;
import java.util.OptionalDouble;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LossChartTest {
    @Test void restoredHistoryAndLiveWeightedLossShareAxesAndRenderContinuousUnicodeCurves() {
        var metrics = new RunMetrics(RunStage.TRAINING,
                new MetricProgress(1, List.of(new MetricTotal("loss", 1, 10))), Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                List.of(new LossPoint(2, OptionalDouble.of(.8), OptionalDouble.of(.9)),
                        new LossPoint(3, OptionalDouble.of(.3), OptionalDouble.of(.4))));
        var snapshot = snapshot(metrics, 4);
        var lines = LossChart.render(snapshot, 60);
        String chart = String.join("\n", lines);
        assertTrue(chart.contains("Epoch 3 → 5"));
        assertTrue(chart.contains("0.10000 │"));
        assertTrue(chart.contains("0.50000 │"));
        assertTrue(chart.contains("0.90000 │"));
        assertEquals(6, lines.stream().filter(line -> line.contains(" │")).count());
        assertEquals(1, lines.stream().filter(line -> line.equals("Train loss")).count());
        assertEquals(1, lines.stream().filter(line -> line.equals("Valid loss")).count());
        assertEquals(TuiTheme.Role.ACCENT, LossChart.role(lines, lines.indexOf("Train loss") + 2));
        assertEquals(TuiTheme.Role.SUCCESS, LossChart.role(lines, lines.indexOf("Valid loss") + 2));
        assertTrue(chart.codePoints().filter(cp -> cp >= 0x2801 && cp <= 0x28ff).count() > 30);
        for (int width : List.of(0, 10, 24, 40, 80)) assertDoesNotThrow(() -> LossChart.render(snapshot, width));
    }

    @Test void missingLossDoesNotBecomeZeroOrRawBatchLossAndConstantCurvesAreVisible() {
        var observations = new MetricProgress(1, List.of(new MetricTotal("loss", Double.NaN, 1)));
        assertTrue(LossChart.render(snapshot(trainingMetrics(observations, List.of()), 0), 60).getFirst().contains("waiting"));
        var constant = trainingMetrics(observations, List.of(new LossPoint(0, OptionalDouble.of(0), OptionalDouble.empty()),
                new LossPoint(1, OptionalDouble.of(0), OptionalDouble.empty())));
        String chart = String.join("\n", LossChart.render(snapshot(constant, 1), 60));
        assertTrue(chart.codePoints().filter(cp -> cp >= 0x2801 && cp <= 0x28ff).count() >= 40);
        assertFalse(chart.contains("Valid loss"));
    }

    private static RunMetrics trainingMetrics(MetricProgress training, List<LossPoint> history) {
        return new RunMetrics(RunStage.TRAINING, training, Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), history);
    }

    private static RunSnapshot snapshot(RunMetrics metrics, long epoch) {
        return new RunSnapshot(RunPhase.RUNNING, RunOptions.epochs(9), epoch, 1, 2, 20,
                new RunProgress(1, 10, 1, OptionalDouble.of(999), 999, 1), Optional.empty(), metrics);
    }
}
