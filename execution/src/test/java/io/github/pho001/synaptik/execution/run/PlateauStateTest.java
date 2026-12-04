package io.github.pho001.synaptik.execution.run;

import java.util.OptionalDouble;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class PlateauStateTest {
    @Test void strictMinAndMaxDeltaResetPatienceAndReduceOnlyAtThreshold() {
        for (var policy : new ReduceLROnPlateau[]{ReduceLROnPlateau.minimize("loss"), ReduceLROnPlateau.maximize("loss")}) {
            policy = policy.minDelta(0.5).patience(2).factor(0.25);
            var first = PlateauState.initial().observe(0, metric(2), policy, 1);
            var equalDelta = first.state().observe(1, metric(policy.direction() == MetricDirection.MIN ? 1.5 : 2.5), policy, first.baseRate());
            assertEquals(1, equalDelta.state().history().badEpochs());
            assertEquals(1, equalDelta.baseRate());
            var reduction = equalDelta.state().observe(2, metric(2), policy, equalDelta.baseRate());
            assertEquals(0.25, reduction.baseRate());
            assertEquals(1, reduction.state().reductions());
            assertEquals(0, reduction.state().history().badEpochs());
            assertEquals(0, reduction.state().history().bestEpoch().orElseThrow());
            var improvement = reduction.state().observe(3, metric(policy.direction() == MetricDirection.MIN ? 1 : 3), policy, reduction.baseRate());
            assertEquals(3, improvement.state().history().bestEpoch().orElseThrow());
            assertEquals(0.25, improvement.baseRate());
        }
    }

    @Test void emptyObservationsSkipPatienceAndNonfiniteValuesCountWithoutBaseline() {
        var policy = ReduceLROnPlateau.minimize("loss").patience(2);
        var decision = PlateauState.initial().observe(0, new MetricTotal("loss", -0.0, 0), policy, 1);
        assertEquals(0, decision.state().history().badEpochs());
        decision = decision.state().observe(1, metric(Double.NaN), policy, decision.baseRate());
        decision = decision.state().observe(2, new MetricTotal("loss", 0, 0), policy, decision.baseRate());
        assertEquals(1, decision.state().history().badEpochs());
        decision = decision.state().observe(3, metric(Double.POSITIVE_INFINITY), policy, decision.baseRate());
        assertEquals(0.5, decision.baseRate());
        assertTrue(decision.state().history().bestValue().isEmpty());
        decision = decision.state().observe(4, metric(Double.NEGATIVE_INFINITY), policy, decision.baseRate());
        assertEquals(1, decision.state().history().badEpochs());
        decision = decision.state().observe(5, new MetricTotal("loss", -0.0, 2), policy, decision.baseRate());
        assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(decision.state().history().bestValue().orElseThrow()));
        assertEquals(0, decision.state().history().badEpochs());
    }

    @Test void floorResetsAttemptsWithoutCountingReductionsOrIncreasingBase() {
        var policy = ReduceLROnPlateau.minimize("loss").patience(1).minRate(0.3);
        var decision = PlateauState.initial().observe(0, metric(1), policy, 0.5);
        decision = decision.state().observe(1, metric(1), policy, decision.baseRate());
        assertEquals(0.3, decision.baseRate());
        assertEquals(1, decision.state().reductions());
        decision = decision.state().observe(2, metric(1), policy, decision.baseRate());
        assertEquals(0.3, decision.baseRate());
        assertEquals(1, decision.state().reductions());
        assertEquals(0, decision.state().history().badEpochs());
        decision = decision.state().observe(3, metric(1), policy, 0.1);
        assertEquals(0.1, decision.baseRate());
        assertEquals(1, decision.state().reductions());
        var underflow = PlateauState.initial().observe(0, metric(Double.NaN), policy.minRate(0), Double.MIN_VALUE);
        assertEquals(0, underflow.baseRate());
        assertEquals(1, underflow.state().reductions());
    }

    @Test void independentControllersRetainDifferentBestHistoriesAndCounters() {
        var plateauPolicy = ReduceLROnPlateau.minimize("loss").minDelta(0.5).patience(2);
        var earlyPolicy = ValidationMonitor.minimize("loss").patience(3);
        var plateau = PlateauState.initial();
        var early = MonitorState.initial();
        double base = 1;
        double[] values = {3, 2.75, 2.5, 2.5, 2.5, 2.5};
        for (int epoch = 0; epoch < values.length; epoch++) {
            var decision = plateau.observe(epoch, metric(values[epoch]), plateauPolicy, base);
            plateau = decision.state(); base = decision.baseRate();
            early = early.observe(epoch, metric(values[epoch]), earlyPolicy);
        }
        assertEquals(0, plateau.history().bestEpoch().orElseThrow());
        assertEquals(2, early.bestEpoch().orElseThrow());
        assertEquals(2, plateau.reductions());
        assertEquals(1, plateau.history().badEpochs());
        assertEquals(3, early.badEpochs());
        assertTrue(early.shouldStop(earlyPolicy));
        assertEquals(0.25, base);
    }

    @Test void validatesPolicyHistoryRatesAndConsecutiveEpochs() {
        var policy = ReduceLROnPlateau.minimize("loss");
        assertEquals(new ReduceLROnPlateau("loss", MetricDirection.MIN, 0.5, 2, 0, 0), policy);
        assertEquals(MetricDirection.MAX, ReduceLROnPlateau.maximize("loss").direction());
        assertThrows(IllegalArgumentException.class, () -> ReduceLROnPlateau.minimize(" "));
        for (double bad : new double[]{0, 1, -1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> policy.factor(bad));
        }
        for (double bad : new double[]{-1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> policy.minDelta(bad));
            assertThrows(IllegalArgumentException.class, () -> policy.minRate(bad));
            assertThrows(IllegalArgumentException.class, () -> PlateauState.initial().observe(0, metric(1), policy, bad));
        }
        assertThrows(IllegalArgumentException.class, () -> policy.patience(0));
        assertThrows(IllegalArgumentException.class, () -> new PlateauState(MonitorState.initial(), 1));
        assertThrows(IllegalArgumentException.class, () -> new PlateauState(MonitorState.initial(), -1));
        assertThrows(IllegalArgumentException.class, () -> PlateauState.initial().observe(1, metric(1), policy, 1));
        var observed = PlateauState.initial().observe(0, metric(1), policy, 1).state();
        assertThrows(IllegalArgumentException.class, () -> observed.observe(0, metric(1), policy, 1));
        assertThrows(IllegalArgumentException.class, () -> PlateauState.initial().observe(0, new MetricTotal("other", 1, 1), policy, 1));
        var max = new PlateauState(new MonitorState(Long.MAX_VALUE, OptionalDouble.empty(), OptionalLong.empty(), 0), 0);
        assertThrows(ArithmeticException.class, () -> max.observe(0, metric(1), policy, 1));
        var options = RunOptions.epochs(5).reduceOnPlateau(policy).monitor(ValidationMonitor.minimize("loss"));
        assertEquals(policy, options.plateau().orElseThrow());
        assertEquals(options.monitor(), options.reduceOnPlateau(policy.factor(0.25)).monitor());
        assertEquals(0.5, policy.factor());
    }

    private static MetricTotal metric(double value) { return new MetricTotal("loss", value, 1); }
}
