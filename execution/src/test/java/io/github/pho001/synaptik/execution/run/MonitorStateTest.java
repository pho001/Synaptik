package io.github.pho001.synaptik.execution.run;

import java.nio.file.Path;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MonitorStateTest {
    @Test void strictMinAndMaxDeltaAndExactPatience() {
        for (var policy : new ValidationMonitor[]{ValidationMonitor.minimize("loss").minDelta(0.5).patience(2),
                ValidationMonitor.maximize("loss").minDelta(0.5).patience(2)}) {
            var state = MonitorState.initial().observe(0, metric(2), policy);
            assertEquals(0, state.bestEpoch().orElseThrow());
            state = state.observe(1, metric(policy.direction() == MetricDirection.MIN ? 1.5 : 2.5), policy);
            assertEquals(1, state.badEpochs());
            assertFalse(state.shouldStop(policy));
            state = state.observe(2, metric(2), policy);
            assertTrue(state.shouldStop(policy));
            state = state.observe(3, metric(policy.direction() == MetricDirection.MIN ? 1 : 3), policy);
            assertEquals(0, state.badEpochs());
            assertEquals(3, state.bestEpoch().orElseThrow());
            assertFalse(state.shouldStop(policy));
        }
    }

    @Test void emptyEpochsSkipCountersAndNonfiniteEpochsCountWithoutBaseline() {
        var policy = ValidationMonitor.minimize("loss").patience(3);
        var state = MonitorState.initial().observe(0, new MetricTotal("loss", -0.0, 0), policy);
        assertEquals(0, state.badEpochs());
        assertTrue(state.bestValue().isEmpty());
        for (double value : new double[]{Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            state = state.observe(state.lastEvaluatedEpoch() + 1, metric(value), policy);
        }
        assertEquals(3, state.badEpochs());
        assertTrue(state.shouldStop(policy));
        state = state.observe(4, metric(-0.0), policy);
        assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(state.bestValue().orElseThrow()));
        assertEquals(0, state.badEpochs());
        state = state.observe(5, new MetricTotal("loss", 0, 0), policy);
        assertEquals(4, state.bestEpoch().orElseThrow());
        assertEquals(0, state.badEpochs());
        assertFalse(state.shouldStop(ValidationMonitor.minimize("loss")));
    }

    @Test void rejectsImpossibleHistoryAndOverflowWithoutWrapping() {
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(-2, OptionalDouble.empty(), OptionalLong.empty(), 0));
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(-1, OptionalDouble.empty(), OptionalLong.empty(), 1));
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(0, OptionalDouble.empty(), OptionalLong.empty(), 2));
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(1, OptionalDouble.of(1), OptionalLong.empty(), 0));
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(1, OptionalDouble.of(Double.NaN), OptionalLong.of(0), 0));
        assertThrows(IllegalArgumentException.class, () -> new MonitorState(1, OptionalDouble.of(1), OptionalLong.of(1), 1));
        var policy = ValidationMonitor.minimize("loss");
        assertThrows(IllegalArgumentException.class, () -> MonitorState.initial().observe(1, metric(1), policy));
        assertThrows(IllegalArgumentException.class, () -> MonitorState.initial().observe(0, new MetricTotal("other", 1, 1), policy));
        var full = new MonitorState(Long.MAX_VALUE - 1, OptionalDouble.empty(), OptionalLong.empty(), Long.MAX_VALUE);
        assertThrows(ArithmeticException.class, () -> full.observe(Long.MAX_VALUE, metric(Double.NaN), policy));
        var finalEpoch = new MonitorState(Long.MAX_VALUE, OptionalDouble.empty(), OptionalLong.empty(), 0);
        assertThrows(ArithmeticException.class, () -> finalEpoch.observe(0, metric(1), policy));
    }

    @Test void observesAggregatedMeanAndLeavesBadCountUnchangedForEmptyMetrics() {
        var policy = ValidationMonitor.minimize("loss").patience(2);
        var state = MonitorState.initial().observe(0, new MetricTotal("loss", 100, 10), policy);
        assertEquals(10, state.bestValue().orElseThrow());
        state = state.observe(1, new MetricTotal("loss", 18, 2), policy);
        assertEquals(9, state.bestValue().orElseThrow());
        state = state.observe(2, metric(9), policy);
        assertEquals(1, state.badEpochs());
        state = state.observe(3, new MetricTotal("loss", 0, 0), policy);
        assertEquals(1, state.badEpochs());
        assertEquals(3, state.lastEvaluatedEpoch());
        assertEquals(1, state.bestEpoch().orElseThrow());
        assertFalse(state.shouldStop(policy));
    }

    @Test void validatesImmutablePolicyAndNormalizesBestTarget() {
        var original = ValidationMonitor.minimize("loss");
        var policy = original.minDelta(-0.0).patience(2).saveBest(Path.of("out", "..", "best.synmodel"));
        assertEquals(Path.of("best.synmodel").toAbsolutePath().normalize(), policy.bestCheckpoint().orElseThrow());
        assertTrue(original.patience().isEmpty());
        assertTrue(original.bestCheckpoint().isEmpty());
        assertEquals(policy, new RunOptions(5).monitor(policy).monitor().orElseThrow());
        assertTrue(new RunOptions(5).monitor().isEmpty());
        assertThrows(IllegalArgumentException.class, () -> ValidationMonitor.minimize(" "));
        for (double delta : new double[]{-1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> original.minDelta(delta));
        }
        assertThrows(IllegalArgumentException.class, () -> original.patience(0));
        assertThrows(IllegalArgumentException.class, () -> original.saveBest(Path.of("/").toAbsolutePath().getRoot()));
        assertThrows(NullPointerException.class, () -> new ValidationMonitor("loss", MetricDirection.MIN, 0, OptionalLong.empty(), null));
    }

    private static MetricTotal metric(double value) { return new MetricTotal("loss", value, 1); }
}
