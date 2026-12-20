package io.github.pho001.synaptik.trace;

import org.junit.jupiter.api.Test;

import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TraceStatisticsTest {
    @Test void aggregatesOutcomesTransfersAndCacheHitsWithoutWrappingOrChangingEarlierSnapshots() {
        var stats = new TraceStatistics();
        var transfer = new TracePayload.Transfer(1, 2, Long.MAX_VALUE);
        stats.accept(new TraceEvent(1, 1, 0, TracePhase.HOST_TO_DEVICE, 0, Long.MAX_VALUE,
                TraceOutcome.SUCCESS, Optional.of(transfer), Optional.empty()));
        var first = stats.snapshot();
        stats.accept(new TraceEvent(1, 2, 0, TracePhase.HOST_TO_DEVICE, 1, 1,
                TraceOutcome.FAILURE, Optional.of(transfer), Optional.empty()));
        stats.accept(new TraceEvent(1, 3, 0, TracePhase.COMPILE, 2, 8, TraceOutcome.SUCCESS,
                Optional.of(new TracePayload.Compilation(1, 2, TraceCacheStatus.HIT, 1, 1)), Optional.empty()));
        stats.accept(new TraceEvent(1, 4, 0, TracePhase.COMPILE, 3, 2,
                TraceOutcome.REJECTED, Optional.empty(), Optional.empty()));
        assertEquals(1, first.get(TracePhase.HOST_TO_DEVICE.ordinal()).count());
        assertEquals(new TraceStatistics.PhaseStats(TracePhase.HOST_TO_DEVICE, 2, Long.MAX_VALUE, Long.MAX_VALUE, 1, 0, 0),
                stats.snapshot().get(TracePhase.HOST_TO_DEVICE.ordinal()));
        assertEquals(new TraceStatistics.PhaseStats(TracePhase.COMPILE, 2, 10, 0, 0, 1, 1),
                stats.snapshot().get(TracePhase.COMPILE.ordinal()));
    }
}
