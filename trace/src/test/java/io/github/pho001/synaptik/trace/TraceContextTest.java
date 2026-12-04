package io.github.pho001.synaptik.trace;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class TraceContextTest {
    @Test
    void snapshotsPhaseSelectionAndExcludesOperationsWithoutConsumingIds() {
        var events = new ArrayList<TraceEvent>();
        var phases = EnumSet.of(TracePhase.CAPTURE);
        TraceContext context = TraceContext.of(events::add, phases);
        phases.clear();
        phases.add(TracePhase.LOWER);
        assertNull(context.start(TracePhase.LOWER));
        TraceSpan capture = context.start(TracePhase.CAPTURE);
        assertNotNull(capture);
        assertEquals(1, capture.id());
        capture.success(new TracePayload.Graph(1, 2, 1));
        assertEquals(1, events.size());
        assertEquals(TracePhase.CAPTURE, events.getFirst().phase());
        assertNull(TraceContext.of(events::add, Set.of()).start(TracePhase.CAPTURE));
        assertSame(TraceContext.disabled(), TraceContext.disabled());
        for (TracePhase phase : TracePhase.values()) assertNull(TraceContext.disabled().start(phase));
        assertEquals(1, events.size());
    }

    @Test
    void correlatesNestedOperationsAndCompletesOnlyOnceWithMonotonicTiming() {
        var events = new ArrayList<TraceEvent>();
        TraceContext context = TraceContext.of(events::add);
        long before = System.nanoTime();
        TraceSpan execution = context.start(TracePhase.EXECUTE);
        TraceSpan download = context.start(TracePhase.DEVICE_TO_HOST, execution.id());
        download.success(new TracePayload.Transfer(1, 2, 4));
        execution.success(new TracePayload.Execution(1, 3, 1, 1));
        long after = System.nanoTime();
        execution.failure(new IllegalStateException("too late"));
        download.success(new TracePayload.Transfer(1, 2, 99));
        assertEquals(2, events.size());
        TraceEvent child = events.getFirst(), parent = events.getLast();
        assertTrue(parent.traceId() > 0);
        assertEquals(parent.traceId(), child.traceId());
        assertNotEquals(parent.operationId(), child.operationId());
        assertEquals(parent.operationId(), child.parentOperationId());
        assertEquals(0, parent.parentOperationId());
        assertTrue(parent.startedNanos() - before >= 0);
        assertTrue(child.startedNanos() - parent.startedNanos() >= 0);
        assertTrue(child.elapsedNanos() >= 0);
        assertTrue(parent.elapsedNanos() >= child.elapsedNanos());
        assertTrue(after - parent.startedNanos() >= parent.elapsedNanos());
        assertEquals(new TracePayload.Transfer(1, 2, 4), child.payload().orElseThrow());
        assertTrue(parent.failure().isEmpty());
        var otherEvents = new ArrayList<TraceEvent>();
        TraceContext.of(otherEvents::add).start(TracePhase.CAPTURE).success(new TracePayload.Graph(0, 0, 0));
        assertNotEquals(parent.traceId(), otherEvents.getFirst().traceId());
    }

    @Test
    void failureEventsSnapshotOnlyExceptionValuesAndPreserveNullMessages() {
        var events = new ArrayList<TraceEvent>();
        var message = new StringBuilder("original");
        RuntimeException failure = new RuntimeException() {
            private static final long serialVersionUID = 1L;
            @Override public String getMessage() { return message.toString(); }
        };
        TraceContext context = TraceContext.of(events::add);
        context.start(TracePhase.LOWER).failure(failure);
        message.replace(0, message.length(), "changed");
        failure.addSuppressed(new IllegalArgumentException("mutable details"));
        TraceEvent event = events.getFirst();
        assertEquals(TraceOutcome.FAILURE, event.outcome());
        assertTrue(event.payload().isEmpty());
        assertEquals(new TraceFailure(failure.getClass().getName(), "original"), event.failure().orElseThrow());
        context.start(TracePhase.COMPILE).failure(new IllegalArgumentException());
        assertNull(events.getLast().failure().orElseThrow().message());
    }

    @Test
    void rejectionRetainsTypedMetadataAndFailureWithoutChangingCompletion() {
        var events = new ArrayList<TraceEvent>();
        TraceSpan span = TraceContext.of(events::add).start(TracePhase.EXECUTE);
        var payload = new TracePayload.Execution(4, 5, 2, 1);
        span.rejected(payload, new IllegalArgumentException("foreign buffer"));
        span.success(payload);
        assertEquals(1, events.size());
        TraceEvent event = events.getFirst();
        assertEquals(TraceOutcome.REJECTED, event.outcome());
        assertEquals(payload, event.payload().orElseThrow());
        assertEquals(new TraceFailure(IllegalArgumentException.class.getName(), "foreign buffer"),
                event.failure().orElseThrow());
    }

    @Test
    void isolatesRuntimeSinkFailuresButPropagatesFatalErrors() {
        TraceContext broken = TraceContext.of(event -> { throw new IllegalStateException("observer"); });
        assertDoesNotThrow(() -> broken.start(TracePhase.CAPTURE).success(new TracePayload.Graph(1, 1, 1)));
        assertDoesNotThrow(() -> broken.start(TracePhase.LOWER).failure(new IllegalArgumentException("compiler")));
        AssertionError fatal = new AssertionError("fatal observer");
        TraceContext fatalContext = TraceContext.of(event -> { throw fatal; });
        assertSame(fatal, assertThrows(AssertionError.class,
                () -> fatalContext.start(TracePhase.CAPTURE).success(new TracePayload.Graph(1, 1, 1))));
    }

    @Test
    void sinkReentrancyCannotCompleteAnOperationTwice() {
        var events = new ArrayList<TraceEvent>();
        TraceSpan[] span = new TraceSpan[1];
        TraceContext context = TraceContext.of(event -> {
            events.add(event);
            span[0].failure(new IllegalStateException("reentrant completion"));
        });
        span[0] = context.start(TracePhase.CAPTURE);
        span[0].success(new TracePayload.Graph(1, 1, 1));
        assertEquals(List.of(TraceOutcome.SUCCESS), events.stream().map(TraceEvent::outcome).toList());
    }
}
