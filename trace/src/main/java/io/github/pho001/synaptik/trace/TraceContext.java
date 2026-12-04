package io.github.pho001.synaptik.trace;

import java.util.Objects;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Explicit diagnostic correlation and phase selection without ambient thread-local state.
 * This measures pipeline activities; it does not capture tensor provenance or construct
 * executable graph IR. Operation IDs are unique within this context; zero is the root
 * parent sentinel. Runtime exceptions from sinks are logged and suppressed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceDiagnostics"}
 */
public final class TraceContext {
    private static final AtomicLong NEXT_TRACE_ID = new AtomicLong();
    private static final TraceContext DISABLED = new TraceContext(null, 0);
    private static final System.Logger LOGGER = System.getLogger(TraceContext.class.getName());

    private final TraceSink sink;
    private final int phases;
    private final long traceId;
    private final AtomicLong nextOperationId;

    private TraceContext(TraceSink sink, int phases) {
        this.sink = sink;
        this.phases = phases;
        traceId = sink == null ? 0 : NEXT_TRACE_ID.incrementAndGet();
        nextOperationId = sink == null ? null : new AtomicLong();
    }

    /**
     * Returns the shared context that excludes every phase.
     * @return disabled context whose start methods return null
     */
    public static TraceContext disabled() {
        return DISABLED;
    }

    /**
     * Creates a fresh correlation context selecting every diagnostic phase.
     * @param sink recipient invoked synchronously when a span completes
     * @return enabled context with a fresh trace ID
     * @throws NullPointerException if sink is null
     */
    public static TraceContext of(TraceSink sink) {
        return new TraceContext(Objects.requireNonNull(sink, "sink"),
                (1 << TracePhase.values().length) - 1);
    }

    /**
     * Creates a fresh context with a snapshot of selected phases. An empty set emits nothing.
     * @param sink synchronous completed-event recipient
     * @param phases phases to measure; later set mutations have no effect
     * @return context selecting exactly the supplied phases
     * @throws NullPointerException if sink, phases or a phase element is null
     */
    public static TraceContext of(TraceSink sink, Set<TracePhase> phases) {
        Objects.requireNonNull(sink, "sink");
        Objects.requireNonNull(phases, "phases");
        int selected = 0;
        for (TracePhase phase : phases) selected |= 1 << phase.ordinal();
        return new TraceContext(sink, selected);
    }

    /**
     * Starts a root operation, or returns null before reading a clock or generating an
     * operation ID when the phase is excluded. Callers must guard completion against null.
     * @param phase pipeline phase to measure
     * @return enabled span with parent zero, or null when excluded
     * @throws NullPointerException if phase is null
     */
    public TraceSpan start(TracePhase phase) {
        return start(phase, 0);
    }

    /**
     * Starts an explicitly parented operation. Parent membership is not looked up; callers
     * supply the desired correlation. Excluded phases return null before parent validation.
     * @param phase pipeline phase to measure
     * @param parentOperationId parent span ID in this context, or zero for a root
     * @return new span, or null when the phase is excluded
     * @throws IllegalArgumentException if an enabled span has a negative parent ID
     * @throws NullPointerException if phase is null
     */
    public TraceSpan start(TracePhase phase, long parentOperationId) {
        Objects.requireNonNull(phase, "phase");
        if ((phases & (1 << phase.ordinal())) == 0) return null;
        if (parentOperationId < 0) throw new IllegalArgumentException("negative parent operation ID");
        return new TraceSpan(this, nextOperationId.incrementAndGet(), parentOperationId,
                phase, System.nanoTime());
    }

    long traceId() {
        return traceId;
    }

    void emit(TraceEvent event) {
        try {
            sink.accept(event);
        } catch (RuntimeException failure) {
            LOGGER.log(System.Logger.Level.WARNING, "Diagnostic trace sink failed", failure);
        }
    }
}
