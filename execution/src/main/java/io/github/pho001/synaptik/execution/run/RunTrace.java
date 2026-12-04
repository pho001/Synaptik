package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSink;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Synchronous, allocation-free event aggregation. Phase durations overlap; they are not wall time.
 *
 * <p>Install {@link #context()} both on runtime creation and on {@link io.github.pho001.synaptik.execution.Execution#on(io.github.pho001.synaptik.runtime.DeviceRuntime, io.github.pho001.synaptik.trace.TraceContext)}. Sinks run synchronously and must not reenter native mutation. Outcome rejection differs from a loss-scaling optimizer skip. Nested phase durations overlap; their sum is not run wall time.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="tracing"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class RunTrace implements TraceSink {
    private static final TracePhase[] PHASES = TracePhase.values();
    private final TraceContext context = TraceContext.of(this);
    private final long[] counts = new long[PHASES.length];
    private final long[] nanos = new long[PHASES.length];
    private final long[] bytes = new long[PHASES.length];
    private final long[] failures = new long[PHASES.length];
    private final long[] rejections = new long[PHASES.length];
    private final long[] hits = new long[PHASES.length];

    /**
     * Saturating per-phase trace aggregates; overlapping elapsed durations are not additive wall time.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="tracing"}
     * @param phase capture/compiler/transfer/execution phase whose counters are represented
     * @param count nonnegative number of aggregated events for this phase
     * @param elapsedNanos accumulated nonnegative elapsed event time; phase nesting means these durations are not additive wall time
     * @param bytes nonnegative accumulated transfer byte count reported by trace payloads
     * @param failures count of trace events explicitly marked as failures
     * @param rejections count of trace events explicitly marked as admission rejections
     * @param cacheHits count of compilation payloads explicitly reporting cache hits
     */
    public record PhaseStats(TracePhase phase, long count, long elapsedNanos, long bytes,
                             long failures, long rejections, long cacheHits) {}

    /**
     * Supply this same context to both runtime creation and execution/capture.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="tracing"}
     * @return the same synchronous trace context to use for runtime and capture/lowering
     */
    public TraceContext context() { return context; }

    /**
     * Aggregates one synchronous event into saturating per-phase counts, durations, outcomes, bytes and compilation hits.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="tracing"}
     * @param event completed synchronous phase event whose duration, outcome, and payload are aggregated
     */
    @Override public synchronized void accept(TraceEvent event) {
        Objects.requireNonNull(event, "event");
        int i = event.phase().ordinal();
        counts[i] = add(counts[i], 1);
        nanos[i] = add(nanos[i], Math.max(0, event.elapsedNanos()));
        if (event.outcome() == TraceOutcome.FAILURE) failures[i] = add(failures[i], 1);
        if (event.outcome() == TraceOutcome.REJECTED) rejections[i] = add(rejections[i], 1);
        if (event.payload().isPresent()) {
            TracePayload payload = event.payload().get();
            if (payload instanceof TracePayload.Transfer transfer) {
                bytes[i] = add(bytes[i], Math.max(0, transfer.byteCount()));
            } else if (payload instanceof TracePayload.Compilation compilation
                    && compilation.cacheStatus() == TraceCacheStatus.HIT) {
                hits[i] = add(hits[i], 1);
            }
        }
    }

    /**
     * Returns immutable per-phase aggregates; nested phase durations overlap and are not additive wall time.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="tracing"}
     * @return immutable per-phase counters, durations, outcomes, transfer bytes and compilation cache-hit counts
     */
    public synchronized List<PhaseStats> snapshot() {
        var result = new ArrayList<PhaseStats>(PHASES.length);
        for (int i = 0; i < PHASES.length; i++) {
            result.add(new PhaseStats(PHASES[i], counts[i], nanos[i], bytes[i], failures[i],
                    rejections[i], hits[i]));
        }
        return List.copyOf(result);
    }

    private static long add(long value, long increment) {
        return increment > Long.MAX_VALUE - value ? Long.MAX_VALUE : value + increment;
    }
}
