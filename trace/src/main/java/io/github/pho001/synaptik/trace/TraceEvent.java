package io.github.pho001.synaptik.trace;

import java.util.Objects;
import java.util.Optional;

/**
 * Immutable diagnostic completion event, not a computational graph node. Timestamps
 * use System.nanoTime() units and origin, not wall-clock time; durations are nanoseconds.
 * IDs correlate events within a context and its producer-defined runtime resources.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @param traceId originating diagnostic-context ID
 * @param operationId operation ID within that context
 * @param parentOperationId parent operation ID, or zero for a root
 * @param phase measured pipeline stage
 * @param startedNanos monotonic-clock start reading
 * @param elapsedNanos elapsed nanoseconds through first completion
 * @param outcome completion classification
 * @param payload optional value-only stage summary
 * @param failure optional class-name/message failure snapshot
 */
public record TraceEvent(long traceId, long operationId, long parentOperationId,
                         TracePhase phase, long startedNanos, long elapsedNanos,
                         TraceOutcome outcome, Optional<TracePayload> payload,
                         Optional<TraceFailure> failure) {
    /**
     * Creates an event; only reference nullability is validated, not ID or outcome combinations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param traceId context correlation ID
     * @param operationId operation correlation ID
     * @param parentOperationId parent correlation ID, zero for root
     * @param phase measured stage
     * @param startedNanos monotonic start timestamp
     * @param elapsedNanos elapsed nanoseconds
     * @param outcome completion classification
     * @param payload optional stage summary
     * @param failure optional failure snapshot
     * @throws NullPointerException if phase, outcome, payload or failure is null
     */
    public TraceEvent {
        Objects.requireNonNull(phase, "phase");
        Objects.requireNonNull(outcome, "outcome");
        Objects.requireNonNull(payload, "payload");
        Objects.requireNonNull(failure, "failure");
    }
}
