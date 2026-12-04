package io.github.pho001.synaptik.trace;

import java.util.Objects;
import java.util.Optional;

/**
 * One enabled diagnostic operation with monotonic-clock timing. Completion is
 * idempotent, including concurrent or reentrant callbacks: the first completion wins.
 * A span must be completed explicitly; creating it alone emits no event.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @see TraceContext#start(TracePhase)
 */
public final class TraceSpan {
    private final TraceContext context;
    private final long id;
    private final long parentOperationId;
    private final TracePhase phase;
    private final long startedNanos;
    private boolean completed;

    TraceSpan(TraceContext context, long id, long parentOperationId,
              TracePhase phase, long startedNanos) {
        this.context = context;
        this.id = id;
        this.parentOperationId = parentOperationId;
        this.phase = phase;
        this.startedNanos = startedNanos;
    }

    /**
     * Returns this operation's correlation ID.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @return positive ID unique within its originating context
     */
    public long id() {
        return id;
    }

    /**
     * Completes successfully with a resource-free stage summary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param payload non-null summary recorded in the event
     * @throws NullPointerException if payload is null, even after prior completion
     */
    public void success(TracePayload payload) {
        complete(TraceOutcome.SUCCESS, Objects.requireNonNull(payload, "payload"), null);
    }

    /**
     * Completes with failure class name and message, without retaining the throwable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param failure non-null failure whose class and message are snapshotted
     * @throws NullPointerException if failure is null, even after prior completion
     */
    public void failure(Throwable failure) {
        complete(TraceOutcome.FAILURE, null, Objects.requireNonNull(failure, "failure"));
    }

    /**
     * Completes as rejected with both a stage summary and a failure snapshot.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param payload non-null stage summary explaining the attempted activity
     * @param failure non-null rejection cause, retained only as class name and message
     * @throws NullPointerException if either argument is null, even after prior completion
     */
    public void rejected(TracePayload payload, Throwable failure) {
        complete(TraceOutcome.REJECTED, Objects.requireNonNull(payload, "payload"),
                Objects.requireNonNull(failure, "failure"));
    }

    private void complete(TraceOutcome outcome, TracePayload payload, Throwable failure) {
        long elapsedNanos;
        synchronized (this) {
            if (completed) return;
            completed = true;
            elapsedNanos = System.nanoTime() - startedNanos;
        }
        TraceFailure snapshot = failure == null ? null
                : new TraceFailure(failure.getClass().getName(), failure.getMessage());
        context.emit(new TraceEvent(context.traceId(), id, parentOperationId, phase,
                startedNanos, elapsedNanos, outcome, Optional.ofNullable(payload), Optional.ofNullable(snapshot)));
    }
}
