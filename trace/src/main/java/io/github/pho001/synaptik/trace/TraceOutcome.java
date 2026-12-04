package io.github.pho001.synaptik.trace;

/**
 * Completion classification selected explicitly by the diagnostic producer.
 * SUCCESS denotes completion, FAILURE an operation failure, and REJECTED a rejected
 * attempt with an accompanying stage summary and failure snapshot.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @see TraceSpan
 */
public enum TraceOutcome {
    /** Operation completed successfully with a stage summary.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    SUCCESS,
    /** Operation failed; a failure snapshot describes the cause.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    FAILURE,
    /** Attempt was rejected with both a summary and a failure snapshot.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    REJECTED
}
