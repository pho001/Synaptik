package io.github.pho001.synaptik.trace;

/**
 * Cache classification reported by a diagnostic compilation summary.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @see TracePayload.Compilation
 */
public enum TraceCacheStatus {
    /** Existing compiled entry reused.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    HIT,
    /** No reusable compiled entry; compilation was required.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    MISS
}
