package io.github.pho001.synaptik.trace;

/**
 * Selectable diagnostic pipeline stages. CAPTURE builds graph IR; SPECIALIZE
 * resolves shapes; LOWER translates IR; COMPILE prepares an executable. HOST_TO_DEVICE,
 * DEVICE_TO_HOST and DEVICE_TO_DEVICE describe transfer direction, while EXECUTE
 * measures an executable invocation. Selection records diagnostics only and does not
 * enable or disable the underlying computational stage.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @see TraceContext#of(TraceSink, java.util.Set)
 */
public enum TracePhase {
    /** Conversion of symbolic tensor provenance to closed graph IR.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    CAPTURE,
    /** Resolution of symbolic dimensions to a concrete graph ABI.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    SPECIALIZE,
    /** Translation of graph IR into a backend representation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    LOWER,
    /** Preparation or cache lookup of a runtime executable.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    COMPILE,
    /** Transfer from host memory to device storage.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    HOST_TO_DEVICE,
    /** Invocation of a prepared executable.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    EXECUTE,
    /** Transfer from device storage to host memory.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    DEVICE_TO_HOST,
    /** Transfer between device buffers or devices.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     */
    DEVICE_TO_DEVICE
}
