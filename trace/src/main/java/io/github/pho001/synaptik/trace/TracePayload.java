package io.github.pho001.synaptik.trace;

/**
 * Value-only stage summaries; these never retain graph objects, tensors or native
 * resources. Resource IDs are diagnostic correlations, not handles for resource access.
 * For example, {@code new TracePayload.Graph(2, 1, 1)} summarizes a two-input,
 * one-node, one-output graph without retaining that graph. Records do not validate counts.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 */
public sealed interface TracePayload {
    /**
     * Graph boundary and computation cardinalities.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param inputCount number of ordered graph input ports
     * @param nodeCount number of graph computation nodes
     * @param outputCount number of distinct physical graph output ports
     */
    record Graph(int inputCount, int nodeCount, int outputCount) implements TracePayload {}

    /**
     * Runtime compilation result and executable-cache classification.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param runtimeId producer runtime correlation ID
     * @param executableId resulting executable correlation ID
     * @param cacheStatus whether an existing compiled entry was reused
     * @param inputCount executable input-port count
     * @param outputCount executable output-port count
     */
    record Compilation(long runtimeId, long executableId, TraceCacheStatus cacheStatus,
                       int inputCount, int outputCount) implements TracePayload {}

    /**
     * One runtime buffer transfer summary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param runtimeId producer runtime correlation ID
     * @param bufferId transferred buffer correlation ID
     * @param byteCount number of bytes transferred
     */
    record Transfer(long runtimeId, long bufferId, long byteCount) implements TracePayload {}

    /**
     * One executable invocation summary, without retaining executable or buffers.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param runtimeId producer runtime correlation ID
     * @param executableId invoked executable correlation ID
     * @param inputCount invocation input-port count
     * @param outputCount invocation output-port count
     */
    record Execution(long runtimeId, long executableId,
                     int inputCount, int outputCount) implements TracePayload {}
}
