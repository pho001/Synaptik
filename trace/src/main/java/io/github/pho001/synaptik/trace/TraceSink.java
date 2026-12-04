package io.github.pho001.synaptik.trace;

/**
 * Synchronous recipient of completed diagnostic events. Sinks may be invoked by
 * multiple caller threads and should provide their own synchronization as needed.
 * TraceContext logs and suppresses RuntimeException from a sink, but not Error.
 * A simple collector is {@code TraceSink sink = events::add;} for an appropriately
 * synchronized event collection.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 */
@FunctionalInterface
public interface TraceSink {
    /**
     * Receives one completed diagnostic span.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
     *
     * @param event immutable completion metadata and optional resource-free stage summary
     */
    void accept(TraceEvent event);
}
