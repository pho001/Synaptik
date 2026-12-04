package io.github.pho001.synaptik.trace;

/**
 * Exception class name and message only; no throwable or stack is retained.
 * For example, TraceSpan.failure snapshots an IllegalArgumentException as its
 * fully qualified class name and original detail message. Direct construction
 * does not validate either string.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceLifecycle"}
 *
 * @param type fully qualified exception class name supplied by the producer
 * @param message exception detail message, possibly null
 */
public record TraceFailure(String type, String message) {}
