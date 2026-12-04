/**
 * Explicit, resource-free diagnostic tracing for graph and runtime pipeline stages.
 *
 * <p>A TraceContext selects phases and correlates completed operations without
 * thread-local state. Start returns null for an excluded phase, before clock reads
 * or operation-ID generation; callers guard completion accordingly. Enabled spans
 * emit once, on their first explicit success, failure or rejected completion.
 * Parents are supplied explicitly using span IDs, with zero denoting a root.
 *
 * <p>Events contain monotonic nanosecond timestamps, counts, diagnostic resource IDs
 * and optional exception class/message snapshots. They do not retain tensors, graph
 * objects, executables, native buffers or exception stacks. A diagnostic CAPTURE
 * event describes graph capture activity; the events themselves are not a captured
 * computation and cannot be compiled or replayed as one.
 *
 * <p>Sinks run synchronously on completing threads. Runtime exceptions from sinks
 * are logged and suppressed by TraceContext; Errors are not suppressed. Concurrent
 * producers require an appropriately thread-safe sink.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="traceDiagnostics"}
 */
package io.github.pho001.synaptik.trace;
