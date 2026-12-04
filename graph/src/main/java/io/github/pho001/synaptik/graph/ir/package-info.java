/**
 * Immutable tensor-free graph representation with closed lexical regions.
 *
 * <p>NodeId and ValueId are separate dense zero-based index spaces local to each
 * Graph. A value is defined once, either by an external input port or a node result;
 * nodes appear in dependency order. An index alone cannot establish ownership:
 * value zero in a branch is unrelated to value zero in its enclosing graph.
 * Positional operand/formal mappings cross these lexical boundaries.
 *
 * <p>Graph outputs are distinct physical ports. GraphRegion semantic results and
 * saved residual roles may repeat or alias one another; its physical outputs are
 * their ordered distinct union. Structured operations retain the ordered roles
 * needed to reconstruct branch, loop and scan interfaces. Structural validation
 * does not replace primitive operation inference or backend support checks.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="controlFlow"}
 *
 * @see io.github.pho001.synaptik.graph.capture.GraphCapture
 * @see io.github.pho001.synaptik.graph.specialization.GraphSpecializer
 */
package io.github.pho001.synaptik.graph.ir;
