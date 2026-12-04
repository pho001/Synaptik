/**
 * Structural capture of symbolic frontend tensors into storage-free graph IR.
 *
 * <p>{@link io.github.pho001.synaptik.graph.capture.CaptureRequest} selects forward
 * publications and optional symbolic derivatives. Capture follows object identity:
 * equal descriptors do not merge independent leaves or computations. An explicit
 * input declaration establishes the complete ordered input ABI, including unused
 * leaves; without one, leaf order follows deterministic traversal encounter order.
 * The resulting {@link io.github.pho001.synaptik.graph.capture.CapturedGraph} retains
 * descriptors and publication roles, not frontend tensors, buffers or executables.
 *
 * <p>State capture adds schema-ordered mappings between graph input positions and
 * forward-publication positions. These are not raw ValueId numbers or physical
 * output indices, and recording a state role neither mutates state nor requests AD.
 * Diagnostic tracing measures capture activity; it is not another name for graph capture.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="capture"}
 *
 * @see io.github.pho001.synaptik.graph.ir
 * @see io.github.pho001.synaptik.graph.specialization
 */
package io.github.pho001.synaptik.graph.capture;
