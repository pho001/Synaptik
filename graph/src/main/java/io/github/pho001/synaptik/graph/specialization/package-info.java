/**
 * Static shape specialization of captured graph descriptors and nested regions.
 *
 * <p>ShapeBindings supplies explicit nonnegative extents and can infer additional
 * extents from concrete input descriptors. Inference checks input order, dtype,
 * rank, repeated dimensions and expression constraints; it rejects ambiguity rather
 * than selecting an arbitrary extent. Fixed assignments are preserved. Construction
 * can leave an upper-bound expression unresolved, but static specialization requires
 * enough bindings to resolve all necessary dimensions and constraints.
 *
 * <p>GraphSpecializer preserves local node/value IDs and publication roles while
 * rebuilding concrete descriptors and validating shape consistency. This is neither
 * numerical evaluation nor backend compilation, and it does not own runtime state.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="shapeBindings"}
 *
 * @see io.github.pho001.synaptik.graph.capture.CapturedGraph
 */
package io.github.pho001.synaptik.graph.specialization;
