/**
 * Symbolic reverse-mode differentiation of floating scalar objectives.
 *
 * <p>{@link io.github.pho001.synaptik.tensor.autograd.Autograd} traverses typed producer
 * dependencies and builds ordinary lazy tensor operations; it performs no numerical evaluation,
 * graph capture or native compilation. Gradients retain identity-based bindings rather than
 * mutable fields on tensors. Broadcast contributions reduce to their operand shapes, floating
 * contributions return to the operand dtype, and integral/Boolean boundaries are discrete.</p>
 *
 * <p>For a vector {@code x}, differentiating {@code x.mul(x).sum()} produces a vector denoting
 * {@code 2*x}. At {@code x=[2,-3]}, it denotes {@code [4,-6]}; actual values require explicit
 * runtime bindings and execution.</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="automaticDifferentiation"}
 *
 * <p>Structured derivatives are themselves ordinary branch/loop/scan expressions. Their saved
 * primals, replay costs and activity semantics remain explicit. Package-private VJP classes are
 * implementation details, not an external operation-registration SPI. The public
 * {@link io.github.pho001.synaptik.tensor.autograd.VjpContext} bridges explicit primal recipes
 * across derivative publications within one request; most callers need only Autograd or
 * {@link io.github.pho001.synaptik.tensor.Tensor#backward()}.</p>
 */
package io.github.pho001.synaptik.tensor.autograd;
