package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import java.util.List;
import java.util.Objects;

/**
 * Boolean-only logical operations; operands are never implicitly cast.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalAnd"}
 */
public final class LogicalOps {
    private static final ElementwiseOperation AND = new ElementwiseOperation.LogicalAnd();
    private static final ElementwiseOperation OR = new ElementwiseOperation.LogicalOr();
    private static final ElementwiseOperation NOT = new ElementwiseOperation.LogicalNot();
    private LogicalOps() {}

    /**
     * Computes Boolean conjunction elementwise. Requires BOOL operands, returning BOOL with the broadcast shape; unary not preserves shape. No implicit casts or Boolean derivatives are defined.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalAnd"}
     * @param left BOOL left operand; no numeric promotion occurs
     * @param right BOOL right operand broadcast-compatible with left; no numeric promotion occurs
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor logicalAnd(Tensor left, Tensor right) { return binary(AND, left, right); }
    /**
     * Computes Boolean disjunction elementwise. Requires BOOL operands, returning BOOL with the broadcast shape; unary not preserves shape. No implicit casts or Boolean derivatives are defined.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalOr"}
     * @param left BOOL left operand; no numeric promotion occurs
     * @param right BOOL right operand broadcast-compatible with left; no numeric promotion occurs
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor logicalOr(Tensor left, Tensor right) { return binary(OR, left, right); }
    /**
     * Inverts each Boolean element. Requires BOOL operands, returning BOOL with the broadcast shape; unary not preserves shape. No implicit casts or Boolean derivatives are defined.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalNot"}
     * @param input BOOL source tensor; dtype and shape are preserved without numeric promotion
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @see Tensor
     */
    public static Tensor logicalNot(Tensor input) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(NOT, List.of(input)).output(0);
    }

    private static Tensor binary(ElementwiseOperation operation, Tensor left, Tensor right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        return new TensorProducer(operation, List.of(left, right)).output(0);
    }
}
