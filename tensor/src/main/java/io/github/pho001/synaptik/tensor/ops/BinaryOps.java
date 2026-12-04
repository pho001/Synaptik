package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;

import java.util.List;
import java.util.Objects;

/**
 * Constructs lazy elementwise binary expressions using shared descriptor inference.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
 */
public final class BinaryOps {
    private static final Operation ADD = new Operation.Add();
    private static final Operation SUB = new Operation.Sub();
    private static final Operation MUL = new Operation.Mul();
    private static final Operation DIV = new Operation.Div();
    private static final Operation MINIMUM = new ElementwiseOperation.Minimum();
    private static final Operation MAXIMUM = new ElementwiseOperation.Maximum();
    private static final Operation POW = new ElementwiseOperation.Pow();

    private BinaryOps() {
    }

    /**
     * Adds symbolic inputs using same-category promotion and right-aligned broadcasting.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @see Tensor
     * @param left non-null ordered left input, retained without inserting a cast
     * @param right non-null ordered right input, retained without inserting a cast
     * @return a fresh expression with the promoted type and broadcast shape
     * @throws NullPointerException if either input is null
     * @throws IllegalArgumentException if types or shapes are incompatible
     */
    public static Tensor add(Tensor left, Tensor right) {
        return binary(ADD, left, right);
    }

    /**
     * Subtracts the right input from the left using numeric promotion and broadcasting.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @see Tensor
     * @param left non-null ordered left input, retained without inserting a cast
     * @param right non-null ordered right input, retained without inserting a cast
     * @return a fresh expression with the promoted type and broadcast shape
     * @throws NullPointerException if either input is null, checked in left-to-right order
     * @throws IllegalArgumentException if types or shapes are incompatible
     */
    public static Tensor sub(Tensor left, Tensor right) {
        return binary(SUB, left, right);
    }

    /**
     * Multiplies symbolic inputs using same-category promotion and right-aligned broadcasting.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @see Tensor
     * @param left non-null ordered left input, retained without inserting a cast
     * @param right non-null ordered right input, retained without inserting a cast
     * @return a fresh expression with the promoted type and broadcast shape
     * @throws NullPointerException if either input is null
     * @throws IllegalArgumentException if types or shapes are incompatible
     */
    public static Tensor mul(Tensor left, Tensor right) {
        return binary(MUL, left, right);
    }

    /**
     * Divides the left floating input by the right using promotion and broadcasting.
     * Element values and zero divisors are not inspected during symbolic construction.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @see Tensor
     * @param left non-null ordered floating numerator
     * @param right non-null ordered floating denominator
     * @return a fresh expression with the promoted floating type and broadcast shape
     * @throws NullPointerException if either input is null, checked in left-to-right order
     * @throws IllegalArgumentException if types or shapes are incompatible, including integral division
     */
    public static Tensor div(Tensor left, Tensor right) {
        return binary(DIV, left, right);
    }

    /**
     * Computes the represented-value minimum, propagating NaN and choosing negative zero for opposite zeros. Uses numeric same-category promotion and right-aligned broadcasting; power requires floating operands. Values and numerical domains are not inspected during construction.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor minimum(Tensor left, Tensor right) {
        return binary(MINIMUM, left, right);
    }

    /**
     * Computes the represented-value maximum, propagating NaN and choosing positive zero for opposite zeros. Uses numeric same-category promotion and right-aligned broadcasting; power requires floating operands. Values and numerical domains are not inspected during construction.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor maximum(Tensor left, Tensor right) {
        return binary(MAXIMUM, left, right);
    }

    /**
     * Raises the left value to the right power elementwise; numerical domains are not inspected during graph construction. Uses numeric same-category promotion and right-aligned broadcasting; power requires floating operands. Values and numerical domains are not inspected during construction.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor pow(Tensor left, Tensor right) {
        return binary(POW, left, right);
    }

    private static Tensor binary(Operation operation, Tensor left, Tensor right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");

        return new TensorProducer(operation, List.of(left, right)).output(0);
    }
}
