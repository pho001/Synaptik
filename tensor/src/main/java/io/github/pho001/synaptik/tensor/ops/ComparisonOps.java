package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import java.util.List;
import java.util.Objects;

/**
 * Numeric comparisons returning broadcast Boolean tensors.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterThan"}
 */
public final class ComparisonOps {
    private ComparisonOps() {}
    private static final ElementwiseOperation GREATERTHAN = new ElementwiseOperation.GreaterThan();
    /**
     * Tests left &gt; right elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterThan"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor greaterThan(Tensor left, Tensor right) {
        return binary(GREATERTHAN, left, right);
    }
    private static final ElementwiseOperation GREATEROREQUAL = new ElementwiseOperation.GreaterOrEqual();
    /**
     * Tests left &gt;= right elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterOrEqual"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor greaterOrEqual(Tensor left, Tensor right) {
        return binary(GREATEROREQUAL, left, right);
    }
    private static final ElementwiseOperation LESSTHAN = new ElementwiseOperation.LessThan();
    /**
     * Tests left &lt; right elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessThan"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor lessThan(Tensor left, Tensor right) {
        return binary(LESSTHAN, left, right);
    }
    private static final ElementwiseOperation LESSOREQUAL = new ElementwiseOperation.LessOrEqual();
    /**
     * Tests left &lt;= right elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessOrEqual"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor lessOrEqual(Tensor left, Tensor right) {
        return binary(LESSOREQUAL, left, right);
    }
    private static final ElementwiseOperation EQUALTO = new ElementwiseOperation.EqualTo();
    /**
     * Tests numeric equality elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opEqualTo"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor equalTo(Tensor left, Tensor right) {
        return binary(EQUALTO, left, right);
    }
    private static final ElementwiseOperation NOTEQUALTO = new ElementwiseOperation.NotEqualTo();
    /**
     * Tests numeric inequality elementwise. Output is BOOL with the right-aligned broadcast shape (unchanged shape for unary not). Operands must be numeric and promotable within their category. Boolean results are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNotEqualTo"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor notEqualTo(Tensor left, Tensor right) {
        return binary(NOTEQUALTO, left, right);
    }
    private static Tensor binary(ElementwiseOperation operation, Tensor left, Tensor right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        return new TensorProducer(operation, List.of(left, right)).output(0);
    }
}
