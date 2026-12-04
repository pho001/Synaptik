package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import java.util.List;
import java.util.Objects;

/**
 * Exact typed scalar sites. Double overloads mean FLOAT64, never an implicit input-type cast.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
 */
public final class ScalarOps {
    private ScalarOps() {}
    /**
     * Adds the scalar to every element. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor add(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarAdd(value), input);
    }

    /**
     * Adds the scalar to every element. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor add(Tensor input, double value) {
        return add(input, ScalarValue.float64(value));
    }

    /**
     * Subtracts the scalar from every element. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor sub(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarSub(value), input);
    }

    /**
     * Subtracts the scalar from every element. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor sub(Tensor input, double value) {
        return sub(input, ScalarValue.float64(value));
    }

    /**
     * Multiplies every element by the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor mul(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarMul(value), input);
    }

    /**
     * Multiplies every element by the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor mul(Tensor input, double value) {
        return mul(input, ScalarValue.float64(value));
    }

    /**
     * Divides every element by the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor div(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarDiv(value), input);
    }

    /**
     * Divides every element by the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor div(Tensor input, double value) {
        return div(input, ScalarValue.float64(value));
    }

    /**
     * Takes the elementwise minimum with the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor minimum(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarMinimum(value), input);
    }

    /**
     * Takes the elementwise minimum with the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor minimum(Tensor input, double value) {
        return minimum(input, ScalarValue.float64(value));
    }

    /**
     * Takes the elementwise maximum with the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor maximum(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarMaximum(value), input);
    }

    /**
     * Takes the elementwise maximum with the scalar. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor maximum(Tensor input, double value) {
        return maximum(input, ScalarValue.float64(value));
    }

    /**
     * Raises every element to the scalar power. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor pow(Tensor input, ScalarValue value) {
        Objects.requireNonNull(input, "input");
        return create(new ElementwiseOperation.ScalarPow(value), input);
    }

    /**
     * Raises every element to the scalar power. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param value exact scalar operand matching input dtype; double means FLOAT64
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor pow(Tensor input, double value) {
        return pow(input, ScalarValue.float64(value));
    }

    /**
     * Clips floating elements between the inclusive bounds. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param minValue inclusive lower scalar bound, with exactly the input dtype
     * @param maxValue inclusive upper scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clamp(Tensor input, ScalarValue minValue, ScalarValue maxValue) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(minValue, "minValue");
        Objects.requireNonNull(maxValue, "maxValue");
        return create(new ElementwiseOperation.Clamp(minValue, maxValue), input);
    }

    /**
     * Clips floating elements between the inclusive bounds. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be floating. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param minValue inclusive lower scalar bound, with exactly the input dtype
     * @param maxValue inclusive upper scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clamp(Tensor input, double minValue, double maxValue) {
        return clamp(input, ScalarValue.float64(minValue), ScalarValue.float64(maxValue));
    }

    /** Applies optional scalar bounds in order, lower then upper. Null means an omitted bound.
     * Operands keep their exact logical numeric type; reversed bounds select the upper bound. */
    public static Tensor clip(Tensor input, Tensor lower, Tensor upper) {
        var type = input.descriptor();
        var encoding = type.encodedDataType().orElse(null);
        if (type.dataType().isBoolean() || encoding != null && !encoding.unsigned())
            throw new IllegalArgumentException("Clip requires an ordinary numeric or unsigned tensor");
        if (lower != null) checkBound(type, lower);
        if (upper != null) checkBound(type, upper);
        if (lower != null) input = encoding == null ? input.maximum(lower)
                : EncodedOps.unsignedBinary(input, lower, UnsignedKind.MAX);
        if (upper != null) input = encoding == null ? input.minimum(upper)
                : EncodedOps.unsignedBinary(input, upper, UnsignedKind.MIN);
        return input;
    }

    private static void checkBound(TensorDescriptor input, Tensor bound) {
        var type = bound.descriptor();
        if (!type.hasSameElementType(input) || !type.shape().isRanked() || type.shape().rank() != 0)
            throw new IllegalArgumentException("Clip bounds must be scalars with the input element type");
    }

    /**
     * Applies an inclusive lower bound. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param minValue inclusive lower scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clampMin(Tensor input, ScalarValue minValue) { return maximum(input, minValue); }
    /**
     * Applies an inclusive lower bound. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMin"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param minValue inclusive lower scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clampMin(Tensor input, double minValue) { return maximum(input, minValue); }
    /**
     * Applies an inclusive upper bound. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param maxValue inclusive upper scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clampMax(Tensor input, ScalarValue maxValue) { return minimum(input, maxValue); }
    /**
     * Applies an inclusive upper bound. Output preserves input shape and dtype. Scalars must match input dtype exactly; double overloads create FLOAT64, not an implicit cast. Input must be numeric. Symbolic construction does not inspect element values or numerical domains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMax"}
     * @param input FLOAT64 source tensor; the double bound or operand is represented as FLOAT64 without conversion to another input dtype
     * @param maxValue inclusive upper scalar bound, with exactly the input dtype
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor clampMax(Tensor input, double maxValue) { return minimum(input, maxValue); }

    private static Tensor create(ElementwiseOperation operation, Tensor input) {
        return new TensorProducer(operation, List.of(input)).output(0);
    }
}
