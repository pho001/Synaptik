package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;

import java.util.List;
import java.util.Objects;

/**
 * Constructs lazy elementwise unary expressions using shared descriptor inference.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNeg"}
 */
public final class UnaryOps {
    private static final Operation NEG = new Operation.Neg();
    private static final Operation RECIPROCAL = new Operation.Reciprocal();
    private static final Operation EXP = new Operation.Exp();
    private static final Operation LOG = new Operation.Log();
    private static final Operation SQRT = new Operation.Sqrt();
    private static final Operation ABS = new ElementwiseOperation.Abs();
    private static final Operation LOG1P = new ElementwiseOperation.Log1p();
    private static final Operation EXPM1 = new ElementwiseOperation.Expm1();
    private static final Operation SIN = new ElementwiseOperation.Sin();
    private static final Operation COS = new ElementwiseOperation.Cos();
    private static final Operation ERF = new ElementwiseOperation.Erf();
    private static final Operation RSQRT = new ElementwiseOperation.Rsqrt();
    private static final Operation FLOOR = new ElementwiseOperation.Floor();
    private static final Operation CEIL = new ElementwiseOperation.Ceil();
    private static final Operation SIGN = new ElementwiseOperation.Sign();
    private static final Operation RELU = new ElementwiseOperation.Relu();
    private static final Operation SIGMOID = new ElementwiseOperation.Sigmoid();
    private static final Operation TANH = new ElementwiseOperation.Tanh();
    private static final Operation GELU = new ElementwiseOperation.Gelu();
    private static final Operation GELU_TANH = new ElementwiseOperation.GeluTanhApproximation();
    private static final Operation SILU = new ElementwiseOperation.Silu();
    private static final Operation IS_FINITE = new ElementwiseOperation.IsFinite();
    private static final Operation IS_NAN = new ElementwiseOperation.IsNaN();
    private static final Operation IS_INF = new ElementwiseOperation.IsInf();

    private UnaryOps() {
    }

    /**
     * Describes numeric negation without evaluating elements.
     * Floating negation uses native numerical semantics; integral negation is modulo the type's width.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNeg"}
     * @see Tensor
     * @param input non-null numeric input retained as the sole producer input
     * @return a fresh expression preserving the input type and exact Shape reference
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is Boolean
     */
    public static Tensor neg(Tensor input) {
        return unary(NEG, input);
    }

    /**
     * Describes a first-class floating reciprocal without inspecting values or zero divisors.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReciprocal"}
     * @see Tensor
     * @param input non-null floating input retained as the sole producer input
     * @return a fresh expression preserving the input type and exact Shape reference
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is not floating
     */
    public static Tensor reciprocal(Tensor input) {
        return unary(RECIPROCAL, input);
    }

    /**
     * Describes a natural floating exponential without evaluating elements.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExp"}
     * @see Tensor
     * @param input non-null floating input retained as the sole producer input
     * @return a fresh expression preserving the input type and exact Shape reference
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is not floating
     */
    public static Tensor exp(Tensor input) {
        return unary(EXP, input);
    }

    /**
     * Describes a natural floating logarithm without inspecting numerical domains.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog"}
     * @see Tensor
     * @param input non-null floating input retained as the sole producer input
     * @return a fresh expression preserving the input type and exact Shape reference
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is not floating
     */
    public static Tensor log(Tensor input) {
        return unary(LOG, input);
    }

    /**
     * Describes a principal floating square root without inspecting numerical domains.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqrt"}
     * @see Tensor
     * @param input non-null floating input retained as the sole producer input
     * @return a fresh expression preserving the input type and exact Shape reference
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is not floating
     */
    public static Tensor sqrt(Tensor input) {
        return unary(SQRT, input);
    }

    /**
     * Describes an explicit elementwise numeric conversion, including decoding logical formats.
     * Even a same-type request creates a fresh expression; numerical conversion belongs to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCast"}
     * @see Tensor
     * @param input non-null source tensor, retained as the sole producer input
     * @param targetDataType non-null requested result type
     * @return a fresh tensor preserving the exact input Shape reference
     * @throws NullPointerException if the input or target type is null, checked in that order
     */
    public static Tensor cast(Tensor input, DataType targetDataType) {
        Objects.requireNonNull(input, "input");
        var encoded = input.descriptor().encodedDataType().orElse(null);
        if (encoded != null)
            return new TensorProducer(new IndexOperation.EncodedCast(encoded, null, Objects.requireNonNull(targetDataType, "targetDataType"),
                    true, IndexOperation.CastRounding.UP), List.of(input)).output(0);
        return new TensorProducer(new Operation.Cast(targetDataType), List.of(input)).output(0);
    }

    /**
     * Computes absolute value for a floating or signed integer input, preserving shape and dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAbs"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor abs(Tensor input) { return unary(ABS, input); }
    /**
     * Computes log(1 + x) elementwise without rewriting the expression as separate addition and logarithm. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog1p"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor log1p(Tensor input) { return unary(LOG1P, input); }
    /**
     * Computes exp(x) - 1 as a named floating operation. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpm1"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor expm1(Tensor input) { return unary(EXPM1, input); }

    /** Expresses log1p with ordinary operations, correcting for the rounding of {@code 1 + x}. */
    public static Tensor log1pComposition(Tensor input) {
        var x = wideFloat(input);
        var type = x.descriptor().dataType();
        var zero = number(type, 0);
        var one = number(type, 1);
        var shifted = x.add(one);
        var unit = shifted.equalTo(Tensor.scalar(one));
        var correct = shifted.greaterThan(Tensor.scalar(zero)).logicalAnd(unit.logicalNot()).logicalAnd(shifted.isInf().logicalNot());
        var safeShift = Tensor.where(correct, shifted, Tensor.scalar(number(type, 2)));
        var numerator = Tensor.where(correct, x, Tensor.scalar(zero));
        var logarithm = shifted.log();
        var corrected = Tensor.where(correct, logarithm, Tensor.scalar(zero)).mul(numerator.div(safeShift.sub(one)));
        return Tensor.where(unit, x, Tensor.where(correct, corrected, logarithm)).cast(input.descriptor().dataType());
    }

    /** Expresses expm1 with a bounded Taylor polynomial near zero and ordinary Exp off that interval. */
    public static Tensor expm1Composition(Tensor input) {
        var x = wideFloat(input);
        var type = x.descriptor().dataType();
        var magnitude = x.abs();
        var small = magnitude.lessOrEqual(Tensor.scalar(number(type, 0.5)));
        var argument = Tensor.where(small, x, Tensor.scalar(number(type, 0)));
        int terms = type == DataType.FLOAT64 ? 16 : 9;
        long factorial = 1;
        for (int degree = 2; degree <= terms; degree++) factorial *= degree;
        Tensor factor = Tensor.scalar(number(type, 1d / factorial));
        // The truncation tail is below one working-precision ulp throughout [-1/2, 1/2].
        for (int degree = terms; degree > 1; degree--) {
            factorial /= degree;
            factor = factor.mul(argument).add(number(type, 1d / factorial));
        }
        var nearZero = magnitude.lessOrEqual(Tensor.scalar(number(type, type == DataType.FLOAT64 ? 0x1p-54 : 0x1p-25)));
        var result = Tensor.where(small, argument.mul(factor), x.exp().sub(number(type, 1)));
        return Tensor.where(nearZero, x, result).cast(input.descriptor().dataType());
    }

    private static Tensor wideFloat(Tensor input) {
        var type = input.descriptor().dataType();
        if (!type.isFloating() || input.descriptor().hasLogicalFormat())
            throw new IllegalArgumentException("Expected an ordinary floating-point tensor");
        return type == DataType.FLOAT64 ? input : input.cast(DataType.FLOAT32);
    }

    private static ScalarValue number(DataType work, double value) {
        return work == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }
    /**
     * Computes sine elementwise with arguments in radians. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor sin(Tensor input) { return unary(SIN, input); }
    /**
     * Computes cosine elementwise with arguments in radians. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCos"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor cos(Tensor input) { return unary(COS, input); }

    /** Constructs the elementwise floating inverse cosine in radians. */
    public static Tensor acos(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ACOS, input); }

    /** Constructs the elementwise floating inverse sine in radians. */
    public static Tensor asin(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ASIN, input); }

    /** Constructs the elementwise floating inverse tangent in radians. */
    public static Tensor atan(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ATAN, input); }

    /** Constructs the elementwise floating inverse hyperbolic cosine. */
    public static Tensor acosh(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ACOSH, input); }

    /** Constructs the elementwise floating inverse hyperbolic sine. */
    public static Tensor asinh(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ASINH, input); }

    /** Constructs the elementwise floating inverse hyperbolic tangent. */
    public static Tensor atanh(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ATANH, input); }

    /** Constructs the elementwise floating hyperbolic cosine. */
    public static Tensor cosh(Tensor input) { return unary(ElementwiseOperation.FloatUnary.COSH, input); }

    /** Constructs the elementwise floating hyperbolic sine. */
    public static Tensor sinh(Tensor input) { return unary(ElementwiseOperation.FloatUnary.SINH, input); }

    /** Constructs the elementwise floating tangent of angles in radians. */
    public static Tensor tan(Tensor input) { return unary(ElementwiseOperation.FloatUnary.TAN, input); }

    /** Constructs elementwise floating rounding to the nearest integer, with ties to even. */
    public static Tensor round(Tensor input) { return unary(ElementwiseOperation.FloatUnary.ROUND, input); }
    /**
     * Computes the Gaussian error function elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opErf"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor erf(Tensor input) { return unary(ERF, input); }
    /**
     * Computes the reciprocal square root elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRsqrt"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor rsqrt(Tensor input) { return unary(RSQRT, input); }
    /**
     * Rounds each floating value toward negative infinity. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFloor"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor floor(Tensor input) { return unary(FLOOR, input); }
    /**
     * Rounds each floating value toward positive infinity. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCeil"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor ceil(Tensor input) { return unary(CEIL, input); }
    /**
     * Computes the floating sign elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSign"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor sign(Tensor input) { return unary(SIGN, input); }
    /**
     * Computes max(x, 0) for a floating or signed integer input, preserving shape and dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRelu"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor relu(Tensor input) { return unary(RELU, input); }
    /**
     * Computes 1 / (1 + exp(-x)) elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSigmoid"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor sigmoid(Tensor input) { return unary(SIGMOID, input); }
    /**
     * Computes the hyperbolic tangent elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTanh"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor tanh(Tensor input) { return unary(TANH, input); }
    /**
     * Computes the Gaussian-error-function GELU activation. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGelu"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor gelu(Tensor input) { return unary(GELU, input); }
    /**
     * Computes the tanh approximation to GELU, rather than the exact error-function form. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGeluTanhApproximation"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor geluTanhApproximation(Tensor input) { return unary(GELU_TANH, input); }
    /**
     * Computes x times sigmoid(x) elementwise. Input must be floating. Output preserves input shape and dtype; numerical domains are deferred to execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSilu"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor silu(Tensor input) { return unary(SILU, input); }
    /**
     * Tests which floating elements are finite. Input must be floating. Output preserves input shape and returns BOOL; Boolean predicates are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsFinite"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor isFinite(Tensor input) { return unary(IS_FINITE, input); }

    /** Expresses finiteness using NaN and infinity tests, without losing finite low-precision values. */
    public static Tensor isFiniteComposition(Tensor input) {
        var working = wideFloat(input);
        return working.isNaN().logicalOr(working.isInf()).logicalNot();
    }
    /**
     * Tests which floating elements are NaN. Input must be floating. Output preserves input shape and returns BOOL; Boolean predicates are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsNaN"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor isNaN(Tensor input) { return unary(IS_NAN, input); }
    /**
     * Tests which floating elements are infinite. Input must be floating. Output preserves input shape and returns BOOL; Boolean predicates are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsInf"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor isInf(Tensor input) { return unary(IS_INF, input); }

    private static Tensor unary(Operation operation, Tensor input) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(operation, List.of(input)).output(0);
    }
}
