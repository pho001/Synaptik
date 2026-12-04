package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.Objects;

/**
 * Typed first-class elementwise semantics; no values are evaluated during construction.
 * Numeric binaries use same-category promotion and right-aligned broadcasting. All new unary
 * mathematical functions are floating-only. Minimum and maximum propagate NaN and use native
 * floating semantics; subnormal handling and zero-result encodings follow the backend.
 * Scalar sites require exact input/parameter dtype equality and retain the named arithmetic site.
 * Log1p and Expm1 are first-class functions, not rounded add/log or exp/sub decompositions.
 * Abs uses native magnitude semantics; NaN remains NaN without a payload/signaling-bit promise.
 * Classification uses native floating predicates. Comparisons use native ordered numerical
 * comparison: signed zeros compare equal, and NaN is unordered (only NotEqualTo returns true).
 * Where selects only the chosen floating branch after broadcasting and promotion.
 * <p>Operands are ordered: subtraction, division, powers and comparisons distinguish left from right. Parameterless records still identify different mathematical functions. Scalar parameters are exact typed metadata rather than extra producer inputs; classification and comparison outputs use BOOL.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var add = new ElementwiseOperation.ScalarAdd(
 *         io.github.pho001.synaptik.tensor.dtype.ScalarValue.float32(2));
 * // FLOAT32 input [1,3], shape [2], symbolically becomes [3,5].
 * // Input dtype must equal the stored FLOAT32 scalar dtype.
 * }</pre>
 */
public sealed interface ElementwiseOperation extends Operation {
    /** Floating unary functions preserving shape and dtype; real-domain errors produce NaN. */
    enum FloatUnary implements ElementwiseOperation {
        /** Inverse cosine in radians, defined for [-1, 1]. */ ACOS,
        /** Inverse sine in radians, defined for [-1, 1]. */ ASIN,
        /** Inverse tangent in radians. */ ATAN,
        /** Inverse hyperbolic cosine, defined for [1, +infinity). */ ACOSH,
        /** Inverse hyperbolic sine. */ ASINH,
        /** Inverse hyperbolic tangent, with signed infinities at -1 and +1. */ ATANH,
        /** Hyperbolic cosine. */ COSH,
        /** Hyperbolic sine. */ SINH,
        /** Tangent of an angle in radians. */ TAN,
        /** Rounds to the nearest integer in the input dtype, breaking ties toward even. */ ROUND
    }

    /**
     * Bitwise operations on INT32 or INT64 without dtype promotion. Binary operands have the
     * same dtype and broadcast; NOT takes one operand. These operations are not differentiable.
     * <pre>{@code
     * var result = new io.github.pho001.synaptik.tensor.TensorProducer(
     *         ElementwiseOperation.Bitwise.XOR, java.util.List.of(left, right)).output(0);
     * }</pre>
     */
    enum Bitwise implements ElementwiseOperation {
        /** Bitwise conjunction. */ AND,
        /** Bitwise inclusive disjunction. */ OR,
        /** Bitwise exclusive disjunction. */ XOR,
        /** Bitwise complement. */ NOT
    }

    /** Binary numeric operations with broadcast, preserving the first operand's dtype. */
    enum NumericBinary implements ElementwiseOperation {
        /** Signed integer division toward zero; zero divisors return zero and signed overflow wraps. */
        TRUNCATE_DIVIDE,
        /** Remainder with the sign of the divisor, using a floor quotient. */
        MOD,
        /** Remainder with the sign of the dividend, using a truncated quotient. */
        FMOD,
        /** Power with independent numeric operand dtypes; integer powers require nonnegative integer exponents. */
        POWER,
        /** Signed integer left shift; a count outside the lane width produces zero. */
        SHIFT_LEFT,
        /** Arithmetic right shift; a count outside the lane width returns the sign extension alone. */
        SHIFT_RIGHT
    }

    /** Reinterprets each lane without changing its bits, dtype width, or shape. */
    record BitCast(DataType targetDataType) implements ElementwiseOperation {
        public BitCast {
            Objects.requireNonNull(targetDataType, "targetDataType");
        }
    }

    /**
     * Pairwise smaller represented values after numeric promotion and broadcasting; a NaN operand propagates.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     *
     */
    record Minimum() implements ElementwiseOperation {}
    /**
     * Pairwise larger represented values after numeric promotion and broadcasting; a NaN operand propagates.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     *
     */
    record Maximum() implements ElementwiseOperation {}
    /**
     * Signed INT32 or INT64 division by a positive constant, truncating toward zero.
     * Preserves the input dtype and shape; unlike floating division this never rounds through
     * a floating-point representation.
     * @param divisor positive divisor representable in the input dtype
     */
    record PositiveIntDivide(long divisor) implements ElementwiseOperation {
        /** @param divisor positive divisor
         * @throws IllegalArgumentException if the divisor is not positive
         */
        public PositiveIntDivide {
            if (divisor <= 0) throw new IllegalArgumentException("Integer divisor must be positive");
        }
    }
    /**
     * Floating elementwise left operand raised to the right operand; shapes broadcast, for example [2,1] with [3] yields [2,3].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     *
     */
    record Pow() implements ElementwiseOperation {}
    /**
     * Floating magnitude at each position, preserving shape and dtype; for example [-2,3] becomes [2,3].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAbs"}
     *
     */
    record Abs() implements ElementwiseOperation {}
    /**
     * Floating natural logarithm of one plus each input, represented as a named function rather than a rounded addition followed by log.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog1p"}
     *
     */
    record Log1p() implements ElementwiseOperation {}
    /**
     * Floating exponential minus one at each position, represented directly rather than subtracting from a rounded exponential.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpm1"}
     *
     */
    record Expm1() implements ElementwiseOperation {}
    /**
     * Elementwise sine with input angles in radians and unchanged floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSin"}
     *
     */
    record Sin() implements ElementwiseOperation {}
    /**
     * Elementwise cosine with input angles in radians and unchanged floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCos"}
     *
     */
    record Cos() implements ElementwiseOperation {}
    /**
     * Elementwise Gaussian error function with unchanged floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opErf"}
     *
     */
    record Erf() implements ElementwiseOperation {}
    /**
     * Elementwise reciprocal square root on floating inputs; numerical domains are handled during execution, not by this descriptor.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRsqrt"}
     *
     */
    record Rsqrt() implements ElementwiseOperation {}
    /**
     * Floating floor toward negative infinity, retaining the floating dtype; for example -1.2 maps to -2.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFloor"}
     *
     */
    record Floor() implements ElementwiseOperation {}
    /**
     * Floating ceiling toward positive infinity, retaining the floating dtype; for example -1.2 maps to -1.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCeil"}
     *
     */
    record Ceil() implements ElementwiseOperation {}
    /**
     * Elementwise floating sign function, preserving input shape and dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSign"}
     *
     */
    record Sign() implements ElementwiseOperation {}
    /**
     * Rectifier max(input, 0) using native floating semantics in the input dtype.
     * NaN remains NaN; result encodings and subnormal handling follow the backend.
     * The VJP passes the upstream gradient only for positive inputs, and is zero at zero/NaN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRelu"}
     *
     */
    record Relu() implements ElementwiseOperation {}
    /**
     * Logistic activation, mathematically 1/(1+exp(-x)), preserving floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSigmoid"}
     *
     */
    record Sigmoid() implements ElementwiseOperation {}
    /**
     * Hyperbolic tangent activation, preserving floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTanh"}
     *
     */
    record Tanh() implements ElementwiseOperation {}
    /**
     * Gaussian error linear activation, mathematically x*(1+erf(x/sqrt(2)))/2.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGelu"}
     *
     */
    record Gelu() implements ElementwiseOperation {}
    /**
     * Tanh-based approximation of GELU; this is a distinct named operation, not the exact error-function variant.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGeluTanhApproximation"}
     *
     */
    record GeluTanhApproximation() implements ElementwiseOperation {}
    /**
     * Sigmoid linear unit, mathematically x*sigmoid(x), retaining floating dtype and shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSilu"}
     *
     */
    record Silu() implements ElementwiseOperation {}
    /**
     * Ordered elementwise left-greater-than-right comparison; broadcast output has BOOL dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterThan"}
     *
     */
    record GreaterThan() implements ElementwiseOperation {}
    /**
     * Ordered elementwise left-greater-or-equal comparison; broadcast output has BOOL dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterOrEqual"}
     *
     */
    record GreaterOrEqual() implements ElementwiseOperation {}
    /**
     * Ordered elementwise left-less-than-right comparison; broadcast output has BOOL dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessThan"}
     *
     */
    record LessThan() implements ElementwiseOperation {}
    /**
     * Ordered elementwise left-less-or-equal comparison; broadcast output has BOOL dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessOrEqual"}
     *
     */
    record LessOrEqual() implements ElementwiseOperation {}
    /**
     * Elementwise numerical equality producing BOOL; signed zeros compare equal and NaNs do not.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opEqualTo"}
     *
     */
    record EqualTo() implements ElementwiseOperation {}
    /**
     * Elementwise numerical inequality producing BOOL; a NaN operand compares unequal.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNotEqualTo"}
     *
     */
    record NotEqualTo() implements ElementwiseOperation {}
    /**
     * Elementwise conjunction of two BOOL tensors with right-aligned broadcasting.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalAnd"}
     *
     */
    record LogicalAnd() implements ElementwiseOperation {}
    /**
     * Elementwise disjunction of two BOOL tensors with right-aligned broadcasting.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalOr"}
     *
     */
    record LogicalOr() implements ElementwiseOperation {}
    /**
     * Elementwise negation of a BOOL tensor, retaining its shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalNot"}
     *
     */
    record LogicalNot() implements ElementwiseOperation {}
    /**
     * Floating classification returning BOOL at each input position: false for either infinity or NaN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsFinite"}
     *
     */
    record IsFinite() implements ElementwiseOperation {}
    /**
     * Floating classification returning true exactly at NaN positions, without exposing payload bits.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsNaN"}
     *
     */
    record IsNaN() implements ElementwiseOperation {}
    /**
     * Floating classification returning true for either sign of infinity and false for finite values and NaN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsInf"}
     *
     */
    record IsInf() implements ElementwiseOperation {}
    /**
     * Three-input conditional selection ordered as [condition, whenTrue, whenFalse]. The BOOL condition and promoted floating branches broadcast; unchosen values do not contribute.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhere"}
     *
     */
    record Where() implements ElementwiseOperation {}
    /**
     * Adds the stored typed scalar to every input position without introducing a tensor operand.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarAdd(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarAdd { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Subtracts the stored typed scalar from each input element; operand order is input minus scalar.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarSub(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarSub { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Multiplies every input element by the stored typed scalar.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarMul(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarMul { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Divides each floating input element by the stored typed scalar; this is not scalar divided by input.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarDiv(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarDiv { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Elementwise minimum against the stored typed scalar, with NaN propagation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarMinimum(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarMinimum { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Elementwise maximum against the stored typed scalar, with NaN propagation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarMaximum(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarMaximum { Objects.requireNonNull(value, "value"); }
    }
    /**
     * Raises each floating input element to the stored scalar exponent.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     *
     * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
     */
    record ScalarPow(ScalarValue value) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
         *
         * @param value non-null exact typed scalar; scalar arithmetic requires the input dtype to match
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScalarPow { Objects.requireNonNull(value, "value"); }
    }
    /** Inclusive MIN(MAX(input, minValue), maxValue), with native extrema and NaN propagation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
     *
     * @param minValue non-null inclusive lower bound with the input dtype
     * @param maxValue non-null inclusive upper bound with the input dtype
     */
    record Clamp(ScalarValue minValue, ScalarValue maxValue) implements ElementwiseOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
         *
         * @param minValue non-null inclusive lower bound with the input dtype
         * @param maxValue non-null inclusive upper bound with the input dtype
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Clamp {
            Objects.requireNonNull(minValue, "minValue");
            Objects.requireNonNull(maxValue, "maxValue");
        }
    }
}
