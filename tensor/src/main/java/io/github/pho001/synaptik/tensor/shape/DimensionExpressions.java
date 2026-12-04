package io.github.pho001.synaptik.tensor.shape;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Validated construction and canonicalization boundary for symbolic dimension arithmetic.
 *
 * <p>Every operation returns the simplest truthful {@link Dimension}: static arithmetic is folded,
 * neutral operations preserve the input reference, and linear terms or symbolic products are
 * flattened and combined within their respective forms. This class creates model values only. It
 * does not bind or evaluate runtime dimensions.</p>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
 *
 */
public final class DimensionExpressions {
    /** Prevents instantiation of this field-free construction boundary. */
    private DimensionExpressions() {
    }

    /**
     * Adds two dimensions using checked arithmetic and canonical linear-term combination.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param left non-null left dimension
     * @param right non-null right dimension
     * @return non-null canonical sum; fully static sums are {@link StaticDimension} values, and
     *     adding static zero returns the exact opposing input reference
     * @throws NullPointerException if {@code left} or {@code right} is {@code null}
     * @throws ArithmeticException if a static value, coefficient, or offset overflows {@code long}
     */
    public static Dimension add(Dimension left, Dimension right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        if (isStaticZero(right)) {
            return left;
        }
        if (isStaticZero(left)) {
            return right;
        }

        Map<Dimension, Long> coefficients = new LinkedHashMap<>();
        long offset = addTerms(coefficients, 0, left, 1);
        offset = addTerms(coefficients, offset, right, 1);
        return canonicalLinearCombination(coefficients, offset);
    }

    /**
     * Adds a signed constant offset to a dimension using checked arithmetic.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param input non-null input dimension
     * @param offset signed constant offset
     * @return non-null canonical result; the exact input reference when {@code offset} is zero
     * @throws NullPointerException if {@code input} is {@code null}
     * @throws ArithmeticException if a static result or accumulated offset overflows {@code long}
     * @throws IllegalArgumentException if a fully static result is negative
     */
    public static Dimension addConstant(Dimension input, long offset) {
        Objects.requireNonNull(input, "input");
        if (offset == 0) {
            return input;
        }

        Map<Dimension, Long> coefficients = new LinkedHashMap<>();
        long combinedOffset = addTerms(coefficients, 0, input, 1);
        combinedOffset = Math.addExact(combinedOffset, offset);
        return canonicalLinearCombination(coefficients, combinedOffset);
    }

    /**
     * Shifts a dimension by a signed constant and clamps the result to zero.
     *
     * @param input non-null input dimension
     * @param offset signed constant offset
     * @return non-null canonical result; a folded static extent for static input, the exact input
     *     for a zero offset, or a symbolic extent otherwise
     * @throws NullPointerException if {@code input} is {@code null}
     * @throws ArithmeticException if a static result or accumulated offset overflows {@code long}
     */
    public static Dimension clampedShift(Dimension input, long offset) {
        Objects.requireNonNull(input, "input");
        if (offset >= 0) return addConstant(input, offset);
        if (input instanceof StaticDimension fixed) {
            return new StaticDimension(Math.max(0, fixed.size() + offset));
        }
        return new ExpressionDimension(new DimensionExpression.ClampedShift(input, offset));
    }

    /**
     * Multiplies a dimension by a non-negative constant using checked arithmetic.
     *
     * <p>A canonical {@link DimensionExpression.Product} remains a product: a positive factor
     * scales its checked constant coefficient instead of wrapping the whole product as one linear
     * term. All pre-product dimensions retain the existing linear or static canonicalization.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param input non-null input dimension
     * @param factor non-negative constant factor
     * @return non-null canonical product; a static zero for factor zero and the exact input
     *     reference for factor one
     * @throws NullPointerException if {@code input} is {@code null}
     * @throws IllegalArgumentException if {@code factor} is negative
     * @throws ArithmeticException if a static value, coefficient, or offset overflows {@code long}
     */
    public static Dimension multiply(Dimension input, long factor) {
        Objects.requireNonNull(input, "input");
        if (factor < 0) {
            throw new IllegalArgumentException("factor must be non-negative: " + factor);
        }
        if (factor == 0) {
            return new StaticDimension(0);
        }
        if (factor == 1) {
            return input;
        }

        DimensionExpression.Product product = productExpression(input);
        if (product != null) {
            return new ExpressionDimension(new DimensionExpression.Product(
                    product.factors(), Math.multiplyExact(product.coefficient(), factor)));
        }

        Map<Dimension, Long> coefficients = new LinkedHashMap<>();
        long offset = addTerms(coefficients, 0, input, factor);
        return canonicalLinearCombination(coefficients, offset);
    }

    /**
     * Multiplies two dimensions using checked static arithmetic and canonical symbolic factors.
     *
     * <p>Static zero absorbs the product, static one preserves the exact opposing reference, and
     * two static operands are multiplied directly. Other static values become the positive
     * coefficient. Nested products are flattened and structurally equal factors have their
     * exponents combined. Multiplication does not distribute over sums or evaluate symbols.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param left non-null left dimension
     * @param right non-null right dimension
     * @return non-null canonical product; static when both inputs are static, the exact opposing
     *     reference for multiplication by static one, or an expression dimension otherwise
     * @throws NullPointerException if {@code left} or {@code right} is {@code null}
     * @throws ArithmeticException if a static product, coefficient, or exponent overflows
     *     {@code long}
     */
    public static Dimension multiply(Dimension left, Dimension right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        if (isStaticZero(left) || isStaticZero(right)) {
            return new StaticDimension(0);
        }
        if (isStaticOne(left)) {
            return right;
        }
        if (isStaticOne(right)) {
            return left;
        }
        if (left instanceof StaticDimension leftStatic
                && right instanceof StaticDimension rightStatic) {
            return new StaticDimension(Math.multiplyExact(leftStatic.size(), rightStatic.size()));
        }

        Map<Dimension, Long> factors = new LinkedHashMap<>();
        long coefficient = addProductFactors(factors, 1L, left);
        coefficient = addProductFactors(factors, coefficient, right);
        return canonicalProduct(factors, coefficient);
    }

    /**
     * Divides a dimension by a positive constant with non-negative integer floor semantics.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param input non-null dividend
     * @param divisor positive constant divisor
     * @return non-null canonical quotient; static when the input is static and the exact input
     *     reference when {@code divisor} is one
     * @throws NullPointerException if {@code input} is {@code null}
     * @throws IllegalArgumentException if {@code divisor} is not positive
     */
    public static Dimension floorDivide(Dimension input, long divisor) {
        Objects.requireNonNull(input, "input");
        requirePositiveDivisor(divisor);
        if (divisor == 1) {
            return input;
        }
        if (input instanceof StaticDimension staticDimension) {
            return new StaticDimension(staticDimension.size() / divisor);
        }
        return new ExpressionDimension(new DimensionExpression.FloorDivision(input, divisor));
    }

    /**
     * Divides a dimension by a positive constant with non-negative integer ceiling semantics.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param input non-null dividend
     * @param divisor positive constant divisor
     * @return non-null canonical quotient; static when the input is static and the exact input
     *     reference when {@code divisor} is one
     * @throws NullPointerException if {@code input} is {@code null}
     * @throws IllegalArgumentException if {@code divisor} is not positive
     */
    public static Dimension ceilingDivide(Dimension input, long divisor) {
        Objects.requireNonNull(input, "input");
        requirePositiveDivisor(divisor);
        if (divisor == 1) {
            return input;
        }
        if (input instanceof StaticDimension staticDimension) {
            long value = staticDimension.size();
            long quotient = value / divisor;
            return new StaticDimension(value % divisor == 0 ? quotient : quotient + 1);
        }
        return new ExpressionDimension(new DimensionExpression.CeilingDivision(input, divisor));
    }

    /**
     * Derives the exact multidirectional broadcast of two dimensions. Equal dimensions are
     * unchanged; a static singleton expands to the other dimension. If compatibility depends
     * on symbolic extents, the expression retains both operands for specialization.
     *
     * @param left non-null left dimension
     * @param right non-null right dimension
     * @return immutable result dimension
     * @throws NullPointerException if either input is {@code null}
     * @throws IllegalArgumentException if both dimensions are statically incompatible
     */
    public static Dimension broadcast(Dimension left, Dimension right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        if (left.equals(right)) return left;
        if (left instanceof StaticDimension lhs && lhs.size() == 1) return right;
        if (right instanceof StaticDimension rhs && rhs.size() == 1) return left;
        if (left instanceof StaticDimension && right instanceof StaticDimension) {
            throw new IllegalArgumentException("Cannot broadcast dimensions " + left + " and " + right);
        }
        return new ExpressionDimension(new DimensionExpression.Broadcast(left, right));
    }

    /**
     * Divides two extents, requiring a positive divisor and no remainder. Symbolic
     * operands are retained so these requirements are checked at specialization.
     *
     * @param dividend non-null dividend extent
     * @param divisor non-null divisor extent
     * @return the exact quotient dimension
     * @throws NullPointerException if either operand is {@code null}
     * @throws IllegalArgumentException if the divisor is statically zero or static division has a remainder
     */
    public static Dimension exactDivide(Dimension dividend, Dimension divisor) {
        Objects.requireNonNull(dividend, "dividend");
        Objects.requireNonNull(divisor, "divisor");
        if (divisor instanceof StaticDimension denominator) {
            long d = denominator.size();
            requirePositiveDivisor(d);
            if (dividend instanceof StaticDimension numerator) {
                long n = numerator.size();
                if (n % d != 0) throw new IllegalArgumentException("Nonintegral dimension quotient: " + n + " / " + d);
                return new StaticDimension(n / d);
            }
        }
        return new ExpressionDimension(new DimensionExpression.ExactQuotient(dividend, divisor));
    }

    /**
     * Constrains two extents to resolve to the same value. The result contributes zero
     * when the constraint holds, so it can be added to an extent without changing its size.
     *
     * @param left non-null left extent
     * @param right non-null right extent
     * @return a zero extent or a symbolic equality check
     * @throws NullPointerException if either operand is {@code null}
     * @throws IllegalArgumentException if both operands are static and differ
     */
    public static Dimension equalityCheck(Dimension left, Dimension right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        if (left instanceof StaticDimension lhs && right instanceof StaticDimension rhs) {
            if (lhs.size() != rhs.size()) {
                throw new IllegalArgumentException("Dimension equality check failed: " + lhs.size() + " != " + rhs.size());
            }
            return new StaticDimension(0);
        }
        return new ExpressionDimension(new DimensionExpression.EqualityCheck(left, right));
    }

    /**
     * Counts steps from a signed start to an exclusive signed limit. A range that does
     * not advance toward its limit has length zero. A linear combination used directly
     * as a bound may resolve to a negative value before its signed offset is applied.
     *
     * @param start non-null start bound
     * @param startOffset signed offset added to the start bound
     * @param limit non-null exclusive limit
     * @param limitOffset signed offset added to the limit
     * @param step signed, nonzero increment
     * @return the folded static or symbolic range length
     * @throws NullPointerException if either bound is {@code null}
     * @throws IllegalArgumentException if {@code step} is zero
     * @throws ArithmeticException if static endpoint addition or the static length overflows
     */
    public static Dimension rangeLength(Dimension start, long startOffset, Dimension limit, long limitOffset, long step) {
        Objects.requireNonNull(start, "start");
        Objects.requireNonNull(limit, "limit");
        if (step == 0) throw new IllegalArgumentException("Range step must be nonzero");
        if (start instanceof StaticDimension first && limit instanceof StaticDimension end) {
            return new StaticDimension(rangeLength(
                    Math.addExact(first.size(), startOffset), Math.addExact(end.size(), limitOffset), step));
        }
        return new ExpressionDimension(new DimensionExpression.RangeLength(start, startOffset, limit, limitOffset, step));
    }

    private static long rangeLength(long start, long limit, long step) {
        long low = step > 0 ? start : limit, high = step > 0 ? limit : start;
        if (low >= high) return 0;
        // ceil(distance / stride) = 1 + (distance - 1) / stride; both magnitudes are unsigned.
        long quotient = Long.divideUnsigned(high - low - 1, Math.abs(step));
        if (quotient < 0 || quotient == Long.MAX_VALUE) throw new ArithmeticException("Range length exceeds Long.MAX_VALUE");
        return quotient + 1;
    }

    /** Computes a conservative lower bound without binding any symbolic dimensions. */
    public static long minimum(Dimension dimension) {
        Objects.requireNonNull(dimension, "dimension");
        if (dimension instanceof StaticDimension fixed) return fixed.size();
        if (!(dimension instanceof ExpressionDimension formula)) return 0;
        return switch (formula.expression()) {
            case DimensionExpression.LinearCombination linear -> {
                long bound = linear.offset();
                for (var term : linear.coefficients().entrySet())
                    bound = Math.addExact(bound, Math.multiplyExact(term.getValue(), Math.max(0, minimum(term.getKey()))));
                yield bound;
            }
            case DimensionExpression.Product product ->
                    product.factors().keySet().stream().allMatch(factor -> minimum(factor) > 0) ? product.coefficient() : 0;
            case DimensionExpression.FloorDivision division -> Math.max(0, minimum(division.dividend())) / division.divisor();
            case DimensionExpression.CeilingDivision division ->
                    Math.ceilDiv(Math.max(0, minimum(division.dividend())), division.divisor());
            case DimensionExpression.ClampedShift shift -> Math.max(0, Math.addExact(Math.max(0, minimum(shift.input())), shift.offset()));
            case DimensionExpression.RangeLength _, DimensionExpression.ExactQuotient _, DimensionExpression.EqualityCheck _ -> 0;
            case DimensionExpression.Broadcast broadcast -> Math.min(minimum(broadcast.left()), minimum(broadcast.right()));
            case DimensionExpression.Unknown unknown -> unknown.minimum();
        };
    }

    /**
     * Creates a distinct unknown extent with inclusive lower and optional upper bounds.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensionExpressions"}
     *
     * @param minimum inclusive non-negative lower bound
     * @param maximum non-null optional inclusive upper-bound dimension; its exact reference is
     *     retained
     * @return non-null expression dimension that is unequal to every result of a separate unknown
     *     construction call, even when the bounds match
     * @throws NullPointerException if {@code maximum} is {@code null}
     * @throws IllegalArgumentException if {@code minimum} is negative or a static maximum is less
     *     than {@code minimum}
     */
    public static Dimension unknown(long minimum, Optional<Dimension> maximum) {
        if (minimum < 0) {
            throw new IllegalArgumentException("minimum must be non-negative: " + minimum);
        }
        Objects.requireNonNull(maximum, "maximum");
        if (maximum.isPresent() && maximum.orElseThrow() instanceof StaticDimension staticMaximum
                && staticMaximum.size() < minimum) {
            throw new IllegalArgumentException(
                    "maximum static size must be greater than or equal to minimum: minimum="
                            + minimum + ", maximum=" + staticMaximum.size());
        }
        return new ExpressionDimension(new DimensionExpression.Unknown(minimum, maximum));
    }

    private static long addTerms(
            Map<Dimension, Long> coefficients,
            long offset,
            Dimension dimension,
            long factor) {
        if (dimension instanceof StaticDimension staticDimension) {
            return Math.addExact(offset, Math.multiplyExact(staticDimension.size(), factor));
        }
        if (dimension instanceof ExpressionDimension expressionDimension
                && expressionDimension.expression()
                instanceof DimensionExpression.LinearCombination combination) {
            long combinedOffset = Math.addExact(
                    offset, Math.multiplyExact(combination.offset(), factor));
            for (Map.Entry<Dimension, Long> entry : combination.coefficients().entrySet()) {
                addCoefficient(
                        coefficients,
                        entry.getKey(),
                        Math.multiplyExact(entry.getValue(), factor));
            }
            return combinedOffset;
        }
        addCoefficient(coefficients, dimension, factor);
        return offset;
    }

    private static void addCoefficient(
            Map<Dimension, Long> coefficients, Dimension dimension, long coefficient) {
        Long existing = coefficients.get(dimension);
        coefficients.put(
                dimension,
                existing == null ? coefficient : Math.addExact(existing, coefficient));
    }

    private static long addProductFactors(
            Map<Dimension, Long> factors, long coefficient, Dimension dimension) {
        if (dimension instanceof StaticDimension staticDimension) {
            return Math.multiplyExact(coefficient, staticDimension.size());
        }
        DimensionExpression.Product product = productExpression(dimension);
        if (product != null) {
            long combinedCoefficient = Math.multiplyExact(coefficient, product.coefficient());
            for (Map.Entry<Dimension, Long> entry : product.factors().entrySet()) {
                addExponent(factors, entry.getKey(), entry.getValue());
            }
            return combinedCoefficient;
        }
        addExponent(factors, dimension, 1L);
        return coefficient;
    }

    private static void addExponent(
            Map<Dimension, Long> factors, Dimension dimension, long exponent) {
        Long existing = factors.get(dimension);
        factors.put(
                dimension,
                existing == null ? exponent : Math.addExact(existing, exponent));
    }

    private static Dimension canonicalProduct(Map<Dimension, Long> factors, long coefficient) {
        if (factors.size() == 1 && coefficient == 1) {
            Map.Entry<Dimension, Long> factor = factors.entrySet().iterator().next();
            if (factor.getValue() == 1) {
                return factor.getKey();
            }
        }
        return new ExpressionDimension(new DimensionExpression.Product(factors, coefficient));
    }

    private static DimensionExpression.Product productExpression(Dimension dimension) {
        if (dimension instanceof ExpressionDimension expressionDimension
                && expressionDimension.expression() instanceof DimensionExpression.Product product) {
            return product;
        }
        return null;
    }

    private static Dimension canonicalLinearCombination(
            Map<Dimension, Long> coefficients, long offset) {
        if (coefficients.isEmpty()) {
            if (offset < 0) {
                throw new IllegalArgumentException(
                        "dimension expression must not produce a negative static size: " + offset);
            }
            return new StaticDimension(offset);
        }
        if (coefficients.size() == 1 && offset == 0) {
            Map.Entry<Dimension, Long> term = coefficients.entrySet().iterator().next();
            if (term.getValue() == 1) {
                return term.getKey();
            }
        }
        return new ExpressionDimension(
                new DimensionExpression.LinearCombination(coefficients, offset));
    }

    private static void requirePositiveDivisor(long divisor) {
        if (divisor <= 0) {
            throw new IllegalArgumentException("divisor must be positive: " + divisor);
        }
    }

    private static boolean isStaticZero(Dimension dimension) {
        return dimension instanceof StaticDimension staticDimension
                && staticDimension.size() == 0;
    }

    private static boolean isStaticOne(Dimension dimension) {
        return dimension instanceof StaticDimension staticDimension
                && staticDimension.size() == 1;
    }
}
