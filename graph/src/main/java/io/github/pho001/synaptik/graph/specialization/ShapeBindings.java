package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.math.BigInteger;
import java.util.HashMap;
import java.util.Map;
import java.util.List;
import java.util.HashSet;
import java.util.Set;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Explicit immutable dimension bindings for one static graph specialization. Extents
 * are nonnegative; explicit expression bindings must agree with derivable arithmetic
 * and unknown bounds. Equal bounds constrain an unknown but do not themselves bind it.
 * Construction permits unresolved upper bounds; specialization requires them resolved.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="shapeBindings"}
 * @param dimensions dimension-identity keys and concrete nonnegative extents
 */
public record ShapeBindings(Map<Dimension, Long> dimensions) {
    /**
     * Copies bindings and checks contradictions derivable from the supplied entries.
     * @param dimensions dimension-to-extent bindings, including optional expression bindings
     * @throws IllegalArgumentException if an extent is negative or contradicts known arithmetic/bounds
     * @throws ArithmeticException if exact dimension arithmetic exceeds long range
     * @throws NullPointerException if the map, a key or a value is null
     */
    public ShapeBindings {
        dimensions = Map.copyOf(Objects.requireNonNull(dimensions, "dimensions"));
        for (var entry : dimensions.entrySet()) {
            if (entry.getValue() < 0) {
                throw new IllegalArgumentException("Negative binding for " + entry.getKey() + ": " + entry.getValue());
            }
        }
        var resolver = new Resolver(dimensions);
        for (Dimension dimension : dimensions.keySet()) resolver.find(dimension, false);
    }

    /**
     * Creates an empty binding set; static dimensions still resolve without entries.
     * @return immutable bindings with no explicit dimension assignments
     */
    public static ShapeBindings empty() {
        return new ShapeBindings(Map.of());
    }

    /**
     * Looks up an extent determined by these bindings without inferring any new operands.
     * An unresolved bound on an otherwise known extent is checked during inference.
     * @param dimension declared input extent
     * @return the known extent, or empty if more bindings are needed
     */
    public OptionalLong knownExtent(Dimension dimension) {
        if (dimension instanceof StaticDimension extent) return OptionalLong.of(extent.size());
        if (dimension instanceof ExpressionDimension) return new Resolver(dimensions).find(dimension, false);
        var extent = dimensions.get(dimension);
        return extent == null ? OptionalLong.empty() : OptionalLong.of(extent);
    }

    /**
     * Infers a concrete input ABI while preserving fixed bindings. Actual descriptors
     * must be static and match input count, dtype and any declared rank. Unranked
     * formals bind no axes. Repeated dimensions must agree. Single-unknown expressions
     * are solved only when constraints determine a unique integral extent; ambiguous division intervals or underdetermined expressions
     * require explicit bindings instead of an arbitrary choice.
     * Piecewise broadcasts are checked after their operands are bound, not used to infer them.
     * Descriptor positions correspond to the same graph input; no name-based matching
     * or tensor evaluation occurs. The returned map includes the fixed assignments and
     * inferred unknown extents; {@code fixedBindings} itself is unchanged.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="inferShapeBindings"}
     * @param symbolic ordered symbolic input descriptors
     * @param actual corresponding concrete runtime input descriptors
     * @param fixedBindings user assignments that inference may extend but never replace
     * @return immutable bindings satisfying all concrete input equations
     * @throws IllegalArgumentException if inputs mismatch, constraints conflict or inference is underdetermined
     * @throws ArithmeticException if exact dimension arithmetic exceeds long range
     * @throws NullPointerException if required descriptors or bindings are null
     * @see #ShapeBindings(Map)
     * @see GraphSpecializer
     */
    public static ShapeBindings infer(List<TensorDescriptor> symbolic, List<TensorDescriptor> actual,
                                      ShapeBindings fixedBindings) {
        return infer(symbolic, actual, fixedBindings, false);
    }

    /**
     * Extends bindings with concrete extents observed from producing the given results.
     * Unlike {@link #infer(List, List, ShapeBindings)}, this never solves for the unobserved
     * operands of a formula. Existing bindings and directly available operands must agree.
     */
    public static ShapeBindings inferResults(List<TensorDescriptor> symbolic, List<TensorDescriptor> actual,
                                             ShapeBindings fixedBindings) {
        return infer(symbolic, actual, fixedBindings, true);
    }

    /**
     * The supplied equations do not infer every required operand. No contradiction was found;
     * callers with additional input equations can try to bind the complete signature instead.
     */
    public static final class UnresolvedInputDimension extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;

        private UnresolvedInputDimension(String message) { super(message); }
    }

    private static ShapeBindings infer(List<TensorDescriptor> symbolic, List<TensorDescriptor> actual,
                                       ShapeBindings fixedBindings, boolean produced) {
        Objects.requireNonNull(fixedBindings, "fixedBindings");
        if (symbolic.size() != actual.size()) throw new IllegalArgumentException("Input count mismatch");
        var bindings = new HashMap<>(fixedBindings.dimensions());
        var equations = new HashMap<Dimension, Long>();
        for (int i = 0; i < symbolic.size(); i++) {
            var expected = symbolic.get(i);
            var concrete = actual.get(i);
            var declaredShape = expected.shape();
            var actualShape = concrete.shape();
            if (!expected.hasSameElementType(concrete)
                    || !actualShape.isRanked()
                    || declaredShape.isRanked() && declaredShape.rank() != actualShape.rank()) {
                throw new IllegalArgumentException("Input dtype/rank mismatch at " + i);
            }
            if (!declaredShape.isRanked()) {
                if (!actualShape.isFullyStatic()) throw new IllegalArgumentException("Actual inputs must have concrete shapes");
                continue;
            }
            for (int axis = 0; axis < declaredShape.rank(); axis++) {
                Dimension dimension = declaredShape.dimension(axis);
                Dimension size = actualShape.dimension(axis);
                if (!(size instanceof StaticDimension extent)) {
                    throw new IllegalArgumentException("Actual inputs must have concrete shapes");
                }
                Long previous = equations.putIfAbsent(dimension, extent.size());
                if (previous != null && previous != extent.size()) {
                    throw new IllegalArgumentException("Inconsistent input dimension: " + dimension);
                }
                if (isUnknown(dimension)) bind(bindings, dimension, extent.size());
            }
        }
        var resolver = new Resolver(bindings);
        if (produced) {
            for (var equation : equations.entrySet()) {
                var dimension = equation.getKey();
                long extent = equation.getValue();
                var value = resolver.find(dimension, false);
                if (value.isEmpty()) bind(bindings, dimension, extent);
                else if (value.getAsLong() != extent)
                    throw new IllegalArgumentException("Result dimension mismatch: " + dimension);
            }
            return new ShapeBindings(bindings);
        }
        boolean progress;
        do {
            progress = false;
            var intervals = new HashMap<Dimension, long[]>();
            for (var equation : equations.entrySet()) {
                var missing = new HashSet<Dimension>();
                if (unknowns(equation.getKey(), bindings, missing) != Inverse.SEARCHABLE || missing.size() != 1)
                    continue;
                Dimension unknown = missing.iterator().next();
                long minimum = 0, maximum = Long.MAX_VALUE;
                if (unknown instanceof ExpressionDimension expression
                        && expression.expression() instanceof DimensionExpression.Unknown constraint) {
                    minimum = constraint.minimum();
                    if (constraint.maximum().isPresent()) {
                        var upper = resolver.find(constraint.maximum().orElseThrow(), false);
                        if (upper.isPresent()) maximum = upper.getAsLong();
                    }
                }
                Dimension formula = equation.getKey();
                BigInteger cap = comparisonCap(formula, BigInteger.valueOf(Long.MAX_VALUE).add(BigInteger.ONE));
                if (minimum > maximum || !nonnegative(formula, resolver, unknown, maximum, cap)) {
                    throw new IllegalArgumentException("No valid dimension domain: " + formula);
                }
                long lo = minimum, hi = maximum;
                while (lo < hi) {
                    long mid = lo + ((hi - lo) >>> 1);
                    if (nonnegative(formula, resolver, unknown, mid, cap)) hi = mid; else lo = mid + 1;
                }
                hi = maximum;
                BigInteger target = BigInteger.valueOf(equation.getValue());
                while (lo < hi) {
                    long mid = lo + ((hi - lo) >>> 1);
                    if (evaluateInput(formula, resolver, unknown, mid, cap).compareTo(target) < 0) lo = mid + 1;
                    else hi = mid;
                }
                if (!evaluateInput(formula, resolver, unknown, lo, cap).equals(target)) {
                    throw new IllegalArgumentException("No integral solution for input dimension: " + formula);
                }
                long first = lo;
                hi = maximum;
                while (lo < hi) {
                    long distance = hi - lo;
                    long mid = lo + (distance >>> 1) + (distance & 1);
                    if (evaluateInput(formula, resolver, unknown, mid, cap).compareTo(target) <= 0) lo = mid;
                    else hi = mid - 1;
                }
                long[] interval = intervals.get(unknown);
                if (interval == null) intervals.put(unknown, new long[]{first, lo});
                else {
                    interval[0] = Math.max(interval[0], first);
                    interval[1] = Math.min(interval[1], lo);
                    if (interval[0] > interval[1]) throw new IllegalArgumentException("Inconsistent input expressions for " + unknown);
                }
            }
            for (var interval : intervals.entrySet()) {
                if (interval.getValue()[0] == interval.getValue()[1]) {
                    bind(bindings, interval.getKey(), interval.getValue()[0]);
                    progress = true;
                }
            }
            if (progress) resolver.resolved.clear();
        } while (progress);
        String unresolved = null;
        for (var equation : equations.entrySet()) {
            var missing = new HashSet<Dimension>();
            var inverse = unknowns(equation.getKey(), bindings, missing);
            if (inverse == Inverse.UNSUPPORTED || !missing.isEmpty()) {
                if (unresolved == null) {
                    String reason = inverse == Inverse.UNSUPPORTED ? "Cannot infer operands of derived input dimension: "
                            : "Underdetermined input dimension: ";
                    unresolved = reason + equation.getKey();
                }
                continue;
            }
            try {
                if (resolver.resolve(equation.getKey()) != equation.getValue()) {
                    throw new IllegalArgumentException("Input dimension mismatch: " + equation.getKey());
                }
            } catch (UnresolvedInputDimension missingBound) {
                if (unresolved == null) unresolved = missingBound.getMessage();
            }
        }
        if (unresolved != null) throw new UnresolvedInputDimension(unresolved);
        return new ShapeBindings(bindings);
    }

    private static boolean isUnknown(Dimension dimension) {
        return dimension instanceof DynamicDimension || dimension instanceof ExpressionDimension expression
                && expression.expression() instanceof DimensionExpression.Unknown;
    }

    private static void bind(Map<Dimension, Long> bindings, Dimension dimension, long value) {
        Long previous = bindings.putIfAbsent(dimension, value);
        if (previous != null && previous != value) throw new IllegalArgumentException("Conflicting binding: " + dimension);
    }

    private enum Inverse {
        BOUND, SEARCHABLE, UNSUPPORTED;

        Inverse combine(Inverse other) {
            return ordinal() >= other.ordinal() ? this : other;
        }
    }

    /** Collects unbound leaves and reports whether all of them are in searchable subexpressions. */
    private static Inverse unknowns(Dimension dimension, Map<Dimension, Long> bindings, Set<Dimension> result) {
        if (bindings.containsKey(dimension) || dimension instanceof StaticDimension) return Inverse.BOUND;
        if (isUnknown(dimension)) { result.add(dimension); return Inverse.SEARCHABLE; }
        return switch (((ExpressionDimension) dimension).expression()) {
            case DimensionExpression.LinearCombination sum -> unknowns(sum.coefficients().keySet(), bindings, result);
            case DimensionExpression.Product product -> unknowns(product.factors().keySet(), bindings, result);
            case DimensionExpression.FloorDivision division -> unknowns(division.dividend(), bindings, result);
            case DimensionExpression.CeilingDivision division -> unknowns(division.dividend(), bindings, result);
            case DimensionExpression.ClampedShift shift -> unknowns(shift.input(), bindings, result);
            case DimensionExpression.Broadcast broadcast -> derivedOperands(broadcast.left(), broadcast.right(), bindings, result);
            case DimensionExpression.ExactQuotient division -> derivedOperands(division.dividend(), division.divisor(), bindings, result);
            case DimensionExpression.EqualityCheck check -> derivedOperands(check.left(), check.right(), bindings, result);
            case DimensionExpression.RangeLength range -> derivedOperands(range.start(), range.limit(), bindings, result);
            case DimensionExpression.Unknown ignored -> throw new AssertionError();
        };
    }

    private static Inverse derivedOperands(Dimension left, Dimension right, Map<Dimension, Long> bindings,
                                           Set<Dimension> result) {
        return unknowns(left, bindings, result).combine(unknowns(right, bindings, result)) == Inverse.BOUND
                ? Inverse.BOUND : Inverse.UNSUPPORTED;
    }

    private static Inverse unknowns(Set<Dimension> children, Map<Dimension, Long> bindings, Set<Dimension> result) {
        var resultKind = Inverse.BOUND;
        for (Dimension child : children) resultKind = resultKind.combine(unknowns(child, bindings, result));
        return resultKind;
    }

    /** A searchable domain is upward-closed: all exact dimension subexpressions must be nonnegative. */
    private static boolean nonnegative(Dimension dimension, Resolver resolver,
                                       Dimension unknown, long value, BigInteger cap) {
        if (resolver.bindings.containsKey(dimension) || dimension instanceof StaticDimension || dimension.equals(unknown)) return true;
        var expression = ((ExpressionDimension) dimension).expression();
        boolean children = switch (expression) {
            case DimensionExpression.LinearCombination sum -> sum.coefficients().keySet().stream()
                    .allMatch(child -> nonnegative(child, resolver, unknown, value, cap));
            case DimensionExpression.Product product -> product.factors().keySet().stream()
                    .allMatch(child -> nonnegative(child, resolver, unknown, value, cap));
            case DimensionExpression.FloorDivision division -> nonnegative(division.dividend(), resolver, unknown, value, cap);
            case DimensionExpression.CeilingDivision division -> nonnegative(division.dividend(), resolver, unknown, value, cap);
            case DimensionExpression.ClampedShift shift -> nonnegative(shift.input(), resolver, unknown, value, cap);
            // Only searched as constants; the resolver checks their operands.
            case DimensionExpression.Broadcast _, DimensionExpression.ExactQuotient _,
                    DimensionExpression.EqualityCheck _, DimensionExpression.RangeLength _ -> true;
            case DimensionExpression.Unknown ignored -> true;
        };
        return children && evaluateInput(dimension, resolver, unknown, value, cap).signum() >= 0;
    }

    private static BigInteger comparisonCap(Dimension dimension, BigInteger needed) {
        if (!(dimension instanceof ExpressionDimension expression)) return needed;
        return switch (expression.expression()) {
            case DimensionExpression.LinearCombination sum -> {
                BigInteger childNeed = needed.add(BigInteger.valueOf(sum.offset()).abs());
                BigInteger cap = childNeed;
                for (Dimension child : sum.coefficients().keySet()) cap = cap.max(comparisonCap(child, childNeed));
                yield cap;
            }
            case DimensionExpression.Product product -> {
                BigInteger cap = needed;
                for (Dimension child : product.factors().keySet()) cap = cap.max(comparisonCap(child, needed));
                yield cap;
            }
            case DimensionExpression.FloorDivision division -> comparisonCap(division.dividend(),
                    needed.add(BigInteger.ONE).multiply(BigInteger.valueOf(division.divisor())));
            case DimensionExpression.CeilingDivision division -> comparisonCap(division.dividend(),
                    needed.add(BigInteger.ONE).multiply(BigInteger.valueOf(division.divisor())));
            case DimensionExpression.ClampedShift shift -> comparisonCap(shift.input(),
                    needed.subtract(BigInteger.valueOf(shift.offset())));
            case DimensionExpression.Broadcast _, DimensionExpression.ExactQuotient _, DimensionExpression.EqualityCheck _,
                    DimensionExpression.RangeLength _, DimensionExpression.Unknown _ -> needed;
        };
    }

    private static BigInteger evaluateInput(Dimension dimension, Resolver resolver,
                                           Dimension unknown, long value, BigInteger cap) {
        if (dimension.equals(unknown)) return BigInteger.valueOf(value);
        Long bound = resolver.bindings.get(dimension);
        if (bound != null) return BigInteger.valueOf(bound);
        if (dimension instanceof StaticDimension fixed) return BigInteger.valueOf(fixed.size());
        return switch (((ExpressionDimension) dimension).expression()) {
            case DimensionExpression.LinearCombination sum -> {
                BigInteger total = BigInteger.valueOf(sum.offset());
                for (var term : sum.coefficients().entrySet()) total = total.add(evaluateInput(
                        term.getKey(), resolver, unknown, value, cap).multiply(BigInteger.valueOf(term.getValue())));
                yield total;
            }
            case DimensionExpression.Product product -> {
                BigInteger total = BigInteger.valueOf(product.coefficient());
                for (var factor : product.factors().entrySet()) {
                    BigInteger base = evaluateInput(factor.getKey(), resolver, unknown, value, cap);
                    long exponent = factor.getValue();
                    while (exponent > 0) {
                        if ((exponent & 1) != 0) total = total.multiply(base).min(cap);
                        exponent >>>= 1;
                        if (exponent != 0) base = base.multiply(base).min(cap);
                    }
                }
                yield total;
            }
            case DimensionExpression.FloorDivision division -> evaluateInput(division.dividend(), resolver, unknown, value, cap)
                    .divide(BigInteger.valueOf(division.divisor()));
            case DimensionExpression.CeilingDivision division -> evaluateInput(division.dividend(), resolver, unknown, value, cap)
                    .add(BigInteger.valueOf(division.divisor() - 1)).divide(BigInteger.valueOf(division.divisor()));
            case DimensionExpression.ClampedShift shift -> evaluateInput(shift.input(), resolver, unknown, value, cap)
                    .add(BigInteger.valueOf(shift.offset())).max(BigInteger.ZERO);
            case DimensionExpression.Broadcast _, DimensionExpression.ExactQuotient _,
                    DimensionExpression.EqualityCheck _, DimensionExpression.RangeLength _ ->
                    BigInteger.valueOf(resolver.resolve(dimension));
            case DimensionExpression.Unknown ignored -> throw new UnresolvedInputDimension("Unbound input dimension");
        };
    }

    /** Per-specialization memoization, never retained by the public immutable bindings. */
    static final class Resolver {
        private final Map<Dimension, Long> bindings;
        private final Map<Dimension, Long> resolved = new HashMap<>();

        Resolver(Map<Dimension, Long> bindings) {
            this.bindings = bindings;
        }

        long resolve(Dimension dimension) {
            return find(dimension, true).orElseThrow(
                    () -> new UnresolvedInputDimension("Unbound dimension: " + dimension));
        }

        OptionalLong find(Dimension dimension, boolean requireBounds) {
            return find(dimension, requireBounds, false);
        }

        private OptionalLong find(Dimension dimension, boolean requireBounds, boolean signed) {
            // Constructor validation may leave upper bounds unresolved; do not cache that pass.
            Long cached = requireBounds ? resolved.get(dimension) : null;
            if (cached != null) return OptionalLong.of(cached);
            Long explicit = bindings.get(dimension);
            OptionalLong derived = switch (dimension) {
                case StaticDimension fixed -> OptionalLong.of(fixed.size());
                case DynamicDimension ignored -> OptionalLong.empty();
                case ExpressionDimension expression -> evaluate(expression.expression(), explicit, requireBounds);
            };
            if (derived.isPresent() && explicit != null && derived.getAsLong() != explicit) {
                throw new IllegalArgumentException("Contradictory binding for " + dimension
                        + ": bound " + explicit + ", derived " + derived.getAsLong());
            }
            if (derived.isEmpty() && explicit != null && dimension instanceof ExpressionDimension expression) {
                validatePartial(expression.expression(), explicit, requireBounds);
            }
            OptionalLong result = derived.isPresent() ? derived
                    : explicit == null ? OptionalLong.empty() : OptionalLong.of(explicit);
            if (result.isPresent()) {
                if (result.getAsLong() < 0) {
                    if (signed) return result; // Never cache negative bounds as ordinary extents.
                    throw new IllegalArgumentException("Negative resolved dimension " + dimension + ": " + result.getAsLong());
                }
                if (requireBounds) resolved.put(dimension, result.getAsLong());
            }
            return result;
        }

        private OptionalLong evaluate(DimensionExpression expression, Long explicit, boolean requireBounds) {
            return switch (expression) {
                case DimensionExpression.LinearCombination sum -> linear(sum, requireBounds);
                case DimensionExpression.Product product -> product(product, requireBounds);
                case DimensionExpression.FloorDivision division -> {
                    OptionalLong value = find(division.dividend(), requireBounds);
                    yield value.isEmpty() ? value : OptionalLong.of(value.getAsLong() / division.divisor());
                }
                case DimensionExpression.CeilingDivision division -> {
                    OptionalLong value = find(division.dividend(), requireBounds);
                    if (value.isEmpty()) yield value;
                    long n = value.getAsLong(), d = division.divisor();
                    yield OptionalLong.of(n / d + (n % d == 0 ? 0 : 1));
                }
                case DimensionExpression.ClampedShift shift -> {
                    OptionalLong value = find(shift.input(), requireBounds);
                    yield value.isEmpty() ? value : OptionalLong.of(clampShift(value.getAsLong(), shift.offset()));
                }
                case DimensionExpression.Broadcast broadcast -> {
                    OptionalLong left = find(broadcast.left(), requireBounds);
                    OptionalLong right = find(broadcast.right(), requireBounds);
                    if (left.isEmpty() || right.isEmpty()) yield OptionalLong.empty();
                    long lhs = left.getAsLong(), rhs = right.getAsLong();
                    if (lhs == 1) yield right;
                    if (rhs == 1 || lhs == rhs) yield left;
                    throw new IllegalArgumentException("Cannot broadcast resolved dimensions " + lhs + " and " + rhs
                            + " in " + broadcast);
                }
                case DimensionExpression.ExactQuotient division -> {
                    OptionalLong dividend = find(division.dividend(), requireBounds);
                    OptionalLong divisor = find(division.divisor(), requireBounds);
                    if (dividend.isEmpty() || divisor.isEmpty()) yield OptionalLong.empty();
                    long n = dividend.getAsLong(), d = divisor.getAsLong();
                    if (d == 0) throw new IllegalArgumentException("Divisor must be positive in " + division);
                    if (n % d != 0) throw new IllegalArgumentException("Nonintegral dimension quotient: " + n + " / " + d
                            + " in " + division);
                    yield OptionalLong.of(n / d);
                }
                case DimensionExpression.EqualityCheck check -> {
                    OptionalLong left = find(check.left(), requireBounds);
                    OptionalLong right = find(check.right(), requireBounds);
                    if (left.isEmpty() || right.isEmpty()) yield OptionalLong.empty();
                    long lhs = left.getAsLong(), rhs = right.getAsLong();
                    if (lhs != rhs) throw new IllegalArgumentException("Dimension equality check failed: " + lhs + " != " + rhs
                            + " in " + check);
                    yield OptionalLong.of(0);
                }
                case DimensionExpression.RangeLength range -> {
                    // A linear combination may be signed at the endpoint root only.
                    OptionalLong start = find(range.start(), requireBounds, true);
                    OptionalLong limit = find(range.limit(), requireBounds, true);
                    if (start.isEmpty() || limit.isEmpty()) yield OptionalLong.empty();
                    long first = Math.addExact(start.getAsLong(), range.startOffset());
                    long end = Math.addExact(limit.getAsLong(), range.limitOffset());
                    yield OptionalLong.of(rangeLength(first, end, range.step()));
                }
                case DimensionExpression.Unknown unknown -> {
                    OptionalLong maximum = unknown.maximum().isEmpty() ? OptionalLong.empty()
                            : find(unknown.maximum().orElseThrow(), requireBounds);
                    if (maximum.isPresent() && maximum.getAsLong() < unknown.minimum()) {
                        throw new IllegalArgumentException("Contradictory dimension bounds: " + unknown);
                    }
                    if (explicit != null && (explicit < unknown.minimum()
                            || maximum.isPresent() && explicit > maximum.getAsLong())) {
                        throw new IllegalArgumentException("Binding " + explicit + " violates " + unknown);
                    }
                    if (requireBounds && unknown.maximum().isPresent() && maximum.isEmpty()) {
                        throw new UnresolvedInputDimension("Unbound upper bound: " + unknown.maximum().orElseThrow());
                    }
                    // Equal bounds constrain an identity-based unknown; they do not bind it.
                    yield OptionalLong.empty();
                }
            };
        }

        private void validatePartial(DimensionExpression expression, long explicit, boolean requireBounds) {
            boolean valid = switch (expression) {
                case DimensionExpression.LinearCombination sum -> {
                    BigInteger known = BigInteger.valueOf(sum.offset());
                    BigInteger minimum = known;
                    BigInteger maximum = known;
                    long divisor = 0;
                    for (var term : sum.coefficients().entrySet()) {
                        OptionalLong value = find(term.getKey(), requireBounds);
                        BigInteger coefficient = BigInteger.valueOf(term.getValue());
                        if (value.isPresent()) {
                            BigInteger contribution = coefficient.multiply(BigInteger.valueOf(value.getAsLong()));
                            known = known.add(contribution);
                            minimum = minimum.add(contribution);
                            maximum = maximum.add(contribution);
                        } else {
                            minimum = minimum.add(coefficient.multiply(BigInteger.valueOf(minimum(term.getKey()))));
                            maximum = maximum.add(coefficient.multiply(
                                    BigInteger.valueOf(maximum(term.getKey(), requireBounds))));
                            divisor = gcd(divisor, term.getValue());
                        }
                    }
                    BigInteger bound = BigInteger.valueOf(explicit);
                    yield bound.compareTo(minimum) >= 0 && bound.compareTo(maximum) <= 0
                            && (divisor == 0 || bound.subtract(known).remainder(BigInteger.valueOf(divisor)).signum() == 0);
                }
                case DimensionExpression.Product product -> {
                    long remaining = explicit;
                    boolean possibleZero = false, divisible = true;
                    long missingExponent = 0;
                    long minimumAllowance = explicit / product.coefficient();
                    long maximumProduct = Math.min(product.coefficient(), explicit);
                    if (remaining != 0) {
                        divisible = remaining % product.coefficient() == 0;
                        remaining /= product.coefficient();
                    }
                    for (var factor : product.factors().entrySet()) {
                        OptionalLong value = find(factor.getKey(), requireBounds);
                        if (value.isEmpty()) missingExponent = gcd(missingExponent, factor.getValue());
                        if (explicit != 0) {
                            maximumProduct = cappedMultiply(maximumProduct,
                                    cappedPower(maximum(factor.getKey(), requireBounds), factor.getValue(), explicit), explicit);
                        }
                        long minimum = value.isPresent() ? value.getAsLong() : minimum(factor.getKey());
                        possibleZero |= minimum == 0;
                        if (explicit != 0 && minimum > 1) {
                            for (long exponent = factor.getValue(); exponent != 0; exponent--) {
                                minimumAllowance /= minimum;
                                if (minimumAllowance == 0) {
                                    divisible = false;
                                    break;
                                }
                            }
                        }
                        if (explicit == 0 || value.isEmpty() || value.getAsLong() == 1) continue;
                        long base = value.getAsLong();
                        if (base == 0) {
                            divisible = false;
                            continue;
                        }
                        for (long exponent = factor.getValue(); exponent != 0; exponent--) {
                            if (remaining == 0 || remaining % base != 0) {
                                divisible = false;
                                break;
                            }
                            remaining /= base;
                        }
                    }
                    yield explicit == 0 ? possibleZero
                            : divisible && maximumProduct >= explicit && isPerfectPower(remaining, missingExponent);
                }
                case DimensionExpression.FloorDivision division ->
                        explicit >= minimum(division.dividend()) / division.divisor()
                                && explicit <= maximum(division.dividend(), requireBounds) / division.divisor();
                case DimensionExpression.CeilingDivision division -> {
                    long low = minimum(division.dividend()), high = maximum(division.dividend(), requireBounds);
                    long divisor = division.divisor();
                    yield explicit >= low / divisor + (low % divisor == 0 ? 0 : 1)
                            && explicit <= high / divisor + (high % divisor == 0 ? 0 : 1);
                }
                case DimensionExpression.ClampedShift shift ->
                        explicit >= clampShift(minimum(shift.input()), shift.offset())
                                && explicit <= clampShift(maximum(shift.input(), requireBounds), shift.offset());
                case DimensionExpression.Broadcast broadcast -> {
                    Dimension left = broadcast.left(), right = broadcast.right();
                    boolean leftExtent = canEqual(left, explicit, requireBounds);
                    boolean rightExtent = canEqual(right, explicit, requireBounds);
                    yield leftExtent && rightExtent
                            || leftExtent && canEqual(right, 1, requireBounds)
                            || rightExtent && canEqual(left, 1, requireBounds);
                }
                case DimensionExpression.EqualityCheck ignored -> explicit == 0;
                case DimensionExpression.ExactQuotient _, DimensionExpression.RangeLength _ -> true;
                case DimensionExpression.Unknown ignored -> true; // Checked by evaluate.
            };
            if (!valid) throw new IllegalArgumentException("Binding " + explicit + " contradicts " + expression);
        }

        private boolean canEqual(Dimension dimension, long value, boolean requireBounds) {
            OptionalLong known = find(dimension, requireBounds);
            return known.isPresent() ? known.getAsLong() == value
                    : value >= minimum(dimension) && value <= unresolvedMaximum(dimension, requireBounds);
        }

        private long minimum(Dimension dimension) {
            Long explicit = bindings.get(dimension);
            if (explicit != null) return explicit;
            if (dimension instanceof StaticDimension fixed) return fixed.size();
            if (dimension instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.Unknown unknown) return unknown.minimum();
            if (dimension instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.ClampedShift shift) {
                return clampShift(minimum(shift.input()), shift.offset());
            }
            return 0;
        }

        private long maximum(Dimension dimension, boolean requireBounds) {
            OptionalLong known = find(dimension, requireBounds);
            return known.isPresent() ? known.getAsLong() : unresolvedMaximum(dimension, requireBounds);
        }

        private long unresolvedMaximum(Dimension dimension, boolean requireBounds) {
            if (dimension instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.Unknown unknown
                    && unknown.maximum().isPresent()) {
                OptionalLong bound = find(unknown.maximum().orElseThrow(), requireBounds);
                if (bound.isPresent()) return bound.getAsLong();
            }
            if (dimension instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.ClampedShift shift) {
                return clampShift(unresolvedMaximum(shift.input(), requireBounds), shift.offset());
            }
            return Long.MAX_VALUE;
        }

        private static long clampShift(long extent, long offset) {
            return Math.max(0, extent + offset); // Nonnegative extent and negative offset cannot overflow.
        }

        private static long rangeLength(long start, long limit, long step) {
            long low = step > 0 ? start : limit, high = step > 0 ? limit : start;
            if (low >= high) return 0;
            // The positive distance and |Long.MIN_VALUE| may need all 64 unsigned bits.
            long quotient = Long.divideUnsigned(high - low - 1, Math.abs(step));
            if (quotient < 0 || quotient == Long.MAX_VALUE) throw new ArithmeticException("Range length exceeds Long.MAX_VALUE");
            return quotient + 1;
        }

        private static long gcd(long left, long right) {
            while (right != 0) {
                long remainder = left % right;
                left = right;
                right = remainder;
            }
            return left;
        }

        private static boolean isPerfectPower(long value, long exponent) {
            if (value <= 1 || exponent <= 1) return true;
            if (exponent >= Long.SIZE - 1) return false;
            long low = 1, high = value;
            while (low <= high) {
                long base = low + (high - low) / 2;
                long power = 1;
                boolean exceeds = false;
                for (long i = 0; i < exponent; i++) {
                    if (power > value / base) {
                        exceeds = true;
                        break;
                    }
                    power *= base;
                }
                if (!exceeds && power == value) return true;
                if (exceeds || power > value) high = base - 1;
                else low = base + 1;
            }
            return false;
        }

        private static long cappedPower(long base, long exponent, long cap) {
            long result = 1;
            while (exponent != 0) {
                if ((exponent & 1) != 0) result = cappedMultiply(result, base, cap);
                exponent >>>= 1;
                if (exponent != 0) base = cappedMultiply(base, base, cap);
            }
            return result;
        }

        private static long cappedMultiply(long left, long right, long cap) {
            if (left == 0 || right == 0) return 0;
            return left > cap / right ? cap : Math.min(left * right, cap);
        }

        private OptionalLong linear(DimensionExpression.LinearCombination sum, boolean requireBounds) {
            long total = sum.offset();
            boolean missing = false;
            BigInteger wide = null;
            for (var term : sum.coefficients().entrySet()) {
                OptionalLong value = find(term.getKey(), requireBounds);
                if (value.isEmpty()) {
                    missing = true;
                    continue;
                }
                if (wide == null) {
                    try {
                        total = Math.addExact(total, Math.multiplyExact(value.getAsLong(), term.getValue()));
                        continue;
                    } catch (ArithmeticException overflow) {
                        wide = BigInteger.valueOf(total);
                    }
                }
                wide = wide.add(BigInteger.valueOf(value.getAsLong()).multiply(BigInteger.valueOf(term.getValue())));
            }
            if (missing) return OptionalLong.empty();
            return OptionalLong.of(wide == null ? total : wide.longValueExact());
        }

        private OptionalLong product(DimensionExpression.Product product, boolean requireBounds) {
            // Resolve all factors before multiplying: a later zero annihilates even an overflowing
            // prefix or an unbound factor. Still visit bound factors to validate their constraints.
            boolean zero = false, missing = false;
            for (Dimension factor : product.factors().keySet()) {
                OptionalLong value = find(factor, requireBounds);
                zero |= value.isPresent() && value.getAsLong() == 0;
                missing |= value.isEmpty();
            }
            if (zero) return OptionalLong.of(0);
            if (missing) return OptionalLong.empty();
            long total = product.coefficient();
            for (var factor : product.factors().entrySet()) {
                long base = find(factor.getKey(), requireBounds).orElseThrow();
                long exponent = factor.getValue();
                while (exponent != 0) {
                    if ((exponent & 1) != 0) total = Math.multiplyExact(total, base);
                    exponent >>>= 1;
                    if (exponent != 0) base = Math.multiplyExact(base, base);
                }
            }
            return OptionalLong.of(total);
        }
    }
}
