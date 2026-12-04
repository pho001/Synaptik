package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;

/** Scoped equality classes for dimensions. The caller supplies already established equalities;
 * this table does not turn an annotation or wildcard into a proof or check a runtime value. */
public final class ExtentEquivalence {
    private final Map<Dimension, Dimension> parents = new HashMap<>();

    /** Starts with no established equalities. */
    public ExtentEquivalence() {}

    /** Returns the representative, preferring a concrete extent and then a named symbol. */
    public Dimension root(Dimension dimension) {
        Objects.requireNonNull(dimension, "dimension");
        var root = dimension;
        for (Dimension parent; (parent = parents.get(root)) != null;) root = parent;
        while (!dimension.equals(root)) dimension = parents.put(dimension, root);
        return root;
    }

    /** Records an equality. Rejects conflicting concrete representative sizes. */
    public void join(Dimension left, Dimension right) {
        var a = root(left);
        var b = root(right);
        if (a.equals(b)) return;
        if (a instanceof StaticDimension && b instanceof StaticDimension)
            throw new IllegalArgumentException("Conflicting dimensions: " + a + " and " + b);
        if (priority(a) >= priority(b)) parents.put(b, a);
        else parents.put(a, b);
    }

    /** Tests whether an extent can be computed from available descriptor bindings without reading staged values. */
    public static boolean descriptorDerivable(Dimension extent, Predicate<Dimension> available, Set<Dimension> staged) {
        if (extent instanceof StaticDimension) return true;
        if (staged.contains(extent)) return false;
        if (available.test(extent)) return true;
        if (!(extent instanceof ExpressionDimension expression)) return false;
        return switch (expression.expression()) {
            case DimensionExpression.LinearCombination sum -> sum.coefficients().keySet().stream()
                    .allMatch(axis -> descriptorDerivable(axis, available, staged));
            case DimensionExpression.Product product -> product.factors().keySet().stream()
                    .allMatch(axis -> descriptorDerivable(axis, available, staged));
            case DimensionExpression.FloorDivision d -> descriptorDerivable(d.dividend(), available, staged);
            case DimensionExpression.CeilingDivision d -> descriptorDerivable(d.dividend(), available, staged);
            case DimensionExpression.ClampedShift d -> descriptorDerivable(d.input(), available, staged);
            case DimensionExpression.Broadcast d -> descriptorDerivable(d.left(), available, staged)
                    && descriptorDerivable(d.right(), available, staged);
            case DimensionExpression.ExactQuotient d -> descriptorDerivable(d.dividend(), available, staged)
                    && descriptorDerivable(d.divisor(), available, staged);
            case DimensionExpression.RangeLength d -> descriptorDerivable(d.start(), available, staged)
                    && descriptorDerivable(d.limit(), available, staged);
            case DimensionExpression.EqualityCheck d -> descriptorDerivable(d.left(), available, staged)
                    && descriptorDerivable(d.right(), available, staged);
            case DimensionExpression.Unknown ignored -> false;
        };
    }

    private static int priority(Dimension dimension) {
        if (dimension instanceof StaticDimension) return 2;
        return dimension instanceof DynamicDimension ? 1 : 0;
    }
}
