package io.github.pho001.synaptik.tensor.shape;

import java.util.Objects;

/**
 * Computes backend-independent result shapes for right-aligned broadcasting.
 *
 * <p>This utility performs deterministic local shape algebra only. It retains deferred
 * compatibility as exact dimension expressions, but does not bind symbols, calculate strides,
 * or infer shapes across a graph.</p>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBroadcast"}
 *
 */
public final class ShapeBroadcast {
    private static final StaticDimension SINGLETON = new StaticDimension(1);

    /** Prevents instantiation of this stateless broadcasting utility. */
    private ShapeBroadcast() {
    }

    /**
     * Computes the immutable shape produced by right-aligned broadcasting of two input shapes.
     *
     * <p>Equal dimensions remain unchanged and a static singleton expands to the opposing
     * dimension. Structurally equal exact expressions are equal dimensions; constrained unknowns
     * are equal only when the same unknown object is reused. Incompatible static sizes are
     * rejected immediately; other pairs retain an expression requiring equal sizes or an
     * extent of one on at least one side at specialization.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBroadcast"}
     *
     * @param left non-null left input shape
     * @param right non-null right input shape
     * @return non-null immutable broadcast result with rank equal to the larger input rank, or
     *     an unranked shape if either input is unranked
     * @throws NullPointerException if either input is {@code null}
     * @throws IllegalArgumentException if any aligned dimension pair is statically incompatible
     */
    public static Shape broadcast(Shape left, Shape right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        if (!left.isRanked() || !right.isRanked()) return Shape.unranked();

        int resultRank = Math.max(left.rank(), right.rank());
        int leftOffset = resultRank - left.rank();
        int rightOffset = resultRank - right.rank();
        Dimension[] result = new Dimension[resultRank];

        for (int axis = 0; axis < resultRank; axis++) {
            Dimension leftDimension = axis < leftOffset
                    ? SINGLETON
                    : left.dimensions().get(axis - leftOffset);
            Dimension rightDimension = axis < rightOffset
                    ? SINGLETON
                    : right.dimensions().get(axis - rightOffset);
            try {
                result[axis] = DimensionExpressions.broadcast(leftDimension, rightDimension);
            } catch (IllegalArgumentException incompatible) {
                throw new IllegalArgumentException(incompatible.getMessage() + " at result axis "
                        + axis + " for " + left + " and " + right, incompatible);
            }
        }
        return Shape.ofDimensions(result);
    }
}
