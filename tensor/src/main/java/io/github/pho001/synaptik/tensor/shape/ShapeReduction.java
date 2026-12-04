package io.github.pho001.synaptik.tensor.shape;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Axis normalization and reduction shapes migrated from the original Tensor reduction helpers.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeReduction"}
 */
public final class ShapeReduction {
    private ShapeReduction() {
    }

    /**
     * Normalizes positive and negative axes, preserving caller order and rejecting repetitions.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeReduction"}
     *
     * @param shape non-null input shape
     * @param axes non-null requested axes; an empty array selects no axes
     * @return immutable non-negative axes in request order
     * @throws NullPointerException if an argument is null
     * @throws IndexOutOfBoundsException if an axis is outside the input rank
     * @throws IllegalArgumentException if two requested axes select the same input axis
     */
    public static List<Integer> normalizeAxes(Shape shape, int... axes) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(axes, "axes");
        var normalized = new ArrayList<Integer>(axes.length);
        boolean[] seen = new boolean[shape.rank()];
        for (int index = 0; index < axes.length; index++) {
            int axis = shape.normalizeAxis(axes[index]);
            if (seen[axis]) {
                throw new IllegalArgumentException("axes contains duplicate axis " + axis + " at index " + index);
            }
            seen[axis] = true;
            normalized.add(axis);
        }
        return List.copyOf(normalized);
    }

    /**
     * Removes selected dimensions or replaces them with static ones, retaining other dimensions.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeReduction"}
     *
     * @param input non-null original shape
     * @param axes non-null unique axes with no null elements; normalized when the input is ranked
     * @param keepDimensions whether selected axes remain as singleton dimensions
     * @return immutable reduction shape, preserving exact unselected Dimension references, or
     *     an unranked shape when the input is unranked
     * @throws NullPointerException if an argument or axis is null
     * @throws IllegalArgumentException if axes repeat or an axis on a ranked input is negative
     * @throws IndexOutOfBoundsException if an axis exceeds the input rank
     */
    public static Shape reduce(Shape input, List<Integer> axes, boolean keepDimensions) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        if (!input.isRanked()) {
            var seen = new java.util.HashSet<Integer>();
            for (int axis : axes) {
                if (!seen.add(axis)) throw new IllegalArgumentException("Duplicate reduction axis: " + axis);
            }
            return input;
        }
        boolean[] selected = new boolean[input.rank()];
        for (int axis : axes) {
            if (axis < 0) {
                throw new IllegalArgumentException("Reduction axes must be normalized: " + axis);
            }
            Objects.checkIndex(axis, input.rank());
            if (selected[axis]) {
                throw new IllegalArgumentException("Duplicate reduction axis: " + axis);
            }
            selected[axis] = true;
        }
        Dimension[] dimensions = new Dimension[keepDimensions ? input.rank() : input.rank() - axes.size()];
        int output = 0;
        for (int axis = 0; axis < input.rank(); axis++) {
            if (!selected[axis]) {
                dimensions[output++] = input.dimension(axis);
            } else if (keepDimensions) {
                dimensions[output++] = new StaticDimension(1);
            }
        }
        return Shape.ofDimensions(dimensions);
    }

    /** Axes of a broadcast pullback, or empty if actual aligned extents must be compared. */
    public static Optional<List<Integer>> sumToShapeAxes(Shape input, Shape target) {
        ShapeTransforms.sumToShape(input, target);
        if (!input.isRanked()) return Optional.empty();
        int prefix = input.rank() - target.rank();
        var axes = new ArrayList<Integer>();
        for (int axis = 0; axis < input.rank(); axis++) {
            var source = input.dimension(axis);
            var destination = axis < prefix ? null : target.dimension(axis - prefix);
            if (source.equals(destination)) continue;
            if (destination != null && destination.staticSize().orElse(-1) != 1) return Optional.empty();
            if (source.staticSize().orElse(-1) != 1) axes.add(axis);
        }
        return Optional.of(List.copyOf(axes));
    }
}
