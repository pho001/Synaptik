package io.github.pho001.synaptik.tensor.shape;

import java.util.ArrayList;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Logical reshape, expansion and sum-to-shape rules from the original Model, without layouts.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
 */
public final class ShapeTransforms {
    private ShapeTransforms() {
    }

    /**
     * Normalizes an insertion axis in the inclusive range [-rank-1, rank].
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param axis requested insertion position
     * @return non-negative insertion position
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if axis is outside the insertion range
     */
    public static int normalizeInsertionAxis(Shape input, int axis) {
        Objects.requireNonNull(input, "input");
        long normalized = axis < 0 ? axis + (long) input.rank() + 1 : axis;
        if (normalized < 0 || normalized > input.rank()) {
            throw new IndexOutOfBoundsException("Axis " + axis + " is outside insertion range for shape rank " + input.rank());
        }
        return (int) normalized;
    }

    /**
     * Inserts a singleton without calculating an element count.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param axis insertion position, with negative positions allowed
     * @return a shape retaining all original Dimension references
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if the insertion position is invalid
     */
    public static Shape expandDims(Shape input, int axis) {
        Objects.requireNonNull(input, "input");
        if (!input.isRanked()) return input;
        int normalized = normalizeInsertionAxis(input, axis);
        var dimensions = new ArrayList<>(input.dimensions());
        dimensions.add(normalized, new StaticDimension(1));
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    /**
     * Removes an axis only when its dimension is statically known to be one.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param axis selected axis, with negative positions allowed
     * @return a shape retaining the unselected Dimension references
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if axis is invalid
     * @throws IllegalArgumentException if the selected dimension is not a static singleton
     */
    public static Shape squeeze(Shape input, int axis) {
        Objects.requireNonNull(input, "input");
        if (!input.isRanked()) return input;
        int normalized = input.normalizeAxis(axis);
        if (!(input.dimension(normalized) instanceof StaticDimension(var size)) || size != 1) {
            throw new IllegalArgumentException("cannot squeeze axis " + normalized + " of "
                    + input + ": dimension must be statically known as 1");
        }
        var dimensions = new ArrayList<>(input.dimensions());
        dimensions.remove(normalized);
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    /**
     * Resolves the raw reshape notation before normal operation inference checks compatibility.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape, used to infer an optional -1 dimension
     * @param requested non-null numeric sizes with at most one -1; never retained or mutated
     * @return immutable target without sentinels; ordinary reshape compatibility is checked separately
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException for invalid sizes, ambiguous zero products or unprovable inference
     * @throws ArithmeticException if the static counts needed for inference overflow
     */
    public static Shape resolveReshape(Shape input, long... requested) {
        return resolveReshape(input, true, requested);
    }

    /** Resolves concrete reshape sizes, optionally treating zero as the matching source extent. */
    public static Shape resolveReshape(Shape input, boolean allowZero, long... requested) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(requested, "requestedShape");
        long[] normalized = requested;
        int inferredAxis = -1;
        boolean hasZero = false;
        for (int axis = 0; axis < requested.length; axis++) {
            long size = requested[axis];
            if (size == 0 && !allowZero) {
                if (!input.isRanked() || axis >= input.rank())
                    throw new IllegalArgumentException("Reshape zero must name an existing source axis: " + axis);
                size = input.dimension(axis).staticSize().orElseThrow(() ->
                        new IllegalArgumentException("Reshape zero requires a known source extent"));
                if (size != 0) {
                    if (normalized == requested) normalized = requested.clone();
                    normalized[axis] = size;
                }
            }
            if (size == -1) {
                if (inferredAxis >= 0) {
                    throw new IllegalArgumentException("requestedShape must contain at most one -1");
                }
                inferredAxis = axis;
            } else if (size < -1) {
                throw new IllegalArgumentException("requestedShape[" + axis + "] must be non-negative or -1: " + size);
            } else if (size == 0) {
                hasZero = true;
            }
        }
        if (inferredAxis < 0) {
            return Shape.of(normalized);
        }
        OptionalLong count = input.knownElementCount();
        if (count.isEmpty()) {
            throw new IllegalArgumentException("cannot infer -1 from dynamic input shape " + input);
        }
        if (hasZero) {
            throw new IllegalArgumentException("cannot infer -1 when known requested dimensions have product zero");
        }
        long product = 1;
        for (int axis = 0; axis < requested.length; axis++) {
            if (axis != inferredAxis) {
                product = Math.multiplyExact(product, normalized[axis]);
            }
        }
        if (count.getAsLong() % product != 0) {
            throw new IllegalArgumentException("cannot infer reshape dimension: input element count "
                    + count.getAsLong() + " is not divisible by known requested product " + product);
        }
        if (normalized == requested) normalized = requested.clone();
        normalized[inferredAxis] = count.getAsLong() / product;
        return Shape.of(normalized);
    }

    /**
     * Checks known element counts and defers equality if either shape is symbolic.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param target non-null requested output shape
     * @return the exact target reference
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException if both counts are known and unequal
     * @throws ArithmeticException if a fully static element count overflows
     */
    public static Shape reshape(Shape input, Shape target) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(target, "targetShape");
        if (!target.isRanked()) throw new IllegalArgumentException("Reshape requires a ranked target");
        OptionalLong sourceCount = input.knownElementCount();
        OptionalLong targetCount = target.knownElementCount();
        if (sourceCount.isPresent() && targetCount.isPresent()
                && sourceCount.getAsLong() != targetCount.getAsLong()) {
            throw new IllegalArgumentException("reshape element count mismatch: input="
                    + sourceCount.getAsLong() + ", target=" + targetCount.getAsLong());
        }
        return target;
    }

    /**
     * Checks a directional right-aligned expansion, deferring unresolved aligned dimensions.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param target non-null target with at least the input rank
     * @return the exact target reference
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException if rank decreases or a known non-singleton dimension changes
     */
    public static Shape expand(Shape input, Shape target) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(target, "targetShape");
        if (!target.isRanked()) throw new IllegalArgumentException("Expand requires a ranked target");
        if (!input.isRanked()) return target;
        if (target.rank() < input.rank()) {
            throw new IllegalArgumentException("expand target rank " + target.rank()
                    + " must be at least input rank " + input.rank());
        }
        int offset = target.rank() - input.rank();
        for (int axis = 0; axis < input.rank(); axis++) {
            Dimension source = input.dimension(axis);
            Dimension destination = target.dimension(offset + axis);
            if (source instanceof StaticDimension(var size)
                    && destination instanceof StaticDimension(var targetSize)
                    && size != targetSize && size != 1) {
                throw new IllegalArgumentException("cannot expand input shape " + input
                        + " to target shape " + target + " at target axis " + (offset + axis));
            }
        }
        return target;
    }

    /**
     * Checks reduction of leading axes and aligned axes whose target dimension is one.
     * Symbolic aligned compatibility is deferred as in the original sumToShape helper.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShapeTransforms"}
     *
     * @param input non-null input shape
     * @param target non-null target with no more axes than the input
     * @return the exact target reference
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException if rank grows or aligned static dimensions are incompatible
     */
    public static Shape sumToShape(Shape input, Shape target) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(target, "targetShape");
        if (!target.isRanked()) throw new IllegalArgumentException("SumToShape requires a ranked target");
        if (!input.isRanked()) return target;
        if (target.rank() > input.rank()) {
            throw new IllegalArgumentException("sumToShape target rank must not exceed input rank: input="
                    + input.rank() + ", target=" + target.rank());
        }
        int offset = input.rank() - target.rank();
        for (int axis = 0; axis < target.rank(); axis++) {
            Dimension source = input.dimension(offset + axis);
            Dimension destination = target.dimension(axis);
            if (source instanceof StaticDimension(var size)
                    && destination instanceof StaticDimension(var targetSize)
                    && size != targetSize && targetSize != 1) {
                throw new IllegalArgumentException("sumToShape incompatible dimension at target axis "
                        + axis + " (input axis " + (offset + axis) + "): input=" + source + ", target=" + destination);
            }
        }
        return target;
    }
}
