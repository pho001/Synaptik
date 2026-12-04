package io.github.pho001.synaptik.tensor.shape;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;
import java.util.StringJoiner;

/**
 * Immutable ordered dimensions describing the logical shape of a tensor value.
 *
 * <p>A ranked shape may combine static, named dynamic, and expression dimensions. An unranked
 * shape has no known axis count, and is distinct from the scalar shape. Rank zero is the
 * canonical scalar shape and has one logical element. Static dimensions may be zero, in which case
 * the fully static shape describes an empty tensor. Shape does not contain strides, storage, or
 * execution state.</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
 * @see ShapeBroadcast
 * @see ShapeTransforms
 * @see ShapeReduction
 */
public final class Shape {
    private static final Shape SCALAR = new Shape(List.of());
    private static final Shape UNRANKED = new Shape();

    private final List<Dimension> dimensions;

    /**
     * Creates a shape from an already validated dimension list.
     *
     * @param dimensions non-null immutable source whose elements are all non-null
     */
    private Shape(List<Dimension> dimensions) {
        this.dimensions = List.copyOf(dimensions);
    }

    private Shape() {
        this.dimensions = null;
    }

    /**
     * Returns the canonical rank-zero scalar shape.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return shared immutable scalar shape with rank zero and known element count one
     */
    public static Shape scalar() {
        return SCALAR;
    }

    /**
     * Returns the shared logical shape whose rank and extents are not known until execution.
     *
     * @return the immutable unranked shape, distinct from a scalar or any ranked shape
     */
    public static Shape unranked() {
        return UNRANKED;
    }

    /**
     * Reports whether the number of axes is known, independently of their extents.
     *
     * @return true for any ranked shape, including a scalar or a shape with dynamic dimensions
     */
    public boolean isRanked() {
        return dimensions != null;
    }

    /**
     * Creates a fully static shape from ordered numeric sizes.
     *
     * <p>The caller-owned array is read during construction and is never retained. An empty array
     * produces the canonical scalar shape.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @param sizes non-null ordered axis extents; each value must be non-negative
     * @return immutable shape containing corresponding {@link StaticDimension} values
     * @throws NullPointerException if {@code sizes} is {@code null}
     * @throws IllegalArgumentException if any size is negative
     */
    public static Shape of(long... sizes) {
        Objects.requireNonNull(sizes, "sizes");
        if (sizes.length == 0) {
            return scalar();
        }

        Dimension[] dimensions = new Dimension[sizes.length];
        for (int index = 0; index < sizes.length; index++) {
            dimensions[index] = new StaticDimension(sizes[index]);
        }
        return ofDimensions(dimensions);
    }

    /**
     * Creates a shape from ordered static, named dynamic, or expression dimensions.
     *
     * <p>The caller-owned array is defensively copied. An empty array produces the canonical scalar
     * shape.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @param dimensions non-null ordered dimensions with no null elements
     * @return immutable shape structurally equal to the supplied dimensions
     * @throws NullPointerException if the array or any dimension is {@code null}
     */
    public static Shape ofDimensions(Dimension... dimensions) {
        Objects.requireNonNull(dimensions, "dimensions");
        if (dimensions.length == 0) {
            return scalar();
        }

        Dimension[] copied = dimensions.clone();
        for (int index = 0; index < copied.length; index++) {
            Objects.requireNonNull(copied[index], "dimensions[" + index + "]");
        }
        return new Shape(Arrays.asList(copied));
    }

    /**
     * Returns the number of axes in this shape.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return non-negative rank; zero identifies the scalar shape
     * @throws IllegalStateException if the shape is unranked
     */
    public int rank() {
        return dimensions().size();
    }

    /**
     * Returns an immutable ordered view of this shape's dimensions.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return non-null unmodifiable list; attempts to mutate it fail and cannot affect this shape
     * @throws IllegalStateException if the shape is unranked
     */
    public List<Dimension> dimensions() {
        if (!isRanked()) throw new IllegalStateException("Shape rank is unknown");
        return dimensions;
    }

    /**
     * Returns the dimension at a positive or negative axis.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @param axis axis in the inclusive range {@code [-rank, rank - 1]}; negative values count from
     *     the final axis
     * @return non-null immutable dimension at the normalized axis
     * @throws IndexOutOfBoundsException if the axis is invalid, including every axis for rank zero
     * @throws IllegalStateException if the shape is unranked
     */
    public Dimension dimension(int axis) {
        return dimensions().get(normalizeAxis(axis));
    }

    /**
     * Normalizes a positive or negative axis to its non-negative index.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @param axis axis in the inclusive range {@code [-rank, rank - 1]}; negative values count from
     *     the final axis
     * @return normalized axis in the inclusive range {@code [0, rank - 1]}
     * @throws IndexOutOfBoundsException if the axis is invalid, including every axis for rank zero
     * @throws IllegalStateException if the shape is unranked
     */
    public int normalizeAxis(int axis) {
        int rank = rank();
        long normalized = axis;
        if (normalized < 0) {
            normalized += rank;
        }
        if (normalized < 0 || normalized >= rank) {
            throw new IndexOutOfBoundsException(
                    "Axis " + axis + " is outside shape rank " + rank);
        }
        return (int) normalized;
    }

    /**
     * Reports whether every dimension has a known static size.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return {@code true} for scalar and fully static shapes; {@code false} when any dimension is
     *     dynamic or rank is unknown
     */
    public boolean isFullyStatic() {
        if (!isRanked()) return false;
        for (Dimension dimension : dimensions) {
            if (dimension.isDynamic()) {
                return false;
            }
        }
        return true;
    }

    /**
     * Calculates the number of logical elements when all dimensions are static.
     *
     * <p>Rank zero has one element. Any fully static shape containing a zero dimension has zero
     * elements, even if multiplying its other dimensions would overflow. Unranked and dynamic
     * shapes return an empty optional because this model does not bind runtime descriptors.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return present non-negative element count for a fully static shape, or an empty optional for
     *     an unranked shape or one containing a dynamic dimension
     * @throws ArithmeticException if a non-zero fully static product exceeds {@link Long#MAX_VALUE}
     */
    public OptionalLong knownElementCount() {
        if (!isFullyStatic()) {
            return OptionalLong.empty();
        }
        for (Dimension dimension : dimensions) {
            if (((StaticDimension) dimension).size() == 0) {
                return OptionalLong.of(0);
            }
        }

        long count = 1;
        for (Dimension dimension : dimensions) {
            count = Math.multiplyExact(count, ((StaticDimension) dimension).size());
        }
        return OptionalLong.of(count);
    }

    /**
     * Returns the element count for a fully static shape, including one for a scalar.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return the non-negative element count; a static zero axis makes the count zero
     * @throws IllegalStateException if rank or any extent is unknown
     * @throws ArithmeticException if a non-zero static product exceeds {@link Long#MAX_VALUE}
     */
    public long elementCount() {
        return knownElementCount().orElseThrow(
                () -> new IllegalStateException("Cannot count elements of dynamic shape " + this));
    }

    /**
     * Copies this shape's static sizes into a primitive array.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return newly allocated ordered sizes; an empty array for the scalar shape
     * @throws IllegalStateException if rank or any extent is unknown
     */
    public long[] toLongArray() {
        if (!isFullyStatic()) {
            throw new IllegalStateException("Cannot extract numeric sizes from dynamic shape " + this);
        }

        long[] sizes = new long[dimensions.size()];
        for (int index = 0; index < dimensions.size(); index++) {
            sizes[index] = ((StaticDimension) dimensions.get(index)).size();
        }
        return sizes;
    }

    /**
     * Compares shapes using ordered structural dimension equality.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @param other candidate object, which may be {@code null}
     * @return {@code true} when {@code other} is a shape with equal ordered dimensions
     */
    @Override
    public boolean equals(Object other) {
        return this == other
                || (other instanceof Shape shape && Objects.equals(dimensions, shape.dimensions));
    }

    /**
     * Returns the structural hash of the ordered dimensions.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return hash code consistent with {@link #equals(Object)}
     */
    @Override
    public int hashCode() {
        return Objects.hashCode(dimensions);
    }

    /**
     * Returns a concise diagnostic representation of this shape.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportShape"}
     *
     * @return non-null text such as {@code Shape[]}, {@code Shape[2, 0, 3]},
     *     {@code Shape[N, 4]}, or {@code Shape[N + 2, unknown(min=1)]}; the format is not a
     *     serialization contract
     */
    @Override
    public String toString() {
        if (!isRanked()) return "Shape[unranked]";
        StringJoiner joiner = new StringJoiner(", ", "Shape[", "]");
        for (Dimension dimension : dimensions) {
            if (dimension instanceof StaticDimension staticDimension) {
                joiner.add(Long.toString(staticDimension.size()));
            } else if (dimension instanceof DynamicDimension dynamicDimension) {
                joiner.add(dynamicDimension.symbol());
            } else if (dimension instanceof ExpressionDimension expressionDimension) {
                joiner.add(expressionDimension.expression().toString());
            }
        }
        return joiner.toString();
    }
}
