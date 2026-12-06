package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.Arrays;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Constructs lazy logical shape transforms without selecting physical layouts.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
 */
public final class TransformOps {
    private TransformOps() {
    }

    /**
     * Describes a logical reshape, deferring count equality when either shape is symbolic.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
     * @see Tensor
     * @param input non-null input of any data type
     * @param targetShape non-null exact target shape
     * @return a fresh expression retaining the exact target shape
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException if known counts differ
     * @throws ArithmeticException if a fully static count overflows
     */
    public static Tensor reshape(Tensor input, Shape targetShape) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new Operation.Reshape(targetShape), List.of(input)).output(0);
    }

    /**
     * Resolves a raw reshape request containing at most one -1 for an inferred dimension.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
     * @see Tensor
     * @param input non-null input
     * @param requestedShape non-null sizes, non-negative except for one optional -1
     * @return a fresh reshape with canonical shape parameters
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException for incompatible or ambiguous requests
     * @throws ArithmeticException if required static arithmetic overflows
     */
    public static Tensor reshape(Tensor input, long... requestedShape) {
        Objects.requireNonNull(input, "input");
        return reshape(input, ShapeTransforms.resolveReshape(input.descriptor().shape(), requestedShape));
    }

    /**
     * Replaces an inclusive axis range by its dimension product, preserving all other axes,
     * including symbolic ones. A known zero extent makes the product zero.
     * @param input ranked input with at least one axis
     * @param startAxis first collapsed axis, allowing negative indices
     * @param endAxis last collapsed axis, allowing negative indices
     * @return reshaped tensor in the same logical order and dtype
     * @throws IndexOutOfBoundsException if an endpoint is outside the input rank
     * @throws IllegalArgumentException if the normalized range is reversed
     * @throws IllegalStateException if the input is unranked
     * @throws ArithmeticException if the nonzero static product overflows
     */
    public static Tensor flattenRange(Tensor input, int startAxis, int endAxis) {
        Shape source = Objects.requireNonNull(input, "input").descriptor().shape();
        int first = source.normalizeAxis(startAxis);
        int last = source.normalizeAxis(endAxis);
        if (first > last) throw new IllegalArgumentException("startAxis must not follow endAxis");

        Dimension[] dimensions = new Dimension[source.rank() - (last - first)];
        for (int axis = 0; axis < first; axis++) dimensions[axis] = source.dimension(axis);
        // Check for a zero extent before multiplying any of the other dimensions.
        Dimension product = null;
        for (int axis = first; axis <= last; axis++) {
            if (source.dimension(axis) instanceof StaticDimension zero && zero.size() == 0) {
                product = zero;
                break;
            }
        }
        if (product == null) {
            product = source.dimension(first);
            for (int axis = first + 1; axis <= last; axis++) {
                product = DimensionExpressions.multiply(product, source.dimension(axis));
            }
        }
        dimensions[first] = product;
        for (int axis = last + 1; axis < source.rank(); axis++) dimensions[axis - (last - first)] = source.dimension(axis);
        return reshape(input, Shape.ofDimensions(dimensions));
    }

    /**
     * Describes directional expansion; unresolved aligned compatibility remains deferred.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
     * @see Tensor
     * @param input non-null input of any data type
     * @param targetShape non-null target with at least the input rank
     * @return a fresh expression retaining the exact target shape
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException if rank decreases or known sizes conflict
     */
    public static Tensor expand(Tensor input, Shape targetShape) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new Operation.Expand(targetShape), List.of(input)).output(0);
    }

    /**
     * Describes expansion to a fully static shape.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
     * @see Tensor
     * @param input non-null input
     * @param requestedShape non-null non-negative target dimensions, defensively copied
     * @return a fresh expansion expression
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException for negative sizes, rank decrease or incompatible sizes
     */
    public static Tensor expand(Tensor input, long... requestedShape) {
        Objects.requireNonNull(input, "input");
        return expand(input, Shape.of(requestedShape));
    }

    /**
     * Inserts a singleton dimension without counting elements.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpandDims"}
     * @see Tensor
     * @param input non-null input of any data type
     * @param axis insertion axis in [-rank-1, rank]
     * @return a fresh expression with a normalized insertion axis
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if axis is outside the insertion range
     */
    public static Tensor expandDims(Tensor input, int axis) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().shape().isRanked())
            return axis < 0 ? runtimeAxisTransform(input, axis, Operation.ShapeTransform.UNSQUEEZE)
                    : create(new Operation.ExpandDims(axis), input);
        int normalized = ShapeTransforms.normalizeInsertionAxis(input.descriptor().shape(), axis);
        return new TensorProducer(new Operation.ExpandDims(normalized), List.of(input)).output(0);
    }

    /**
     * Removes one statically known singleton dimension.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqueeze"}
     * @see Tensor
     * @param input non-null input of any data type
     * @param axis selected axis, allowing negative indices
     * @return a fresh expression with a normalized input axis
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if axis is invalid
     * @throws IllegalArgumentException if the selected dimension is not statically one
     */
    public static Tensor squeeze(Tensor input, int axis) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().shape().isRanked())
            return axis < 0 ? runtimeAxisTransform(input, axis, Operation.ShapeTransform.SQUEEZE)
                    : create(new Operation.Squeeze(axis), input);
        int normalized = input.descriptor().shape().normalizeAxis(axis);
        return new TensorProducer(new Operation.Squeeze(normalized), List.of(input)).output(0);
    }

    private static Tensor runtimeAxisTransform(Tensor input, int axis, Operation.ShapeTransform kind) {
        var axes = Tensor.full(Shape.of(1), ScalarValue.int64(axis));
        return new TensorProducer(new Operation.ShapeTransformFrom(Shape.unranked(), kind), List.of(input, axes)).output(0);
    }

    /**
     * Reorders dimensions with a complete, non-repeating axis permutation, preserving dtype. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPermute"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor permute(Tensor input, int... axes) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "requestedAxes");
        return create(new IndexOperation.Permute(Arrays.stream(axes).boxed().toList()), input);
    }

    /**
     * Swaps the axes of an exactly rank-two tensor; this overload does not implement a general batched transpose. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTranspose"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IllegalStateException if input rank is not two
     * @see Tensor
     */
    public static Tensor transpose(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().shape().isRanked()) return permute(input, 1, 0);
        int rank = input.descriptor().shape().rank();
        if (rank != 2) throw new IllegalStateException("transpose() requires rank-2 tensor, got rank=" + rank);
        return permute(input, 1, 0);
    }

    /**
     * Creates an explicit logical contiguous operation, preserving shape and dtype; physical layout is a backend concern. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opContiguous"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @see Tensor
     */
    public static Tensor contiguous(Tensor input) {
        Objects.requireNonNull(input, "input");
        return create(new IndexOperation.Contiguous(), input);
    }

    /**
     * Extracts a strided logical slice, preserving dtype and replacing selected extents by slice lengths. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSlice"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param starts per-selected-axis starting coordinates
     * @param ends per-selected-axis exclusive end coordinates
     * @param axes unique selected axes; negative values count from the end
     * @param steps per-selected-axis nonzero strides
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor slice(Tensor input, long[] starts, long[] ends, int[] axes, long[] steps) {
        Objects.requireNonNull(input, "input");
        return slice(input, IndexInference.slice(input.descriptor().shape(), starts, ends, axes, steps));
    }

    /**
     * Extracts slices specified by start and element count rather than an exclusive end. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceByLength"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param starts per-selected-axis starting coordinates
     * @param lengths per-selected-axis non-negative output element counts
     * @param axes unique selected axes; negative values count from the end
     * @param steps per-selected-axis nonzero strides
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sliceByLength(Tensor input, long[] starts, long[] lengths, int[] axes, long[] steps) {
        Objects.requireNonNull(input, "input");
        return slice(input, IndexInference.sliceByLength(input.descriptor().shape(), starts, lengths, axes, steps));
    }

    /**
     * Extracts a strided logical slice, preserving dtype and replacing selected extents by slice lengths. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSlice"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param slice canonical start/length/stride specification
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor slice(Tensor input, SliceSpec slice) {
        Objects.requireNonNull(input, "input");
        return create(new IndexOperation.Slice(slice), input);
    }

    /**
     * Extracts one strided axis range with an exclusive end; the overload without step uses one. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceAxis"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param start inclusive starting coordinate
     * @param end exclusive stopping coordinate
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sliceAxis(Tensor input, int axis, long start, long end) {
        return sliceAxis(input, axis, start, end, 1);
    }

    /**
     * Extracts one strided axis range with an exclusive end; the overload without step uses one. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceAxis"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param start inclusive starting coordinate
     * @param end exclusive stopping coordinate
     * @param step nonzero stride; defaults to one where omitted
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sliceAxis(Tensor input, int axis, long start, long end, long step) {
        return slice(input, new long[]{start}, new long[]{end}, new int[]{axis}, new long[]{step});
    }

    /**
     * Reverses the selected axes using negative-stride slices, preserving shape and dtype. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFlip"}
     * @param input source tensor with a known rank; selected extents may be symbolic
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor flip(Tensor input, int... axes) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) throw new IllegalArgumentException("flip requires a ranked input");
        for (int axis : axes) {
            if (!shape.dimension(shape.normalizeAxis(axis)).isStatic())
                return flipSymbolic(input, shape, axes);
        }
        var spec = IndexInference.flip(shape, axes);
        for (long length : spec.lengths()) if (length > 1) return slice(input, spec);
        return input;
    }

    private static Tensor flipSymbolic(Tensor input, Shape shape, int[] axes) {
        var seen = new boolean[shape.rank()];
        var reversed = new ArrayList<Operation.SliceAxis>(axes.length);
        var last = new Operation.SliceBound(Long.MAX_VALUE, Optional.empty());
        var beforeFirst = new Operation.SliceBound(Long.MIN_VALUE, Optional.empty());
        for (int raw : axes) {
            int axis = shape.normalizeAxis(raw);
            if (seen[axis]) throw new IllegalArgumentException("flip axes contain a duplicate axis " + axis);
            seen[axis] = true;
            if (shape.dimension(axis).staticSize().orElse(2) > 1)
                reversed.add(new Operation.SliceAxis(axis, -1, last, beforeFirst));
        }
        return create(new Operation.SliceByDescriptor(shape, reversed), input);
    }

    /**
     * Replaces a logical region of base with update, without mutating either operand. Shapes must match the selected region and dtypes must match exactly. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param starts per-selected-axis starting coordinates
     * @param axes unique selected axes; negative values count from the end
     * @param steps per-selected-axis nonzero strides
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sliceUpdate(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps) {
        Objects.requireNonNull(base, "base");
        Objects.requireNonNull(update, "update");
        return sliceUpdate(base, update, IndexInference.updateSlice(base.descriptor(), update.descriptor(), starts, axes, steps));
    }

    /**
     * Replaces a logical region of base with update, without mutating either operand. Shapes must match the selected region and dtypes must match exactly. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param slice canonical start/length/stride specification
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor sliceUpdate(Tensor base, Tensor update, SliceSpec slice) {
        Objects.requireNonNull(base, "base");
        Objects.requireNonNull(update, "update");
        return new TensorProducer(new IndexOperation.SliceUpdate(slice), List.of(base, update)).output(0);
    }

    /**
     * Replaces a logical region of base with update, without mutating either operand. Shapes must match the selected region and dtypes must match exactly. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param prefixShape per-axis non-negative starting offsets, encoded as a shape
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor sliceUpdate(Tensor base, Tensor update, Shape prefixShape) {
        Objects.requireNonNull(base, "base");
        Objects.requireNonNull(update, "update");
        return new TensorProducer(new IndexOperation.PrefixUpdate(prefixShape), List.of(base, update)).output(0);
    }

    /**
     * Extracts targetShape at the non-negative per-axis offset encoded by prefixShape. Input, targetShape and prefixShape must have equal rank; each statically known offset plus target extent must not exceed the input extent. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCropToShape"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param targetShape requested result dimensions, with the same rank as input and prefixShape and within offset-plus-size bounds
     * @param prefixShape per-axis non-negative starting offsets, encoded as a shape of the same rank as input and targetShape
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor cropToShape(Tensor input, Shape targetShape, Shape prefixShape) {
        Objects.requireNonNull(input, "input");
        return create(new IndexOperation.Crop(targetShape, prefixShape), input);
    }

    /**
     * Adds update into a selected region of base by composing zero-fill, slice replacement and addition; this does not mutate base. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAddSlice"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param prefixShape per-axis non-negative starting offsets, encoded as a shape
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor addSlice(Tensor base, Tensor update, Shape prefixShape) {
        return base.add(sliceUpdate(CreationOps.zerosLike(base), update, prefixShape));
    }

    /**
     * Adds update into a selected region of base by composing zero-fill, slice replacement and addition; this does not mutate base. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAddSlice"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param slice canonical start/length/stride specification
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor addSlice(Tensor base, Tensor update, SliceSpec slice) {
        return base.add(sliceUpdate(CreationOps.zerosLike(base), update, slice));
    }

    /**
     * Adds update into a selected region of base by composing zero-fill, slice replacement and addition; this does not mutate base. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAddSlice"}
     * @param base unmodified base expression
     * @param update region values with the same dtype as base
     * @param starts per-selected-axis starting coordinates
     * @param axes unique selected axes; negative values count from the end
     * @param steps per-selected-axis nonzero strides
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor addSlice(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps) {
        return base.add(sliceUpdate(CreationOps.zerosLike(base), update, starts, axes, steps));
    }

    /**
     * Adds constant-valued padding on both sides of every axis. Padding widths are non-negative and the scalar dtype must exactly match input. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param before non-negative padding widths before each axis
     * @param after non-negative padding widths after each axis
     * @param constantValue padding scalar; double overloads require FLOAT64 input
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor pad(Tensor input, long[] before, long[] after, double constantValue) {
        return pad(input, before, after, ScalarValue.float64(constantValue));
    }

    /**
     * Adds constant-valued padding on both sides of every axis. Padding widths are non-negative and the scalar dtype must exactly match input. This is a lazy logical transform, not a host-memory operation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param before non-negative padding widths before each axis
     * @param after non-negative padding widths after each axis
     * @param constantValue padding scalar; double overloads require FLOAT64 input
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor pad(Tensor input, long[] before, long[] after, ScalarValue constantValue) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(before, "before");
        Objects.requireNonNull(after, "after");
        Objects.requireNonNull(constantValue, "constantValue");
        return create(new IndexOperation.Pad(Arrays.stream(before).boxed().toList(),
                Arrays.stream(after).boxed().toList(), constantValue), input);
    }

    /**
     * Repeats the input along every axis; provide one nonnegative repeat count per input axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTile"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param repeats nonnegative repeat count for each input axis
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor tile(Tensor input, long... repeats) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(repeats, "repeats");
        return create(new IndexOperation.Tile(Arrays.stream(repeats).boxed().toList()), input);
    }

    private static Tensor create(Operation operation, Tensor input) {
        return new TensorProducer(operation, List.of(input)).output(0);
    }
}
