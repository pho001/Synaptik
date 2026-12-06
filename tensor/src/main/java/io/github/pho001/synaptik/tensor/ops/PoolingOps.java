package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.PoolLattice;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Constructs fixed-count average pooling and native-maximum pooling expressions.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool1d"}
 */
public final class PoolingOps {
    private PoolingOps() {}

    /** Applies a descriptor-defined N-D pooling window. */
    public static Tensor pool(Tensor input, SpatialOperation.DescriptorPool geometry) {
        return new TensorProducer(geometry, List.of(input)).output(0);
    }

    /**
     * Completes the last legacy ceil-mode windows with physical identity padding. Ordinary
     * floor pooling on the result retains the full divisor for average pooling.
     *
     * @param input channels-first input
     * @param result result shape of the original ceil window
     * @param spatialSizes actual result spatial extents, or null when they are fixed
     * @param window explicit ceil geometry with MAX or full-divisor AVERAGE reduction
     * @return input with only the extra trailing cells required by the native lattice
     */
    public static Tensor completeCeilWindows(Tensor input, Shape result, Tensor spatialSizes,
                                             SpatialOperation.DescriptorPool window) {
        var source = input.descriptor().shape();
        int rank = window.axes().size() + 2;
        boolean max = window.reduction() == SpatialOperation.PoolReduction.MAX;
        if (!window.ceilMode() || window.padding() != SpatialOperation.PoolPadding.EXPLICIT
                || !max && window.reduction() != SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING
                || source.rank() != rank || result.rank() != rank)
            throw new IllegalArgumentException("Expected an explicit native ceil pooling lattice");
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var after = new long[rank];
        var output = source.dimensions().toArray(Dimension[]::new);
        Tensor[] widths = null;
        boolean extended = false;
        for (int i = 2; i < rank; i++) {
            var axis = window.axes().get(i - 2);
            var length = source.dimension(i).staticSize();
            var count = result.dimension(i).staticSize();
            if (length.isPresent() && count.isPresent()) {
                long required = PoolLattice.requiredTrailing(length.getAsLong(), count.getAsLong(), axis.stride(),
                        axis.effectiveKernel(), axis.before());
                after[i] = Math.max(0, required - axis.after());
                if (after[i] != 0) {
                    output[i] = DimensionExpressions.addConstant(output[i], after[i]);
                    extended = true;
                }
                continue;
            }
            if (widths == null) widths = new Tensor[rank];
            var positions = count.isPresent() ? Tensor.scalar(ScalarValue.int64(count.getAsLong()))
                    : Objects.requireNonNull(spatialSizes, "ceil output spatial sizes").select(0, i - 2);
            widths[i] = positions.mul(ScalarValue.int64(axis.stride()))
                    .add(ScalarValue.int64(PoolLattice.extraTrailingOffset(axis)))
                    .sub(RuntimeShapeOps.extent(input, i)).maximum(zero);
            output[i] = DimensionExpressions.unknown(0, Optional.empty());
        }
        if (!extended && widths == null) return input;
        var dtype = input.descriptor().dataType();
        var fill = max ? switch (dtype) {
            case FLOAT64 -> ScalarValue.float64(Double.NEGATIVE_INFINITY);
            case FLOAT32 -> ScalarValue.float32(Float.NEGATIVE_INFINITY);
            case FLOAT16 -> ScalarValue.float16(Float.NEGATIVE_INFINITY);
            case BFLOAT16 -> ScalarValue.bfloat16(Float.NEGATIVE_INFINITY);
            default -> throw new IllegalArgumentException("Explicit ceil padding requires a floating type with infinity");
        } : ScalarValue.zero(dtype);
        if (widths == null) return TransformOps.pad(input, new long[rank], after, fill);
        var pads = new Tensor[rank * 2];
        for (int axis = 0; axis < rank; axis++) {
            pads[axis] = zero;
            pads[axis + rank] = widths[axis] != null ? widths[axis]
                    : after[axis] == 0 ? zero : Tensor.scalar(ScalarValue.int64(after[axis]));
        }
        return new TensorProducer(new Operation.PadFromSizes(Shape.ofDimensions(output), IndexOperation.PadMode.CONSTANT, false),
                List.of(input, Tensor.scalar(fill), Tensor.stack(0, pads))).output(0);
    }

    /**
     * Composes native fixed-divisor average pooling, including the sign of zero.
     * A zero result is negative only when every kernel position contains an actual negative zero.
     * @param input channels-first floating data
     * @param result result shape of the native window
     * @param spatialSizes actual result spatial extents for a symbolic ceil window
     * @param window explicit full-divisor native geometry
     * @return pooled values rounded once into the source dtype
     */
    public static Tensor legacyAverageComposition(Tensor input, Shape result, Tensor spatialSizes,
                                                   SpatialOperation.DescriptorPool window) {
        if (window.padding() != SpatialOperation.PoolPadding.EXPLICIT
                || window.reduction() != SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING)
            throw new IllegalArgumentException("Native average pooling requires explicit full-divisor geometry");
        var type = input.descriptor().dataType();
        var work = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var data = input.cast(work);
        if (window.ceilMode()) data = completeCeilWindows(data, result, spatialSizes, window);
        var floor = new SpatialOperation.DescriptorPool(window.axes(), window.padding(), false, window.reduction());
        var pooled = pool(data, floor);

        boolean wide = work == DataType.FLOAT64;
        var storage = new TensorProducer(new ElementwiseOperation.BitCast(wide ? DataType.INT64 : DataType.INT32),
                List.of(data)).output(0);
        var negativeBits = Tensor.scalar(wide ? ScalarValue.int64(Long.MIN_VALUE) : ScalarValue.int32(Integer.MIN_VALUE));
        // Include declared padding in this denominator: an absent position is not negative zero.
        var negative = pool(storage.equalTo(negativeBits).cast(DataType.FLOAT64), floor)
                .equalTo(Tensor.scalar(ScalarValue.float64(1)));
        var zero = Tensor.scalar(ScalarValue.zero(work));
        var minusZero = Tensor.scalar(wide ? ScalarValue.float64(-0.0) : ScalarValue.float32(-0.0f));
        return Tensor.where(pooled.equalTo(zero), Tensor.where(negative, minusZero, zero), pooled).cast(type);
    }

    /** Joint maximum values and flattened source indices. */
    public record IndexedMaximum(Tensor values, Tensor indices) {}

    /** Selects values and indices in one pass. Column major affects flattening, not tie order. */
    public static IndexedMaximum maxPoolWithIndices(Tensor input, SpatialOperation.DescriptorPool geometry, boolean columnMajor) {
        var result = new TensorProducer(new SpatialOperation.IndexedMaxPool(geometry, columnMajor), List.of(input));
        return new IndexedMaximum(result.output(0), result.output(1));
    }

    /** Transposes average or L1 pooling with the same declared padding and sampled geometry as the forward window. */
    public static Tensor descriptorWindowAdjoint(Tensor input, Tensor cotangent, SpatialOperation.DescriptorPool geometry) {
        return DescriptorPoolAdjoints.pullback(input, cotangent, geometry);
    }

    /** Routes a maximum-pooling cotangent through the saved flattened winners. An absent winner is {@code -1}. */
    public static Tensor indexedMaxPoolAdjoint(Tensor input, Tensor indices, Tensor cotangent, boolean columnMajor) {
        var shape = input.descriptor().shape();
        var positions = indices.descriptor();
        var type = input.descriptor().dataType();
        if (!shape.isRanked() || shape.rank() < 3 || !type.isFloating() || input.descriptor().hasLogicalFormat()
                || positions.dataType() != DataType.INT64 || positions.hasLogicalFormat()
                || !positions.shape().isRanked() || positions.shape().rank() != shape.rank()
                || !positions.shape().equals(cotangent.descriptor().shape())
                || !input.descriptor().hasSameElementType(cotangent.descriptor()))
            throw new IllegalArgumentException("Maximum-pooling cotangent and saved INT64 winners must have matching geometry");
        var extents = RuntimeShapeOps.shape(input);
        var size = shape.isFullyStatic() ? index(shape.elementCount()) : extents.prod();
        var winners = RuntimeShapeOps.flatten(indices, 0).squeeze(0);
        var valid = winners.greaterOrEqual(index(0)).logicalAnd(winners.lessThan(size));
        Tensor addresses = winners;
        if (columnMajor && shape.rank() > 3) {
            var volume = RuntimeShapeOps.shape(input, 2, shape.rank()).prod().maximum(ScalarValue.int64(1));
            var batchOffset = quotient(winners, volume).mul(volume);
            var ordinal = winners.sub(batchOffset);
            var rowMajor = index(0);
            for (int axis = 2; axis < shape.rank(); axis++) {
                var extent = RuntimeShapeOps.extent(input, axis).maximum(ScalarValue.int64(1));
                var next = quotient(ordinal, extent);
                rowMajor = rowMajor.mul(extent).add(ordinal.sub(next.mul(extent)));
                ordinal = next;
            }
            addresses = batchOffset.add(rowMajor);
        }
        var capacity = size.add(ScalarValue.int64(1));
        // The extra lane absorbs undefined selections; other invalid coordinates still fail.
        var routed = Tensor.where(valid, addresses, Tensor.where(winners.equalTo(index(-1)), size, capacity));
        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var weights = RuntimeShapeOps.flatten(cotangent, 0).squeeze(0).cast(work);
        var scratch = RuntimeShapeOps.full(capacity.expandDims(0), ScalarValue.zero(work));
        var collected = scratch.scatterElements(routed, weights, 0, ScatterReduction.ADD);
        var data = RuntimeShapeOps.slice(collected, index(0).expandDims(0), size.expandDims(0), null, null);
        return RuntimeShapeOps.reshape(data, extents, true, shape).cast(type);
    }

    static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    static Tensor quotient(Tensor value, Tensor divisor) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(value, divisor)).output(0);
    }

    /**
     * Reduces all spatial dimensions of a channels-first tensor, keeping them as singletons.
     * @param input channels-first tensor with at least one spatial axis
     * @param average true for mean; false for maximum
     * @return the pooled tensor with the same rank as the input
     */
    public static Tensor global(Tensor input, boolean average) {
        return global(input, average, true);
    }

    /**
     * Reduces all axes after batch and channel using the ordinary tensor reduction rules.
     * @param input channels-first tensor with at least one spatial axis
     * @param average true for mean; false for maximum
     * @param keepDimensions true to keep singleton spatial axes; false for a rank-two result
     * @return the pooled tensor with batch and channel retained
     */
    public static Tensor global(Tensor input, boolean average, boolean keepDimensions) {
        int rank = input.descriptor().shape().rank();
        if (rank < 3) throw new IllegalArgumentException("Global pooling needs at least one spatial axis");
        int[] axes = new int[rank - 2];
        for (int index = 0; index < axes.length; index++) axes[index] = index + 2;
        // Keep the actual pooling operand as an autodiff boundary. The compiler may
        // evaluate a compact broadcast producer after the forward and adjoint are captured.
        return average ? input.mean(axes, keepDimensions) : input.max(axes, keepDimensions);
    }

    /**
     * Constructs channels-first maxPool1d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Uses native maximum semantics; gradients at tied maxima follow the operation rule.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool1d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor maxPool1d(Tensor input, MaxPool1dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        SpatialInference.pool1d(input.descriptor(), geometry);
        MaxPool2dAttrs mapped = new MaxPool2dAttrs(1, geometry.kernelWidth(), 1, geometry.strideWidth(), 0, geometry.paddingWidth(), 1, geometry.dilationWidth(), geometry.ceilMode());
        return maxPool2d(input.expandDims(2), mapped).squeeze(2);
    }
    /**
     * Constructs channels-first maxPool2d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Uses native maximum semantics; gradients at tied maxima follow the operation rule.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor maxPool2d(Tensor input, MaxPool2dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        return new TensorProducer(new SpatialOperation.MaxPool2d(geometry), List.of(input)).output(0);
    }
    /**
     * Constructs channels-first maxPool3d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Uses native maximum semantics; gradients at tied maxima follow the operation rule.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor maxPool3d(Tensor input, MaxPool3dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        return new TensorProducer(new SpatialOperation.MaxPool3d(geometry), List.of(input)).output(0);
    }
    /**
     * Constructs channels-first averagePool1d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Averages use the fixed kernel element count, including padded positions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool1d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor averagePool1d(Tensor input, AveragePool1dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        SpatialInference.pool1d(input.descriptor(), geometry);
        AveragePool2dAttrs mapped = new AveragePool2dAttrs(1, geometry.kernelWidth(), 1, geometry.strideWidth(), 0, geometry.paddingWidth(), 1, geometry.dilationWidth(), geometry.ceilMode());
        return averagePool2d(input.expandDims(2), mapped).squeeze(2);
    }
    /**
     * Constructs channels-first averagePool2d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Averages use the fixed kernel element count, including padded positions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor averagePool2d(Tensor input, AveragePool2dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        return new TensorProducer(new SpatialOperation.AveragePool2d(geometry), List.of(input)).output(0);
    }
    /**
     * Constructs channels-first averagePool3d pooling. Batch and channel extents are retained; spatial extents follow kernel, stride, padding, dilation and ceilMode. Output preserves floating dtype. Averages use the fixed kernel element count, including padded positions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param geometry validated stride, padding, dilation, grouping or pooling kernel configuration
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor averagePool3d(Tensor input, AveragePool3dAttrs geometry) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(geometry, "geometry");
        return new TensorProducer(new SpatialOperation.AveragePool3d(geometry), List.of(input)).output(0);
    }
}
