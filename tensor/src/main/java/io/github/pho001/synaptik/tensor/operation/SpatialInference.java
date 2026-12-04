package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.internal.PoolLattice;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.List;
import java.util.Objects;

/** Pure, canonical spatial descriptor inference.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="convolutionDefaults"}
 *
 */
public final class SpatialInference {
    private SpatialInference() {}

    /** Validates the rank-one convenience before any composing producer is constructed.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 8));
     * var kernel = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 3, 3));
     * var output = SpatialInference.convolution1d(List.of(input, kernel),
     *         new Conv1dAttrs(1, 0, 1, 1), false);
     * // FLOAT32 [2,4,6]; no convolution values are evaluated.
     * }</pre>
     * @param inputs ordered descriptors [input, kernel] plus bias when requested
     * @param geometry non-null positive stride/dilation/groups and non-negative symmetric padding
     * @param bias whether a third channel-vector bias descriptor is required
     * @return inferred floating result descriptor
     * @throws IllegalArgumentException if arity, dtype, channel grouping or spatial geometry is incompatible
     */
    public static TensorDescriptor convolution1d(List<TensorDescriptor> inputs, Conv1dAttrs geometry, boolean bias) {
        Objects.requireNonNull(geometry, "geometry");
        DataType type = convolutionType(inputs, bias, 1, geometry.groups());
        Shape in = inputs.get(0).shape(), weight = inputs.get(1).shape();
        Dimension width = windowOutputDimension(in.dimension(2), ((StaticDimension) weight.dimension(2)).size(),
                geometry.padding(), geometry.stride(), geometry.dilation(), false, "conv1d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), weight.dimension(0), width));
    }

    /**
     * Infers channel-first rank-three pooling while preserving batch and channel dimensions. Window geometry affects only output width; this performs no pooling arithmetic.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 8));
     * var output = SpatialInference.pool1d(input, new MaxPool1dAttrs(2, 2, 0, 1, false));
     * // FLOAT32 [2,3,4]; no maxima are evaluated.
     * }</pre>
     *
     * @param input non-null floating descriptor with shape [batch, channels, width]
     * @param geometry non-null kernel, stride, symmetric padding, dilation and ceiling policy
     * @return floating descriptor with inferred pooled width
     * @throws IllegalArgumentException if dtype, rank or window geometry is incompatible
     */
    public static TensorDescriptor pool1d(TensorDescriptor input, MaxPool1dAttrs geometry) {
        Objects.requireNonNull(geometry, "geometry");
        return pool1d(input, geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(),
                geometry.dilationWidth(), geometry.ceilMode(), "maxPool1d");
    }

    /**
     * Infers channel-first rank-three pooling while preserving batch and channel dimensions. Window geometry affects only output width; this performs no pooling arithmetic.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 8));
     * var output = SpatialInference.pool1d(input, new AveragePool1dAttrs(2, 2, 0, 1, false));
     * // FLOAT32 [2,3,4]; no averages are evaluated.
     * }</pre>
     *
     * @param input non-null floating descriptor with shape [batch, channels, width]
     * @param geometry non-null kernel, stride, symmetric padding, dilation and ceiling policy
     * @return floating descriptor with inferred pooled width
     * @throws IllegalArgumentException if dtype, rank or window geometry is incompatible
     */
    public static TensorDescriptor pool1d(TensorDescriptor input, AveragePool1dAttrs geometry) {
        Objects.requireNonNull(geometry, "geometry");
        return pool1d(input, geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(),
                geometry.dilationWidth(), geometry.ceilMode(), "averagePool1d");
    }

    private static TensorDescriptor pool1d(TensorDescriptor input, long kernel, long stride, long padding,
            long dilation, boolean ceilMode, String name) {
        DataType type = floating(input, name + " input");
        Shape shape = input.shape();
        rank(shape, 3, name + " input");
        Dimension width = windowOutputDimension(shape.dimension(2), kernel, padding, stride, dilation,
                ceilMode, name, "width");
        return new TensorDescriptor(type, Shape.ofDimensions(shape.dimension(0), shape.dimension(1), width));
    }

    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks channel-first spatial ranks, grouping and window geometry without choosing a physical layout. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 6));
     * var outputs = SpatialInference.infer(
     *         new SpatialOperation.UnfoldAxis(1, 3, 1), List.of(input));
     * // One FLOAT32 [2,4,3] descriptor; windows are described, not evaluated.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(SpatialOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(inputs, "inputs");
        for (TensorDescriptor input : inputs) Objects.requireNonNull(input, "input descriptor");
        boolean maximum = operation instanceof SpatialOperation.IndexedMaxPool
                || operation instanceof SpatialOperation.DescriptorPool pool && pool.reduction() == SpatialOperation.PoolReduction.MAX;
        if (!(operation instanceof SpatialOperation.UnfoldAxis))
            for (TensorDescriptor input : inputs) {
                if (input.narrowInteger().isPresent() && !(maximum && input.narrowInteger().orElseThrow().bitWidth() == 8))
                    throw OperationInference.unsupportedNarrow(operation, input);
                if (input.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, input);
            }
        if (operation instanceof SpatialOperation.IndexedMaxPool pool) {
            count(inputs, 1);
            var values = descriptorPool(inputs.getFirst(), pool.window());
            return List.of(values, new TensorDescriptor(DataType.INT64, values.shape()));
        }
        TensorDescriptor result = switch (operation) {
            case SpatialOperation.Conv2d(var geometry, var bias) -> convolution2d(inputs, geometry, bias);
            case SpatialOperation.Conv3d(var geometry, var bias) -> convolution3d(inputs, geometry, bias);
            case SpatialOperation.SameConvolution same -> convolutionSame(inputs, same);
            case SpatialOperation.Convolution conv -> convolutionDescriptor(inputs, conv);
            case SpatialOperation.TransposedConvolution conv -> TransposedConvolutionInference.infer(conv, inputs);
            case SpatialOperation.Conv2dInputGrad(var shape, var geometry) -> convolutionAdjoint(inputs, shape, geometry, true);
            case SpatialOperation.Conv2dWeightGrad(var shape, var geometry) -> convolutionAdjoint(inputs, shape, geometry, false);
            case SpatialOperation.Conv3dInputGrad(var shape, var geometry) -> convolutionAdjoint(inputs, shape, geometry, true);
            case SpatialOperation.Conv3dWeightGrad(var shape, var geometry) -> convolutionAdjoint(inputs, shape, geometry, false);
            case SpatialOperation.DescriptorPool pool -> { count(inputs, 1); yield descriptorPool(inputs.getFirst(), pool); }
            case SpatialOperation.IndexedMaxPool ignored -> throw new AssertionError(operation);
            case SpatialOperation.MaxUnpool pool -> maxUnpool(inputs, pool);
            case SpatialOperation.MaxPool2d(var geometry) -> { count(inputs, 1); yield pool(inputs.getFirst(), geometry); }
            case SpatialOperation.MaxPool3d(var geometry) -> { count(inputs, 1); yield pool(inputs.getFirst(), geometry); }
            case SpatialOperation.MaxPool2dGrad(var geometry) -> poolAdjoint(inputs, geometry, false);
            case SpatialOperation.MaxPool2dGather(var geometry) -> poolAdjoint(inputs, geometry, true);
            case SpatialOperation.MaxPool3dGrad(var geometry) -> poolAdjoint(inputs, geometry, false);
            case SpatialOperation.MaxPool3dGather(var geometry) -> poolAdjoint(inputs, geometry, true);
            case SpatialOperation.AveragePool2d(var geometry) -> { count(inputs, 1); yield pool(inputs.getFirst(), geometry); }
            case SpatialOperation.AveragePool3d(var geometry) -> { count(inputs, 1); yield pool(inputs.getFirst(), geometry); }
            case SpatialOperation.WindowSum2d(var window) -> { count(inputs, 1); yield windowSum(inputs.getFirst(), window); }
            case SpatialOperation.WindowSum3d(var window) -> { count(inputs, 1); yield windowSum(inputs.getFirst(), window); }
            case SpatialOperation.WindowSum2dTranspose(var shape, var window) -> {
                count(inputs, 1);
                var target = new TensorDescriptor(floating(inputs.getFirst(), "window sum cotangent"), shape);
                requireAdjointDomain(inputs.getFirst().shape(), windowSum(target, window).shape());
                yield target;
            }
            case SpatialOperation.WindowSum3dTranspose(var shape, var window) -> {
                count(inputs, 1);
                var target = new TensorDescriptor(floating(inputs.getFirst(), "window sum cotangent"), shape);
                requireAdjointDomain(inputs.getFirst().shape(), windowSum(target, window).shape());
                yield target;
            }
            case SpatialOperation.UnfoldAxis op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield unfoldAxis(input, op.axis(), op.size(), op.step()); }
            case SpatialOperation.FoldAxis op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield foldAxis(input, op.axis(), op.outputSize(), op.step()); }
            case SpatialOperation.Unfold2d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield unfold2d(input, op.window(), null); }
            case SpatialOperation.PaddedUnfold2d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield unfold2d(input, op.window(), op.paddingValue()); }
            case SpatialOperation.Unfold3d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield unfold3d(input, op.window(), null); }
            case SpatialOperation.PaddedUnfold3d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield unfold3d(input, op.window(), op.paddingValue()); }
            case SpatialOperation.Fold2d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield fold2d(input, op.outputShape(), op.window()); }
            case SpatialOperation.Fold3d op -> { count(inputs, 1); TensorDescriptor input = inputs.getFirst(); yield fold3d(input, op.outputShape(), op.window()); }
        };
        return List.of(result);
    }

    private static TensorDescriptor maxUnpool(List<TensorDescriptor> inputs, SpatialOperation.MaxUnpool pool) {
        count(inputs, pool.explicitShape() ? 3 : 2);
        var data = inputs.getFirst();
        var shape = data.shape();
        var indices = inputs.get(1);
        var indexSpace = unpoolIndexSpace(shape, pool);
        if (indices.dataType() != DataType.INT64 || indices.shape().rank() != shape.rank())
            throw new IllegalArgumentException("MaxUnpool indices must be INT64 with the input shape");
        for (int axis = 0; axis < shape.rank(); axis++)
            if (shape.dimension(axis).isStatic() && indices.shape().dimension(axis).isStatic()
                    && !shape.dimension(axis).equals(indices.shape().dimension(axis)))
                throw new IllegalArgumentException("MaxUnpool indices must have the input shape");
        var actual = pool.explicitShape() ? inputs.get(2).shape() : indexSpace;
        rank(actual, shape.rank(), "MaxUnpool output");
        return new TensorDescriptor(floating(data, "MaxUnpool input"), actual);
    }

    /**
     * Determines the canonical shape for decoding flattened MaxUnpool indices.
     * @param input channel-first shape of the pooled input
     * @param pool unpool geometry
     * @return the unpool index-space shape before any explicit crop or extension
     */
    public static Shape unpoolIndexSpace(Shape input, SpatialOperation.MaxUnpool pool) {
        int n = pool.axes().size();
        rank(input, n + 2, "MaxUnpool input");
        var extents = input.dimensions().toArray(Dimension[]::new);
        for (int i = 0; i < n; i++) {
            var axis = pool.axes().get(i);
            long padding = pool.explicitShape() ? 0 : Math.addExact(axis.before(), axis.after());
            long offset = Math.subtractExact(axis.kernel() - axis.stride(), padding);
            extents[i + 2] = DimensionExpressions.clampedShift(DimensionExpressions.multiply(extents[i + 2], axis.stride()), offset);
        }
        return Shape.ofDimensions(extents);
    }

    private static void count(List<TensorDescriptor> inputs, int expected) {
        if (inputs.size() != expected) throw new IllegalArgumentException("Expected " + expected + " inputs, got " + inputs.size());
    }
    private static void rank(Shape shape, int expected, String role) {
        if (shape.rank() != expected) throw new IllegalArgumentException(role + " rank must be " + expected + ": " + shape.rank());
    }
    private static DataType floating(TensorDescriptor input, String role) {
        if (!input.dataType().isFloating()) throw new IllegalArgumentException(role + " must have a floating data type, but was " + input.dataType());
        return input.dataType();
    }
    private static long kernel(Dimension dimension, String axis) {
        if (!(dimension instanceof StaticDimension value) || value.size() == 0)
            throw new IllegalArgumentException("convolution kernel " + axis + " must be positive and static: " + dimension);
        return value.size();
    }
    private static void divisible(Dimension channels, long groups, String role) {
        if (channels instanceof StaticDimension value && value.size() % groups != 0)
            throw new IllegalArgumentException(role + " channels must be divisible by groups: " + channels);
    }
    private static DataType convolutionType(List<TensorDescriptor> inputs, boolean bias, int dimensions, long groups) {
        count(inputs, bias ? 3 : 2);
        TensorDescriptor input = inputs.get(0), weight = inputs.get(1);
        DataType inputType = floating(input, "input"), weightType = floating(weight, "weight");
        DataType biasType = bias ? floating(inputs.get(2), "bias") : null;
        DataType result = DataTypePromotion.promoteFloating(inputType, weightType);
        if (bias) result = DataTypePromotion.promoteFloating(result, biasType);
        Shape in = input.shape(), w = weight.shape();
        rank(in, dimensions + 2, "input");
        rank(w, dimensions + 2, "weight");
        if (bias) rank(inputs.get(2).shape(), 1, "bias");
        divisible(in.dimension(1), groups, "input");
        divisible(w.dimension(0), groups, "output");
        if (in.dimension(1) instanceof StaticDimension ic && w.dimension(1) instanceof StaticDimension wc
                && Math.multiplyExact(wc.size(), groups) != ic.size())
            throw new IllegalArgumentException("convolution weight channels per group do not match input channels");
        if (bias && inputs.get(2).shape().dimension(0) instanceof StaticDimension bc
                && w.dimension(0) instanceof StaticDimension oc && bc.size() != oc.size())
            throw new IllegalArgumentException("convolution bias length must match output channels");
        return result;
    }

    private static TensorDescriptor convolutionDescriptor(List<TensorDescriptor> inputs, SpatialOperation.Convolution conv) {
        int n = conv.axes().size();
        var type = convolutionType(inputs, conv.bias(), n, conv.groups());
        var input = inputs.getFirst().shape();
        var weight = inputs.get(1).shape();
        var shape = new Dimension[n + 2];
        shape[0] = input.dimension(0);
        shape[1] = weight.dimension(0);
        boolean same = conv.padding() == SpatialOperation.PoolPadding.SAME_UPPER
                || conv.padding() == SpatialOperation.PoolPadding.SAME_LOWER;
        for (int i = 0; i < n; i++) {
            var axis = conv.axes().get(i);
            var kernel = weight.dimension(i + 2);
            if (kernel instanceof StaticDimension fixed) {
                if (fixed.size() == 0 || axis.kernel() != 0 && axis.kernel() != fixed.size())
                    throw new IllegalArgumentException("Invalid convolution kernel extent at spatial axis " + i);
                Math.incrementExact(Math.multiplyExact(fixed.size() - 1, axis.dilation()));
            }
            if (axis.kernel() != 0) kernel = new StaticDimension(axis.kernel());
            var extent = input.dimension(i + 2);
            shape[i + 2] = same ? DimensionExpressions.ceilingDivide(extent, axis.stride())
                    : DimensionExpressions.rangeLength(DimensionExpressions.multiply(kernel, axis.dilation()),
                            -axis.dilation(), extent, Math.addExact(axis.before(), axis.after()), axis.stride());
        }
        return new TensorDescriptor(type, Shape.ofDimensions(shape));
    }

    private static TensorDescriptor descriptorPool(TensorDescriptor input, SpatialOperation.DescriptorPool pool) {
        var shape = input.shape();
        rank(shape, pool.axes().size() + 2, "descriptor pool input");
        if (input.narrowInteger().isEmpty()) floating(input, "descriptor pool input");
        var dimensions = new Dimension[shape.rank()];
        dimensions[0] = shape.dimension(0);
        dimensions[1] = shape.dimension(1);
        boolean same = pool.padding() == SpatialOperation.PoolPadding.SAME_LOWER
                || pool.padding() == SpatialOperation.PoolPadding.SAME_UPPER;
        for (int i = 0; i < pool.axes().size(); i++) {
            var axis = pool.axes().get(i);
            var length = shape.dimension(i + 2);
            if (same) {
                dimensions[i + 2] = DimensionExpressions.ceilingDivide(length, axis.stride());
                continue;
            }
            // For ceil mode, cap the numerator at length + before so no window starts in right padding.
            var extent = DimensionExpressions.clampedShift(length,
                    Math.addExact(axis.before(), PoolLattice.trailingOffset(axis, pool.ceilMode())));
            dimensions[i + 2] = DimensionExpressions.ceilingDivide(extent, axis.stride());
        }
        return input.withShape(Shape.ofDimensions(dimensions));
    }

    /**
     * Whether an otherwise compatible ceiling lattice may have samples beginning in right
     * padding that are not part of the descriptor's output. Symbolic extents retain the
     * possibility and can be trimmed at runtime.
     */
    public static boolean ceilPoolNeedsTrim(SpatialOperation.PoolAxis axis, Dimension input, Dimension output) {
        if (!PoolLattice.canTrimCeiling(axis)) return false;
        var extent = input.staticSize();
        var positions = output.staticSize();
        return extent.isEmpty() || positions.isEmpty()
                || PoolLattice.untrimmedCeiling(axis, extent.getAsLong()) > positions.getAsLong();
    }

    private static TensorDescriptor convolutionSame(List<TensorDescriptor> inputs, SpatialOperation.SameConvolution same) {
        int spatial = same.strides().size();
        var type = convolutionType(inputs, same.bias(), spatial, same.groups());
        for (int i = 0; i < spatial; i++) kernel(inputs.get(1).shape().dimension(i + 2), "axis " + i);
        var in = inputs.getFirst().shape();
        var weight = inputs.get(1).shape();
        var dimensions = new Dimension[spatial + 2];
        dimensions[0] = in.dimension(0);
        dimensions[1] = weight.dimension(0);
        for (int i = 0; i < spatial; i++) {
            long kernel = ((StaticDimension) weight.dimension(i + 2)).size();
            Math.incrementExact(Math.multiplyExact(kernel - 1, same.dilations().get(i)));
            dimensions[i + 2] = DimensionExpressions.ceilingDivide(in.dimension(i + 2), same.strides().get(i));
        }
        return new TensorDescriptor(type, Shape.ofDimensions(dimensions));
    }

    private static TensorDescriptor convolution2d(List<TensorDescriptor> inputs, Conv2dAttrs g, boolean bias) {
        DataType type = convolutionType(inputs, bias, 2, g.groups());
        for (int i = 0; i < 2; i++) kernel(inputs.get(1).shape().dimension(i + 2), "axis " + i);
        Shape in = inputs.get(0).shape(), w = inputs.get(1).shape();
        Dimension height = windowOutputDimension(in.dimension(2), ((StaticDimension) w.dimension(2)).size(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), false, "conv2d", "height");
        Dimension width = windowOutputDimension(in.dimension(3), ((StaticDimension) w.dimension(3)).size(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), false, "conv2d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), w.dimension(0), height, width));
    }
    private static TensorDescriptor convolution3d(List<TensorDescriptor> inputs, Conv3dAttrs g, boolean bias) {
        DataType type = convolutionType(inputs, bias, 3, g.groups());
        for (int i = 0; i < 3; i++) kernel(inputs.get(1).shape().dimension(i + 2), "axis " + i);
        Shape in = inputs.get(0).shape(), w = inputs.get(1).shape();
        Dimension depth = windowOutputDimension(in.dimension(2), ((StaticDimension) w.dimension(2)).size(), g.paddingDepth(), g.strideDepth(), g.dilationDepth(), false, "conv3d", "depth");
        Dimension height = windowOutputDimension(in.dimension(3), ((StaticDimension) w.dimension(3)).size(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), false, "conv3d", "height");
        Dimension width = windowOutputDimension(in.dimension(4), ((StaticDimension) w.dimension(4)).size(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), false, "conv3d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), w.dimension(0), depth, height, width));
    }
    private static DataType adjointType(List<TensorDescriptor> inputs) {
        count(inputs, 2);
        return DataTypePromotion.promoteFloating(
                floating(inputs.get(0), "adjoint first input"), floating(inputs.get(1), "adjoint second input"));
    }

    private static void requireAdjointDomain(Shape actual, Shape expected) {
        if (!actual.equals(expected)) {
            throw new IllegalArgumentException("Spatial adjoint domain " + actual + " does not match " + expected);
        }
    }

    private static TensorDescriptor convolutionAdjoint(List<TensorDescriptor> inputs, Shape target,
            Conv2dAttrs geometry, boolean inputGradient) {
        var result = new TensorDescriptor(adjointType(inputs), target);
        TensorDescriptor expected = convolution2d(inputGradient
                ? List.of(result, inputs.get(1)) : List.of(inputs.get(0), result), geometry, false);
        requireAdjointDomain(inputs.get(inputGradient ? 0 : 1).shape(), expected.shape());
        return result;
    }

    private static TensorDescriptor convolutionAdjoint(List<TensorDescriptor> inputs, Shape target,
            Conv3dAttrs geometry, boolean inputGradient) {
        var result = new TensorDescriptor(adjointType(inputs), target);
        TensorDescriptor expected = convolution3d(inputGradient
                ? List.of(result, inputs.get(1)) : List.of(inputs.get(0), result), geometry, false);
        requireAdjointDomain(inputs.get(inputGradient ? 0 : 1).shape(), expected.shape());
        return result;
    }

    private static TensorDescriptor poolAdjoint(List<TensorDescriptor> inputs, MaxPool2dAttrs geometry, boolean gather) {
        DataType type = adjointType(inputs);
        TensorDescriptor pooled = pool(inputs.getFirst(), geometry);
        requireAdjointDomain(inputs.get(1).shape(), gather ? inputs.getFirst().shape() : pooled.shape());
        return new TensorDescriptor(type, gather ? pooled.shape() : inputs.getFirst().shape());
    }

    private static TensorDescriptor poolAdjoint(List<TensorDescriptor> inputs, MaxPool3dAttrs geometry, boolean gather) {
        DataType type = adjointType(inputs);
        TensorDescriptor pooled = pool(inputs.getFirst(), geometry);
        requireAdjointDomain(inputs.get(1).shape(), gather ? inputs.getFirst().shape() : pooled.shape());
        return new TensorDescriptor(type, gather ? pooled.shape() : inputs.getFirst().shape());
    }
    private static TensorDescriptor windowSum(TensorDescriptor input, Window2dAttrs w) {
        DataType type = floating(input, "windowSum2d input");
        Shape in = input.shape();
        rank(in, 4, "windowSum2d input");
        Dimension height = windowOutputDimension(in.dimension(2), w.kernelHeight(), w.paddingHeight(), w.strideHeight(), w.dilationHeight(), w.ceilMode(), "windowSum2d", "height");
        Dimension width = windowOutputDimension(in.dimension(3), w.kernelWidth(), w.paddingWidth(), w.strideWidth(), w.dilationWidth(), w.ceilMode(), "windowSum2d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), height, width));
    }

    private static TensorDescriptor windowSum(TensorDescriptor input, Window3dAttrs w) {
        DataType type = floating(input, "windowSum3d input");
        Shape in = input.shape();
        rank(in, 5, "windowSum3d input");
        Dimension depth = windowOutputDimension(in.dimension(2), w.kernelDepth(), w.paddingDepth(), w.strideDepth(), w.dilationDepth(), w.ceilMode(), "windowSum3d", "depth");
        Dimension height = windowOutputDimension(in.dimension(3), w.kernelHeight(), w.paddingHeight(), w.strideHeight(), w.dilationHeight(), w.ceilMode(), "windowSum3d", "height");
        Dimension width = windowOutputDimension(in.dimension(4), w.kernelWidth(), w.paddingWidth(), w.strideWidth(), w.dilationWidth(), w.ceilMode(), "windowSum3d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), depth, height, width));
    }

    private static TensorDescriptor pool(TensorDescriptor input, MaxPool2dAttrs g) {
        DataType type = floating(input, "maxPool2d input");
        Shape in = input.shape();
        rank(in, 4, "maxPool2d input");
        Dimension height = windowOutputDimension(in.dimension(2), g.kernelHeight(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), g.ceilMode(), "maxPool2d", "height");
        Dimension width = windowOutputDimension(in.dimension(3), g.kernelWidth(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), g.ceilMode(), "maxPool2d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), height, width));
    }
    private static TensorDescriptor pool(TensorDescriptor input, MaxPool3dAttrs g) {
        DataType type = floating(input, "maxPool3d input");
        Shape in = input.shape();
        rank(in, 5, "maxPool3d input");
        Dimension depth = windowOutputDimension(in.dimension(2), g.kernelDepth(), g.paddingDepth(), g.strideDepth(), g.dilationDepth(), g.ceilMode(), "maxPool3d", "depth");
        Dimension height = windowOutputDimension(in.dimension(3), g.kernelHeight(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), g.ceilMode(), "maxPool3d", "height");
        Dimension width = windowOutputDimension(in.dimension(4), g.kernelWidth(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), g.ceilMode(), "maxPool3d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), depth, height, width));
    }
    private static TensorDescriptor pool(TensorDescriptor input, AveragePool2dAttrs g) {
        DataType type = floating(input, "averagePool2d input");
        Shape in = input.shape();
        rank(in, 4, "averagePool2d input");
        Dimension height = windowOutputDimension(in.dimension(2), g.kernelHeight(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), g.ceilMode(), "averagePool2d", "height");
        Dimension width = windowOutputDimension(in.dimension(3), g.kernelWidth(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), g.ceilMode(), "averagePool2d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), height, width));
    }
    private static TensorDescriptor pool(TensorDescriptor input, AveragePool3dAttrs g) {
        DataType type = floating(input, "averagePool3d input");
        Shape in = input.shape();
        rank(in, 5, "averagePool3d input");
        Dimension depth = windowOutputDimension(in.dimension(2), g.kernelDepth(), g.paddingDepth(), g.strideDepth(), g.dilationDepth(), g.ceilMode(), "averagePool3d", "depth");
        Dimension height = windowOutputDimension(in.dimension(3), g.kernelHeight(), g.paddingHeight(), g.strideHeight(), g.dilationHeight(), g.ceilMode(), "averagePool3d", "height");
        Dimension width = windowOutputDimension(in.dimension(4), g.kernelWidth(), g.paddingWidth(), g.strideWidth(), g.dilationWidth(), g.ceilMode(), "averagePool3d", "width");
        return new TensorDescriptor(type, Shape.ofDimensions(in.dimension(0), in.dimension(1), depth, height, width));
    }
    private static int normalizeAxis(int axis, int rank) {
        long normalizedAxis = axis;
        if (normalizedAxis < 0) {
            normalizedAxis += rank;
        }
        if (normalizedAxis < 0 || normalizedAxis >= rank) {
            throw new IndexOutOfBoundsException(
                    "Axis " + axis + " is outside shape rank " + rank);
        }
        return (int) normalizedAxis;
    }

    private static long requireStaticSize(
            Shape shape, int axis, String operation, String dimension) {
        Dimension selected = shape.dimensions().get(axis);
        if (!(selected instanceof StaticDimension staticDimension)) {
            throw new IllegalArgumentException(
                    operation + " requires static " + dimension + " dimension at axis " + axis);
        }
        return staticDimension.size();
    }

    private static Shape unfoldAxisShape(Shape inputShape, SpatialOperation.UnfoldAxis attrs) {
        long selectedSize = ((StaticDimension) inputShape.dimensions().get(attrs.axis())).size();
        long windowCount = Math.addExact(
                (selectedSize - attrs.size()) / attrs.step(), 1L);
        Dimension[] dimensions = new Dimension[inputShape.rank() + 1];
        for (int index = 0; index < inputShape.rank(); index++) {
            dimensions[index] = index == attrs.axis()
                    ? new StaticDimension(windowCount)
                    : inputShape.dimensions().get(index);
        }
        dimensions[inputShape.rank()] = new StaticDimension(attrs.size());
        return Shape.ofDimensions(dimensions);
    }

    private static Shape foldAxisShape(Shape inputShape, SpatialOperation.FoldAxis attrs) {
        Dimension[] dimensions = new Dimension[inputShape.rank() - 1];
        for (int index = 0; index < dimensions.length; index++) {
            dimensions[index] = index == attrs.axis()
                    ? new StaticDimension(attrs.outputSize())
                    : inputShape.dimensions().get(index);
        }
        return Shape.ofDimensions(dimensions);
    }

    private static Shape unfold2dShape(Shape inputShape, Window2dAttrs window) {
        Dimension channels = inputShape.dimensions().get(1);
        Dimension height = inputShape.dimensions().get(2);
        Dimension width = inputShape.dimensions().get(3);
        Dimension channelWindows = DimensionExpressions.multiply(
                DimensionExpressions.multiply(channels, window.kernelHeight()),
                window.kernelWidth());
        Dimension outputHeight = windowOutputDimension(
                height,
                window.kernelHeight(),
                window.paddingHeight(),
                window.strideHeight(),
                window.dilationHeight(),
                window.ceilMode(),
                "unfold2d",
                "height");
        Dimension outputWidth = windowOutputDimension(
                width,
                window.kernelWidth(),
                window.paddingWidth(),
                window.strideWidth(),
                window.dilationWidth(),
                window.ceilMode(),
                "unfold2d",
                "width");
        Dimension windowCount = DimensionExpressions.multiply(outputHeight, outputWidth);
        return Shape.ofDimensions(
                inputShape.dimensions().get(0),
                channelWindows,
                windowCount);
    }

    private static void validateFold2dShape(
            Shape inputShape, Shape outputShape, Window2dAttrs window) {
        Dimension actualChannelWindows = inputShape.dimensions().get(1);
        Dimension actualWindowCount = inputShape.dimensions().get(2);
        Dimension outputChannels = outputShape.dimensions().get(1);
        Dimension outputHeightSize = outputShape.dimensions().get(2);
        Dimension outputWidthSize = outputShape.dimensions().get(3);
        Dimension expectedChannelWindows = DimensionExpressions.multiply(
                DimensionExpressions.multiply(outputChannels, window.kernelHeight()),
                window.kernelWidth());
        if (!actualChannelWindows.equals(expectedChannelWindows)) {
            throw new IllegalArgumentException(
                    "fold2d column-channel dimension "
                            + dimensionDiagnostic(actualChannelWindows)
                            + " does not match output channels and kernel geometry: expected="
                            + dimensionDiagnostic(expectedChannelWindows));
        }
        Dimension outputHeight = windowOutputDimension(
                outputHeightSize,
                window.kernelHeight(),
                window.paddingHeight(),
                window.strideHeight(),
                window.dilationHeight(),
                window.ceilMode(),
                "fold2d",
                "height");
        Dimension outputWidth = windowOutputDimension(
                outputWidthSize,
                window.kernelWidth(),
                window.paddingWidth(),
                window.strideWidth(),
                window.dilationWidth(),
                window.ceilMode(),
                "fold2d",
                "width");
        Dimension expectedWindowCount = DimensionExpressions.multiply(outputHeight, outputWidth);
        if (!actualWindowCount.equals(expectedWindowCount)) {
            throw new IllegalArgumentException(
                    "fold2d column count " + dimensionDiagnostic(actualWindowCount)
                            + " does not match output shape and window geometry: expected="
                            + dimensionDiagnostic(expectedWindowCount));
        }
    }

    private static Shape unfold3dShape(Shape inputShape, Window3dAttrs window) {
        Dimension depth = windowOutputDimension(
                inputShape.dimensions().get(2), window.kernelDepth(), window.paddingDepth(),
                window.strideDepth(), window.dilationDepth(), window.ceilMode(),
                "unfold3d", "depth");
        Dimension height = windowOutputDimension(
                inputShape.dimensions().get(3), window.kernelHeight(), window.paddingHeight(),
                window.strideHeight(), window.dilationHeight(), window.ceilMode(),
                "unfold3d", "height");
        Dimension width = windowOutputDimension(
                inputShape.dimensions().get(4), window.kernelWidth(), window.paddingWidth(),
                window.strideWidth(), window.dilationWidth(), window.ceilMode(),
                "unfold3d", "width");
        Dimension channelWindows = DimensionExpressions.multiply(
                DimensionExpressions.multiply(
                        DimensionExpressions.multiply(
                                inputShape.dimensions().get(1), window.kernelDepth()),
                        window.kernelHeight()),
                window.kernelWidth());
        Dimension windowCount = DimensionExpressions.multiply(
                DimensionExpressions.multiply(depth, height), width);
        return Shape.ofDimensions(
                inputShape.dimensions().get(0), channelWindows, windowCount);
    }

    private static void validateFold3dShape(
            Shape inputShape, Shape outputShape, Window3dAttrs window) {
        Dimension actualChannelWindows = inputShape.dimensions().get(1);
        Dimension expectedChannelWindows = DimensionExpressions.multiply(
                DimensionExpressions.multiply(
                        DimensionExpressions.multiply(
                                outputShape.dimensions().get(1), window.kernelDepth()),
                        window.kernelHeight()),
                window.kernelWidth());
        if (!actualChannelWindows.equals(expectedChannelWindows)) {
            throw new IllegalArgumentException(
                    "fold3d column-channel dimension "
                            + dimensionDiagnostic(actualChannelWindows)
                            + " does not match output channels and kernel geometry: expected="
                            + dimensionDiagnostic(expectedChannelWindows));
        }
        Dimension depth = windowOutputDimension(
                outputShape.dimensions().get(2), window.kernelDepth(), window.paddingDepth(),
                window.strideDepth(), window.dilationDepth(), window.ceilMode(),
                "fold3d", "depth");
        Dimension height = windowOutputDimension(
                outputShape.dimensions().get(3), window.kernelHeight(), window.paddingHeight(),
                window.strideHeight(), window.dilationHeight(), window.ceilMode(),
                "fold3d", "height");
        Dimension width = windowOutputDimension(
                outputShape.dimensions().get(4), window.kernelWidth(), window.paddingWidth(),
                window.strideWidth(), window.dilationWidth(), window.ceilMode(),
                "fold3d", "width");
        Dimension expectedWindowCount = DimensionExpressions.multiply(
                DimensionExpressions.multiply(depth, height), width);
        Dimension actualWindowCount = inputShape.dimensions().get(2);
        if (!actualWindowCount.equals(expectedWindowCount)) {
            throw new IllegalArgumentException(
                    "fold3d column count " + dimensionDiagnostic(actualWindowCount)
                            + " does not match output shape and window geometry: expected="
                            + dimensionDiagnostic(expectedWindowCount));
        }
    }

    /** Position count for a symmetric extraction lattice, retaining a symbolic source extent. */
    public static Dimension patchPositions(Dimension extent, long kernel, long stride, long padding, long dilation, boolean ceil) {
        return windowOutputDimension(extent, kernel, padding, stride, dilation, ceil, "patch window", "axis");
    }

    static Dimension windowOutputDimension(
            Dimension inputSize,
            long kernel,
            long padding,
            long stride,
            long dilation,
            boolean ceilMode,
            String operation,
            String dimension) {
        if (inputSize instanceof StaticDimension staticDimension) {
            return new StaticDimension(windowOutputSize(
                    staticDimension.size(), kernel, padding, stride, dilation, ceilMode,
                    operation, dimension));
        }
        long effectiveKernel = Math.addExact(
                Math.multiplyExact(dilation, Math.subtractExact(kernel, 1L)), 1L);
        long offset = Math.subtractExact(Math.multiplyExact(2L, padding), effectiveKernel);
        Dimension numerator = DimensionExpressions.addConstant(inputSize, offset);
        Dimension quotient = ceilMode
                ? DimensionExpressions.ceilingDivide(numerator, stride)
                : DimensionExpressions.floorDivide(numerator, stride);
        return DimensionExpressions.addConstant(quotient, 1L);
    }

    private static String dimensionDiagnostic(Dimension dimension) {
        if (dimension instanceof StaticDimension staticDimension) {
            return Long.toString(staticDimension.size());
        }
        return dimension.toString();
    }

    static long windowOutputSize(
            long inputSize,
            long kernel,
            long padding,
            long stride,
            long dilation,
            boolean ceilMode,
            String operation,
            String dimension) {
        long effectiveKernel = Math.addExact(
                Math.multiplyExact(dilation, Math.subtractExact(kernel, 1L)), 1L);
        long paddedInput = Math.addExact(inputSize, Math.multiplyExact(2L, padding));
        long numerator = Math.subtractExact(paddedInput, effectiveKernel);
        if (numerator < 0) {
            throw new IllegalArgumentException(
                    operation + " effective kernel does not fit padded " + dimension);
        }
        long quotient = numerator / stride;
        if (ceilMode && numerator % stride != 0) {
            quotient = Math.addExact(quotient, 1L);
        }
        return Math.addExact(quotient, 1L);
    }


    private static TensorDescriptor unfoldAxis(TensorDescriptor input, int axis, long size, long step) {
        Shape shape = input.shape();
        if (shape.rank() < 1) throw new IllegalArgumentException("unfold requires rank at least 1");
        int normalized = normalizeAxis(axis, shape.rank());
        if (size <= 0) throw new IllegalArgumentException("size must be positive: " + size);
        if (step <= 0) throw new IllegalArgumentException("step must be positive: " + step);
        long extent = requireStaticSize(shape, normalized, "unfold", "selected");
        if (size > extent) throw new IllegalArgumentException("unfold size " + size + " exceeds selected dimension " + extent);
        return input.withShape(unfoldAxisShape(shape, new SpatialOperation.UnfoldAxis(normalized, size, step)));
    }
    private static TensorDescriptor foldAxis(TensorDescriptor input, int axis, long outputSize, long step) {
        Shape shape = input.shape();
        if (shape.rank() < 2) throw new IllegalArgumentException("foldAxis requires rank at least 2");
        int normalized = normalizeAxis(axis, shape.rank() - 1);
        if (outputSize < 0) throw new IllegalArgumentException("outputSize must be non-negative: " + outputSize);
        if (step <= 0) throw new IllegalArgumentException("step must be positive: " + step);
        if ((!input.dataType().isFloating() && !input.dataType().isIntegral())) throw new IllegalArgumentException("foldAxis requires floating or integral input: " + input.dataType());
        long actual = requireStaticSize(shape, normalized, "foldAxis", "window-count");
        Dimension last = shape.dimension(shape.rank() - 1);
        if (!(last instanceof StaticDimension window) || window.size() <= 0)
            throw new IllegalArgumentException("foldAxis requires a positive static final window dimension");
        long expected;
        if (outputSize == 0) expected = 0;
        else {
            if (window.size() > outputSize) throw new IllegalArgumentException("foldAxis window size exceeds output size");
            expected = Math.addExact((outputSize - window.size()) / step, 1);
        }
        if (actual != expected) throw new IllegalArgumentException("foldAxis window count " + actual + " does not match output size and window geometry: expected=" + expected);
        return new TensorDescriptor(input.dataType(), foldAxisShape(shape, new SpatialOperation.FoldAxis(normalized, outputSize, step)));
    }
    private static TensorDescriptor unfold2d(TensorDescriptor input, Window2dAttrs window, ScalarValue paddingValue) {
        rank(input.shape(), 4, "unfold2d input");
        floating(input, "unfold2d input");
        if (paddingValue != null && paddingValue.dataType() != input.dataType())
            throw new IllegalArgumentException("unfold2d paddingValue data type must match input data type");
        return new TensorDescriptor(input.dataType(), unfold2dShape(input.shape(), window));
    }
    private static TensorDescriptor fold2d(TensorDescriptor input, Shape outputShape, Window2dAttrs window) {
        rank(input.shape(), 3, "fold2d input");
        rank(outputShape, 4, "fold2d outputShape");
        floating(input, "fold2d input");
        if (!input.shape().dimension(0).equals(outputShape.dimension(0)))
            throw new IllegalArgumentException("fold2d output batch dimension must match column batch dimension");
        validateFold2dShape(input.shape(), outputShape, window);
        return new TensorDescriptor(input.dataType(), outputShape);
    }
    private static TensorDescriptor unfold3d(TensorDescriptor input, Window3dAttrs window, ScalarValue paddingValue) {
        rank(input.shape(), 5, "unfold3d input");
        floating(input, "unfold3d input");
        if (paddingValue != null && paddingValue.dataType() != input.dataType())
            throw new IllegalArgumentException("unfold3d paddingValue data type must match input data type");
        return new TensorDescriptor(input.dataType(), unfold3dShape(input.shape(), window));
    }
    private static TensorDescriptor fold3d(TensorDescriptor input, Shape outputShape, Window3dAttrs window) {
        rank(input.shape(), 3, "fold3d input");
        rank(outputShape, 5, "fold3d outputShape");
        floating(input, "fold3d input");
        if (!input.shape().dimension(0).equals(outputShape.dimension(0)))
            throw new IllegalArgumentException("fold3d output batch dimension must match column batch dimension");
        validateFold3dShape(input.shape(), outputShape, window);
        return new TensorDescriptor(input.dataType(), outputShape);
    }
}
