package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.Objects;
import java.util.function.IntFunction;

/**
 * Constructs extraction and overlap-accumulation window transforms.
 * <p>All window factories preserve the input dtype. One-axis extraction appends a
 * window-size axis; spatial extraction uses channels-first patch geometry.
 * Fold operations sum overlapping contributions, so folding an unfolded tensor is
 * generally not an identity. Floating extraction and accumulation support gradients
 * through the corresponding reverse accumulation and extraction operations.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold"}
 *
 */
public final class WindowOps {
    private WindowOps() {}
    /**
     * Extracts sliding windows along an axis, replacing that extent by window count and appending a window-size axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param size positive number of elements in each window
     * @param step nonzero stride; defaults to one where omitted
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @throws IndexOutOfBoundsException if an axis is outside the supported range
     * @see Tensor
     */
    public static Tensor unfold(Tensor input, int axis, long size, long step) {
        Objects.requireNonNull(input, "input");
        axis = normalizeAxis(input, axis, false);
        return new TensorProducer(new SpatialOperation.UnfoldAxis(axis, size, step), List.of(input)).output(0);
    }
    /**
     * Accumulates overlapping windows into the selected output axis and removes the final window-size axis; it is not an averaging inverse.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFoldAxis"}
     * @param input source tensor of rank at least two, with trailing window-size axis
     * @param axis reconstructed axis normalized against effective rank {@code input.descriptor().shape().rank()-1}, excluding the trailing window-size axis; valid range is [-effectiveRank,effectiveRank-1]
     * @param outputSize requested reconstructed axis extent
     * @param step nonzero stride; defaults to one where omitted
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @throws IndexOutOfBoundsException if an axis is outside the supported range
     * @see Tensor
     */
    public static Tensor foldAxis(Tensor input, int axis, long outputSize, long step) {
        Objects.requireNonNull(input, "input");
        axis = normalizeAxis(input, axis, true);
        return new TensorProducer(new SpatialOperation.FoldAxis(axis, outputSize, step), List.of(input)).output(0);
    }

    /** Portable decomposition of one-axis extraction or overlap accumulation. */
    public static Tensor axisComposition(Tensor input, SpatialOperation operation) {
        var descriptor = input.descriptor();
        var source = descriptor.shape();
        var output = SpatialInference.infer(operation, List.of(descriptor)).getFirst().shape();
        if (operation instanceof SpatialOperation.UnfoldAxis unfold) {
            int axis = source.normalizeAxis(unfold.axis());
            long count = output.dimension(axis).staticSize().orElseThrow();
            var origins = Tensor.iota(Shape.of(count), 0, DataType.INT64);
            if (unfold.step() != 1) origins = origins.mul(ScalarValue.int64(unfold.step()));
            var offsets = Tensor.iota(Shape.of(unfold.size()), 0, DataType.INT64);
            var windows = input.gather(origins.expandDims(1).add(offsets), axis);
            if (axis + 1 == source.rank()) return windows;
            var permutation = new int[source.rank() + 1];
            for (int i = 0; i < source.rank(); i++) permutation[i] = i <= axis ? i : i + 1;
            permutation[source.rank()] = axis + 1;
            return windows.permute(permutation);
        }
        if (!(operation instanceof SpatialOperation.FoldAxis fold))
            throw new IllegalArgumentException("Expected a one-axis window operation");
        int axis = output.normalizeAxis(fold.axis());
        // Empty output has a zero window-count axis, and selecting one offset needs no accumulation.
        if (fold.outputSize() == 0) return input.select(-1, 0);
        long window = source.dimension(-1).staticSize().orElseThrow();
        var type = descriptor.dataType();
        var work = type.isFloating() && type.bitWidth() < Float.SIZE ? DataType.FLOAT32 : type;
        var values = work == type ? input : input.cast(work);
        var coordinates = Tensor.iota(Shape.of(fold.outputSize()), 0, DataType.INT64);
        var stride = index(fold.step());
        var zero = index(0);
        var count = index(source.dimension(axis).staticSize().orElseThrow());
        Tensor result = Tensor.scalar(ScalarValue.zero(work));
        Tensor seen = null;
        // A fixed target sees positions in increasing order, hence offsets in decreasing order.
        for (long k = window; k-- > 0;) {
            var delta = k == 0 ? coordinates : coordinates.sub(ScalarValue.int64(k));
            var position = fold.step() == 1 ? delta : divide(delta, stride);
            var valid = delta.greaterOrEqual(zero).logicalAnd(position.lessThan(count));
            if (fold.step() != 1) valid = valid.logicalAnd(delta.equalTo(position.mul(stride)));
            var contribution = values.select(-1, k).gather(Tensor.where(valid, position, zero), axis);
            for (int i = 0; i < output.rank(); i++) if (i != axis) valid = valid.expandDims(i);
            var accumulated = seen == null ? contribution : Tensor.where(seen, result.add(contribution), contribution);
            result = Tensor.where(valid, accumulated, result);
            if (k != 0) seen = seen == null ? valid : seen.logicalOr(valid);
        }
        return work == type ? result : result.cast(type);
    }

    /**
     * Extracts channels-first image patches using the supplied window geometry.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param window patch kernel, stride, padding and dilation configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor unfold2d(Tensor input, Window2dAttrs window) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.Unfold2d(window), List.of(input)).output(0);
    }
    /**
     * Extracts channels-first image patches using the supplied window geometry.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param window patch kernel, stride, padding and dilation configuration
     * @param paddingValue exact typed constant used outside input bounds
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor unfold2d(Tensor input, Window2dAttrs window, ScalarValue paddingValue) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.PaddedUnfold2d(window, paddingValue), List.of(input)).output(0);
    }
    /**
     * Accumulates image patches into outputShape, summing overlaps rather than averaging.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold2d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param outputShape requested reconstructed tensor shape
     * @param window patch kernel, stride, padding and dilation configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor fold2d(Tensor input, Shape outputShape, Window2dAttrs window) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.Fold2d(outputShape, window), List.of(input)).output(0);
    }
    /**
     * Extracts channels-first volume patches using the supplied window geometry.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param window patch kernel, stride, padding and dilation configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor unfold3d(Tensor input, Window3dAttrs window) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.Unfold3d(window), List.of(input)).output(0);
    }
    /**
     * Extracts channels-first volume patches using the supplied window geometry.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param window patch kernel, stride, padding and dilation configuration
     * @param paddingValue exact typed constant used outside input bounds
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor unfold3d(Tensor input, Window3dAttrs window, ScalarValue paddingValue) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.PaddedUnfold3d(window, paddingValue), List.of(input)).output(0);
    }

    /** Decomposes 2D extraction into separable gathers. A null padding value denotes typed zero. */
    public static Tensor unfoldByGather(Tensor input, Window2dAttrs window, ScalarValue padding) {
        var op = padding == null ? new SpatialOperation.Unfold2d(window) : new SpatialOperation.PaddedUnfold2d(window, padding);
        return unfoldByGather(input, op, padding, window.ceilMode(), axes(window));
    }

    /** Decomposes 3D extraction into separable gathers. A null padding value denotes typed zero. */
    public static Tensor unfoldByGather(Tensor input, Window3dAttrs window, ScalarValue padding) {
        var op = padding == null ? new SpatialOperation.Unfold3d(window) : new SpatialOperation.PaddedUnfold3d(window, padding);
        return unfoldByGather(input, op, padding, window.ceilMode(), axes(window));
    }

    private record PatchAxis(long kernel, long stride, long padding, long dilation) { }

    private static PatchAxis[] axes(Window2dAttrs window) {
        return new PatchAxis[]{
                new PatchAxis(window.kernelHeight(), window.strideHeight(), window.paddingHeight(), window.dilationHeight()),
                new PatchAxis(window.kernelWidth(), window.strideWidth(), window.paddingWidth(), window.dilationWidth())};
    }

    private static PatchAxis[] axes(Window3dAttrs window) {
        return new PatchAxis[]{
                new PatchAxis(window.kernelDepth(), window.strideDepth(), window.paddingDepth(), window.dilationDepth()),
                new PatchAxis(window.kernelHeight(), window.strideHeight(), window.paddingHeight(), window.dilationHeight()),
                new PatchAxis(window.kernelWidth(), window.strideWidth(), window.paddingWidth(), window.dilationWidth())};
    }

    /** Decomposes a spatial window sum in working precision using the native extraction lattice. */
    public static Tensor windowSumComposition(Tensor input, SpatialOperation operation) {
        var output = SpatialInference.infer(operation, List.of(input.descriptor())).getFirst();
        var type = output.dataType();
        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var data = input.cast(work);
        var patches = switch (operation) {
            case SpatialOperation.WindowSum2d sum -> gatherPatches(data, null, sum.window().ceilMode(), axes(sum.window()));
            case SpatialOperation.WindowSum3d sum -> gatherPatches(data, null, sum.window().ceilMode(), axes(sum.window()));
            default -> throw new IllegalArgumentException("Expected a 2D or 3D window sum");
        };
        var axes = output.shape().rank() == 4 ? new int[]{2, 3} : new int[]{2, 3, 4};
        // Unlike Fold, window sums start with positive zero, even for all-negative-zero taps.
        var sum = patches.values().sum(axes).add(ScalarValue.zero(work));
        if (patches.invalid() != null)
            sum = RuntimeShapeOps.reshape(sum, RuntimeShapeOps.shape(sum).add(IndexOps.checkedZero(patches.invalid())),
                    true, output.shape());
        return sum.cast(type);
    }

    /**
     * Routes a max-pool tangent or cotangent using the lowest source index at tied maxima.
     * Padding-only windows have no winner. Like native max-pool adjoints, the NaN winner order is unspecified.
     */
    public static Tensor maxPoolAdjointComposition(Tensor primal, Tensor source, SpatialOperation operation) {
        var output = SpatialInference.infer(operation, List.of(primal.descriptor(), source.descriptor())).getFirst();
        boolean gather = operation instanceof SpatialOperation.MaxPool2dGather
                || operation instanceof SpatialOperation.MaxPool3dGather;
        var work = output.dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var data = primal.cast(work);
        var pad = work == DataType.FLOAT64 ? ScalarValue.float64(Double.NEGATIVE_INFINITY)
                : ScalarValue.float32(Float.NEGATIVE_INFINITY);
        var patches = switch (operation) {
            case SpatialOperation.MaxPool2dGrad p -> maxPoolPatches(data, pad, p.geometry());
            case SpatialOperation.MaxPool2dGather p -> maxPoolPatches(data, pad, p.geometry());
            case SpatialOperation.MaxPool3dGrad p -> maxPoolPatches(data, pad, p.geometry());
            case SpatialOperation.MaxPool3dGather p -> maxPoolPatches(data, pad, p.geometry());
            default -> throw new IllegalArgumentException("Expected a 2D or 3D max-pool adjoint");
        };
        var image = primal.descriptor().shape();
        var axes = image.rank() == 4 ? new int[]{2, 3} : new int[]{2, 3, 4};
        var none = index(Long.MAX_VALUE);
        var values = patches.values();
        var scores = Tensor.where(values.isNaN(), Tensor.scalar(pad), values);
        var max = scores.max(axes, true);
        var winners = Tensor.where(scores.equalTo(max), patches.indices(), none).min(axes, false);
        var pooled = winners.descriptor().shape();
        var imageSizes = RuntimeShapeOps.shape(primal);
        var pooledSizes = RuntimeShapeOps.shape(winners);
        var projectedSizes = gather ? pooledSizes : imageSizes;
        var checked = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(source), gather ? imageSizes : pooledSizes);
        var prefix = RuntimeShapeOps.shape(primal, 0, 2);
        var extent = RuntimeShapeOps.shape(primal, 2, image.rank()).prod();
        var windowCount = RuntimeShapeOps.shape(winners, 2, pooled.rank()).prod();
        var flatImage = flattenedSpatial(image);
        var flatPooled = flattenedSpatial(pooled);
        var pooledVector = Tensor.concat(0, prefix, windowCount.expandDims(0));
        var inputShape = gather ? flatImage : flatPooled;
        var inputVector = Tensor.concat(0, checked.sliceAxis(0, 0, 2),
                checked.sliceAxis(0, 2, image.rank()).prod().expandDims(0));
        if (patches.invalid() != null) inputVector = inputVector.add(IndexOps.checkedZero(patches.invalid()));
        var inputs = RuntimeShapeOps.reshape(source.cast(work), inputVector, true, inputShape);
        var valid = winners.notEqualTo(none);
        // Each batch/channel owns one extra lane: missing winners cannot read or update real data.
        var indices = RuntimeShapeOps.reshape(Tensor.where(valid, winners, extent), pooledVector, true, flatPooled);
        var zero = ScalarValue.zero(work);
        Tensor result;
        if (gather) {
            result = inputs.pad(new long[3], new long[]{0, 0, 1}, zero).gatherElements(indices, 2);
        } else {
            var size = DimensionExpressions.addConstant(flatImage.dimension(2), 1);
            var padded = Shape.ofDimensions(flatImage.dimension(0), flatImage.dimension(1), size);
            var storage = RuntimeShapeOps.full(Tensor.concat(0, prefix, extent.add(index(1)).expandDims(0)), zero, padded);
            var updates = Tensor.where(indices.notEqualTo(extent), inputs, Tensor.scalar(zero));
            var reversed = storage.scatterElements(indices, updates, 2, ScatterReduction.ADD);
            result = RuntimeShapeOps.slice(reversed, index(0).expandDims(0), extent.expandDims(0),
                    index(2).expandDims(0), null, flatImage);
        }
        return RuntimeShapeOps.reshape(result, projectedSizes, true, output.shape()).cast(output.dataType());
    }

    private static Shape flattenedSpatial(Shape shape) {
        var dimensions = shape.dimensions();
        var spatial = Shape.ofDimensions(dimensions.subList(2, dimensions.size()).toArray(Dimension[]::new));
        return Shape.ofDimensions(dimensions.get(0), dimensions.get(1), RuntimeShapeOps.elementCount(spatial));
    }

    private static Patches maxPoolPatches(Tensor input, ScalarValue padding, MaxPool2dAttrs g) {
        return gatherPatches(input, padding, g.ceilMode(), true,
                new PatchAxis(g.kernelHeight(), g.strideHeight(), g.paddingHeight(), g.dilationHeight()),
                new PatchAxis(g.kernelWidth(), g.strideWidth(), g.paddingWidth(), g.dilationWidth()));
    }

    private static Patches maxPoolPatches(Tensor input, ScalarValue padding, MaxPool3dAttrs g) {
        return gatherPatches(input, padding, g.ceilMode(), true,
                new PatchAxis(g.kernelDepth(), g.strideDepth(), g.paddingDepth(), g.dilationDepth()),
                new PatchAxis(g.kernelHeight(), g.strideHeight(), g.paddingHeight(), g.dilationHeight()),
                new PatchAxis(g.kernelWidth(), g.strideWidth(), g.paddingWidth(), g.dilationWidth()));
    }

    private record Patches(Tensor values, Tensor invalid, long kernel, Tensor indices) {}

    private static Tensor unfoldByGather(Tensor input, SpatialOperation operation, ScalarValue padding, boolean ceil, PatchAxis... axes) {
        var output = SpatialInference.infer(operation, List.of(input.descriptor())).getFirst().shape();
        var patches = gatherPatches(input, padding, ceil, axes);
        var arranged = patches.values();
        if (patches.invalid() == null) return arranged.reshape(output);
        var packedChannels = RuntimeShapeOps.shape(input, 1, 2).mul(ScalarValue.int64(patches.kernel()));
        var windows = RuntimeShapeOps.shape(arranged, 2 + axes.length, 2 + 2 * axes.length).prod().expandDims(0);
        var sizes = Tensor.concat(0, RuntimeShapeOps.shape(input, 0, 1), packedChannels, windows);
        return RuntimeShapeOps.reshape(arranged, sizes.add(IndexOps.checkedZero(patches.invalid())), true, output);
    }

    private static Patches gatherPatches(Tensor input, ScalarValue padding, boolean ceil, PatchAxis... axes) {
        return gatherPatches(input, padding, ceil, false, axes);
    }

    private static Patches gatherPatches(Tensor input, ScalarValue padding, boolean ceil, boolean trackIndices, PatchAxis... axes) {
        var source = input.descriptor().shape();
        var pad = padding == null ? ScalarValue.zero(input.descriptor().dataType()) : padding;
        var samples = input;
        var permutation = new int[2 + 2 * axes.length];
        permutation[1] = 1;
        Tensor invalid = null;
        Tensor flat = trackIndices ? index(0) : null;
        Tensor valid = null;
        long kernel = 1;
        for (int i = 0; i < axes.length; i++) {
            var axis = axes[i];
            var size = source.dimension(i + 2);
            var positions = SpatialInference.patchPositions(size, axis.kernel(), axis.stride(), axis.padding(), axis.dilation(), ceil);
            var offsets = Tensor.iota(Shape.of(axis.kernel()), 0, DataType.INT64);
            if (axis.dilation() != 1) offsets = offsets.mul(ScalarValue.int64(axis.dilation()));
            var starts = Tensor.iota(Shape.ofDimensions(positions), 0, DataType.INT64);
            if (axis.stride() != 1) starts = starts.mul(ScalarValue.int64(axis.stride()));
            var coordinates = offsets.expandDims(1).add(starts.expandDims(0));
            var actual = extent(input, i + 2);
            if (!size.isStatic()) {
                long effective = Math.incrementExact(Math.multiplyExact(axis.kernel() - 1, axis.dilation()));
                long totalPad = Math.multiplyExact(2, axis.padding());
                Tensor outside = effective > totalPad ? actual.lessThan(index(effective - totalPad)) : null;
                if (totalPad != 0) {
                    var overflow = actual.greaterThan(index(Long.MAX_VALUE - totalPad));
                    outside = outside == null ? overflow : outside.logicalOr(overflow);
                }
                if (outside != null) invalid = invalid == null ? outside : invalid.logicalOr(outside);
            }
            int selected = 2 + 2 * i;
            if (axis.padding() != 0 || ceil) {
                if (axis.padding() != 0) coordinates = coordinates.sub(ScalarValue.int64(axis.padding()));
                var outside = coordinates.lessThan(index(0)).logicalOr(coordinates.greaterOrEqual(actual));
                if (trackIndices) {
                    var inside = patchCoordinates(outside.logicalNot(), i, axes.length);
                    valid = valid == null ? inside : valid.logicalAnd(inside);
                }
                coordinates = Tensor.where(outside, actual, coordinates);
                // One sentinel lane per sampled axis, independent of the declared padding width.
                int rank = samples.descriptor().shape().rank();
                var after = new long[rank];
                after[selected] = 1;
                samples = samples.pad(new long[rank], after, pad);
            }
            if (trackIndices) {
                // Row-major spatial index; omit batch/channel, which are independent in both adjoints.
                flat = flat.mul(actual).add(patchCoordinates(coordinates, i, axes.length));
            }
            samples = samples.gather(coordinates, selected);
            permutation[2 + i] = selected;
            permutation[2 + axes.length + i] = selected + 1;
            kernel = Math.multiplyExact(kernel, axis.kernel());
        }
        if (valid != null) flat = Tensor.where(valid, flat, index(Long.MAX_VALUE));
        return new Patches(samples.permute(permutation), invalid, kernel, flat);
    }

    private static Tensor patchCoordinates(Tensor coordinates, int axis, int rank) {
        for (int i = 0; i < rank * 2; i++)
            if (i != axis && i != axis + rank) coordinates = coordinates.expandDims(i);
        return coordinates;
    }

    /** Ordered 2D overlap addition using a runtime INT64 vector of the spatial extents. */
    public static Tensor foldByGather(Tensor columns, Shape output, Tensor spatialSizes, Window2dAttrs window) {
        return foldByGather(columns, output, spatialSizes, new SpatialOperation.Fold2d(output, window), window.ceilMode(), axes(window));
    }

    /** Ordered 3D overlap addition using a runtime INT64 vector of the spatial extents. */
    public static Tensor foldByGather(Tensor columns, Shape output, Tensor spatialSizes, Window3dAttrs window) {
        return foldByGather(columns, output, spatialSizes, new SpatialOperation.Fold3d(output, window), window.ceilMode(), axes(window));
    }

    /** Transposes a native window sum into the saved shape, supplied as a full INT64 extent vector. */
    public static Tensor windowSumTransposeComposition(Tensor cotangent, Tensor outputExtents, SpatialOperation operation) {
        return switch (operation) {
            case SpatialOperation.WindowSum2dTranspose sum ->
                    foldByGather(cotangent, sum.outputShape(), outputExtents, sum, sum.window().ceilMode(), axes(sum.window()));
            case SpatialOperation.WindowSum3dTranspose sum ->
                    foldByGather(cotangent, sum.outputShape(), outputExtents, sum, sum.window().ceilMode(), axes(sum.window()));
            default -> throw new IllegalArgumentException("Expected a 2D or 3D transposed window sum");
        };
    }

    private record PatchSample(Tensor index, Tensor valid) { }

    private static Tensor foldByGather(Tensor columns, Shape output, Tensor spatialSizes, SpatialOperation operation,
                                       boolean ceil, PatchAxis... axes) {
        SpatialInference.infer(operation, List.of(columns.descriptor()));
        boolean transpose = operation instanceof SpatialOperation.WindowSum2dTranspose
                || operation instanceof SpatialOperation.WindowSum3dTranspose;
        int batchAxes = transpose ? 2 : 0;
        int windowAxis = transpose ? 2 : 3;
        checkFoldSize(spatialSizes, batchAxes + axes.length);
        var arrangedDimensions = new Dimension[windowAxis + axes.length];
        arrangedDimensions[0] = output.dimension(0);
        arrangedDimensions[1] = output.dimension(1);
        var sizes = new Tensor[2 + axes.length];
        var arrangedSizes = new Tensor[windowAxis + axes.length];
        var samples = new PatchSample[axes.length][];
        Tensor invalid = transpose ? extent(spatialSizes, 0).notEqualTo(index(output.rank())) : null;
        Tensor windowCount = transpose ? null : index(1);
        long kernel = 1;
        boolean emptyImage = false;
        for (int a = 0; a < axes.length; a++) {
            var axis = axes[a];
            kernel = Math.multiplyExact(kernel, axis.kernel());
            var imageSize = output.dimension(a + 2);
            var positions = SpatialInference.patchPositions(imageSize, axis.kernel(), axis.stride(),
                    axis.padding(), axis.dilation(), ceil);
            int window = a + windowAxis;
            arrangedDimensions[window] = positions;
            var supplied = spatialSizes.gather(index(a + batchAxes), 0);
            var fixed = imageSize.staticSize();
            Tensor outside = null;
            if (fixed.isPresent()) {
                sizes[a + 2] = index(fixed.getAsLong());
                outside = supplied.notEqualTo(sizes[a + 2]);
                arrangedSizes[window] = index(positions.staticSize().orElseThrow());
                emptyImage |= fixed.getAsLong() == 0;
            } else {
                sizes[a + 2] = supplied;
                long effective = Math.incrementExact(Math.multiplyExact(axis.kernel() - 1, axis.dilation()));
                long padding = Math.multiplyExact(2, axis.padding());
                var span = supplied.add(ScalarValue.int64(padding - effective));
                outside = supplied.lessThan(index(Math.max(0, effective - padding)));
                if (padding != 0) outside = outside.logicalOr(supplied.greaterThan(index(Long.MAX_VALUE - padding)));
                var stride = index(axis.stride());
                var quotient = divide(span, stride);
                if (ceil) quotient = quotient.add(span.notEqualTo(quotient.mul(stride)).cast(DataType.INT64));
                arrangedSizes[window] = quotient.add(ScalarValue.int64(1));
            }
            invalid = invalid == null ? outside : invalid.logicalOr(outside);
            if (transpose) invalid = invalid.logicalOr(arrangedSizes[window].notEqualTo(extent(columns, a + 2)));
            else windowCount = windowCount.mul(arrangedSizes[window]);
        }
        if (transpose) {
            for (int a = 0; a < 2; a++) {
                sizes[a] = spatialSizes.gather(index(a), 0);
                invalid = invalid.logicalOr(sizes[a].notEqualTo(extent(columns, a)));
                var fixed = output.dimension(a).staticSize();
                if (fixed.isPresent()) invalid = invalid.logicalOr(sizes[a].notEqualTo(index(fixed.getAsLong())));
            }
        } else {
            arrangedDimensions[2] = new StaticDimension(kernel);
            sizes[0] = arrangedSizes[0] = extent(columns, 0);
            sizes[1] = arrangedSizes[1] = divide(extent(columns, 1), index(kernel));
            arrangedSizes[2] = index(kernel);
            invalid = invalid.logicalOr(windowCount.notEqualTo(extent(columns, 2)));
        }
        var checked = IndexOps.checkedZero(invalid);
        var type = columns.descriptor().dataType();
        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var zero = Tensor.scalar(ScalarValue.zero(work));
        Tensor value = zero;
        if (!emptyImage) {
            for (int a = 0; a < axes.length; a++)
                samples[a] = foldSamples(axes[a], a, axes.length, output.dimension(a + 2), sizes[a + 2],
                        arrangedDimensions[a + windowAxis], arrangedSizes[a + windowAxis]);
            var workValues = columns.cast(work);
            var arranged = transpose ? workValues : RuntimeShapeOps.reshape(workValues,
                    Tensor.stack(0, arrangedSizes).add(checked), true, Shape.ofDimensions(arrangedDimensions));
            Tensor seen = null, previous = null;
            var offsets = new PatchSample[axes.length];
            offsets:
            for (long step = 0; step < kernel; step++) {
                // Transpose sees the original taps in reverse order because the input lattice is dilated.
                long ordinal = transpose ? kernel - step - 1 : step;
                long digits = ordinal;
                for (int a = axes.length - 1; a >= 0; a--) {
                    offsets[a] = samples[a][(int) (digits % axes[a].kernel())];
                    if (offsets[a] == null) continue offsets;
                    digits /= axes[a].kernel();
                }
                Tensor contribution = transpose ? arranged : arranged.gather(index(ordinal), 2);
                Tensor valid = offsets[0].valid();
                for (int a = 0; a < offsets.length; a++) {
                    contribution = contribution.gather(offsets[a].index(), a + 2);
                    if (a != 0) valid = valid.logicalAnd(offsets[a].valid());
                }
                if (transpose) {
                    value = value.add(Tensor.where(valid, contribution, zero));
                    continue;
                }
                if (previous != null) seen = seen == null ? previous : seen.logicalOr(previous);
                // Assign the first contributor directly, then add in kernel order in the work dtype.
                var sum = seen == null ? contribution : Tensor.where(seen, value.add(contribution), contribution);
                value = Tensor.where(valid, sum, value);
                previous = valid;
            }
        }
        if (value == zero)
            value = new TensorProducer(new Operation.ExpandFromShape(output),
                    List.of(zero, Tensor.stack(0, sizes).add(checked))).output(0);
        else if (transpose)
            value = RuntimeShapeOps.reshape(value, Tensor.stack(0, sizes).add(checked), true, output);
        return work == type ? value : value.cast(type);
    }

    private static PatchSample[] foldSamples(PatchAxis axis, int a, int rank, Dimension imageSize, Tensor size,
                                             Dimension positions, Tensor windows) {
        var samples = new PatchSample[Math.toIntExact(axis.kernel())];
        var shape = Shape.ofDimensions(imageSize);
        var fixed = imageSize.staticSize();
        var coordinate = fixed.isPresent() ? Tensor.iota(shape, 0, DataType.INT64) : RuntimeShapeOps.iota(size, shape);
        var zero = index(0);
        var stride = index(axis.stride());
        for (int k = 0; k < samples.length; k++) {
            long offset = Math.subtractExact(Math.multiplyExact(k, axis.dilation()), axis.padding());
            if (fixed.isPresent()) {
                long first = Math.max(0, Math.ceilDiv(-offset, axis.stride()));
                long last = Math.min(positions.staticSize().orElseThrow() - 1,
                        Math.floorDiv(Math.subtractExact(fixed.getAsLong() - 1, offset), axis.stride()));
                if (first > last) continue;
            }
            var delta = offset == 0 ? coordinate : coordinate.sub(ScalarValue.int64(offset));
            var position = axis.stride() == 1 ? delta : divide(delta, stride);
            var valid = delta.greaterOrEqual(zero).logicalAnd(position.lessThan(windows));
            if (axis.stride() != 1) valid = valid.logicalAnd(delta.equalTo(position.mul(stride)));
            var safe = Tensor.where(valid, position, zero);
            for (int i = 0; i < rank; i++) if (i != a) valid = valid.expandDims(i);
            samples[k] = new PatchSample(safe, valid);
        }
        return samples;
    }
    /**
     * Accumulates volume patches into outputShape, summing overlaps rather than averaging.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold3d"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param outputShape requested reconstructed tensor shape
     * @param window patch kernel, stride, padding and dilation configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor fold3d(Tensor input, Shape outputShape, Window3dAttrs window) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new SpatialOperation.Fold3d(outputShape, window), List.of(input)).output(0);
    }

    /**
     * Accumulates channels-first columns {@code [N, C*blockElements, windows]} into an image.
     * Image and block sizes are runtime INT64 vectors, and padding lists the starts then ends.
     * Overlaps are summed (OR for BOOL), discarding out-of-image contributions.
     * Half-precision inputs accumulate in FLOAT32 and round once at the output.
     * The shape factory supplies fresh descriptors for intermediate tensors with runtime sizes.
     */
    public static Tensor foldColumns(Tensor input, Tensor image, Tensor block, long[] padding, long[] strides,
                                     long[] dilations, IntFunction<Shape> runtimeShape) {
        var descriptor = input.descriptor();
        var inputShape = descriptor.shape();
        if (!inputShape.isRanked() || inputShape.rank() != 3)
            throw new IllegalArgumentException("Column fold requires shape [N, C*blockElements, windows]");
        int spatial = strides.length;
        if (spatial < 2 || spatial > 30 || padding.length != 2 * spatial || dilations.length != spatial)
            throw new IllegalArgumentException("Column fold requires matching geometry with 2 to 30 spatial axes");
        checkFoldSize(image, spatial);
        checkFoldSize(block, spatial);
        var type = descriptor.dataType();
        var narrow = descriptor.narrowInteger().orElse(null);
        var encoded = descriptor.encodedDataType().orElse(null);
        if (type.isFloating() && type.bitWidth() < Short.SIZE || encoded != null && !encoded.unsigned()
                || narrow != null && narrow.bitWidth() < Byte.SIZE)
            throw new IllegalArgumentException("Unsupported column fold dtype: " + descriptor);
        boolean half = type == DataType.FLOAT16 || type == DataType.BFLOAT16;
        // Integer addition in the carrier preserves modular sums at the logical width.
        // UINT32 needs only i32; half precision needs an explicit f32 scatter even after export.
        DataType workType = half ? DataType.FLOAT32
                : type == DataType.BOOL || encoded == EncodedDataType.UINT32 ? DataType.INT32 : type;
        var accumulation = narrow != null || encoded != null || workType != type ? input.cast(workType) : input;

        var zero = index(0);
        var one = index(1);
        // Reshaping also enforces the vector lengths when their extents are unknown.
        image = image.reshape(Shape.of(spatial));
        block = block.reshape(Shape.of(spatial));
        var imageAxes = new Tensor[spatial];
        var blockAxes = new Tensor[spatial];
        var gridAxes = new Tensor[spatial];
        Tensor pixels = one, cells = one, windows = one;
        var valid = Tensor.scalar(ScalarValue.bool(true));
        for (int axis = 0; axis < spatial; axis++) {
            if (padding[axis] < 0 || padding[axis + spatial] < 0 || strides[axis] <= 0 || dilations[axis] <= 0)
                throw new IllegalArgumentException("Column fold requires nonnegative padding and positive strides and dilations");
            var extent = imageAxes[axis] = image.select(0, axis);
            var size = blockAxes[axis] = block.select(0, axis);
            var numerator = extent.add(index(Math.addExact(padding[axis], padding[axis + spatial])))
                    .sub(size.sub(one).mul(index(dilations[axis])).add(one));
            var grid = gridAxes[axis] = Tensor.where(numerator.lessThan(zero), zero, divide(numerator, index(strides[axis])).add(one));
            valid = valid.logicalAnd(extent.greaterOrEqual(zero)).logicalAnd(size.greaterThan(zero));
            pixels = pixels.mul(extent);
            cells = cells.mul(size);
            windows = windows.mul(grid);
        }
        var batch = extent(input, 0);
        var packed = extent(input, 1);
        var inputWindows = extent(input, 2);
        var channels = divide(packed, Tensor.where(cells.greaterThan(zero), cells, one));
        valid = valid.logicalAnd(channels.mul(cells).equalTo(packed)).logicalAnd(windows.equalTo(inputWindows));
        channels = Tensor.where(valid, channels, index(-2)); // Also reject invalid geometry for empty batches.
        var contributions = cells.mul(windows);
        var values = reshape(accumulation, runtimeShape, batch, channels, contributions).permute(2, 0, 1);

        // Each spatial destination is shared by all batches and channels.
        var order = new TensorProducer(new Operation.IotaFromSize(runtimeShape.apply(1)),
                List.of(contributions.expandDims(0))).output(0);
        var cellIndex = divide(order, Tensor.where(windows.greaterThan(zero), windows, one));
        var gridIndex = order.sub(cellIndex.mul(windows));
        var inside = Tensor.scalar(ScalarValue.bool(true));
        var destination = zero;
        var pitch = one;
        for (int axis = spatial - 1; axis >= 0; axis--) {
            var cell = blockAxes[axis];
            var grid = gridAxes[axis];
            var previousCell = divide(cellIndex, Tensor.where(cell.greaterThan(zero), cell, one));
            var previousGrid = divide(gridIndex, Tensor.where(grid.greaterThan(zero), grid, one));
            var offset = cellIndex.sub(previousCell.mul(cell)).mul(index(dilations[axis]));
            var location = gridIndex.sub(previousGrid.mul(grid)).mul(index(strides[axis])).add(offset).sub(index(padding[axis]));
            inside = inside.logicalAnd(location.greaterOrEqual(zero)).logicalAnd(location.lessThan(imageAxes[axis]));
            destination = destination.add(location.mul(pitch));
            pitch = pitch.mul(imageAxes[axis]);
            cellIndex = previousCell;
            gridIndex = previousGrid;
        }
        // Padded contributions go to a disjoint dummy cell, even when their payload is NaN.
        destination = Tensor.where(inside, destination, pixels);
        var accumulator = new TensorProducer(new Operation.FullFromShape(runtimeShape.apply(3),
                ScalarValue.zero(accumulation.descriptor().dataType())),
                List.of(Tensor.stack(0, pixels.add(one), batch, channels))).output(0);
        // Taking the maximum of 0/1 lanes implements OR without a counter that can overflow.
        var reduction = type == DataType.BOOL ? ScatterReduction.MAX : ScatterReduction.ADD;
        var filled = accumulator.scatterNd(destination.expandDims(1), values, reduction);
        var flat = new TensorProducer(new Operation.SliceFromBounds(runtimeShape.apply(3), false, false),
                List.of(filled, zero.expandDims(0), pixels.expandDims(0))).output(0).permute(1, 2, 0);
        var dimensions = new Tensor[spatial + 2];
        dimensions[0] = batch;
        dimensions[1] = channels;
        System.arraycopy(imageAxes, 0, dimensions, 2, spatial);
        var output = reshape(flat, runtimeShape, dimensions);
        if (narrow != null) return new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(output)).output(0);
        if (encoded != null) return new TensorProducer(new IndexOperation.EncodedCast(null, encoded, null,
                true, IndexOperation.CastRounding.UP), List.of(output)).output(0);
        return workType == type ? output : output.cast(type);
    }

    private static void checkFoldSize(Tensor size, int spatial) {
        var descriptor = size.descriptor();
        var shape = descriptor.shape();
        if (descriptor.dataType() != DataType.INT64 || descriptor.hasLogicalFormat() || !shape.isRanked()
                || shape.rank() != 1 || shape.dimension(0).staticSize().orElse(spatial) != spatial)
            throw new IllegalArgumentException("Column fold sizes must be INT64 vectors matching the spatial rank");
    }

    private static Tensor divide(Tensor numerator, Tensor divisor) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(numerator, divisor)).output(0);
    }

    private static Tensor reshape(Tensor data, IntFunction<Shape> runtimeShape, Tensor... dims) {
        return new TensorProducer(new Operation.ReshapeFromShape(runtimeShape.apply(dims.length), true),
                List.of(data, Tensor.stack(0, dims))).output(0);
    }

    private static Tensor extent(Tensor data, int axis) {
        var fixed = data.descriptor().shape().dimension(axis).staticSize();
        return fixed.isPresent() ? index(fixed.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static int normalizeAxis(Tensor input, int axis, boolean fold) {
        int rank = input.descriptor().shape().rank() - (fold ? 1 : 0);
        if (rank < 1) throw new IllegalArgumentException(fold ? "foldAxis requires rank at least 2" : "unfold requires rank at least 1");
        long normalized = axis < 0 ? (long) axis + rank : axis;
        if (normalized < 0 || normalized >= rank)
            throw new IndexOutOfBoundsException("Axis " + axis + " is outside shape rank " + rank);
        return (int) normalized;
    }
}
