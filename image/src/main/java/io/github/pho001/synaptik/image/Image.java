package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.AffineGridOps;
import io.github.pho001.synaptik.tensor.ops.DetectionOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.ops.ImageShapeOps;
import io.github.pho001.synaptik.tensor.ops.RoiOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.WindowOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** Image geometry, sampling and detection operations on dense tensor expressions. */
public final class Image {
    private Image() {}

    /** Samples a channels-first image at normalized grid coordinates. */
    public static Tensor gridSample(Tensor input, Tensor grid, GridSampleOps.Mode mode,
                                    GridSampleOps.Padding padding, boolean alignCorners) {
        return GridSampleOps.sample(input, grid, mode, padding, alignCorners);
    }

    /** Builds the normalized grid of batched affine transforms from descriptor extents. */
    public static Tensor affineGrid(Tensor theta, Dimension batch, List<Dimension> spatial, boolean alignCorners) {
        return AffineGridOps.grid(theta, batch, spatial, alignCorners);
    }

    /** Builds the normalized grid from runtime INT64 sizes {@code [N, C, spatial...]}. */
    public static Tensor affineGrid(Tensor theta, Tensor size, int spatialRank, boolean alignCorners) {
        return AffineGridOps.grid(theta, size, spatialRank, alignCorners, RuntimeShapeOps::iota);
    }

    /** Crops or zero-pads around the center, placing the extra cell of an odd difference at the end. */
    public static Tensor centerCropPad(Tensor input, long[] sizes, int... axes) {
        var selected = axes.length == 0 ? ResizeGeometry.allAxes(input.descriptor().shape()) : axes;
        return ImageShapeOps.centerCropPad(input, sizes, selected);
    }

    /** Crops or zero-pads around the center to runtime sizes on the selected axes. */
    public static Tensor centerCropPad(Tensor input, Tensor sizes, int... axes) {
        var before = input.descriptor().shape();
        var selected = axes.length == 0 ? ResizeGeometry.allAxes(before) : ResizeGeometry.selectedAxes(before, axes);
        var dims = before.dimensions().toArray(Dimension[]::new);
        for (int axis : selected) dims[axis] = DimensionExpressions.unknown(0, Optional.empty());
        return ImageShapeOps.centerCropPad(input, sizes, selected, Shape.ofDimensions(dims));
    }

    /** Order of packed channels and spatial offsets. */
    public enum ChannelPacking { BLOCK_FIRST, CHANNEL_FIRST }

    /** Distributes packed channels across a square spatial block in each NCHW cell. */
    public static Tensor depthToSpace(Tensor input, long block, ChannelPacking packing) {
        var shape = rearrangementInput(input, packing);
        var target = channelPackingShape(shape, block, true);
        if (block == 1) return input;
        var unit = new StaticDimension(block);
        Dimension n = shape.dimension(0), h = shape.dimension(2), w = shape.dimension(3), channels = target.dimension(1);
        var pixels = packing == ChannelPacking.BLOCK_FIRST
                ? input.reshape(Shape.ofDimensions(n, unit, unit, channels, h, w)).permute(0, 3, 4, 1, 5, 2)
                : input.reshape(Shape.ofDimensions(n, channels, unit, unit, h, w)).permute(0, 1, 4, 2, 5, 3);
        return pixels.reshape(target);
    }

    /** Packs square spatial blocks into channels, validating that both spatial extents divide exactly. */
    public static Tensor spaceToDepth(Tensor input, long block, ChannelPacking packing) {
        var shape = rearrangementInput(input, packing);
        var target = channelPackingShape(shape, block, false);
        if (block == 1) return input;
        var unit = new StaticDimension(block);
        Dimension n = shape.dimension(0), c = shape.dimension(1), h = target.dimension(2), w = target.dimension(3);
        var blocks = input.reshape(Shape.ofDimensions(n, c, h, unit, w, unit));
        var packed = packing == ChannelPacking.BLOCK_FIRST ? blocks.permute(0, 3, 5, 1, 2, 4) : blocks.permute(0, 1, 3, 5, 2, 4);
        return packed.reshape(target);
    }

    /** Checks NCHW block geometry, retaining symbolic exact division of the affected extents. */
    public static Shape channelPackingShape(Shape shape, long block, boolean depthToSpace) {
        if (block <= 0 || shape.isRanked() && shape.rank() != 4)
            throw new IllegalArgumentException("Spatial channel rearrangement requires NCHW and a positive block size");
        long area = Math.multiplyExact(block, block);
        if (!shape.isRanked()) return runtimeShape(4);
        if (block == 1) return shape;
        Dimension n = shape.dimension(0), c = shape.dimension(1), h = shape.dimension(2), w = shape.dimension(3);
        return depthToSpace
                ? Shape.ofDimensions(n, DimensionExpressions.exactDivide(c, new StaticDimension(area)),
                        DimensionExpressions.multiply(h, block), DimensionExpressions.multiply(w, block))
                : Shape.ofDimensions(n, DimensionExpressions.multiply(c, area),
                        DimensionExpressions.exactDivide(h, new StaticDimension(block)), DimensionExpressions.exactDivide(w, new StaticDimension(block)));
    }

    private static Shape rearrangementInput(Tensor input, ChannelPacking packing) {
        Objects.requireNonNull(packing, "packing");
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) throw new IllegalArgumentException("Spatial channel rearrangement requires a known NCHW rank");
        return shape;
    }

    /** Aligns NCHW regions using bilinear sampling, reducing by average or by maximum weighted corner. */
    public static Tensor roiAlign(Tensor input, Tensor boxes, Tensor batchIndices, long outputHeight, long outputWidth,
                                  float spatialScale, long samplingRatio, boolean halfPixel, boolean max) {
        return RoiOps.align(input, boxes, batchIndices, outputHeight, outputWidth, spatialScale, samplingRatio, halfPixel, max);
    }

    /** Max-pools NCHW regions with the supplied spatial scale and pooled dimensions. */
    public static Tensor maxRoiPool(Tensor input, Tensor boxes, long outputHeight, long outputWidth, float spatialScale) {
        return RoiOps.pool(input, boxes, outputHeight, outputWidth, spatialScale);
    }

    /** Selects detection rows {@code [batch, class, box]} by score, breaking ties by lower box index. */
    public static Tensor nonMaxSuppression(Tensor boxes, Tensor scores, Tensor maxOutputBoxesPerClass,
                                           Tensor iouThreshold, Optional<Tensor> scoreThreshold, boolean centerPointBox) {
        return DetectionOps.nonMaxSuppression(boxes, scores, maxOutputBoxesPerClass, iouThreshold, scoreThreshold, centerPointBox);
    }

    /** Folds columns into a channels-first image, summing overlapping contributions. */
    public static Tensor foldColumns(Tensor columns, Tensor imageSize, Tensor blockSize, long[] padding,
                                     long[] strides, long[] dilations) {
        return WindowOps.foldColumns(columns, imageSize, blockSize, padding, strides, dilations, Image::runtimeShape);
    }

    private static Shape runtimeShape(int rank) {
        var dimensions = new Dimension[rank];
        Arrays.setAll(dimensions, ignored -> DimensionExpressions.unknown(0, Optional.empty()));
        return Shape.ofDimensions(dimensions);
    }
}
