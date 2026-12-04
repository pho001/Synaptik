package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.List;

/** Shape-preserving-rank transformations for image tensors. */
public final class ImageShapeOps {
    private ImageShapeOps() {}

    /** Centers each selected axis in a fixed target extent, padding with zeros or cropping as needed. */
    public static Tensor centerCropPad(Tensor input, long[] sizes, int... axes) {
        var shape = input.descriptor().shape();
        var selected = selectedAxes(shape, axes);
        if (sizes.length != selected.length) throw new IllegalArgumentException("Expected one target size per axis");
        if (selected.length == 0) return input;
        var before = new Long[shape.rank()];
        var after = new Long[shape.rank()];
        Arrays.fill(before, 0L);
        Arrays.fill(after, 0L);
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        boolean fixed = true;
        for (int i = 0; i < selected.length; i++) {
            int axis = selected[i];
            long size = sizes[i];
            if (size < 0) throw new IllegalArgumentException("Target sizes must be nonnegative");
            var extent = shape.dimension(axis).staticSize();
            if (extent.isEmpty()) fixed = false;
            else {
                long delta = size - extent.getAsLong();
                before[axis] = delta / 2;
                after[axis] = delta - before[axis];
            }
            dimensions[axis] = new StaticDimension(size);
        }
        if (!fixed) return runtime(input, vector(sizes), selected, Shape.ofDimensions(dimensions));
        var zero = Tensor.scalar(ScalarValue.zero(input.descriptor().dataType()));
        return new TensorProducer(new IndexOperation.BoundaryPad(List.of(before), List.of(after),
                IndexOperation.PadMode.CONSTANT), List.of(input, zero)).output(0);
    }

    /**
     * Centers the selected axes in sizes supplied at execution time. Size order follows {@code axes};
     * the shape descriptor must preserve non-selected axes and declare the result extents on selected axes.
     * An odd difference puts the extra crop or pad at the end of the axis.
     */
    public static Tensor centerCropPad(Tensor input, Tensor sizes, int[] axes, Shape outputShape) {
        var shape = input.descriptor().shape();
        var selected = selectedAxes(shape, axes);
        var sizeShape = sizes.descriptor().shape();
        if (!sizes.descriptor().dataType().isIntegral() || !sizeShape.isRanked() || sizeShape.rank() != 1
                || sizeShape.dimension(0).staticSize().orElse(selected.length) != selected.length)
            throw new IllegalArgumentException("Expected one integer target size per axis");
        if (outputShape.rank() != shape.rank()) throw new IllegalArgumentException("Output rank must match input rank");
        var changed = new boolean[shape.rank()];
        for (int axis : selected) changed[axis] = true;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (!changed[axis] && !shape.dimension(axis).equals(outputShape.dimension(axis)))
                throw new IllegalArgumentException("Center crop/pad cannot change an unselected extent");
        }
        if (sizeShape.dimension(0).staticSize().isPresent()) {
            if (selected.length == 0) return input;
        } else {
            sizes = sizes.reshape(Shape.of(selected.length));
        }
        return runtime(input, sizes.cast(DataType.INT64), selected, outputShape);
    }

    private static Tensor runtime(Tensor input, Tensor sizes, int[] axes, Shape outputShape) {
        var constant = IndexOperation.PadMode.CONSTANT;
        var fill = Tensor.scalar(ScalarValue.zero(input.descriptor().dataType()));
        if (axes.length == 0) {
            // Preserve a live size-vector length check even for an empty axis selection.
            var empty = Tensor.full(Shape.of(0), ScalarValue.int64(0));
            return new TensorProducer(new Operation.PadFromSizes(outputShape, constant, true),
                    List.of(input, fill, sizes, empty)).output(0);
        }
        var positions = vector(Arrays.stream(axes).asLongStream().toArray());
        var extents = new TensorProducer(new IndexOperation.ShapeOf(0, input.descriptor().shape().rank()), List.of(input)).output(0);
        // Cap invalid signed values at -1: cropping past the extent is invalid, without arithmetic overflow.
        var delta = sizes.maximum(integer(-1)).sub(extents.gather(positions, 0));
        var before = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE,
                List.of(delta, integer(2))).output(0);
        var pads = Tensor.concat(0, before, delta.sub(before));
        return new TensorProducer(new Operation.PadFromSizes(outputShape, constant, true),
                List.of(input, fill, pads, positions)).output(0);
    }

    private static int[] selectedAxes(Shape shape, int[] axes) {
        var selected = axes.clone();
        var seen = new boolean[shape.rank()];
        for (int i = 0; i < selected.length; i++) {
            int axis = shape.normalizeAxis(selected[i]);
            if (seen[axis]) throw new IllegalArgumentException("Duplicate center crop/pad axis: " + axis);
            selected[i] = axis;
            seen[axis] = true;
        }
        return selected;
    }

    private static Tensor vector(long[] values) {
        return Tensor.stack(0, Arrays.stream(values).mapToObj(ImageShapeOps::integer).toArray(Tensor[]::new));
    }

    private static Tensor integer(long value) {
        return Tensor.scalar(ScalarValue.int64(value));
    }
}
