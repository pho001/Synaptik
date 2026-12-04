package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.List;

/** Multilinear sampling followed by grouped cross-correlation, expressed as ordinary tensor operations. */
public final class DeformableConvolutionOps {
    private static final Dimension ONE = new StaticDimension(1);
    private static final Dimension ZERO = new StaticDimension(0);

    private DeformableConvolutionOps() {}

    /**
     * Constructs channels-first N-D deformable cross-correlation. Offsets are ordered by offset group,
     * row-major kernel tap, then spatial axis. Bias and mask are optional; a mask omits the last of those
     * offset channel factors. Pads list all leading widths followed by all trailing widths.
     *
     * @param data input [batch, input channels, spatial...]
     * @param weights kernel [output channels, input channels / groups, kernel...]
     * @param offset sampling offsets [batch, offset groups × kernel volume × spatial rank, output spatial...]
     * @param bias optional output-channel vector (null for zero)
     * @param mask optional modulation [batch, offset groups × kernel volume, output spatial...] (null for one)
     * @param kernelShape optional declared kernel extents (null to use the weight shape)
     * @param strides positive stride per spatial axis
     * @param dilations positive dilation per spatial axis
     * @param pads nonnegative padding before and after each spatial axis
     * @param groups convolution channel group count
     * @param offsetGroups independent offset channel group count
     * @return lazy channels-first result, with the same floating dtype as the inputs
     */
    public static Tensor deformConv(Tensor data, Tensor weights, Tensor offset, Tensor bias, Tensor mask,
                                    long[] kernelShape, long[] strides, long[] dilations, long[] pads,
                                    long groups, long offsetGroups) {
        var type = data.descriptor().dataType();
        require(type.isFloating() && sameType(type, weights) && sameType(type, offset)
                && (bias == null || sameType(type, bias)) && (mask == null || sameType(type, mask)),
                "operands must have the same floating dtype");
        var input = shape(data);
        var weight = shape(weights);
        var offsets = shape(offset);
        var masks = mask == null ? null : shape(mask);
        int rank = input.rank() - 2;
        require(rank > 0 && weight.rank() == input.rank() && offsets.rank() == input.rank()
                && (masks == null || masks.rank() == input.rank()), "data, weights, offsets and mask must have matching spatial ranks");
        require(bias == null || shape(bias).rank() == 1, "bias must be a vector");
        require(groups > 0 && offsetGroups > 0, "group counts must be positive");
        require(strides.length == rank && dilations.length == rank && pads.length == 2 * rank
                && (kernelShape == null || kernelShape.length == rank), "geometry must match the spatial rank");

        var batch = input.dimension(0);
        var inputChannels = input.dimension(1);
        var outputChannels = weight.dimension(0);
        var weightChannels = weight.dimension(1);
        var outputPerGroup = DimensionExpressions.floorDivide(outputChannels, groups);
        var inputPerOffsetGroup = DimensionExpressions.floorDivide(inputChannels, offsetGroups);
        var check = check(ZERO, inputChannels, DimensionExpressions.multiply(weightChannels, groups), "weight input channels");
        check = check(check, outputChannels, DimensionExpressions.multiply(outputPerGroup, groups), "output channels / group");
        check = check(check, inputChannels, DimensionExpressions.multiply(inputPerOffsetGroup, offsetGroups), "input channels / offset_group");
        check = check(check, batch, offsets.dimension(0), "offset batch size");
        if (masks != null) check = check(check, batch, masks.dimension(0), "mask batch size");
        if (bias != null) check = check(check, outputChannels, shape(bias).dimension(0), "bias length");

        var inputSpatial = spatial(input);
        var outputSpatial = spatial(offsets);
        var kernelSpatial = spatial(weight);
        for (int i = 0; i < rank; i++) {
            require(strides[i] > 0 && dilations[i] > 0 && pads[i] >= 0 && pads[i + rank] >= 0,
                    "strides and dilations must be positive and pads nonnegative");
            var k = kernelSpatial[i];
            if (kernelShape != null) {
                var declared = new StaticDimension(kernelShape[i]);
                check = check(check, k, declared, "kernel_shape axis " + i);
                kernelSpatial[i] = k = declared;
            }
            require(k.staticSize().orElse(1) > 0, "kernel extents must be positive");
            if (!k.isStatic()) {
                var positive = DimensionExpressions.addConstant(DimensionExpressions.clampedShift(k, -1), 1);
                check = check(check, k, positive, "kernel axis " + i + " must be positive");
            }
            long padding = Math.addExact(pads[i], pads[i + rank]);
            var expected = outputExtent(inputSpatial[i], k, padding, strides[i], dilations[i]);
            check = check(check, expected, outputSpatial[i], "offset spatial axis " + i);
            if (masks != null) check = check(check, outputSpatial[i], masks.dimension(i + 2), "mask spatial axis " + i);
        }

        var kernelSize = product(kernelSpatial);
        var outputSize = product(outputSpatial);
        var offsetGroup = new StaticDimension(offsetGroups);
        var group = new StaticDimension(groups);
        var maskChannels = DimensionExpressions.multiply(kernelSize, offsetGroups);
        check = check(check, DimensionExpressions.multiply(maskChannels, rank), offsets.dimension(1), "offset channels");
        if (masks != null) check = check(check, maskChannels, masks.dimension(1), "mask channels");

        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var domain = product(inputSpatial);
        var planes = DimensionExpressions.multiply(batch, offsetGroups);
        // Flatten only the indexed rows; each gather shares coordinates across an entire offset group.
        var rows = data.reshape(Shape.ofDimensions(batch, offsetGroup, inputPerOffsetGroup, domain))
                .permute(0, 1, 3, 2).reshape(Shape.ofDimensions(DimensionExpressions.multiply(planes, domain), inputPerOffsetGroup));
        var shifts = offset.reshape(Shape.ofDimensions(batch, offsetGroup, kernelSize, new StaticDimension(rank), outputSize));
        var sampled = sample(data, cast(rows, work), shifts, batch, offsetGroup, planes, inputSpatial,
                kernelSpatial, kernelSize, outputSpatial, outputSize, strides, dilations, pads, work);
        if (mask != null) {
            sampled = sampled.mul(cast(mask, work).reshape(Shape.ofDimensions(batch, offsetGroup, kernelSize, outputSize, ONE)));
        }

        // Reassemble ordinary channel order before splitting by convolution group: group boundaries
        // need not align with offset-group boundaries. The contraction axis is (channel, tap).
        var contraction = DimensionExpressions.multiply(weightChannels, kernelSize);
        var left = sampled.permute(0, 3, 1, 4, 2)
                .reshape(Shape.ofDimensions(DimensionExpressions.add(batch, check), outputSize, group, contraction))
                .permute(0, 2, 1, 3);
        var right = cast(weights, work).reshape(Shape.ofDimensions(group, outputPerGroup, contraction)).permute(0, 2, 1);
        var result = new TensorProducer(new LinearOperation.Matmul(), List.of(left, right)).output(0).permute(0, 1, 3, 2);
        var output = offsets.dimensions().toArray(Dimension[]::new);
        output[0] = batch;
        output[1] = outputChannels;
        result = result.reshape(Shape.ofDimensions(output));
        if (bias != null) {
            Arrays.fill(output, ONE);
            output[1] = outputChannels;
            result = result.add(cast(bias, work).reshape(Shape.ofDimensions(output)));
        }
        return cast(result, type);
    }

    private static Tensor sample(Tensor data, Tensor rows, Tensor shifts, Dimension batch, Dimension offsetGroups,
                                 Dimension planes, Dimension[] input, Dimension[] kernel, Dimension kernelSize,
                                 Dimension[] output, Dimension outputSize, long[] strides, long[] dilations, long[] pads,
                                 DataType work) {
        var widths = new Dimension[input.length];
        for (int i = 0; i < widths.length; i++) {
            // min(input extent, 2): a singleton has one possible neighbor and an empty axis has none.
            widths[i] = DimensionExpressions.rangeLength(DimensionExpressions.clampedShift(input[i], -2), 0, input[i], 0, 1);
        }
        var corners = product(widths);
        var keys = iota(planes).reshape(Shape.ofDimensions(batch, offsetGroups, ONE, ONE, ONE));
        var floatZero = Tensor.scalar(ScalarValue.float64(0));
        var floatOne = Tensor.scalar(ScalarValue.float64(1));
        Tensor coefficient = null;
        for (int i = 0; i < input.length; i++) {
            // Form the integer window origin before adding the floating offset.
            Tensor base = pads[i] == 0 ? null : integer(-pads[i]);
            if (!ONE.equals(output[i])) {
                var positions = along(grid(iota(output[i]), output, outputSize, i), 1, 2);
                var strided = scale(positions, strides[i]);
                base = base == null ? strided : base.add(strided);
            }
            if (!ONE.equals(kernel[i])) {
                var taps = along(grid(iota(kernel[i]), kernel, kernelSize, i), 0, 2);
                var dilated = scale(taps, dilations[i]);
                base = base == null ? dilated : base.add(dilated);
            }
            var position = cast(shifts.select(3, i), DataType.FLOAT64);
            if (base != null) position = position.add(base.cast(DataType.FLOAT64));
            var samples = position.expandDims(-1);
            if (!ONE.equals(widths[i])) {
                var length = extent(data, i + 2);
                var lane = iota(widths[i]);
                var known = input[i].staticSize();
                var lastStart = known.isPresent()
                        ? integer(known.getAsLong() - widths[i].staticSize().orElseThrow())
                        : length.sub(extent(lane, 0));
                var floor = position.floor();
                // Clamp to a complete in-bounds neighborhood. The triangular weights below
                // give out-of-range points zero contribution, also at fractional borders.
                var atEnd = floor.greaterOrEqual(lastStart.cast(DataType.FLOAT64));
                var interior = floor.greaterThan(floatZero).logicalAnd(atEnd.logicalNot());
                var start = Tensor.where(atEnd, lastStart, Tensor.where(interior, floor, floatZero).cast(DataType.INT64));
                var neighbor = start.expandDims(-1).add(grid(lane, widths, corners, i));
                keys = keys.mul(length).add(neighbor);
                samples = samples.sub(neighbor.cast(DataType.FLOAT64));
            }
            // A singleton axis always indexes zero and contributes just the weight at zero.
            var factor = floatOne.sub(samples.abs()).maximum(floatZero);
            coefficient = coefficient == null ? factor : coefficient.mul(factor);
        }
        var weight = cast(coefficient, work).expandDims(-1);
        var values = rows.gather(keys, 0);
        // A zero coefficient cannot import a NaN or infinity from an unrelated neighbor.
        var zero = Tensor.scalar(ScalarValue.zero(work));
        var result = Tensor.where(weight.greaterThan(zero), values.mul(weight), zero);
        return ONE.equals(corners) ? result.squeeze(4) : result.sum(4);
    }

    private static Dimension outputExtent(Dimension input, Dimension kernel, long padding, long stride, long dilation) {
        var known = kernel.staticSize();
        if (known.isPresent()) {
            long reach = Math.multiplyExact(known.getAsLong() - 1, dilation);
            return DimensionExpressions.ceilingDivide(DimensionExpressions.clampedShift(input, Math.subtractExact(padding, reach)), stride);
        }
        return DimensionExpressions.rangeLength(DimensionExpressions.multiply(kernel, dilation), -dilation, input, padding, stride);
    }

    private static Dimension check(Dimension checks, Dimension expected, Dimension supplied, String label) {
        if (expected.equals(supplied)) return checks;
        require(!expected.isStatic() || !supplied.isStatic(), label + ": expected " + expected + ", got " + supplied);
        return DimensionExpressions.add(checks, DimensionExpressions.equalityCheck(expected, supplied));
    }

    private static Tensor cast(Tensor tensor, DataType type) {
        return sameType(type, tensor) ? tensor : tensor.cast(type);
    }

    private static boolean sameType(DataType type, Tensor tensor) {
        return tensor.descriptor().dataType() == type;
    }

    private static Shape shape(Tensor tensor) {
        return tensor.descriptor().shape();
    }

    private static Dimension[] spatial(Shape shape) {
        return shape.dimensions().subList(2, shape.rank()).toArray(Dimension[]::new);
    }

    private static Dimension product(Dimension[] extents) {
        var result = ONE;
        for (var extent : extents) result = DimensionExpressions.multiply(result, extent);
        return result;
    }

    private static Tensor extent(Tensor source, int axis) {
        var known = shape(source).dimension(axis).staticSize();
        return known.isPresent() ? integer(known.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(source)).output(0).squeeze(0);
    }

    private static Tensor grid(Tensor vector, Dimension[] extents, Dimension size, int axis) {
        if (extents.length == 1) return vector;
        return along(vector, axis, extents.length).expand(Shape.ofDimensions(extents)).reshape(Shape.ofDimensions(size));
    }

    private static Tensor along(Tensor vector, int axis, int rank) {
        var dims = new Dimension[rank];
        Arrays.fill(dims, ONE);
        dims[axis] = shape(vector).dimension(0);
        return vector.reshape(Shape.ofDimensions(dims));
    }

    private static Tensor iota(Dimension size) {
        return Tensor.iota(Shape.ofDimensions(size), 0, DataType.INT64);
    }

    private static Tensor scale(Tensor values, long factor) {
        return factor == 1 ? values : values.mul(ScalarValue.int64(factor));
    }

    private static Tensor integer(long value) {
        return Tensor.scalar(ScalarValue.int64(value));
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException("DeformConv " + message);
    }
}
