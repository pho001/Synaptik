package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.ExtentChecks;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;

/** Signed or unsigned 8-bit channel-first convolution with canonical INT32 accumulation. */
public final class QuantizedConvolutionOps {
    // Every centered product is at most 255², including unsigned inputs.
    // Reserve the full signed INT32 bias in the binary64 exact-integer range.
    private static final long EXACT_TERMS = ((1L << 53) - (1L << 31)) / (255L * 255L);
    private static final StaticDimension ONE = new StaticDimension(1);

    private QuantizedConvolutionOps() {}

    /** Convolves centered operands and returns the exact signed INT32 result (modulo 2^32 on overflow). */
    public static Tensor convolutionInteger(Tensor data, Tensor weights, Tensor dataZero, Tensor weightZero,
                                            SpatialOperation.Convolution geometry) {
        return accumulated(data, weights, dataZero, weightZero, null, geometry, new ExtentChecks(Dimension::equals));
    }

    /** Convolves centered operands, adds an optional INT32 bias, then rescales and saturates the result. */
    public static Tensor qLinearConvolution(Tensor data, Tensor dataScale, Tensor dataZero,
                                           Tensor weights, Tensor weightScale, Tensor weightZero,
                                           Tensor outputScale, Tensor outputZero, Tensor bias,
                                           SpatialOperation.Convolution geometry) {
        var checks = new ExtentChecks(Dimension::equals);
        requireScale(dataScale, dataZero, checks);
        requireScale(weightScale, weightZero, checks);
        requireScale(outputScale, outputZero, checks);
        var output = narrow(outputZero);
        int rank = geometry.axes().size() + 2;
        weights = geometryRank(weights, rank);
        var ratio = scalarParameter(dataScale, checks)
                .mul(channelParameter(weightScale, weights, rank, 1, checks))
                .div(scalarParameter(outputScale, checks));
        var offset = scalarParameter(outputZero, checks).cast(DataType.FLOAT64);
        var sum = accumulated(data, weights, dataZero, weightZero, bias, geometry, checks);
        var shifted = sum.cast(DataType.FLOAT64).mul(ratio.cast(DataType.FLOAT64)).add(offset);
        var integral = shifted.round().maximum((double) output.minValue()).minimum((double) output.maxValue()).cast(DataType.INT32);
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(output), List.of(integral)).output(0);
    }

    private static Tensor accumulated(Tensor data, Tensor weights, Tensor dataZero, Tensor weightZero,
                                      Tensor bias, SpatialOperation.Convolution geometry, ExtentChecks checks) {
        narrow(data);
        narrow(weights);
        require(geometry.bias() == (bias != null), "Integer convolution bias disagrees with its geometry");
        int rank = geometry.axes().size() + 2;
        data = geometryRank(data, rank);
        weights = geometryRank(weights, rank);
        var wShape = weights.descriptor().shape();
        checkContraction(weights, wShape, checks);
        if (bias != null) {
            require(bias.descriptor().dataType() == DataType.INT32 && !bias.descriptor().hasLogicalFormat(),
                    "QLinearConv bias must be INT32 with one value per output channel");
            bias = alignVector(geometryRank(bias, 1), weights, checks, "QLinearConv bias must have one value per output channel")
                    .cast(DataType.FLOAT64);
        }
        var x = centered(data, dataZero, false, checks);
        var w = centered(weights, weightZero, true, checks);
        var checked = checks.checkedZero();
        if (checked != null) w = ExtentChecks.checkedView(w, wShape, RuntimeShapeOps.shape(weights), checked);
        return new TensorProducer(geometry, bias == null ? List.of(x, w) : List.of(x, w, bias)).output(0)
                .cast(DataType.INT64).cast(DataType.INT32);
    }

    private static Tensor geometryRank(Tensor operand, int rank) {
        var shape = operand.descriptor().shape();
        if (shape.isRanked()) {
            require(shape.rank() == rank, "Integer convolution operand must have rank " + rank);
            return operand;
        }
        // Geometry fixes the rank, not the extents. Check the actual shape vector
        // before giving the operand a descriptor with that rank.
        var length = Tensor.full(Shape.of(1), ScalarValue.int64(rank));
        var extents = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(operand), length, true, Shape.of(rank));
        return RuntimeShapeOps.reshape(operand, extents, true);
    }

    private static void checkContraction(Tensor weights, Shape shape, ExtentChecks checks) {
        long capacity = EXACT_TERMS;
        boolean symbolic = false;
        for (int axis = 1; axis < shape.rank(); axis++) {
            var fixed = shape.dimension(axis).staticSize();
            if (fixed.isEmpty()) symbolic = true;
            else {
                long extent = fixed.getAsLong();
                if (extent == 0) return;
                capacity /= extent;
            }
        }
        if (!symbolic) {
            require(capacity > 0, "Integer convolution kernel contraction exceeds exact accumulation");
            return;
        }
        var remaining = Tensor.scalar(ScalarValue.int64(capacity));
        Tensor exceeds = null, nonempty = null;
        for (int axis = 1; axis < shape.rank(); axis++) if (!shape.dimension(axis).isStatic()) {
            var extent = RuntimeShapeOps.extent(weights, axis);
            var outside = extent.greaterThan(remaining);
            var positive = extent.greaterThan(Tensor.scalar(ScalarValue.int64(0)));
            exceeds = exceeds == null ? outside : exceeds.logicalOr(outside);
            nonempty = nonempty == null ? positive : nonempty.logicalAnd(positive);
            // Diminishing the positive budget instead of multiplying extents
            // cannot overflow, even with independently declared empty shapes.
            var divisor = extent.maximum(ScalarValue.int64(1));
            remaining = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(remaining, divisor)).output(0);
        }
        checks.reject(exceeds.logicalAnd(nonempty));
    }

    private static Tensor centered(Tensor data, Tensor zero, boolean filter, ExtentChecks checks) {
        var result = data.cast(DataType.FLOAT64);
        if (zero == null) return result;
        require(narrow(data) == narrow(zero), "Input and zero point must have the same dtype");
        var wide = zero.cast(DataType.FLOAT64);
        return result.sub(filter ? channelParameter(wide, data, data.descriptor().shape().rank(), 0, checks)
                : scalarParameter(wide, checks));
    }

    private static void requireScale(Tensor scale, Tensor zero, ExtentChecks checks) {
        var shape = scale.descriptor().shape();
        var offset = zero.descriptor().shape();
        var message = "QLinearConv scale must be FLOAT32 with the same shape as the zero point";
        require(scale.descriptor().dataType() == DataType.FLOAT32
                && (!shape.isRanked() || shape.rank() <= 1) && (!offset.isRanked() || offset.rank() <= 1), message);
        if (shape.isRanked() && offset.isRanked()) require(shape.rank() == offset.rank(), message);
        else checks.reject(parameterRank(scale).notEqualTo(parameterRank(zero)));
    }

    private static Tensor parameterRank(Tensor parameter) {
        var shape = parameter.descriptor().shape();
        return shape.isRanked() ? Tensor.scalar(ScalarValue.int64(shape.rank()))
                : RuntimeShapeOps.extent(RuntimeShapeOps.shape(parameter), 0);
    }

    private static NarrowInteger narrow(Tensor tensor) {
        return tensor.descriptor().narrowInteger().filter(format -> format.bitWidth() == 8)
                .orElseThrow(() -> new IllegalArgumentException("Integer convolution requires INT8 or UINT8"));
    }

    private static Tensor scalarParameter(Tensor parameter, ExtentChecks checks) {
        var shape = parameter.descriptor().shape();
        var message = "Expected a scalar quantization parameter";
        if (!shape.isRanked()) {
            checks.reject(parameterRank(parameter).greaterThan(Tensor.scalar(ScalarValue.int64(1))));
            var sizes = Tensor.full(Shape.of(0), ScalarValue.int64(0));
            return RuntimeShapeOps.reshape(parameter, sizes, true, Shape.scalar());
        }
        require(shape.rank() <= 1, message);
        if (shape.rank() == 0) return parameter;
        checks.match(parameter, 0, ONE, Tensor.scalar(ScalarValue.int64(1)), message);
        return parameter.reshape(Shape.scalar());
    }

    private static Tensor channelParameter(Tensor parameter, Tensor filters, int rank, int axis, ExtentChecks checks) {
        var shape = parameter.descriptor().shape();
        if (shape.isRanked() && shape.rank() == 0) return parameter;
        var vector = shape.isRanked()
                ? alignVector(parameter, filters, checks, "Expected scalar or one quantization parameter per output channel")
                : runtimeChannelVector(parameter, filters, checks);
        var axes = new Dimension[rank];
        Arrays.fill(axes, ONE);
        axes[axis] = vector.descriptor().shape().dimension(0);
        return vector.reshape(Shape.ofDimensions(axes));
    }

    private static Tensor runtimeChannelVector(Tensor parameter, Tensor filters, ExtentChecks checks) {
        var sizes = RuntimeShapeOps.shape(parameter);
        var rank = RuntimeShapeOps.extent(sizes, 0);
        var width = sizes.prod(0);
        var channels = RuntimeShapeOps.extent(filters, 0);
        // A scalar broadcasts; a vector (even a one-element vector) must match the output channels.
        checks.reject(rank.greaterThan(Tensor.scalar(ScalarValue.int64(1)))
                .logicalOr(rank.notEqualTo(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(width.notEqualTo(channels))));
        var vector = RuntimeShapeOps.reshape(parameter, width.expandDims(0), true);
        var target = Shape.ofDimensions(filters.descriptor().shape().dimension(0));
        return new TensorProducer(new Operation.ExpandFromShape(target), List.of(vector, channels.expandDims(0))).output(0);
    }

    private static Tensor alignVector(Tensor vector, Tensor filters, ExtentChecks checks, String message) {
        var actual = vector.descriptor().shape();
        var filter = filters.descriptor().shape();
        require(actual.isRanked() && actual.rank() == 1 && filter.isRanked() && filter.rank() >= 3, message);
        var extent = filter.dimension(0);
        if (actual.dimension(0).equals(extent)) return vector;
        var size = RuntimeShapeOps.extent(filters, 0);
        checks.match(vector, 0, extent, size, message);
        return ExtentChecks.checkedView(vector, Shape.ofDimensions(extent), size.expandDims(0), null);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
