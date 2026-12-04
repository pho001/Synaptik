package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialInference;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.DescriptorPool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolReduction;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;

import static io.github.pho001.synaptik.tensor.ops.PoolingOps.index;
import static io.github.pho001.synaptik.tensor.ops.PoolingOps.quotient;

/** N-D window transposes. Routing is shared across batch and channels. */
final class DescriptorPoolAdjoints {
    private DescriptorPoolAdjoints() {}

    static Tensor pullback(Tensor input, Tensor seed, DescriptorPool pool) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        if (pool.reduction() == PoolReduction.MAX || !descriptor.dataType().isFloating() || descriptor.hasLogicalFormat())
            throw new IllegalArgumentException("Expected a floating average or L1 pooling window");
        if (!SpatialInference.infer(pool, List.of(descriptor)).getFirst().equals(seed.descriptor()))
            throw new IllegalArgumentException("Pooling cotangent must match the window output descriptor");
        int rank = shape.rank();
        var inputVolume = RuntimeShapeOps.shape(input, 2, rank).prod();
        var work = descriptor.dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var rows = RuntimeShapeOps.flatten(seed.cast(work), 2);
        var rowsShape = rows.descriptor().shape();
        var rowCount = RuntimeShapeOps.extent(rows, 0);
        var positions = RuntimeShapeOps.extent(rows, 1);
        long taps = 1;
        for (var axis : pool.axes()) taps = Math.multiplyExact(taps, axis.kernel());
        var windows = windows(input, seed, pool, taps, positions);
        var locations = Tensor.where(windows.valid(), windows.addresses(), inputVolume);
        if (pool.reduction() != PoolReduction.L1) {
            var divisor = windows.counted().cast(DataType.INT64).sum(0).maximum(ScalarValue.int64(1));
            rows = rows.div(divisor.cast(work));
        }
        var tapCount = index(taps);
        var expandedShape = Shape.ofDimensions(rowsShape.dimension(0), new StaticDimension(taps), rowsShape.dimension(1));
        var weighted = expand(rows.expandDims(1), Tensor.stack(0, rowCount, tapCount, positions), expandedShape);
        var total = positions.mul(ScalarValue.int64(taps));
        var addressesShape = Shape.ofDimensions(rowsShape.dimension(0), DimensionExpressions.multiply(rowsShape.dimension(1), taps));
        var updateShape = Tensor.stack(0, rowCount, total);
        var indices = expand(RuntimeShapeOps.flatten(locations, 0), updateShape, addressesShape);
        var updates = RuntimeShapeOps.reshape(weighted, updateShape, true, addressesShape);
        var scratch = RuntimeShapeOps.full(Tensor.stack(0, rowCount, inputVolume.add(ScalarValue.int64(1))), ScalarValue.zero(work));
        var collected = scratch.scatterElements(indices, updates, 1, ScatterReduction.ADD);
        var valid = RuntimeShapeOps.slice(collected, index(0).expandDims(0), inputVolume.expandDims(0), index(1).expandDims(0), null);
        var result = RuntimeShapeOps.reshape(valid, RuntimeShapeOps.shape(input), true, shape);
        if (pool.reduction() == PoolReduction.L1) {
            var x = input.cast(work);
            var zero = Tensor.scalar(ScalarValue.zero(work));
            result = Tensor.where(x.greaterThan(zero), result, Tensor.where(x.lessThan(zero), result.neg(), zero));
        }
        return result.cast(descriptor.dataType());
    }

    private record Windows(Tensor addresses, Tensor valid, Tensor counted) {}

    private static Windows windows(Tensor input, Tensor seed, DescriptorPool pool, long taps, Tensor positions) {
        var tap = Tensor.iota(Shape.of(taps), 0, DataType.INT64);
        var position = RuntimeShapeOps.iota(positions);
        var addresses = index(0);
        var pitch = index(1);
        Tensor valid = null, counted = null;
        boolean include = pool.reduction() == PoolReduction.AVERAGE_INCLUDE_PADDING;
        for (int axis = pool.axes().size() + 1; axis >= 2; axis--) {
            var settings = pool.axes().get(axis - 2);
            var source = RuntimeShapeOps.extent(input, axis);
            var output = RuntimeShapeOps.extent(seed, axis);
            var safe = output.maximum(ScalarValue.int64(1));
            var nextPosition = quotient(position, safe);
            var ordinal = position.sub(nextPosition.mul(safe)).mul(ScalarValue.int64(settings.stride()));
            var nextTap = quotient(tap, index(settings.kernel()));
            var offset = tap.sub(nextTap.mul(ScalarValue.int64(settings.kernel()))).mul(ScalarValue.int64(settings.dilation()));
            var sample = offset.expandDims(1).add(ordinal.expandDims(0));
            var padding = padding(pool.padding(), settings, source, output);
            var at = sample.sub(padding.before());
            var inBounds = at.greaterOrEqual(index(0)).logicalAnd(at.lessThan(source));
            addresses = addresses.add(Tensor.where(inBounds, at, index(0)).mul(pitch));
            valid = valid == null ? inBounds : valid.logicalAnd(inBounds);
            if (include) {
                // Ceil may need more physical padding than was declared. It never increases the divisor.
                var declared = at.lessThan(source.add(padding.after()));
                counted = counted == null ? declared : counted.logicalAnd(declared);
            }
            if (axis > 2) {
                tap = nextTap;
                position = nextPosition;
                pitch = pitch.mul(source);
            }
        }
        return new Windows(addresses, valid, include ? counted : valid);
    }

    private record Padding(Tensor before, Tensor after) {}

    private static Padding padding(PoolPadding type, PoolAxis axis, Tensor input, Tensor output) {
        return switch (type) {
            case EXPLICIT -> new Padding(index(axis.before()), index(axis.after()));
            case VALID -> new Padding(index(0), index(0));
            case SAME_UPPER, SAME_LOWER -> {
                var total = output.sub(ScalarValue.int64(1)).mul(ScalarValue.int64(axis.stride()))
                        .add(ScalarValue.int64(axis.effectiveKernel())).sub(input).maximum(ScalarValue.int64(0));
                var half = quotient(total, index(2));
                var extra = total.sub(half);
                yield type == PoolPadding.SAME_UPPER ? new Padding(half, extra) : new Padding(extra, half);
            }
        };
    }

    private static Tensor expand(Tensor value, Tensor sizes, Shape shape) {
        return new TensorProducer(new Operation.ExpandFromShape(shape), List.of(value, sizes)).output(0);
    }
}
