package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialInference;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.DescriptorPool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.MaxUnpool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;

import static io.github.pho001.synaptik.tensor.ops.PoolingOps.index;
import static io.github.pho001.synaptik.tensor.ops.PoolingOps.quotient;

/** Tensor compositions for Lp pooling and indexed max unpooling. */
public final class ExtraPoolingOps {
    private ExtraPoolingOps() {}

    /** Reduces powers of magnitudes over the specified pooling windows, then takes the p-th root. */
    public static Tensor lpPool(Tensor input, DescriptorPool geometry, double p) {
        if (geometry.reduction() != PoolReduction.L1) {
            throw new IllegalArgumentException("LpPool requires L1 window reduction geometry");
        }
        var type = input.descriptor().dataType();
        var work = floatingWork(input, p);
        // The window primitive already takes the magnitude when p == 1.
        var powers = p == 1 ? work : powers(work, p);
        var sum = new TensorProducer(geometry, List.of(powers)).output(0);
        return root(sum, p).cast(type);
    }

    /** Computes one p-norm per batch and channel, retaining singleton spatial dimensions. */
    public static Tensor globalLpPool(Tensor input, double p) {
        int rank = input.descriptor().shape().rank();
        if (rank < 3) throw new IllegalArgumentException("GlobalLpPool requires at least one spatial axis");
        var axes = new int[rank - 2];
        for (int i = 0; i < axes.length; i++) axes[i] = i + 2;
        var type = input.descriptor().dataType();
        var sum = powers(floatingWork(input, p), p).sum(axes, true);
        return root(sum, p).cast(type);
    }

    /**
     * Places the pooled values at their flattened indices. Duplicate locations retain the last value.
     * @param input pooled values
     * @param indices matching INT64 tensor of canonical flattened indices
     * @param target tensor supplying only the desired shape, or null for inferred output
     * @param geometry unpool geometry and whether a target is supplied
     * @return unpooled tensor with unwritten values set to zero
     */
    public static Tensor maxUnpool(Tensor input, Tensor indices, Tensor target, MaxUnpool geometry) {
        if (geometry.explicitShape() != (target != null)) throw new IllegalArgumentException("Expected matching unpool target geometry");
        return new TensorProducer(geometry, target == null ? List.of(input, indices) : List.of(input, indices, target)).output(0);
    }

    /** Routes each cotangent only to the last entry that actually wrote its unpooled coordinate. */
    public static Tensor maxUnpoolAdjoint(Tensor input, Tensor indices, Tensor target, Tensor cotangent, MaxUnpool geometry) {
        if (geometry.explicitShape() != (target != null)) throw new IllegalArgumentException("Expected matching unpool target geometry");
        var descriptors = target == null ? List.of(input.descriptor(), indices.descriptor())
                : List.of(input.descriptor(), indices.descriptor(), target.descriptor());
        var result = SpatialInference.infer(geometry, descriptors).getFirst();
        if (!result.equals(cotangent.descriptor()))
            throw new IllegalArgumentException("MaxUnpool cotangent must match the output descriptor");
        var inputShape = input.descriptor().shape();
        var inputSizes = RuntimeShapeOps.shape(input);
        var indexSizes = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(indices), inputSizes);
        var flat = Shape.ofDimensions(RuntimeShapeOps.elementCount(inputShape));
        var address = RuntimeShapeOps.reshape(indices, indexSizes.prod().expandDims(0), true, flat);
        var outputSizes = RuntimeShapeOps.shape(cotangent);
        var outputCount = outputSizes.prod();
        var capacity = outputCount;
        var locations = address;
        if (target != null && !result.shape().equals(SpatialInference.unpoolIndexSpace(inputShape, geometry))) {
            var rest = address;
            var position = index(0);
            var pitch = index(1);
            capacity = index(1);
            Tensor inside = null;
            for (int axis = inputShape.rank() - 1; axis >= 0; axis--) {
                var extent = RuntimeShapeOps.extent(input, axis);
                if (axis >= 2) {
                    var settings = geometry.axes().get(axis - 2);
                    extent = extent.mul(ScalarValue.int64(settings.stride()))
                            .add(ScalarValue.int64(settings.kernel() - settings.stride())).maximum(ScalarValue.int64(0));
                }
                var radix = extent.maximum(ScalarValue.int64(1));
                var next = quotient(rest, radix);
                var at = rest.sub(next.mul(radix));
                var width = RuntimeShapeOps.extent(cotangent, axis);
                var fits = at.lessThan(width);
                inside = inside == null ? fits : inside.logicalAnd(fits);
                position = position.add(at.mul(pitch));
                capacity = capacity.mul(extent);
                if (axis > 0) {
                    pitch = pitch.mul(width);
                    rest = next;
                }
            }
            locations = Tensor.where(inside, position, outputCount);
        }
        var invalid = address.lessThan(index(0)).logicalOr(address.greaterOrEqual(capacity)).any();
        locations = locations.add(IndexOps.checkedZero(invalid));
        var ordinals = RuntimeShapeOps.iota(inputSizes.prod(), flat).add(ScalarValue.int64(1));
        var writers = RuntimeShapeOps.full(outputCount.add(ScalarValue.int64(1)).expandDims(0), ScalarValue.int64(0))
                .scatterElements(locations, ordinals, 0, ScatterReduction.MAX);
        var selected = locations.lessThan(outputCount).logicalAnd(writers.gather(locations, 0).equalTo(ordinals));
        var zero = Tensor.scalar(ScalarValue.zero(result.dataType()));
        var upstream = Tensor.concat(0, RuntimeShapeOps.flatten(cotangent, 0).squeeze(0), zero.expandDims(0));
        var gradient = Tensor.where(selected, upstream.gather(locations, 0), zero);
        return RuntimeShapeOps.reshape(gradient, inputSizes, true, inputShape);
    }

    private static Tensor floatingWork(Tensor input, double p) {
        var type = input.descriptor().dataType();
        if (!type.isFloating() || !Double.isFinite(p) || p <= 0) {
            throw new IllegalArgumentException("Lp pooling requires floating input and a positive finite p");
        }
        return input.cast(type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32);
    }

    private static Tensor powers(Tensor work, double p) {
        if (p == 2) return work.mul(work);
        var magnitude = work.abs();
        return p == 1 ? magnitude : magnitude.pow(exponent(work, p));
    }

    private static Tensor root(Tensor sum, double p) {
        if (p == 1) return sum;
        return p == 2 ? sum.sqrt() : sum.pow(exponent(sum, 1 / p));
    }

    private static Tensor exponent(Tensor work, double value) {
        return Tensor.scalar(work.descriptor().dataType() == DataType.FLOAT64
                ? ScalarValue.float64(value) : ScalarValue.float32((float) value));
    }
}
