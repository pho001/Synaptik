package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;

import java.util.List;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Sample extension at the boundary of a finite signal. */
public enum SignalBoundary {
    CONSTANT, EDGE, WRAP, SYMMETRIC, REFLECT, ANTISYMMETRIC, ANTISYMMETRIC_REFLECT, SMOOTH, LINE,
    MEAN, MEDIAN, MINIMUM, MAXIMUM;

    Tensor gather(Tensor signal, Tensor indices, long length, double constant) {
        var type = signal.descriptor().dataType();
        var lastIndex = integer(length - 1);
        var clipped = indices.maximum(integer(0)).minimum(lastIndex);
        var inBounds = indices.equalTo(clipped);
        return switch (this) {
            case CONSTANT -> Tensor.where(inBounds, signal.gather(clipped, -1), Tensor.scalar(ScalarValue.float64(constant)).cast(type));
            case EDGE -> signal.gather(clipped, -1);
            case WRAP -> signal.gather(modulo(indices, length), -1);
            case SYMMETRIC, ANTISYMMETRIC -> {
                long period = Math.multiplyExact(2, length);
                var mod = modulo(indices, period);
                var values = signal.gather(mod.minimum(integer(period - 1).sub(mod)), -1);
                yield this == SYMMETRIC ? values : Tensor.where(mod.lessThan(integer(length)), values, values.neg());
            }
            case REFLECT, ANTISYMMETRIC_REFLECT -> {
                if (length == 1) yield signal.gather(clipped, -1);
                long period = Math.multiplyExact(2, length - 1);
                var mod = modulo(indices, period);
                var values = signal.gather(mod.minimum(integer(period).sub(mod)), -1);
                if (this == REFLECT) yield values;
                var first = signal.gather(clipped.mul(ScalarValue.int64(0)), -1);
                var last = signal.gather(clipped.mul(ScalarValue.int64(0)).add(lastIndex), -1);
                var periods = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(period),
                        List.of(indices.sub(mod))).output(0).cast(type);
                var reflected = Tensor.where(mod.lessOrEqual(lastIndex), values, last.add(last).sub(values));
                var offset = last.sub(first).mul(periods);
                var repeated = reflected.add(offset.add(offset));
                var near = indices.greaterOrEqual(lastIndex.neg()).logicalAnd(indices.lessOrEqual(integer(period)));
                var edge = Tensor.where(indices.lessThan(integer(0)), first, last);
                yield Tensor.where(inBounds, values, Tensor.where(near, edge.add(edge).sub(values), repeated));
            }
            case SMOOTH, LINE -> {
                var values = signal.gather(clipped, -1);
                if (length == 1) yield values;
                var left = indices.lessThan(integer(0));
                var edge = Tensor.where(left, integer(0), lastIndex);
                var other = this == LINE ? lastIndex.sub(edge)
                        : Tensor.where(left, integer(1), integer(length - 2));
                var slope = signal.gather(other, -1).sub(signal.gather(edge, -1)).div(other.sub(edge).cast(type));
                yield Tensor.where(inBounds, values, values.add(slope.mul(indices.sub(clipped).cast(type))));
            }
            case MEAN, MEDIAN, MINIMUM, MAXIMUM -> {
                var background = switch (this) {
                    case MEAN -> signal.mean(-1);
                    case MINIMUM -> signal.min(-1);
                    case MAXIMUM -> signal.max(-1);
                    case MEDIAN -> {
                        var sorted = signal.sort(-1);
                        var middle = sorted.select(-1, length / 2);
                        if (length % 2 != 0) yield middle;
                        var half = Tensor.scalar(ScalarValue.float64(.5)).cast(type);
                        yield middle.mul(half).add(sorted.select(-1, length / 2 - 1).mul(half));
                    }
                    default -> throw new AssertionError(this);
                };
                for (int i = 0; i < indices.descriptor().shape().rank(); i++) background = background.expandDims(-1);
                yield Tensor.where(inBounds, signal.gather(clipped, -1), background);
            }
        };
    }

    private static Tensor modulo(Tensor indices, long period) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.MOD, List.of(indices, integer(period))).output(0);
    }
}
