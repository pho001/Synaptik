package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;

/** Half-open arithmetic progressions with descriptor-derived or runtime lengths. */
public final class RangeOps {
    private RangeOps() {}

    /**
     * Returns {@code start + i * step} up to, but not including, {@code limit}.
     * All three inputs must be matching ordinary numeric scalars. An opposite-direction
     * step produces an empty vector; zero and overflowing lengths are rejected. Floating
     * operands must be finite, and floating values are generated in FLOAT64 before casting back.
     */
    public static Tensor range(Tensor start, Tensor limit, Tensor step) {
        var type = requireScalars(start, limit, step);
        if (type.isFloating()) return floatingRange(start, limit, step, type, DataType.FLOAT64);
        var literalStart = literal(start);
        var literalLimit = literal(limit);
        var literalStep = literal(step);
        if (literalStep != null) {
            long increment = int64(literalStep);
            if (increment == 0) throw new IllegalArgumentException("Range step must be nonzero");
            if (literalStart != null && literalLimit != null) {
                var zero = new StaticDimension(0);
                return descriptorRange(start, zero, int64(literalStart), limit, zero, int64(literalLimit), increment);
            }
            if (type == DataType.INT64 && increment == 1 && literalStart != null && int64(literalStart) == 0)
                return RuntimeShapeOps.iota(limit.maximum(integer(0)));
        }
        return integerRange(start, limit, step, type);
    }

    /** Returns a floating range with explicit FLOAT32 or FLOAT64 arithmetic for generating its values. */
    public static Tensor range(Tensor start, Tensor limit, Tensor step, DataType workingType) {
        var type = requireScalars(start, limit, step);
        if (!type.isFloating() || workingType != DataType.FLOAT32 && workingType != DataType.FLOAT64)
            throw new IllegalArgumentException("Floating Range requires floating operands and FLOAT32 or FLOAT64 working precision");
        return floatingRange(start, limit, step, type, workingType);
    }

    /** Builds an integer range with bounds proven as an extent plus a signed offset. */
    public static Tensor descriptorRange(Tensor start, Dimension startExtent, long startOffset,
                                         Tensor limit, Dimension limitExtent, long limitOffset, long step) {
        var length = DimensionExpressions.rangeLength(startExtent, startOffset, limitExtent, limitOffset, step);
        return new TensorProducer(new IndexOperation.DescriptorRange(Shape.ofDimensions(length), step),
                List.of(start, limit)).output(0);
    }

    private static DataType requireScalars(Tensor start, Tensor limit, Tensor step) {
        var descriptor = start.descriptor();
        var type = descriptor.dataType();
        if (!descriptor.shape().equals(Shape.scalar()) || !descriptor.equals(limit.descriptor())
                || !descriptor.equals(step.descriptor()) || descriptor.hasLogicalFormat()
                || !type.isIntegral() && !type.isFloating())
            throw new IllegalArgumentException("Range requires matching ordinary numeric scalars");
        return type;
    }

    private static Tensor integerRange(Tensor start, Tensor limit, Tensor step, DataType type) {
        boolean narrow = type == DataType.INT32;
        var first = narrow ? start.cast(DataType.INT64) : start;
        var last = narrow ? limit.cast(DataType.INT64) : limit;
        var delta = narrow ? step.cast(DataType.INT64) : step;
        var zero = integer(0);
        var one = integer(1);
        var ascending = delta.greaterThan(zero);
        var low = Tensor.where(ascending, first, last);
        var high = Tensor.where(ascending, last, first);
        var magnitude = Tensor.where(ascending, delta, zero.sub(delta));
        var divisor = magnitude.maximum(one);
        var remaining = high.sub(low).sub(one);
        var quotient = narrow ? divide(remaining, divisor) : unsignedQuotient(remaining, magnitude, divisor);
        var count = Tensor.where(high.greaterThan(low), quotient.add(one), zero);
        // Lengths in [2^63, 2^64-1] have their sign bit set and fail iota's extent check.
        var extent = Tensor.where(delta.notEqualTo(zero), count, integer(-1));
        var result = RuntimeShapeOps.iota(extent).mul(delta).add(first);
        return narrow ? result.cast(type) : result;
    }

    private static Tensor unsignedQuotient(Tensor remaining, Tensor magnitude, Tensor divisor) {
        // Divide half of the unsigned distance minus one, then double the quotient.
        // This estimate is at most one too small; correct it using the unsigned residual.
        var zero = integer(0);
        var two = integer(2);
        var min = integer(Long.MIN_VALUE);
        var hasHighBit = remaining.lessThan(zero);
        var lowBits = Tensor.where(hasHighBit, remaining.sub(min), remaining);
        var half = divide(lowBits, two).add(Tensor.where(hasHighBit, integer(1L << 62), zero));
        var estimate = divide(half, divisor).mul(two);
        var residual = remaining.sub(estimate.mul(divisor));
        var increment = residual.lessThan(zero).logicalOr(residual.greaterOrEqual(divisor));
        var quotient = estimate.add(increment.cast(DataType.INT64));
        // The unsigned magnitude of Long.MIN_VALUE is 2^63.
        return Tensor.where(magnitude.equalTo(min), hasHighBit.cast(DataType.INT64), quotient);
    }

    private static Tensor floatingRange(Tensor start, Tensor limit, Tensor step, DataType type, DataType work) {
        var first = literal(start);
        var last = literal(limit);
        var delta = literal(step);
        var indices = first != null && last != null && delta != null
                ? Tensor.iota(Shape.of(floatingCount(float64(first), float64(last), float64(delta))), 0, DataType.INT64)
                : RuntimeShapeOps.iota(floatingCount(cast(start, DataType.FLOAT64), cast(limit, DataType.FLOAT64),
                        cast(step, DataType.FLOAT64)));
        return cast(cast(indices, work).mul(cast(step, work)).add(cast(start, work)), type);
    }

    private static long floatingCount(double start, double limit, double step) {
        if (!Double.isFinite(start) || !Double.isFinite(limit) || !Double.isFinite(step) || step == 0)
            throw new IllegalArgumentException("Range bounds and nonzero step must be finite");
        if (!(step > 0 ? limit > start : limit < start)) return 0;
        double difference = limit - start;
        double ratio = Double.isInfinite(difference) ? limit / step - start / step : difference / step;
        double count = Math.max(1, Math.ceil(ratio));
        if (count >= 0x1p63) throw new IllegalArgumentException("Range length exceeds INT64");
        return (long) count;
    }

    private static Tensor floatingCount(Tensor start, Tensor limit, Tensor step) {
        var zero = Tensor.scalar(ScalarValue.float64(0));
        var invalid = start.isInf().logicalOr(start.isNaN()).logicalOr(limit.isInf()).logicalOr(limit.isNaN())
                .logicalOr(step.isInf()).logicalOr(step.isNaN()).logicalOr(step.equalTo(zero));
        var advances = limit.greaterThan(start).logicalAnd(step.greaterThan(zero))
                .logicalOr(limit.lessThan(start).logicalAnd(step.lessThan(zero)));
        var difference = limit.sub(start);
        var ratio = Tensor.where(difference.isInf(), limit.div(step).sub(start.div(step)), difference.div(step));
        var count = Tensor.where(advances, ratio.ceil().maximum(1.), zero);
        invalid = invalid.logicalOr(count.greaterOrEqual(Tensor.scalar(ScalarValue.float64(0x1p63))));
        var validCount = Tensor.where(invalid, zero, count).cast(DataType.INT64);
        return checkedExtent(validCount, invalid);
    }

    private static Tensor checkedExtent(Tensor count, Tensor invalid) {
        // Keep the invalidity check as a value dependency. A negative sentinel would
        // look like a valid empty interval if the iota were expressed as a half-open range.
        var check = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0);
        return count.add(check);
    }

    private static ScalarValue literal(Tensor value) {
        return value.provenance().map(p -> p.producer().operation() instanceof Operation.Full full ? full.value() : null)
                .orElse(null);
    }

    private static long int64(ScalarValue value) {
        return CastValueConversions.convert(value, DataType.INT64).int64Value();
    }

    private static Tensor cast(Tensor input, DataType type) {
        return input.descriptor().dataType() == type ? input : input.cast(type);
    }

    private static double float64(ScalarValue value) {
        return CastValueConversions.convert(value, DataType.FLOAT64).float64Value();
    }

    private static Tensor divide(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(left, right)).output(0);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
