package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.function.UnaryOperator;

/** Arithmetic and numeric conversion of logical encodings represented by dense native lanes. */
public final class EncodedOps {
    private EncodedOps() {}

    /** Converts from or to an encoded element type. For an ordinary target pass its dtype instead. */
    public static Tensor cast(Tensor input, EncodedDataType encoding, DataType ordinary, boolean saturate, CastRounding rounding) {
        var source = input.descriptor().encodedDataType().orElse(null);
        if (source == encoding) return encoding == null ? input.cast(ordinary) : input;
        if (encoding != null && input.descriptor().narrowInteger().isPresent()) input = input.cast(DataType.INT32);
        return new TensorProducer(new IndexOperation.EncodedCast(source, encoding, encoding == null ? ordinary : null,
                saturate, rounding), List.of(input)).output(0);
    }

    /**
     * Returns the exact binary32 values denoted by these six-bit codes in the target format.
     * Unlike a numeric FP6 conversion, this keeps every code, including the sign of zero.
     * An exact cast of the result to the target FP6 element type completes the reinterpretation.
     */
    public static Tensor reinterpretFloat6Values(Tensor input, EncodedDataType target) {
        var source = input.descriptor().encodedDataType().orElse(null);
        if (source == null || source.bitWidth() != 6 || target.bitWidth() != 6)
            throw new IllegalArgumentException("Reinterpretation requires two six-bit float formats");
        var value = cast(input, null, DataType.FLOAT32, true, CastRounding.UP);
        if (source == target) return value;
        var f32 = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var u32 = new TensorDescriptor(EncodedDataType.UINT32, Shape.scalar());
        var bits = decode(bitCast(value, f32, u32));
        var negative = bits.greaterOrEqual(Tensor.scalar(ScalarValue.int64(1L << 31)));
        var absoluteBits = new TensorProducer(ElementwiseOperation.Bitwise.AND,
                List.of(bits, Tensor.scalar(ScalarValue.int64(Integer.MAX_VALUE)))).output(0);

        int fraction = source.finiteFloatFractionBits(), bias = source.finiteFloatExponentBias();
        // One division keeps the binary32 exponent and the explicit bits of an FP6 normal significand.
        var normal = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(1L << (23 - fraction)),
                List.of(absoluteBits)).output(0).sub(ScalarValue.int64((127L - bias) << fraction));
        var subnormal = value.abs().mul(ScalarValue.float32(Math.scalb(1f, bias + fraction - 1))).cast(DataType.INT64);
        var code = Tensor.where(normal.greaterOrEqual(Tensor.scalar(ScalarValue.int64(1L << fraction))), normal, subnormal);

        fraction = target.finiteFloatFractionBits();
        bias = target.finiteFloatExponentBias();
        var expandedBits = code.add(ScalarValue.int64((127L - bias) << fraction))
                .mul(ScalarValue.int64(1L << (23 - fraction)));
        var normalValue = bitCast(encode(expandedBits, EncodedDataType.UINT32), u32, f32);
        var subnormalValue = code.cast(DataType.FLOAT32).mul(ScalarValue.float32(Math.scalb(1f, 1 - bias - fraction)));
        var absolute = Tensor.where(code.lessThan(Tensor.scalar(ScalarValue.int64(1L << fraction))), subnormalValue, normalValue);
        return Tensor.where(negative, absolute.neg(), absolute);
    }

    private static Tensor bitCast(Tensor input, TensorDescriptor source, TensorDescriptor target) {
        return new TensorProducer(new IndexOperation.LogicalBitCast(source, target), List.of(input)).output(0);
    }

    /** Applies an unsigned arithmetic, comparison or bitwise operation to two UINT32 or UINT64 operands. */
    public static Tensor unsignedBinary(Tensor left, Tensor right, UnsignedKind kind) {
        return new TensorProducer(new IndexOperation.UnsignedBinary(unsigned(left), kind), List.of(left, right)).output(0);
    }

    /** Returns zero for a zero unsigned lane and one otherwise, preserving the logical format. */
    public static Tensor unsignedSign(Tensor input) {
        var format = unsigned(input);
        var zero = encode(Tensor.scalar(ScalarValue.int64(0)), format);
        return encode(unsignedBinary(input, zero, UnsignedKind.EQUAL).logicalNot(), format);
    }

    /** Complements only the declared logical bits of each unsigned lane. */
    public static Tensor unsignedNot(Tensor input) {
        var format = unsigned(input);
        var ones = encode(Tensor.scalar(ScalarValue.int64(-1)), format);
        return unsignedBinary(input, ones, UnsignedKind.XOR);
    }

    /** Contracts matching unsigned tensors with vector and batch promotion and modulo the logical lane width. */
    public static Tensor unsignedMatMul(Tensor left, Tensor right) {
        var format = unsigned(left);
        if (format != unsigned(right)) throw new IllegalArgumentException("Unsigned MatMul operands must have the same format");
        return encode(decode(left).matmul(decode(right)), format);
    }

    /** Converts to signed keys whose ascending order is the unsigned order. */
    public static Tensor unsignedOrderKey(Tensor input) {
        var raw = decode(input);
        return unsigned(input) == EncodedDataType.UINT64 ? flipSign(raw) : raw;
    }

    /** Restores the original logical unsigned bits from a key. */
    public static Tensor unsignedOrderValue(Tensor key, EncodedDataType format) {
        return encode(format == EncodedDataType.UINT64 ? flipSign(key) : key, format);
    }

    /** Computes an exact truncating unsigned mean using the supplied element count and matching sum reduction. */
    public static Tensor unsignedMean(Tensor values, Tensor elements, UnaryOperator<Tensor> sum) {
        var format = unsigned(values);
        var divisor = elements.maximum(ScalarValue.int64(1));
        var raw = decode(values);
        var quotient = decode(unsignedBinary(values, encode(divisor, format), UnsignedKind.DIV));
        var remainder = raw.sub(quotient.mul(divisor));
        // The sum of floor(x/n) fits an unsigned lane. The sum of remainders fits the dense host ABI.
        var carried = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE,
                List.of(sum.apply(remainder), divisor)).output(0);
        return encode(sum.apply(quotient).add(carried), format);
    }

    static boolean isUnsigned(Tensor value) {
        return value.descriptor().encodedDataType().filter(EncodedDataType::unsigned).isPresent();
    }

    static Tensor unsignedMean(Tensor input, int[] axes, boolean keep) {
        if (axes.length == 0) return input;
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) {
            var coordinates = new Tensor[axes.length];
            for (int i = 0; i < coordinates.length; i++) coordinates[i] = Tensor.scalar(ScalarValue.int64(axes[i]));
            return RuntimeShapeOps.reduce(input, Tensor.stack(0, coordinates), Operation.ReduceKind.MEAN, keep, true);
        }
        Tensor dynamic = null;
        long fixed = 1;
        for (int axis : axes) {
            var size = shape.dimension(axis).staticSize();
            if (size.isPresent()) fixed = Math.multiplyExact(fixed, size.getAsLong());
            else {
                var extent = RuntimeShapeOps.extent(input, axis);
                dynamic = dynamic == null ? extent : extent.mul(dynamic);
            }
        }
        var count = dynamic == null ? Tensor.scalar(ScalarValue.int64(fixed))
                : fixed == 1 ? dynamic : dynamic.mul(ScalarValue.int64(fixed));
        return unsignedMean(input, count, operand -> operand.sum(axes, keep));
    }

    /** Raises a numeric base to an unsigned exponent, including exponents with bit 63 set. */
    public static Tensor unsignedPower(Tensor base, Tensor exponent) {
        var raw = decode(exponent);
        if (unsigned(exponent) == EncodedDataType.UINT32)
            return new TensorProducer(ElementwiseOperation.NumericBinary.POWER, List.of(base, raw)).output(0);
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var high = raw.lessThan(zero);
        var odd = new TensorProducer(ElementwiseOperation.Bitwise.AND, List.of(raw, one)).output(0).greaterThan(zero);
        var half = decode(unsignedBinary(exponent, encode(one, EncodedDataType.UINT64), UnsignedKind.SHIFT_RIGHT));
        var signedExponent = Tensor.where(high, half, raw);
        var result = new TensorProducer(ElementwiseOperation.NumericBinary.POWER, List.of(base, signedExponent)).output(0);
        var square = result.mul(result);
        return Tensor.where(high, Tensor.where(odd, square.mul(base), square), result);
    }

    private static Tensor flipSign(Tensor value) {
        return new TensorProducer(ElementwiseOperation.Bitwise.XOR,
                List.of(value, Tensor.scalar(ScalarValue.int64(Long.MIN_VALUE)))).output(0);
    }

    private static Tensor decode(Tensor value) { return cast(value, null, DataType.INT64, true, CastRounding.UP); }
    private static Tensor encode(Tensor value, EncodedDataType encoding) { return cast(value, encoding, null, true, CastRounding.UP); }

    private static EncodedDataType unsigned(Tensor value) {
        return value.descriptor().encodedDataType().filter(EncodedDataType::unsigned)
                .orElseThrow(() -> new IllegalArgumentException("Expected a UINT32 or UINT64 tensor"));
    }
}
