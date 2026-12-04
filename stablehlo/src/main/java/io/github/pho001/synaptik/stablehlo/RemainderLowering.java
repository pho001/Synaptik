package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.stream.IntStream;
import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;
import static io.github.pho001.synaptik.stablehlo.NumericCasts.*;

/** Remainders without integer traps or a target-specific floating-point remainder call. */
final class RemainderLowering {
    private RemainderLowering() {}

    static Value lower(MlirContext c, Value left, Value right, TensorDescriptor out, boolean truncating) {
        Value x = c.broadcast(left, out.shape()), y = c.broadcast(right, out.shape());
        if (!out.dataType().isFloating()) return integral(c, x, y, truncating);
        if (out.dataType().bitWidth() < Short.SIZE) {
            x = c.work(x);
            y = c.work(y);
        }
        return floating(c, x, y, truncating);
    }

    private static Value integral(MlirContext c, Value x, Value y, boolean truncating) {
        var type = x.dataType();
        Value zero = c.zero(type, Shape.scalar());
        Value one = c.one(type, Shape.scalar());
        Value negativeOne = c.number(type, -1, Shape.scalar());
        // An integer zero divisor is unspecified by ONNX; choose zero. MIN_VALUE % -1 is
        // mathematically zero too, but lowering a signed remainder directly may overflow.
        Value unit = or(c, c.compare("EQ", y, zero), c.compare("EQ", y, negativeOne));
        Value remainder = c.binary("remainder", x, c.select(unit, one, y));
        if (truncating) return remainder;
        Value differentSigns = c.binary("xor", c.compare("LT", x, zero), c.compare("LT", y, zero));
        Value correct = and(c, differentSigns, c.compare("NE", remainder, zero));
        return c.binary("add", remainder, c.select(correct, y, zero));
    }

    private static Value floating(MlirContext c, Value x, Value y, boolean truncating) {
        DataType type = x.dataType();
        Format f = format(type);
        long signBit = 1L << (f.width() - 1);
        long magnitudeMask = signBit - 1;
        Value xBits = bits(c, x), yBits = bits(c, y);
        Value a = mask(c, xBits, magnitudeMask), b = mask(c, yBits, magnitudeMask);
        Value infinity = u(c, (long) f.maxExponent() << f.fraction());
        Value zero = u(c, 0);
        Value invalid = or(c, c.compare("GE", a, infinity),
                or(c, c.compare("GT", b, infinity), c.compare("EQ", b, zero)));
        Value reduce = and(c, not(c, invalid), c.compare("GE", a, b));
        Value magnitude = c.select(reduce, positiveRemainder(c, a, b, reduce, f), a);
        if (!truncating) {
            Value differentSigns = c.compare("NE", mask(c, xBits, signBit), mask(c, yBits, signBit));
            Value correct = and(c, differentSigns, c.compare("NE", magnitude, zero));
            // One rounded subtraction supplies the floor correction, including +infinity
            // for an infinite divisor. Lift very small lanes first: some CPUs flush denormals.
            magnitude = c.select(correct, complement(c, b, magnitude, type, f), magnitude);
        }
        Value sign = mask(c, truncating ? xBits : yBits, signBit);
        return c.select(invalid, c.number(type, Double.NaN, Shape.scalar()), fromBits(c, or(c, magnitude, sign), type));
    }

    private static Value complement(MlirContext c, Value divisor, Value remainder, DataType type, Format f) {
        // At or above the cutoff even the previous representable value differs by a normal
        // amount, and a subnormal remainder cannot affect rounding. Below it, move the
        // exponent in bits so the operands and any nonzero difference are normal.
        Value small = c.compare("LT", divisor, u(c, (long) (f.fraction() + 3) << f.fraction()));
        Value shift = c.integer(f.fraction() + 1L);
        Value b = c.select(small, scaleMagnitude(c, divisor, shift, f), divisor);
        Value r = c.select(small, scaleMagnitude(c, remainder, shift, f), remainder);
        Value difference = c.binary("subtract", c.work(fromBits(c, b, type)), c.work(fromBits(c, r, type)));
        Value raw = mask(c, bits(c, c.convert(difference, type)), (1L << (f.width() - 1)) - 1);
        return c.select(small, scaleMagnitude(c, raw, c.integer(-f.fraction() - 1L), f), raw);
    }

    private static Value scaleMagnitude(MlirContext c, Value magnitude, Value shift, Format f) {
        Normalized value = normalize(c, magnitude, f);
        Value exponent = c.select(c.compare("EQ", magnitude, u(c, 0)), c.integer(1),
                c.binary("add", value.exponent(), shift));
        return encodeMagnitude(c, value.significand(), exponent, f);
    }

    private record Normalized(Value significand, Value exponent) {}

    private static Value positiveRemainder(MlirContext c, Value a, Value b, Value reduce, Format f) {
        Normalized x = normalize(c, a, f), y = normalize(c, b, f);
        Value zero = u(c, 0);
        Value divisor = c.select(reduce, y.significand(), u(c, 1));
        // Normalized nonzero significands have the same width, so at most one subtraction
        // is needed before consuming the exponent gap. Inactive lanes start at zero.
        Value dividend = c.select(reduce, x.significand(), zero);
        Value seed = c.select(c.compare("GE", dividend, divisor), c.binary("subtract", dividend, divisor), dividend);
        Value gap = c.select(c.compare("NE", seed, zero),
                c.binary("subtract", x.exponent(), y.exponent()), c.integer(0));

        // Reduce (seed * 2^gap) modulo the divisor, taking the largest shifts that fit
        // in ui64 without losing bits. No floating division or rounded quotient is used.
        int chunkBits = Long.SIZE - (f.fraction() + 1);
        Value chunk = c.integer(chunkBits), noShift = c.integer(0);
        var axes = IntStream.range(0, gap.shape().rank()).boxed().toList();
        Value maxGap = c.reduce(gap, axes, "maximum", ScalarValue.int64(0));
        Value count = c.binary("divide", c.binary("add", maxGap, c.integer(chunkBits - 1)), chunk);
        Value remainder = c.forLoop(count, List.of(seed), (iteration, carry) -> {
            Value remaining = c.binary("subtract", gap, c.binary("multiply", iteration, chunk));
            Value step = c.binary("minimum", chunk, c.binary("maximum", noShift, remaining));
            return List.of(c.binary("remainder", shl(c, carry.getFirst(), step), divisor));
        }).getFirst();
        return encodeMagnitude(c, remainder, y.exponent(), f);
    }

    private static Normalized normalize(MlirContext c, Value magnitude, Format f) {
        long hiddenBit = 1L << f.fraction();
        Value exponent = c.convertRaw(shr(c, magnitude, f.fraction()), "i64");
        Value fraction = mask(c, magnitude, hiddenBit - 1);
        Value subnormal = c.compare("EQ", exponent, c.integer(0));
        Value shift = c.select(subnormal, normalizationShift(c, fraction, f), c.integer(0));
        Value significand = c.select(subnormal, shl(c, fraction, shift), or(c, fraction, u(c, hiddenBit)));
        return new Normalized(significand, c.binary("subtract", c.binary("maximum", exponent, c.integer(1)), shift));
    }

    private static Value encodeMagnitude(MlirContext c, Value significand, Value exponent, Format f) {
        Value zero = c.integer(0);
        Value shift = normalizationShift(c, significand, f);
        Value encodedExponent = c.binary("subtract", exponent, shift);
        // Stop left-shifting at the smallest normal exponent; a subnormal divisor
        // can instead require a right shift. Those discarded bits are exactly zero.
        Value netShift = c.binary("minimum", shift, c.binary("subtract", exponent, c.integer(1)));
        Value scaled = c.select(c.compare("GE", netShift, zero),
                shl(c, significand, c.binary("maximum", netShift, zero)),
                shr(c, significand, c.binary("maximum", c.unary("negate", netShift), zero)));
        Value fraction = mask(c, scaled, (1L << f.fraction()) - 1);
        Value encoded = or(c, fraction, shl(c, c.convertRaw(c.binary("maximum", encodedExponent, zero), "ui64"), f.fraction()));
        return c.select(c.compare("EQ", significand, u(c, 0)), u(c, 0), encoded);
    }

    private static Value normalizationShift(MlirContext c, Value significand, Format f) {
        Value leadingZeros = c.convertRaw(c.unary("count_leading_zeros", significand), "i64");
        return c.binary("subtract", leadingZeros, c.integer(Long.SIZE - 1 - f.fraction()));
    }

    private static Value fromBits(MlirContext c, Value bits, DataType type) {
        Value raw = c.convertRaw(bits, "i" + type.bitWidth());
        return c.oneRaw("bitcast_convert", List.of(raw), MlirContext.elementType(type), bits.shape(), "");
    }
}
