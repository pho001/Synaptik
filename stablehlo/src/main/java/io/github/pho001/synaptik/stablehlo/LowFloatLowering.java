package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;

import java.util.List;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/** Casts between numeric values and integer codes, without requiring backend support for low floats. */
final class LowFloatLowering {
    private static final int F64_FRACTION = 52;
    private static final int F64_BIAS = 1023;
    private static final int F64_SPECIAL = 2047;
    private static final long F64_IMPLICIT = 1L << F64_FRACTION;
    private static final long F64_FRACTION_MASK = F64_IMPLICIT - 1;
    private static final long F64_NAN = 0x7ff8_0000_0000_0000L;
    private static final long F64_INFINITY = 0x7ff0_0000_0000_0000L;

    private LowFloatLowering() {}

    static Value encode(MlirContext c, Value input, EncodedDataType format, boolean saturate, CastRounding rounding) {
        Value x = NumericCasts.cast(c, input, DataType.FLOAT64);
        Value raw = bitcast(c, x, "i64");
        Value exponent = and(c, shift(c, "shift_right_logical", raw, F64_FRACTION), F64_SPECIAL);
        Value fraction = and(c, raw, F64_FRACTION_MASK);
        Value special = c.compare("EQ", exponent, c.integer(F64_SPECIAL));
        if (format == EncodedDataType.FLOAT8E8M0) {
            return encodeExponent(c, exponent, fraction, special, saturate, rounding);
        }

        Format f = format(format);
        Value negative = c.compare("LT", raw, c.integer(0));
        Value nan = c.binary("and", special, c.compare("NE", fraction, c.integer(0)));
        int minimumNormalExponent = F64_BIAS + 1 - f.bias;
        Value roundedExponent = c.binary("maximum", exponent, c.integer(minimumNormalExponent));
        Value discard = c.binary("add", c.integer(F64_FRACTION - f.fraction),
                c.binary("subtract", roundedExponent, exponent));
        // For a low subnormal the quantization step stays constant at the minimum normal's ULP.
        // A source f64 subnormal is below the first midpoint of every signed target format.
        // Clamp only the machine shift; any value needing more than 53 discarded bits rounds to zero.
        Value shift = c.binary("minimum", discard, c.integer(F64_FRACTION + 1));
        Value significand = c.binary("or", fraction, c.integer(F64_IMPLICIT));
        Value truncated = c.binary("shift_right_logical", significand, shift);
        Value half = c.binary("shift_left", c.integer(1), c.binary("subtract", shift, c.integer(1)));
        Value remainder = c.binary("and", significand,
                c.binary("subtract", shift(c, "shift_left", half, 1), c.integer(1)));
        Value increment = c.binary("or", c.compare("GT", remainder, half),
                c.binary("and", c.compare("EQ", remainder, half), c.compare("NE", and(c, truncated, 1), c.integer(0))));
        Value rounded = c.select(c.compare("LE", discard, c.integer(F64_FRACTION + 1)),
                c.binary("add", truncated, c.convertRaw(increment, "i64")), c.integer(0));
        // The leading significand bit supplies exponent field 1; a rounding carry increments that field.
        Value code = c.binary("add", shift(c, "shift_left",
                c.binary("subtract", roundedExponent, c.integer(minimumNormalExponent)), f.fraction), rounded);
        Value overflow = c.compare("GT", code, c.integer(f.maxFinite));
        if (saturate || f.finiteOnly()) {
            code = c.select(overflow, c.integer(f.maxFinite), code);
        } else if (f.unsignedZero()) {
            code = c.select(overflow, c.integer(f.nanCode), code);
        } else {
            code = c.select(overflow, c.integer(f.maxFinite + 1), code);
        }
        Value sign = c.select(negative, c.integer(f.signBit), c.integer(0));
        if (f.unsignedZero()) {
            sign = c.select(c.compare("EQ", code, c.integer(0)), c.integer(0), sign);
        }
        return c.convertRaw(c.select(nan, c.integer(f.nanCode), c.binary("or", code, sign)), "i32");
    }

    static Value decode(MlirContext c, Value input, EncodedDataType format, DataType target) {
        Value code = c.convertRaw(input, "i64");
        if (format == EncodedDataType.FLOAT8E8M0) {
            Value bits = exponentBits(c, c.binary("add", code, c.integer(F64_BIAS - 127)));
            return NumericCasts.cast(c, bitcast(c, c.select(c.compare("EQ", code, c.integer(0xff)),
                    c.integer(F64_NAN), bits), "f64"), target);
        }

        Format f = format(format);
        Value magnitude = and(c, code, f.signBit - 1);
        Value exponent = shift(c, "shift_right_logical", magnitude, f.fraction);
        Value fraction = and(c, magnitude, (1 << f.fraction) - 1);
        Value subnormal = c.compare("EQ", exponent, c.integer(0));
        Value significand = c.select(subnormal, fraction, c.binary("or", fraction, c.integer(1 << f.fraction)));
        Value bias = c.integer(F64_BIAS - f.bias - f.fraction);
        Value scaleBits = exponentBits(c, c.binary("add", c.select(subnormal, c.integer(1), exponent), bias));
        Value value = c.binary("multiply", c.convert(significand, DataType.FLOAT64), bitcast(c, scaleBits, "f64"));
        Value negative = c.compare("NE", and(c, code, f.signBit), c.integer(0));
        Value sign = c.select(negative, c.integer(Long.MIN_VALUE), c.integer(0));
        Value bits = c.binary("or", bitcast(c, value, "i64"), sign);
        if (f.unsignedZero()) {
            bits = c.select(c.compare("EQ", code, c.integer(f.nanCode)), c.integer(F64_NAN), bits);
        } else if (!f.finiteOnly()) {
            if (f.hasInfinity) {
                bits = c.select(c.compare("EQ", magnitude, c.integer(f.maxFinite + 1)),
                        c.binary("or", c.integer(F64_INFINITY), sign), bits);
                bits = c.select(c.compare("GT", magnitude, c.integer(f.maxFinite + 1)), c.integer(F64_NAN), bits);
            } else {
                bits = c.select(c.compare("EQ", magnitude, c.integer(f.nanCode)), c.integer(F64_NAN), bits);
            }
        }
        return NumericCasts.cast(c, bitcast(c, bits, "f64"), target);
    }

    private static Value encodeExponent(MlirContext c, Value exponent, Value fraction, Value special,
                                        boolean saturate, CastRounding rounding) {
        Value code = c.binary("subtract", exponent, c.integer(F64_BIAS - 127));
        if (rounding != CastRounding.DOWN) {
            Value increment = rounding == CastRounding.UP
                    ? c.compare("NE", fraction, c.integer(0))
                    : c.compare("GE", fraction, c.integer(F64_IMPLICIT / 2));
            code = c.binary("add", code, c.convertRaw(increment, "i64"));
        }
        code = c.binary("maximum", code, c.integer(0));
        code = c.binary("minimum", code, c.integer(saturate ? 0xfe : 0xff));
        return c.convertRaw(c.select(special, c.integer(0xff), code), "i32");
    }

    private static Value bitcast(MlirContext c, Value value, String element) {
        return c.oneRaw("bitcast_convert", List.of(value), element, value.shape(), "");
    }

    private static Value exponentBits(MlirContext c, Value exponent) {
        return shift(c, "shift_left", exponent, F64_FRACTION);
    }

    private static Value shift(MlirContext c, String operation, Value value, int amount) {
        return c.binary(operation, value, c.integer(amount));
    }

    private static Value and(MlirContext c, Value value, long mask) {
        return c.binary("and", value, c.integer(mask));
    }

    private static Format format(EncodedDataType format) {
        return switch (format) {
            case FLOAT8E4M3FN -> new Format(3, 7, 0x80, 0x7e, 0x7f, false);
            case FLOAT8E4M3FNUZ -> new Format(3, 8, 0x80, 0x7f, 0x80, false);
            case FLOAT8E5M2 -> new Format(2, 15, 0x80, 0x7b, 0x7e, true);
            case FLOAT8E5M2FNUZ -> new Format(2, 16, 0x80, 0x7f, 0x80, false);
            // No NaN encoding: match the oracle's canonical conversion to negative zero.
            case FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2 -> {
                int sign = 1 << (format.bitWidth() - 1);
                yield new Format(format.finiteFloatFractionBits(), format.finiteFloatExponentBias(), sign, sign - 1, sign, false);
            }
            default -> throw new IllegalArgumentException("Not a signed low float format: " + format);
        };
    }

    private record Format(int fraction, int bias, int signBit, int maxFinite, int nanCode, boolean hasInfinity) {
        boolean finiteOnly() { return signBit != 0x80; }
        boolean unsignedZero() { return !finiteOnly() && nanCode == signBit; }
    }
}
