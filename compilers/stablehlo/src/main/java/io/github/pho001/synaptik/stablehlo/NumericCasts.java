package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/** Native floating-result casts; explicit integer/Boolean semantics and represented-bit helpers. */
final class NumericCasts {
    private NumericCasts() {}

    record Format(int width, int fraction, int bias, int maxExponent) {}
    static Format format(DataType type) {
        return switch (type) {
            case FLOAT64 -> new Format(64, 52, 1023, 2047);
            case FLOAT32 -> new Format(32, 23, 127, 255);
            case BFLOAT16 -> new Format(16, 7, 127, 255);
            case FLOAT16 -> new Format(16, 10, 15, 31);
            case FLOAT8_E4M3 -> new Format(8, 3, 7, 15);
            case FLOAT8_E5M2 -> new Format(8, 2, 15, 31);
            default -> throw new IllegalArgumentException("Not a floating type: " + type);
        };
    }
    static Value u(MlirContext c, long n) { return c.convertRaw(c.integer(n), "ui64"); }
    static Value bin(MlirContext c, String op, Value a, Value b) { return c.binary(op, a, b); }
    static Value and(MlirContext c, Value a, Value b) { return bin(c, "and", a, b); }
    static Value or(MlirContext c, Value a, Value b) { return bin(c, "or", a, b); }
    static Value not(MlirContext c, Value a) { return c.unary("not", a); }
    static Value mask(MlirContext c, Value a, long m) { return and(c, a, u(c, m)); }
    static Value shl(MlirContext c, Value a, Value n) { return bin(c, "shift_left", a, c.convertRaw(n, "ui64")); }
    static Value shr(MlirContext c, Value a, Value n) { return bin(c, "shift_right_logical", a, c.convertRaw(n, "ui64")); }
    static Value shl(MlirContext c, Value a, long n) { return shl(c, a, c.integer(n)); }
    static Value shr(MlirContext c, Value a, long n) { return shr(c, a, c.integer(n)); }
    static Value bits(MlirContext c, Value x) {
        int width = x.dataType().bitWidth();
        Value raw = c.oneRaw("bitcast_convert", List.of(x), "i" + width, x.shape(), "");
        Value wide = c.convertRaw(raw, "ui64");
        return width == 64 ? wide : mask(c, wide, (1L << width) - 1);
    }
    static Value sign(MlirContext c, Value x) {
        return c.compare("NE", mask(c, bits(c, x), 1L << (x.dataType().bitWidth() - 1)), u(c, 0));
    }
    static Value magnitude(MlirContext c, Value x) {
        return mask(c, bits(c, x), x.dataType().bitWidth() == 64 ? Long.MAX_VALUE : (1L << (x.dataType().bitWidth() - 1)) - 1);
    }
    static Value isNaN(MlirContext c, Value x) {
        return c.compare("NE", x, x);
    }
    static Value isInf(MlirContext c, Value x) {
        if (x.dataType() == DataType.FLOAT8_E4M3) return c.broadcast(c.bool(false), x.shape());
        return c.compare("EQ", c.unary("abs", x),
                c.number(x.dataType(), Double.POSITIVE_INFINITY, Shape.scalar()));
    }

    static Value cast(MlirContext c, Value input, DataType target) {
        DataType source = input.dataType();
        if (source == target) return input;
        if (target.isFloating()) return c.convert(input, target);
        if (target == DataType.BOOL) {
            return source.isFloating() ? c.compare("NE", magnitude(c, input), u(c, 0))
                    : c.compare("NE", input, c.zero(source, Shape.scalar()));
        }
        if (!source.isFloating()) return c.convert(input, target);

        // Float-to-integer saturation/NaN handling is a value contract, not a floating-bit contract.
        Format f = format(source);
        Value raw = bits(c, input);
        Value negative = c.compare("NE", mask(c, raw, 1L << (f.width - 1)), u(c, 0));
        Value exponentBits = c.convertRaw(mask(c, shr(c, raw, f.fraction), f.maxExponent), "i64");
        Value fraction = mask(c, raw, (1L << f.fraction) - 1);
        Value subnormal = c.compare("EQ", exponentBits, c.integer(0));
        Value significand = c.select(subnormal, fraction, or(c, fraction, u(c, 1L << f.fraction)));
        Value scale = bin(c, "subtract", c.select(subnormal, c.integer(1), exponentBits), c.integer(f.bias + f.fraction));
        int width = target.bitWidth();
        Value shifted = c.select(c.compare("GE", scale, c.integer(0)), shl(c, significand, scale),
                shr(c, significand, c.unary("negate", scale)));
        shifted = c.select(c.compare("LE", scale, c.integer(-64)), u(c, 0), shifted);
        Value limit = c.select(negative, u(c, 1L << (width - 1)), u(c, width == 64 ? Long.MAX_VALUE : Integer.MAX_VALUE));
        Value highest = bin(c, "subtract", c.integer(63), c.convertRaw(c.unary("count_leading_zeros", significand), "i64"));
        Value exponent = bin(c, "add", highest, scale);
        Value overflow = or(c, isInf(c, input), or(c, c.compare("GT", exponent, c.integer(width - 1)),
                and(c, c.compare("EQ", exponent, c.integer(width - 1)), c.compare("GT", shifted, limit))));
        shifted = c.select(overflow, limit, shifted);
        shifted = c.select(negative, c.unary("negate", shifted), shifted);
        shifted = c.select(isNaN(c, input), u(c, 0), shifted);
        return c.convertRaw(shifted, target == DataType.INT64 ? "i64" : "i32");
    }
}
