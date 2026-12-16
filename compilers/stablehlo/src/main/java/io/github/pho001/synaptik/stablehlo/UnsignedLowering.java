package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/** Unsigned arithmetic over portable i64 lanes, without a provider-specific device ABI. */
final class UnsignedLowering {
    private static final long MASK32 = 0xffff_ffffL;
    private UnsignedLowering() {}

    static Value encode(MlirContext c, Value x, EncodedDataType format) {
        boolean wide = format == EncodedDataType.UINT64;
        if (!x.dataType().isFloating()) return canonical(c, c.convert(x, DataType.INT64), wide);
        var limit = c.number(DataType.FLOAT64, wide ? 0x1p64 : 0x1p32, Shape.scalar());
        var zero = c.number(DataType.FLOAT64, 0, Shape.scalar());
        var work = c.convert(x, DataType.FLOAT64);
        var fits = c.binary("and", c.compare("GE", work, zero), c.compare("LT", work, limit));
        work = c.select(fits, work, zero);
        if (!wide) return c.convert(work, DataType.INT64);
        // Both branches convert only a nonnegative, signed-representable magnitude.
        var half = c.number(DataType.FLOAT64, 0x1p63, Shape.scalar());
        var high = c.compare("GE", work, half);
        var magnitude = c.convert(c.binary("subtract", work, c.select(high, half, zero)), DataType.INT64);
        return c.binary("or", magnitude, c.select(high, c.integer(Long.MIN_VALUE), c.integer(0)));
    }

    static Value decode(MlirContext c, Value x, EncodedDataType format, DataType target) {
        if (!target.isFloating() || format == EncodedDataType.UINT32) return c.convert(x, target);
        var high = c.compare("LT", x, c.integer(0));
        // Round the half-width magnitude once, with the discarded bit as sticky, then restore the exponent.
        var half = c.binary("or", c.binary("shift_right_logical", x, c.integer(1)), c.binary("and", x, c.integer(1)));
        var magnitude = c.convert(c.select(high, half, x), target);
        return c.binary("multiply", magnitude, c.select(high, c.number(target, 2, Shape.scalar()),
                c.number(target, 1, Shape.scalar())));
    }

    static Value binary(MlirContext c, Value x, Value y, IndexOperation.UnsignedBinary operation) {
        boolean wide = operation.format() == EncodedDataType.UINT64;
        return switch (operation.kind()) {
            case ADD -> canonical(c, c.binary("add", x, y), wide);
            case SUB -> canonical(c, c.binary("subtract", x, y), wide);
            case MUL -> canonical(c, c.binary("multiply", x, y), wide);
            case DIV -> wide ? divide(c, x, y) : c.binary("divide", x, c.binary("maximum", y, c.integer(1)));
            case MOD -> wide ? c.binary("subtract", x, c.binary("multiply", divide(c, x, y), y))
                    : c.binary("remainder", x, c.binary("maximum", y, c.integer(1)));
            case MIN -> wide ? c.select(compare(c, "LE", x, y, true), x, y) : c.binary("minimum", x, y);
            case MAX -> wide ? c.select(compare(c, "GE", x, y, true), x, y) : c.binary("maximum", x, y);
            case AND -> c.binary("and", x, y);
            case OR -> c.binary("or", x, y);
            case XOR -> c.binary("xor", x, y);
            case SHIFT_LEFT -> shift(c, x, y, wide, true);
            case SHIFT_RIGHT -> shift(c, x, y, wide, false);
            case EQUAL -> c.compare("EQ", x, y);
            case LESS -> compare(c, "LT", x, y, wide);
            case LESS_EQUAL -> compare(c, "LE", x, y, wide);
            case GREATER -> compare(c, "GT", x, y, wide);
            case GREATER_EQUAL -> compare(c, "GE", x, y, wide);
        };
    }

    private static Value divide(MlirContext c, Value x, Value y) {
        var zero = c.integer(0);
        var one = c.integer(1);
        var largeDivisor = c.compare("LT", y, zero);
        // With a signed-positive divisor, halving the dividend loses at most one quotient unit.
        // A divisor with the high bit set can only produce zero or one.
        var provisional = c.binary("shift_left", c.binary("divide", c.binary("shift_right_logical", x, one),
                c.binary("maximum", y, one)), one);
        var remainder = c.binary("subtract", x, c.binary("multiply", provisional, y));
        var corrected = c.binary("add", provisional, c.convert(compare(c, "GE", remainder, y, true), DataType.INT64));
        return c.select(largeDivisor, c.convert(compare(c, "GE", x, y, true), DataType.INT64), corrected);
    }

    private static Value shift(MlirContext c, Value x, Value y, boolean wide, boolean left) {
        int bits = wide ? Long.SIZE : Integer.SIZE;
        var zero = c.integer(0);
        var count = c.binary("and", y, c.integer(bits - 1));
        var valid = c.compare("LT", y, c.integer(bits));
        if (wide) valid = c.binary("and", valid, c.compare("GE", y, zero));
        var shifted = c.binary(left ? "shift_left" : "shift_right_logical", x, count);
        return c.select(valid, left ? canonical(c, shifted, wide) : shifted, zero);
    }

    private static Value canonical(MlirContext c, Value x, boolean wide) {
        return wide ? x : c.binary("and", x, c.integer(MASK32));
    }

    private static Value compare(MlirContext c, String direction, Value x, Value y, boolean wide) {
        if (!wide) return c.compare(direction, x, y);
        var sign = c.integer(Long.MIN_VALUE);
        return c.compare(direction, c.binary("xor", x, sign), c.binary("xor", y, sign));
    }
}
