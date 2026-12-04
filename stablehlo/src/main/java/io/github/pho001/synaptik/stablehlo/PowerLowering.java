package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;
import static io.github.pho001.synaptik.stablehlo.NumericCasts.*;

/** ONNX Pow keeps the base dtype and never narrows the exponent to it. */
final class PowerLowering {
    private PowerLowering() {}

    static Value lower(MlirContext c, Value base, Value exponent, TensorDescriptor out) {
        if (out.shape().elementCount() == 0) return c.zero(out.dataType(), out.shape());
        if (base.dataType().isFloating() || exponent.dataType().isFloating()) {
            return cast(c, floatingPower(c, base, exponent, out.shape()), out.dataType());
        }
        Value zero = c.zero(exponent.dataType(), Shape.scalar());
        Value nonnegative = c.compare("GE", exponent, zero);
        Value active = activity(c, base, exponent, out.shape());
        Value valid = nonnegative;
        if (active != null) {
            valid = c.broadcast(valid, out.shape());
            c.recordActivity(valid, active);
        }
        c.require(valid, "Integer Pow requires nonnegative exponents");
        return squarePower(c, base, c.select(nonnegative, exponent, zero), out.shape(), active);
    }

    private static Value floatingPower(MlirContext c, Value base, Value exponent, Shape shape) {
        DataType baseType = base.dataType(), exponentType = exponent.dataType();
        // NumPy promotes an int32/int64 operand paired with ordinary floating types to double.
        DataType work = baseType == DataType.FLOAT64 || exponentType == DataType.FLOAT64
                || !baseType.isFloating() || !exponentType.isFloating() ? DataType.FLOAT64 : DataType.FLOAT32;
        Value x = c.convert(base, work), y = c.convert(exponent, work);
        Value zero = c.zero(work, Shape.scalar()), one = c.one(work, Shape.scalar());
        Value inf = c.number(work, Double.POSITIVE_INFINITY, Shape.scalar());
        Value ax = c.unary("abs", x), ay = c.unary("abs", y);
        Value posExp = c.compare("GT", y, zero), infExp = c.compare("EQ", ay, inf);
        Value unitMagnitude = c.compare("EQ", ax, one);

        Value positive = c.binary("power", ax, y);
        if (!baseType.isFloating()) positive = integralBaseMagnitude(c, ax, y, positive, shape, baseType.bitWidth());
        // IREE can expand dynamic floating power to exp(y * log(x)). Set the cases that
        // expansion cannot represent explicitly, including the exact exponent ±1.
        positive = c.select(c.compare("EQ", y, one), ax, positive);
        positive = c.select(c.compare("EQ", y, c.unary("negate", one)), c.binary("divide", one, ax), positive);
        Value zeroPower = c.select(posExp, zero, inf), infPower = c.select(posExp, inf, zero);
        positive = c.select(infExp, c.select(c.compare("GT", ax, one), infPower, zeroPower), positive);
        positive = c.select(c.compare("EQ", ax, zero), zeroPower, positive);
        positive = c.select(c.compare("EQ", ax, inf), infPower, positive);
        positive = c.select(unitMagnitude, one, positive);

        Value odd;
        Value invalid = isNaN(c, x);
        if (exponentType.isFloating()) {
            Value half = c.number(work, 0.5, Shape.scalar());
            Value root = c.unary("sqrt", ax);
            positive = c.select(c.compare("EQ", y, half), root, positive);
            positive = c.select(c.compare("EQ", y, c.unary("negate", half)), c.binary("divide", one, root), positive);
            // For a represented magnitude this computes mod 2 without a backend fmod libcall.
            Value halves = c.unary("floor", c.binary("multiply", ay, half));
            Value low = c.binary("subtract", ay, c.binary("add", halves, halves));
            odd = c.compare("EQ", low, one);
            Value fractional = and(c, c.compare("LT", ay, inf), c.compare("NE", y, c.unary("floor", y)));
            Value negativeFinite = and(c, c.compare("LT", x, zero), c.compare("LT", ax, inf));
            invalid = or(c, isNaN(c, y), or(c, invalid, and(c, fractional, negativeFinite)));
        } else {
            // Conversion to double can discard the low bit of a large int64 exponent.
            Value intOne = c.one(exponentType, Shape.scalar());
            odd = c.compare("EQ", and(c, exponent, intOne), intOne);
        }
        Value signed = c.select(and(c, sign(c, x), odd), c.unary("negate", positive), positive);
        Value result = c.select(invalid, c.number(work, Double.NaN, Shape.scalar()), signed);
        return c.select(or(c, c.compare("EQ", y, zero), c.compare("EQ", x, one)), one, result);
    }

    private static Value integralBaseMagnitude(MlirContext c, Value base, Value exponent,
                                               Value approximate, Shape shape, int width) {
        Value factor = c.convertRaw(base, "ui64");
        Value power = exponent;
        // Recover exactly integral powers before truncation. For a non-integral binary
        // exponent this is only possible if its denominator divides the base's root degree.
        for (int rootDegree = 2; rootDegree < width; rootDegree *= 2) {
            Value root = c.convertRaw(c.unary("sqrt", c.convertRaw(factor, "f64")), "ui64");
            Value exact = c.compare("EQ", c.binary("multiply", root, root), factor);
            Value take = and(c, exact, c.compare("NE", power, c.unary("floor", power)));
            factor = c.select(take, root, factor);
            power = c.select(take, c.binary("add", power, power), power);
        }
        Value zero = c.zero(DataType.FLOAT64, Shape.scalar());
        Value bounded = and(c, c.compare("GT", power, zero),
                c.compare("LT", power, c.number(DataType.FLOAT64, width, Shape.scalar())));
        Value whole = c.compare("EQ", power, c.unary("floor", power));
        // The unsigned accumulator covers the full representable signed output range,
        // including the magnitude of INT64_MIN. Exclude powers that can wrap it.
        Value fits = c.compare("LT", approximate, c.number(DataType.FLOAT64, 0x1p64, Shape.scalar()));
        Value exact = and(c, and(c, bounded, whole), fits);
        Value steps = c.convert(c.select(exact, power, zero), DataType.INT32);
        Value powered = squarePower(c, factor, steps, shape, null);
        return c.select(exact, c.convertRaw(powered, "f64"), approximate);
    }

    private static Value squarePower(MlirContext c, Value base, Value exponent, Shape shape, Value active) {
        DataType exponentType = exponent.dataType();
        Value zero = c.zero(exponentType, Shape.scalar()), one = c.one(exponentType, Shape.scalar());
        var axes = new ArrayList<Integer>(exponent.shape().rank());
        for (int axis = 0; axis < exponent.shape().rank(); axis++) axes.add(axis);
        Value largest = c.reduce(exponent, axes, "maximum", ScalarValue.zero(exponentType));
        Value iterations = c.binary("subtract", c.number(exponentType, exponentType.bitWidth(), Shape.scalar()),
                c.unary("count_leading_zeros", largest));
        Value initial = c.broadcast(c.convertRaw(one, base.elementType()), shape);
        if (active != null) c.recordActivity(initial, active);
        // Keep factor and exponent in their original broadcast shapes; only the accumulator
        // needs all output lanes. The largest exponent's bit length bounds the pure loop.
        return c.whileLoop(List.of(initial, base, exponent, zero), true,
                state -> c.compare("LT", state.get(3), iterations), state -> {
                    Value acc = state.getFirst(), factor = state.get(1), remaining = state.get(2);
                    Value bit = c.compare("EQ", and(c, remaining, one), one);
                    return List.of(c.select(bit, c.binary("multiply", acc, factor), acc),
                            c.binary("multiply", factor, factor), c.binary("shift_right_logical", remaining, one),
                            c.binary("add", state.get(3), one));
                }).getFirst();
    }

    private static Value activity(MlirContext c, Value base, Value exponent, Shape shape) {
        Value left = c.activityMask(base), right = c.activityMask(exponent);
        if (left == null) return right == null ? null : c.broadcast(right, shape);
        if (right == null || left == right) return c.broadcast(left, shape);
        return and(c, c.broadcast(left, shape), c.broadcast(right, shape));
    }
}
