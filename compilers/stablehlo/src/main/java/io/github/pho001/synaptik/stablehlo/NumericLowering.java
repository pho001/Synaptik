package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeReduction;
import java.util.ArrayList;
import java.util.List;
import java.util.StringJoiner;
import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;
import static io.github.pho001.synaptik.stablehlo.NumericCasts.*;

/** Numeric semantics, deliberately separate from graph control and layout/index lowering. */
final class NumericLowering {
    private NumericLowering() {}

    static Value cast(MlirContext c, Value input, DataType target) { return NumericCasts.cast(c, input, target); }

    static List<Value> lower(MlirContext c, Operation op, List<Value> inputs, List<TensorDescriptor> outputs) {
        if (op instanceof ReductionOperation r) return reductions(c, r, inputs, outputs);
        if (op instanceof ElementwiseOperation e) {
            var target = outputs.getFirst();
            if (e instanceof ElementwiseOperation.Relu) {
                var source = c.broadcastSource(inputs.getFirst());
                if (source != null) {
                    var small = target.withShape(source.shape());
                    var result = c.finish(elementwise(c, e, List.of(source), small), small);
                    return List.of(c.explicitBroadcast(result, target.shape()));
                }
            }
            return List.of(c.finish(elementwise(c, e, inputs, target), target));
        }
        TensorDescriptor out = outputs.getFirst();
        Value x = inputs.isEmpty() ? null : inputs.getFirst();
        Value result;
        switch (op) {
            case Operation.Full v -> result = c.full(v.value(), v.shape());
            case Operation.Cast v -> result = cast(c, x, v.targetDataType());
            case Operation.Reshape _, Operation.ExpandDims _, Operation.Squeeze _ -> result = c.reshape(x, out.shape());
            case Operation.Expand _ -> result = c.explicitBroadcast(x, out.shape());
            case Operation.Sum v -> result = sum(c, x, v.axes(), out.shape());
            case Operation.SumToShape _ ->
                    result = sum(c, x, ShapeReduction.sumToShapeAxes(x.shape(), out.shape()).orElseThrow(), out.shape());
            case Operation.Neg _ -> result = c.unary("negate", x);
            case Operation.Add _ -> result = arithmetic(c, "add", inputs.get(0), inputs.get(1), out.dataType());
            case Operation.Sub _ -> result = arithmetic(c, "subtract", inputs.get(0), inputs.get(1), out.dataType());
            case Operation.Mul _ -> result = arithmetic(c, "multiply", inputs.get(0), inputs.get(1), out.dataType());
            case Operation.Div _ -> result = arithmetic(c, "divide", inputs.get(0), inputs.get(1), out.dataType());
            case Operation.Reciprocal _ -> result = c.binary("divide", c.one(x.dataType(), x.shape()), x);
            case Operation.Exp _ -> result = c.unary("exponential", x);
            case Operation.Log _ -> result = c.unary("log", x);
            case Operation.Sqrt _ -> result = c.unary("sqrt", x);
            default -> { return null; }
        }
        return List.of(c.finish(result, out));
    }

    private static Value arithmetic(MlirContext c, String op, Value x, Value y, DataType type) {
        return c.binary(op, cast(c, x, type), cast(c, y, type));
    }

    private static Value power(MlirContext c, Value x, Value y, TensorDescriptor out) {
        return PowerLowering.lower(c, cast(c, x, out.dataType()), cast(c, y, out.dataType()), out);
    }

    private static Value truncateDivide(MlirContext c, Value x, Value y) {
        var zero = c.zero(x.dataType(), Shape.scalar());
        var one = c.one(x.dataType(), Shape.scalar());
        var minusOne = c.number(x.dataType(), -1, Shape.scalar());
        var min = c.scalar(x.dataType() == DataType.INT32 ? ScalarValue.int32(Integer.MIN_VALUE)
                : ScalarValue.int64(Long.MIN_VALUE));
        var zeroDivisor = c.compare("EQ", y, zero);
        var overflow = and(c, c.compare("EQ", x, min), c.compare("EQ", y, minusOne));
        var safe = c.select(or(c, zeroDivisor, overflow), one, y);
        return c.select(zeroDivisor, zero, c.binary("divide", x, safe));
    }

    private static Value shift(MlirContext c, Value x, Value amount, boolean left) {
        var type = x.dataType();
        var zero = c.zero(type, Shape.scalar());
        var width = c.number(type, type.bitWidth(), Shape.scalar());
        var valid = and(c, c.compare("GE", amount, zero), c.compare("LT", amount, width));
        if (!left) {
            // Clamp invalid counts to the last bit, which yields precisely the sign extension.
            var last = c.number(type, type.bitWidth() - 1, Shape.scalar());
            return c.binary("shift_right_arithmetic", x, c.select(valid, amount, last));
        }
        var shifted = c.binary("shift_left", x, c.select(valid, amount, zero));
        return c.select(valid, shifted, zero);
    }

    static Value extrema(MlirContext c, Value x, Value y, boolean maximum) {
        Value result = c.binary(maximum ? "maximum" : "minimum", x, y);
        if (!x.dataType().isFloating()) return result;
        // Some native plugins ignore a NaN operand; propagation is a framework value contract.
        Value unordered = or(c, isNaN(c, x), isNaN(c, y));
        return c.select(unordered, c.number(x.dataType(), Double.NaN, Shape.scalar()), result);
    }

    private static Value elementwise(MlirContext c, ElementwiseOperation op, List<Value> in, TensorDescriptor out) {
        Value x = in.getFirst();
        DataType type = out.dataType();
        switch (op) {
            case ElementwiseOperation.Abs _ -> { return c.unary("abs", x); }
            case ElementwiseOperation.Sin _ -> { return c.unary("sine", x); }
            case ElementwiseOperation.Cos _ -> { return c.unary("cosine", x); }
            case ElementwiseOperation.Relu _ -> {
                return extrema(c, x, c.zero(x.dataType(), Shape.scalar()), true);
            }
            case ElementwiseOperation.IsNaN _ -> { return isNaN(c, x); }
            case ElementwiseOperation.IsInf _ -> { return isInf(c, x); }
            case ElementwiseOperation.IsFinite _ -> { return c.one("is_finite", List.of(x), new TensorDescriptor(DataType.BOOL, x.shape()), ""); }
            case ElementwiseOperation.LogicalNot _ -> { return c.unary("not", x); }
            case ElementwiseOperation.LogicalAnd _ -> { return c.binary("and", x, in.get(1)); }
            case ElementwiseOperation.LogicalOr _ -> { return c.binary("or", x, in.get(1)); }
            case ElementwiseOperation.Bitwise bitwise -> {
                return switch (bitwise) {
                    case AND -> c.binary("and", x, in.get(1));
                    case OR -> c.binary("or", x, in.get(1));
                    case XOR -> c.binary("xor", x, in.get(1));
                    case NOT -> c.unary("not", x);
                };
            }
            case ElementwiseOperation.NumericBinary binary -> {
                var y = in.getLast();
                return switch (binary) {
                    case TRUNCATE_DIVIDE -> truncateDivide(c, x, y);
                    case MOD, FMOD -> RemainderLowering.lower(c, x, y, out, binary == ElementwiseOperation.NumericBinary.FMOD);
                    case POWER -> PowerLowering.lower(c, x, y, out);
                    case SHIFT_LEFT, SHIFT_RIGHT -> shift(c, x, y, binary == ElementwiseOperation.NumericBinary.SHIFT_LEFT);
                };
            }
            case ElementwiseOperation.BitCast(var target) -> {
                return x.dataType() == target ? x : c.one("bitcast_convert", List.of(x), out, "");
            }
            case ElementwiseOperation.FloatUnary unary -> { return floatUnary(c, unary, c.work(x)); }
            case ElementwiseOperation.Where _ -> {
                return c.select(x, cast(c, in.get(1), type), cast(c, in.get(2), type));
            }
            case ElementwiseOperation.Minimum _ -> { return extrema(c, cast(c, x, type), cast(c, in.get(1), type), false); }
            case ElementwiseOperation.Maximum _ -> { return extrema(c, cast(c, x, type), cast(c, in.get(1), type), true); }
            case ElementwiseOperation.Pow _ -> { return power(c, x, in.get(1), out); }
            case ElementwiseOperation.ScalarAdd v -> { return arithmetic(c, "add", x, c.scalar(v.value()), type); }
            case ElementwiseOperation.ScalarSub v -> { return arithmetic(c, "subtract", x, c.scalar(v.value()), type); }
            case ElementwiseOperation.ScalarMul v -> { return arithmetic(c, "multiply", x, c.scalar(v.value()), type); }
            case ElementwiseOperation.ScalarDiv v -> { return arithmetic(c, "divide", x, c.scalar(v.value()), type); }
            case ElementwiseOperation.PositiveIntDivide v -> {
                return c.binary("divide", x, countValue(c, x, v.divisor()));
            }
            case ElementwiseOperation.ScalarPow v -> { return power(c, x, c.scalar(v.value()), out); }
            case ElementwiseOperation.ScalarMinimum v -> { return extrema(c, x, c.scalar(v.value()), false); }
            case ElementwiseOperation.ScalarMaximum v -> { return extrema(c, x, c.scalar(v.value()), true); }
            case ElementwiseOperation.Clamp v -> { return extrema(c, extrema(c, x, c.scalar(v.minValue()), true), c.scalar(v.maxValue()), false); }
            case ElementwiseOperation.GreaterThan _, ElementwiseOperation.GreaterOrEqual _,
                 ElementwiseOperation.LessThan _, ElementwiseOperation.LessOrEqual _,
                 ElementwiseOperation.EqualTo _, ElementwiseOperation.NotEqualTo _ -> {
                DataType promoted = DataTypePromotion.promoteNumeric(x.dataType(), in.get(1).dataType());
                String direction = switch (op) {
                    case ElementwiseOperation.GreaterThan _ -> "GT";
                    case ElementwiseOperation.GreaterOrEqual _ -> "GE";
                    case ElementwiseOperation.LessThan _ -> "LT";
                    case ElementwiseOperation.LessOrEqual _ -> "LE";
                    case ElementwiseOperation.EqualTo _ -> "EQ";
                    default -> "NE";
                };
                return c.compare(direction, cast(c, x, promoted), cast(c, in.get(1), promoted));
            }
            default -> { /* Floating mathematical functions operate once in the declared work type. */ }
        }
        // Named fused activations use opmath precision and narrow only at their public output.
        Value w = op instanceof ElementwiseOperation.Erf || op instanceof ElementwiseOperation.Gelu
                || op instanceof ElementwiseOperation.GeluTanhApproximation || op instanceof ElementwiseOperation.Silu
                || op instanceof ElementwiseOperation.Log1p || op instanceof ElementwiseOperation.Expm1
                ? c.work(x) : x;
        Value zero = c.zero(w.dataType(), Shape.scalar()), one = c.one(w.dataType(), Shape.scalar());
        return switch (op) {
            case ElementwiseOperation.Log1p _ -> preserveNearZero(c, w, "log_plus_one");
            case ElementwiseOperation.Expm1 _ -> preserveNearZero(c, w, "exponential_minus_one");
            case ElementwiseOperation.Erf _ -> erf(c, w);
            case ElementwiseOperation.Rsqrt _ -> c.unary("rsqrt", w);
            case ElementwiseOperation.Floor _ -> c.unary("floor", w);
            case ElementwiseOperation.Ceil _ -> c.unary("ceil", w);
            case ElementwiseOperation.Sign _ -> c.select(isNaN(c, x), w,
                    c.select(c.compare("EQ", magnitude(c, x), u(c, 0)), w,
                            c.select(sign(c, x), c.unary("negate", one), one)));
            case ElementwiseOperation.Sigmoid _ -> sigmoid(c, w);
            case ElementwiseOperation.Tanh _ -> tanh(c, w);
            case ElementwiseOperation.Silu _ -> c.binary("multiply", w, sigmoid(c, w));
            case ElementwiseOperation.Gelu _ -> {
                Value e = erf(c, c.binary("multiply", w, coefficient(c, w, Math.sqrt(0.5))));
                yield c.binary("multiply", c.binary("multiply", w, coefficient(c, w, 0.5)), c.binary("add", one, e));
            }
            case ElementwiseOperation.GeluTanhApproximation _ -> {
                Value cube = c.binary("multiply", c.binary("multiply", w, w), w);
                Value inner = c.binary("multiply", coefficient(c, w, Math.sqrt(2 / Math.PI)),
                        c.binary("add", w, c.binary("multiply", coefficient(c, w, 0.044715), cube)));
                yield c.binary("multiply", c.binary("multiply", coefficient(c, w, 0.5), w),
                        c.binary("add", one, tanh(c, inner)));
            }
            default -> throw new AssertionError("Elementwise dispatch is incomplete: " + op);
        };
    }

    private static Value preserveNearZero(MlirContext c, Value x, String intrinsic) {
        // In this interval the correctly rounded result is the operand, including -0.
        var threshold = coefficient(c, x, x.dataType() == DataType.FLOAT64 ? 0x1p-54 : 0x1p-25);
        var tiny = c.compare("LE", c.unary("abs", x), threshold);
        return c.select(tiny, x, c.unary(intrinsic, x));
    }

    private static Value floatUnary(MlirContext c, ElementwiseOperation.FloatUnary op, Value x) {
        if (op == ElementwiseOperation.FloatUnary.ACOSH) return acosh(c, x);
        if (op == ElementwiseOperation.FloatUnary.ROUND) {
            // Apply the original sign to the rounded magnitude, including when it rounds to zero.
            return signed(c, x, c.unary("round_nearest_even", c.unary("abs", x)));
        }
        Value a = c.unary("abs", x);
        Value result = switch (op) {
            case ACOS, ASIN -> inverseCircular(c, x, a, op == ElementwiseOperation.FloatUnary.ACOS);
            case ATAN -> x.dataType() == DataType.FLOAT64 ? signed(c, x, atanPositive64(c, a))
                    : c.binary("atan2", x, coefficient(c, x, 1));
            case ACOSH, ROUND -> throw new AssertionError("Already lowered: " + op);
            case ASINH -> signed(c, x, asinh(c, a));
            case ATANH -> signed(c, x, atanh(c, a));
            case COSH -> hyperbolic(c, a, true);
            case SINH -> signed(c, x, hyperbolic(c, a, false));
            case TAN -> c.select(c.compare("EQ", a, coefficient(c, x, Double.POSITIVE_INFINITY)),
                    coefficient(c, x, Double.NaN),
                    c.binary("divide", c.unary("sine", x), c.unary("cosine", x)));
        };
        if (op == ElementwiseOperation.FloatUnary.ACOS || op == ElementwiseOperation.FloatUnary.COSH) return result;
        // Each odd function is x + O(x^3). Returning x here preserves tiny values and signed zero.
        double small = x.dataType() == DataType.FLOAT64 ? 0x1p-28 : 0x1p-13;
        return c.select(c.compare("LT", a, coefficient(c, x, small)), x, result);
    }

    private static Value inverseCircular(MlirContext c, Value x, Value a, boolean cosine) {
        Value one = coefficient(c, x, 1);
        // Factoring 1-x² retains the distance to the endpoint.
        Value root = c.unary("sqrt", c.binary("multiply",
                c.binary("subtract", one, a), c.binary("add", one, a)));
        Value angle;
        if (x.dataType() == DataType.FLOAT64) {
            if (cosine) {
                Value acute = atanPositive64(c, c.binary("divide", root, a));
                angle = c.select(sign(c, x), c.binary("subtract", coefficient(c, x, Math.PI), acute), acute);
            } else {
                angle = signed(c, x, atanPositive64(c, c.binary("divide", a, root)));
            }
        } else {
            angle = cosine ? c.binary("atan2", root, x) : c.binary("atan2", x, root);
        }
        return c.select(c.compare("LE", a, one), angle, coefficient(c, x, Double.NaN));
    }

    private static Value atanPositive64(MlirContext c, Value a) {
        // Some CPU targets lower f64 atan2 to an unavailable libm call.
        // Reciprocal and half-angle reduction bound z to [0, sqrt(2)-1].
        Value one = coefficient(c, a, 1);
        Value large = c.compare("GT", a, one);
        Value t = c.select(large, c.binary("divide", one, a), a);
        Value h = c.unary("sqrt", c.binary("add", one, c.binary("multiply", t, t)));
        Value z = c.binary("divide", t, c.binary("add", one, h));
        Value square = c.binary("multiply", z, z);
        // The first omitted alternating term is z^43/43, below 1e-18 at the reduced bound.
        Value series = coefficient(c, a, 1.0 / 41);
        for (int i = 19; i >= 1; i--) {
            double term = (i % 2 == 0 ? 1.0 : -1.0) / (2 * i + 1);
            series = c.binary("add", coefficient(c, a, term), c.binary("multiply", square, series));
        }
        Value half = c.binary("add", z, c.binary("multiply", z, c.binary("multiply", square, series)));
        Value angle = c.binary("add", half, half);
        return c.select(large, c.binary("subtract", coefficient(c, a, Math.PI / 2), angle), angle);
    }

    private static Value tanh(MlirContext c, Value x) {
        if (x.dataType() != DataType.FLOAT64) return c.unary("tanh", x);
        // Use expm1 rather than a target-specific f64 tanh library call.
        Value a = c.unary("abs", x);
        Value t = c.unary("exponential_minus_one", c.binary("multiply", coefficient(c, a, -2), a));
        Value magnitude = c.binary("divide", c.unary("negate", t), c.binary("add", coefficient(c, a, 2), t));
        return signed(c, x, magnitude);
    }

    private static Value acosh(MlirContext c, Value x) {
        Value one = coefficient(c, x, 1);
        Value delta = c.binary("subtract", x, one);
        Value nearRoot = c.unary("sqrt", c.binary("multiply", delta, c.binary("add", x, one)));
        Value near = c.unary("log_plus_one", c.binary("add", delta, nearRoot));
        // Scale by x before squaring or adding; acosh(maxFinite) must stay finite.
        Value r = c.binary("divide", one, x);
        Value farRoot = c.unary("sqrt", c.binary("multiply",
                c.binary("subtract", one, r), c.binary("add", one, r)));
        Value far = c.binary("add", c.unary("log", x), c.unary("log_plus_one", farRoot));
        Value result = c.select(c.compare("LT", x, coefficient(c, x, 2)), near, far);
        return c.select(c.compare("GE", x, one), result, coefficient(c, x, Double.NaN));
    }

    private static Value asinh(MlirContext c, Value a) {
        Value one = coefficient(c, a, 1);
        Value square = c.binary("multiply", a, a);
        Value root = c.unary("sqrt", c.binary("add", one, square));
        Value correction = c.binary("divide", square, c.binary("add", one, root));
        Value near = c.unary("log_plus_one", c.binary("add", a, correction));
        Value r = c.binary("divide", one, a);
        Value scaledRoot = c.unary("sqrt", c.binary("add", one, c.binary("multiply", r, r)));
        Value far = c.binary("add", c.unary("log", a), c.unary("log_plus_one", scaledRoot));
        return c.select(c.compare("LE", a, one), near, far);
    }

    private static Value atanh(MlirContext c, Value a) {
        Value one = coefficient(c, a, 1);
        Value ratio = c.binary("divide", c.binary("add", a, a), c.binary("subtract", one, a));
        Value result = c.binary("multiply", coefficient(c, a, 0.5), c.unary("log_plus_one", ratio));
        return c.select(c.compare("LE", a, one), result, coefficient(c, a, Double.NaN));
    }

    private static Value hyperbolic(MlirContext c, Value a, boolean cosine) {
        Value half = coefficient(c, a, 0.5);
        Value halfArgument = c.binary("multiply", a, half);
        if (cosine) {
            // cosh(a) = 1 + (exp(a/2) - exp(-a/2))² / 2, with no cancellation near 1.
            Value difference = c.binary("subtract", c.unary("exponential_minus_one", halfArgument),
                    c.unary("exponential_minus_one", c.unary("negate", halfArgument)));
            return c.binary("add", coefficient(c, a, 1),
                    c.binary("multiply", difference, c.binary("multiply", difference, half)));
        }
        // e^a / 2 can be representable even when e^a overflows.
        Value e = c.unary("exponential", halfArgument);
        Value leading = c.binary("multiply", e, c.binary("multiply", e, half));
        Value trailing = c.binary("multiply", half, c.unary("exponential", c.unary("negate", a)));

        // expm1 avoids subtracting two rounded values close to one for sinh near zero.
        Value t = c.unary("exponential_minus_one", a);
        Value near = c.binary("multiply", half, c.binary("add", t,
                c.binary("divide", t, c.binary("add", t, coefficient(c, a, 1)))));
        return c.select(c.compare("LT", a, coefficient(c, a, 1)), near,
                c.binary("subtract", leading, trailing));
    }

    private static Value signed(MlirContext c, Value signSource, Value magnitude) {
        return c.select(sign(c, signSource), c.unary("negate", magnitude), magnitude);
    }

    private static Value coefficient(MlirContext c, Value x, double n) { return c.number(x.dataType(), n, Shape.scalar()); }

    private static Value countValue(MlirContext c, Value x, long count) {
        return cast(c, c.integer(count), x.dataType());
    }
    static Value sigmoid(MlirContext c, Value x) {
        // Form the exponential of a nonpositive argument, retaining the tails at both infinities.
        Value nonnegative = c.compare("GE", x, c.zero(x.dataType(), x.shape()));
        Value magnitude = c.select(nonnegative, c.unary("negate", x), x);
        Value e = c.unary("exponential", magnitude);
        Value one = c.one(x.dataType(), x.shape());
        Value denominator = c.binary("add", one, e);
        return c.select(nonnegative, c.binary("divide", one, denominator), c.binary("divide", e, denominator));
    }

    private static Value polynomial(MlirContext c, Value x, double... coefficients) {
        Value result = coefficient(c, x, coefficients[0]);
        for (int i = 1; i < coefficients.length; i++) result = c.binary("add", c.binary("multiply", result, x), coefficient(c, x, coefficients[i]));
        return result;
    }

    /** Cephes rational erf/erfc approximants; no CHLO expansion or runtime custom target. */
    private static Value erf(MlirContext c, Value x) {
        Value a = c.unary("abs", x), z = c.binary("multiply", a, a);
        Value small = c.binary("multiply", a, c.binary("divide",
                polynomial(c, z, 9.60497373987051638749, 90.0260197203842689217, 2232.00534594684319226, 7003.32514112805075473, 55592.3013010394962768),
                polynomial(c, z, 1, 33.5617141647503099647, 521.357949780152679795, 4594.32382970980127987, 22629.0000613890934246, 49267.3942608635921086)));
        Value medium = c.binary("divide",
                polynomial(c, a, 2.46196981473530512524e-10, 0.564189564831068821977, 7.46321056442269912687, 48.6371970985681366614, 196.520832956077098242, 526.445194995477358631, 934.52852717195760754, 1027.55188689515710272, 557.535335369399327526),
                polynomial(c, a, 1, 13.2281951154744992508, 86.7072140885989742329, 354.937778887819891062, 975.708501743205489753, 1823.90916687909736289, 2246.33760818710981792, 1656.66309194161350182, 557.535340817727675546));
        Value large = c.binary("divide",
                polynomial(c, a, 0.564189583547755073984, 1.27536670759978104416, 5.01905042251180477414, 6.16021097993053585195, 7.40974269950448939160, 2.97886665372100240670),
                polynomial(c, a, 1, 2.26052863220117276590, 9.39603524938001434673, 12.0489539808096656605, 17.0814450747565897222, 9.60896809063285878198, 3.36907645100081516050));
        Value ratio = c.select(c.compare("LT", a, coefficient(c, a, 8)), medium, large);
        Value tail = c.binary("multiply", c.unary("exponential", c.unary("negate", z)), ratio);
        Value magnitude = c.select(c.compare("LE", a, coefficient(c, a, 1)), small,
                c.binary("subtract", coefficient(c, a, 1), tail));
        // Avoid inf/inf in the rational branches, including finite inputs whose square overflows.
        magnitude = c.select(c.compare("GT", a, coefficient(c, a, 27)), coefficient(c, a, 1), magnitude);
        Value result = c.select(sign(c, x), c.unary("negate", magnitude), magnitude);
        return c.select(isNaN(c, x), x, result);
    }

    private static Value sum(MlirContext c, Value input, List<Integer> axes, Shape output) {
        if (axes.isEmpty() || domain(input.shape(), axes) == 1) return c.reshape(input, output);
        return c.reshape(c.reduce(input, axes, "add", ScalarValue.zero(input.dataType())), output);
    }
    private static long domain(Shape shape, List<Integer> axes) {
        for (int axis : axes) if (MlirContext.dim(shape, axis) == 0) return 0;
        long count = 1;
        for (int axis : axes) count = Math.multiplyExact(count, MlirContext.dim(shape, axis));
        return count;
    }

    private static List<Value> reductions(MlirContext c, ReductionOperation op, List<Value> in, List<TensorDescriptor> out) {
        Value x = in.getFirst();
        TensorDescriptor target = out.getFirst();
        // Kept-axis reductions can stay compact if every reduced extent is unchanged by the broadcast.
        var repeated = switch (op) {
            case ReductionOperation.Mean mean when mean.keepDimensions() -> compactPool(c, x, target, mean.axes(), true);
            case ReductionOperation.Max max when max.keepDimensions() -> compactPool(c, x, target, max.axes(), false);
            default -> null;
        };
        if (repeated != null) return List.of(repeated);
        Value result;
        switch (op) {
            case ReductionOperation.Reduce v -> result = reduce(c, x, v);
            case ReductionOperation.MaskedSum v -> result = masked(c, x, in.get(1), v.axis(), false);
            case ReductionOperation.MaskedMean v -> result = masked(c, x, in.get(1), v.axis(), true);
            case ReductionOperation.CumSum v -> result = cumulative(c, x, v.axis(), v.exclusive(), v.reverse(), false);
            case ReductionOperation.CumProd v -> result = cumulative(c, x, v.axis(), v.exclusive(), v.reverse(), true);
            case ReductionOperation.Sort v -> {
                List<Value> sorted = sort(c, x, v.axis(), v.descending());
                Value indices = c.finish(sorted.get(1), out.get(1));
                c.recordUniqueIndices(indices, v.axis());
                return List.of(c.finish(sorted.getFirst(), target), indices);
            }
            case ReductionOperation.Argsort v -> {
                Value indices = c.finish(sort(c, x, v.axis(), v.descending()).get(1), target);
                c.recordUniqueIndices(indices, v.axis());
                return List.of(indices);
            }
            case ReductionOperation.ArgMin v -> result = arg(c, x, v.axis(), false, v.tiePolicy(), target.shape());
            case ReductionOperation.ArgMax v -> result = arg(c, x, v.axis(), true, v.tiePolicy(), target.shape());
            case ReductionOperation.TopK v -> {
                List<Value> selected = topK(c, x, v);
                Value indices = c.finish(selected.get(1), out.get(1));
                c.recordUniqueIndices(indices, v.axis());
                return List.of(c.finish(selected.getFirst(), target), indices);
            }
            default -> {
                List<Integer> axes = axes(op);
                long count = domain(x.shape(), axes);
                Shape reduced = ShapeReduction.reduce(x.shape(), axes, false);
                switch (op) {
                    case ReductionOperation.Mean _ -> result = mean(c, x, axes, reduced, count);
                    case ReductionOperation.Prod _ -> result = product(c, x, axes, count);
                    case ReductionOperation.Min _ -> result = reduceExtrema(c, x, axes, false);
                    case ReductionOperation.Max _ -> result = reduceExtrema(c, x, axes, true);
                    case ReductionOperation.All _ -> result = c.reduce(x, axes, "and", ScalarValue.bool(true));
                    case ReductionOperation.Any _ -> result = c.reduce(x, axes, "or", ScalarValue.bool(false));
                    case ReductionOperation.L1Norm _ -> result = sum(c, c.unary("abs", x), axes, reduced);
                    case ReductionOperation.L2Norm _ -> result = l2(c, x, axes, reduced);
                    case ReductionOperation.LogSumExp _ -> result = logSumExp(c, x, axes, reduced, count);
                    case ReductionOperation.Variance _, ReductionOperation.StandardDeviation _ -> {
                        Value w = c.work(x);
                        long correction = op instanceof ReductionOperation.Variance v ? v.correction() : ((ReductionOperation.StandardDeviation) op).correction();
                        Value mean = c.binary("divide", sum(c, w, axes, reduced), countValue(c, w, count));
                        Value centered = c.binary("subtract", w, restore(c, mean, x.shape(), axes));
                        Value squares = sum(c, c.binary("multiply", centered, centered), axes, reduced);
                        result = c.binary("divide", squares, countValue(c, w, count - correction));
                        if (op instanceof ReductionOperation.StandardDeviation) result = c.unary("sqrt", result);
                    }
                    default -> throw new AssertionError("Reduction dispatch is incomplete: " + op);
                }
            }
        }
        return List.of(c.finish(c.reshape(result, target.shape()), target));
    }

    private static Value compactPool(MlirContext c, Value input, TensorDescriptor output, List<Integer> axes, boolean average) {
        var source = c.broadcastSource(input);
        if (source == null || source.shape().rank() != input.shape().rank()) return null;
        for (int axis : axes)
            if (MlirContext.dim(source.shape(), axis) != MlirContext.dim(input.shape(), axis)) return null;
        var kept = ShapeReduction.reduce(source.shape(), axes, true);
        var reduced = ShapeReduction.reduce(source.shape(), axes, false);
        var result = average ? mean(c, source, axes, reduced, domain(source.shape(), axes))
                : reduceExtrema(c, source, axes, true);
        return c.explicitBroadcast(c.finish(c.reshape(result, kept), output.withShape(kept)), output.shape());
    }

    private static Value reduce(MlirContext c, Value x, ReductionOperation.Reduce op) {
        List<Integer> axes = op.axes();
        Shape reduced = ShapeReduction.reduce(x.shape(), axes, false);
        return switch (op.kind()) {
            case SUM -> sum(c, x, axes, reduced);
            case MEAN -> mean(c, x, axes, reduced, domain(x.shape(), axes));
            case MIN, MAX -> {
                boolean maximum = op.kind() == Operation.ReduceKind.MAX;
                if (x.dataType() != DataType.BOOL) yield reduceExtrema(c, x, axes, maximum);
                yield domain(x.shape(), axes) == 1 ? c.reshape(x, reduced)
                        : c.reduce(x, axes, maximum ? "or" : "and", ScalarValue.bool(!maximum));
            }
            case PROD -> product(c, x, axes, domain(x.shape(), axes));
            case L1 -> sum(c, c.unary("abs", x), axes, reduced);
            case L2 -> l2(c, x, axes, reduced);
            case LOG_SUM -> {
                Value w = x.dataType().isIntegral() ? c.convert(x, DataType.FLOAT64) : c.work(x);
                yield c.unary("log", sum(c, w, axes, reduced));
            }
            case LOG_SUM_EXP -> logSumExp(c, x, axes, reduced, domain(x.shape(), axes));
            case SUM_SQUARE -> sumSquare(c, x, axes, reduced);
        };
    }

    private static Value product(MlirContext c, Value x, List<Integer> axes, long count) {
        return count == 1 ? x : c.reduce(x, axes, "multiply", ScalarValue.one(x.dataType()));
    }

    private static Value mean(MlirContext c, Value x, List<Integer> axes, Shape reduced, long count) {
        if (count == 1) return c.reshape(x, reduced);
        if (x.dataType().isFloating()) {
            Value w = c.work(x);
            return c.binary("divide", sum(c, w, axes, reduced), countValue(c, w, count));
        }
        if (count == 0 || reduced.elementCount() == 0) return c.zero(x.dataType(), reduced);
        Value n = c.integer(count);
        // Bounded dense inputs make the widened INT32 sum exact.
        if (x.dataType() == DataType.INT32)
            return c.binary("divide", sum(c, c.convert(x, DataType.INT64), axes, reduced), n);
        // Sum quotients and remainders separately to avoid overflowing an INT64 sum.
        // Each remainder is smaller than n, so their sum fits under the dense input limit.
        Value q = sum(c, c.binary("divide", x, n), axes, reduced);
        Value r = sum(c, c.binary("remainder", x, n), axes, reduced);
        Value whole = c.binary("add", q, c.binary("divide", r, n));
        Value fraction = c.binary("remainder", r, n);
        // The fraction can oppose the whole part; adjust to truncate the exact mean towards zero.
        Value zero = c.integer(0);
        Value up = and(c, c.compare("GT", fraction, zero), c.compare("LT", whole, zero));
        Value down = and(c, c.compare("LT", fraction, zero), c.compare("GT", whole, zero));
        return c.binary("add", whole, c.select(up, c.integer(1), c.select(down, c.integer(-1), zero)));
    }

    private static Value sumSquare(MlirContext c, Value x, List<Integer> axes, Shape reduced) {
        return sum(c, c.binary("multiply", x, x), axes, reduced);
    }

    private static Value l2(MlirContext c, Value x, List<Integer> axes, Shape reduced) {
        if (x.dataType().isIntegral())
            return c.unary("sqrt", c.convert(sumSquare(c, x, axes, reduced), DataType.FLOAT32));
        return c.unary("sqrt", sumSquare(c, c.work(x), axes, reduced));
    }

    private static Value logSumExp(MlirContext c, Value x, List<Integer> axes, Shape reduced, long count) {
        if (count == 1) return c.reshape(x, reduced);
        Value w = x.dataType().isIntegral() ? c.convert(x, DataType.FLOAT64) : c.work(x);
        Value max = reduceExtrema(c, w, axes, true);
        Value aligned = restore(c, max, x.shape(), axes);
        Value terms = c.unary("exponential", c.binary("subtract", w, aligned));
        Value finite = c.binary("add", max, c.unary("log", sum(c, terms, axes, reduced)));
        return c.select(or(c, isInf(c, max), isNaN(c, max)), max, finite);
    }

    private static List<Integer> axes(ReductionOperation op) {
        return switch (op) {
            case ReductionOperation.Mean v -> v.axes();
            case ReductionOperation.Prod v -> v.axes();
            case ReductionOperation.Min v -> v.axes();
            case ReductionOperation.Max v -> v.axes();
            case ReductionOperation.All v -> v.axes();
            case ReductionOperation.Any v -> v.axes();
            case ReductionOperation.LogSumExp v -> v.axes();
            case ReductionOperation.L1Norm v -> v.axes();
            case ReductionOperation.L2Norm v -> v.axes();
            case ReductionOperation.Variance v -> v.axes();
            case ReductionOperation.StandardDeviation v -> v.axes();
            default -> throw new AssertionError(op);
        };
    }

    private static Value restore(MlirContext c, Value x, Shape input, List<Integer> axes) {
        long[] dimensions = MlirContext.dims(input);
        for (int axis : axes) dimensions[axis] = 1;
        return c.broadcast(c.reshape(x, Shape.of(dimensions)), input);
    }

    private static Value masked(MlirContext c, Value x, Value mask, int axis, boolean mean) {
        Value w = mean ? c.work(x) : x;
        Value selected = c.broadcast(mask, x.shape());
        Value values = c.select(selected, w, c.zero(w.dataType(), x.shape()));
        List<Integer> axes = List.of(axis);
        Shape reduced = ShapeReduction.reduce(x.shape(), axes, false);
        Value total = sum(c, values, axes, reduced);
        if (!mean) return total;
        Value counts = c.reduce(c.convert(selected, DataType.INT64), axes, "add", ScalarValue.int64(0));
        return c.binary("divide", total, cast(c, counts, w.dataType()));
    }

    private static ScalarValue initialExtrema(DataType type, boolean maximum) {
        return switch (type) {
            case INT32 -> ScalarValue.int32(maximum ? Integer.MIN_VALUE : Integer.MAX_VALUE);
            case INT64 -> ScalarValue.int64(maximum ? Long.MIN_VALUE : Long.MAX_VALUE);
            default -> io.github.pho001.synaptik.tensor.dtype.CastValueConversions.convert(
                    ScalarValue.float64(maximum ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY), type);
        };
    }

    private static Value reduceExtrema(MlirContext c, Value x, List<Integer> axes, boolean maximum) {
        if (axes.isEmpty() || domain(x.shape(), axes) == 1) return c.reshape(x, ShapeReduction.reduce(x.shape(), axes, false));
        // E4M3 alone cannot represent the infinite reduction identity.
        Value w = x.dataType() == DataType.FLOAT8_E4M3 ? c.work(x) : x;
        Value result = c.reduce(w, axes, maximum ? "maximum" : "minimum", initialExtrema(w.dataType(), maximum));
        if (!w.dataType().isFloating()) return result;
        Value unordered = c.reduce(isNaN(c, w), axes, "or", ScalarValue.bool(false));
        return c.select(unordered, c.number(w.dataType(), Double.NaN, Shape.scalar()), result);
    }

    private static DataType orderingIndexType(Value x, int axis) {
        return MlirContext.dim(x.shape(), axis) <= Integer.MAX_VALUE ? DataType.INT32 : DataType.INT64;
    }

    private static List<Value> sort(MlirContext c, Value x, int axis, boolean descending) {
        return sortPair(c, x, c.iota(x.shape(), axis, orderingIndexType(x, axis)), axis, descending);
    }

    private static List<Value> topK(MlirContext c, Value x, ReductionOperation.TopK operation) {
        int axis = operation.axis(), last = x.shape().rank() - 1;
        if (operation.k() == 0 || x.shape().elementCount() == 0) {
            long[] dimensions = MlirContext.dims(x.shape());
            dimensions[axis] = operation.k();
            Shape shape = Shape.of(dimensions);
            return List.of(c.zero(x.dataType(), shape), c.zero(DataType.INT64, shape));
        }
        var permutation = new ArrayList<Integer>(x.shape().rank());
        for (int i = 0; i < x.shape().rank(); i++) permutation.add(i);
        java.util.Collections.swap(permutation, axis, last);
        Value original = c.transpose(x, permutation);
        List<Value> ordered = sortPair(c, original,
                c.iota(original.shape(), last, orderingIndexType(original, last)), last, operation.largest(), true);
        long[] starts = new long[x.shape().rank()], limits = MlirContext.dims(original.shape()), strides = new long[x.shape().rank()];
        java.util.Arrays.fill(strides, 1);
        limits[last] = operation.k();
        Value values = c.slice(ordered.getFirst(), starts, limits, strides);
        Value indices = c.slice(ordered.get(1), starts, limits, strides);
        if (!operation.sorted()) {
            // Unsorted selection promises input order, not an arbitrary kernel order.
            List<Value> restored = sortPair(c, indices, values, last, false);
            indices = restored.getFirst();
            values = restored.get(1);
        }
        if (original.dataType().isFloating()) {
            Value offsets = c.zero(DataType.INT64, indices.shape());
            for (int dimension = 0; dimension <= last; dimension++) {
                Value coordinate = dimension == last ? c.convert(indices, DataType.INT64)
                        : c.iota(indices.shape(), dimension, DataType.INT64);
                offsets = c.binary("add", c.binary("multiply", offsets,
                        c.integer(MlirContext.dim(original.shape(), dimension))), coordinate);
            }
            values = NativeIndexing.gatherFlat(c,
                    c.reshape(original, Shape.of(original.shape().elementCount())), offsets);
        }
        return List.of(c.transpose(values, permutation), c.transpose(indices, permutation));
    }

    private static List<Value> sortPair(MlirContext c, Value keys, Value payload, int axis, boolean descending) {
        return sortPair(c, keys, payload, axis, descending, false);
    }

    private static List<Value> sortPair(MlirContext c, Value keys, Value payload, int axis, boolean descending,
            boolean totalOrder) {
        List<Value> result = c.freshAll(List.of(keys.descriptor(), payload.descriptor()));
        Value a = c.fresh(new TensorDescriptor(keys.dataType(), Shape.scalar()));
        Value b = c.fresh(new TensorDescriptor(keys.dataType(), Shape.scalar()));
        Value ai = c.fresh(new TensorDescriptor(payload.dataType(), Shape.scalar()));
        Value bi = c.fresh(new TensorDescriptor(payload.dataType(), Shape.scalar()));
        c.line(c.names(result) + " = \"stablehlo.sort\"(" + c.names(List.of(keys, payload)) + ") ({");
        c.indent();
        c.line("^bb0(" + c.bindings(List.of(a, b, ai, bi)) + "):");
        // Emit the index comparison first. IREE's iota-sort-slice fusion sees a
        // leading GT as a plain TopK and drops the rest of the comparator.
        Value indexBefore = totalOrder ? c.compare("LT", ai, bi) : null;
        // Float keys need stored-bit comparison to keep subnormals and signed zeros distinct.
        Value comparison = descending ? NumericOrdering.less(c, b, a) : NumericOrdering.less(c, a, b);
        if (totalOrder) {
            var equal = NumericOrdering.equal(c, a, b);
            comparison = c.binary("or", comparison, c.binary("and", equal, indexBefore));
        }
        c.returnValues(List.of(comparison));
        c.dedent();
        c.line("}) {dimension = " + axis + " : i64, is_stable = " + !totalOrder + "} : "
                + c.types(List.of(keys, payload)) + " -> " + c.types(result));
        return result;
    }

    private static Value arg(MlirContext c, Value x, int axis, boolean maximum, ArgExtremaTiePolicy tie, Shape output) {
        if (MlirContext.dim(x.shape(), axis) == 1) return c.zero(DataType.INT64, output);
        Shape reduced = ShapeReduction.reduce(x.shape(), List.of(axis), false);
        Value indices = c.iota(x.shape(), axis, DataType.INT64);
        // An invalid index is the identity; a zero-valued seed must never win a nonempty slice.
        List<Value> operands = List.of(x, indices, c.scalar(ScalarValue.zero(x.dataType())), c.integer(-1));
        List<Value> results = c.freshAll(List.of(new TensorDescriptor(x.dataType(), reduced),
                new TensorDescriptor(DataType.INT64, reduced)));
        Value previous = c.fresh(new TensorDescriptor(x.dataType(), Shape.scalar()));
        Value previousIndex = c.fresh(new TensorDescriptor(DataType.INT64, Shape.scalar()));
        Value candidate = c.fresh(new TensorDescriptor(x.dataType(), Shape.scalar()));
        Value candidateIndex = c.fresh(new TensorDescriptor(DataType.INT64, Shape.scalar()));
        c.line(c.names(results) + " = \"stablehlo.reduce\"(" + c.names(operands) + ") ({");
        c.indent();
        c.line("^bb0(" + c.bindings(List.of(previous, previousIndex, candidate, candidateIndex)) + "):");
        Value candidateLess = NumericOrdering.less(c, candidate, previous);
        Value previousLess = NumericOrdering.less(c, previous, candidate);
        Value better = maximum ? previousLess : candidateLess;
        Value same = not(c, or(c, candidateLess, previousLess));
        if (x.dataType().isFloating()) {
            Value cn = isNaN(c, candidate), pn = isNaN(c, previous);
            better = or(c, and(c, cn, not(c, pn)), and(c, not(c, or(c, cn, pn)), better));
            same = or(c, and(c, cn, pn), and(c, not(c, or(c, cn, pn)), same));
        }
        // Original indices, not reducer operand order, decide ties across parallel partitions.
        Value tieBetter = c.compare(tie == ArgExtremaTiePolicy.LAST_INDEX ? "GT" : "LT", candidateIndex, previousIndex);
        Value choose = and(c, c.compare("GE", candidateIndex, c.integer(0)),
                or(c, c.compare("LT", previousIndex, c.integer(0)), or(c, better, and(c, same, tieBetter))));
        c.returnValues(List.of(c.select(choose, candidate, previous),
                c.select(choose, candidateIndex, previousIndex)));
        c.dedent();
        c.line("}) {dimensions = array<i64: " + axis + ">} : " + c.types(operands) + " -> " + c.types(results));
        return c.reshape(results.get(1), output);
    }

    private static Value cumulative(MlirContext c, Value x, int axis, boolean exclusive, boolean reverse, boolean product) {
        if (x.shape().elementCount() == 0) return x;
        long extent = MlirContext.dim(x.shape(), axis);
        Value seed = c.scalar(product ? ScalarValue.one(x.dataType()) : ScalarValue.zero(x.dataType()));
        if (extent == 1) return exclusive ? c.broadcast(seed, x.shape()) : x;

        // Keep the canonical full-width, left-padded window visible to the backend's scan lowering.
        Value stored = NativeIndexing.storage(c, x);
        if (reverse) stored = c.reverse(stored, List.of(axis));
        Value input = NativeIndexing.restore(c, stored, x);
        Value result = c.fresh(x.descriptor());
        List<Value> operands = List.of(input, seed);
        c.line(result.name() + " = \"stablehlo.reduce_window\"(" + c.names(operands) + ") ({");
        c.indent();
        Value left = c.freshRaw(x.elementType(), Shape.scalar());
        Value right = c.freshRaw(x.elementType(), Shape.scalar());
        c.line("^bb0(" + c.bindings(List.of(left, right)) + "):");
        c.indent();
        c.returnValues(List.of(c.binary(product ? "multiply" : "add", left, right)));
        c.dedent();
        c.dedent();
        long[] dimensions = new long[x.shape().rank()];
        java.util.Arrays.fill(dimensions, 1);
        dimensions[axis] = extent;
        var padding = new StringJoiner(", ", "dense<[", "]> : tensor<" + dimensions.length + "x2xi64>");
        for (int dimension = 0; dimension < dimensions.length; dimension++) {
            padding.add("[" + (dimension == axis ? extent - 1 : 0) + ", 0]");
        }
        c.line("}) {window_dimensions = " + MlirContext.i64Array(dimensions) + ", padding = " + padding
                + "} : " + c.types(operands) + " -> " + c.type(result));

        // Copy the one-contributor prefix exactly; adding the window's +0 seed can change -0.
        // Exclusive prefixes prepend the identity and omit the last inclusive result.
        long[] starts = new long[dimensions.length], limits = MlirContext.dims(x.shape());
        long[] strides = new long[dimensions.length];
        java.util.Arrays.fill(strides, 1);
        limits[axis] = 1;
        var pieces = new ArrayList<Value>(3);
        if (exclusive) pieces.add(NativeIndexing.storage(c, c.broadcast(seed, Shape.of(limits))));
        pieces.add(c.slice(stored, starts, limits, strides));
        starts[axis] = 1;
        limits[axis] = exclusive ? extent - 1 : extent;
        if (limits[axis] > 1) pieces.add(c.slice(NativeIndexing.storage(c, result), starts, limits, strides));
        Value output = c.concatenate(pieces, axis);
        if (reverse) output = c.reverse(output, List.of(axis));
        return NativeIndexing.restore(c, output, x);
    }
}
