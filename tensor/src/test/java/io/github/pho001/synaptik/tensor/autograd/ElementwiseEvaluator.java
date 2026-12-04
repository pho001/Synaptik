package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import java.util.function.Function;

/**
 * Static-shape double formula interpreter, not a production backend or low-precision model.
 * Like TensorEvaluator it cannot represent arbitrary INT64 inputs. Transcendentals use host
 * doubles; low-format working arithmetic, DAZ/FTZ, NaN payloads and route accuracy are not modeled.
 * The erf reference uses its positive-term convergent series, not a backend approximation.
 */
final class ElementwiseEvaluator {
    private ElementwiseEvaluator() {}

    static double[] evaluate(ElementwiseOperation operation, Tensor output, Function<Tensor, double[]> evaluate) {
        var inputs = output.provenance().orElseThrow().producer().inputs();
        double[][] values = new double[inputs.size()][];
        long[][] shapes = new long[inputs.size()][];
        for (int index = 0; index < inputs.size(); index++) {
            values[index] = evaluate.apply(inputs.get(index));
            shapes[index] = inputs.get(index).descriptor().shape().toLongArray();
        }
        long[] shape = output.descriptor().shape().toLongArray();
        double[] result = new double[Math.toIntExact(output.descriptor().shape().elementCount())];
        for (int index = 0; index < result.length; index++) {
            double x = values[0][project(index, shape, shapes[0])];
            double y = values.length > 1 ? values[1][project(index, shape, shapes[1])] : 0;
            result[index] = switch (operation) {
                case ElementwiseOperation.Minimum() -> Math.min(x, y);
                case ElementwiseOperation.Maximum() -> Math.max(x, y);
                case ElementwiseOperation.Pow() -> Math.pow(x, y);
                case ElementwiseOperation.Abs() -> Math.abs(x);
                case ElementwiseOperation.Log1p() -> Math.log1p(x);
                case ElementwiseOperation.Expm1() -> Math.expm1(x);
                case ElementwiseOperation.Sin() -> Math.sin(x);
                case ElementwiseOperation.Cos() -> Math.cos(x);
                case ElementwiseOperation.FloatUnary unary -> switch (unary) {
                    case ACOS -> Math.acos(x);
                    case ASIN -> Math.asin(x);
                    case ATAN -> Math.atan(x);
                    case ACOSH -> acosh(x);
                    case ASINH -> asinh(x);
                    case ATANH -> 0.5 * (Math.log1p(x) - Math.log1p(-x));
                    case COSH -> Math.cosh(x);
                    case SINH -> Math.sinh(x);
                    case TAN -> Math.tan(x);
                    case ROUND -> Math.rint(x);
                };
                case ElementwiseOperation.Bitwise bitwise -> switch (bitwise) {
                    case AND -> (long) x & (long) y;
                    case OR -> (long) x | (long) y;
                    case XOR -> (long) x ^ (long) y;
                    case NOT -> ~(long) x;
                };
                case ElementwiseOperation.NumericBinary binary -> {
                    var type = output.descriptor().dataType();
                    long a = (long) x, b = (long) y;
                    int width = type.bitWidth();
                    yield switch (binary) {
                        case TRUNCATE_DIVIDE -> b == 0 ? 0 : type == DataType.INT32 ? (int) (a / b) : a / b;
                        case MOD -> type.isIntegral() ? b == 0 ? 0 : Math.floorMod(a, b) : floatingMod(x, y);
                        case FMOD -> type.isIntegral() ? b == 0 ? 0 : a % b : x % y;
                        case POWER -> power(inputs.getLast().descriptor().dataType(), type, x, y);
                        case SHIFT_LEFT -> b < 0 || b >= width ? 0 : type == DataType.INT32 ? (int) a << b : a << b;
                        case SHIFT_RIGHT -> a >> (b < 0 || b >= width ? width - 1 : b);
                    };
                }
                case ElementwiseOperation.BitCast(var type) -> bitCast(inputs.getFirst().descriptor().dataType(), type, x);
                case ElementwiseOperation.Erf() -> erf(x);
                case ElementwiseOperation.Rsqrt() -> 1 / Math.sqrt(x);
                case ElementwiseOperation.Floor() -> Math.floor(x);
                case ElementwiseOperation.Ceil() -> Math.ceil(x);
                case ElementwiseOperation.Sign() -> Math.signum(x);
                case ElementwiseOperation.Relu() -> Math.max(x, 0.0);
                case ElementwiseOperation.Sigmoid() -> sigmoid(x);
                case ElementwiseOperation.Tanh() -> Math.tanh(x);
                case ElementwiseOperation.Gelu() -> x == Double.NEGATIVE_INFINITY ? -0.0
                        : x == Double.POSITIVE_INFINITY ? x : (0.5 * x) * (1 + erf(x / Math.sqrt(2)));
                case ElementwiseOperation.GeluTanhApproximation() -> x == Double.NEGATIVE_INFINITY ? -0.0
                        : x == Double.POSITIVE_INFINITY ? x
                        : (0.5 * x) * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * (x * x * x))));
                case ElementwiseOperation.Silu() -> x == Double.NEGATIVE_INFINITY ? -0.0
                        : x >= 0 ? x / (1 + Math.exp(-x)) : x * Math.exp(x) / (1 + Math.exp(x));
                case ElementwiseOperation.GreaterThan() -> bool(x > y);
                case ElementwiseOperation.GreaterOrEqual() -> bool(x >= y);
                case ElementwiseOperation.LessThan() -> bool(x < y);
                case ElementwiseOperation.LessOrEqual() -> bool(x <= y);
                case ElementwiseOperation.EqualTo() -> bool(x == y);
                case ElementwiseOperation.NotEqualTo() -> bool(x != y);
                case ElementwiseOperation.LogicalAnd() -> bool(x != 0 && y != 0);
                case ElementwiseOperation.LogicalOr() -> bool(x != 0 || y != 0);
                case ElementwiseOperation.LogicalNot() -> bool(x == 0);
                case ElementwiseOperation.IsFinite() -> bool(Double.isFinite(x));
                case ElementwiseOperation.IsNaN() -> bool(Double.isNaN(x));
                case ElementwiseOperation.IsInf() -> bool(Double.isInfinite(x));
                case ElementwiseOperation.Where() -> x != 0 ? y : values[2][project(index, shape, shapes[2])];
                case ElementwiseOperation.ScalarAdd(var value) -> x + TensorEvaluator.numericValue(value);
                case ElementwiseOperation.ScalarSub(var value) -> x - TensorEvaluator.numericValue(value);
                case ElementwiseOperation.ScalarMul(var value) -> x * TensorEvaluator.numericValue(value);
                case ElementwiseOperation.ScalarDiv(var value) -> x / TensorEvaluator.numericValue(value);
                case ElementwiseOperation.PositiveIntDivide(var divisor) -> (long) x / divisor;
                case ElementwiseOperation.ScalarMinimum(var value) -> Math.min(x, TensorEvaluator.numericValue(value));
                case ElementwiseOperation.ScalarMaximum(var value) -> Math.max(x, TensorEvaluator.numericValue(value));
                case ElementwiseOperation.ScalarPow(var value) -> Math.pow(x, TensorEvaluator.numericValue(value));
                case ElementwiseOperation.Clamp(var min, var max) ->
                        Math.min(Math.max(x, TensorEvaluator.numericValue(min)), TensorEvaluator.numericValue(max));
            };
        }
        return result;
    }

    private static double bool(boolean value) { return value ? 1 : 0; }

    private static double floatingMod(double x, double y) {
        double r = x % y;
        if (r == 0) return Math.copySign(0, y);
        return Math.copySign(1, r) == Math.copySign(1, y) ? r : r + y;
    }

    private static double power(DataType exponent, DataType type, double x, double y) {
        if (type.isIntegral() && exponent.isIntegral()) {
            long base = (long) x, count = (long) y, result = 1;
            if (count < 0) throw new IllegalArgumentException("Integer Pow requires nonnegative exponents");
            for (; count != 0; count >>>= 1, base *= base) if ((count & 1) != 0) result *= base;
            return type == DataType.INT32 ? (int) result : result;
        }
        var value = CastValueConversions.convert(ScalarValue.float64(Math.pow(x, y)), type);
        return TensorEvaluator.numericValue(value);
    }

    private static double bitCast(DataType source, DataType target, double x) {
        if (source == target) return x;
        long bits = switch (source) {
            case FLOAT64 -> Double.doubleToRawLongBits(x);
            case FLOAT32 -> Float.floatToRawIntBits((float) x);
            case FLOAT16 -> Float16Bits.fromFloat((float) x);
            case BFLOAT16 -> BFloat16Bits.fromFloat((float) x);
            case FLOAT8_E4M3 -> Float8E4M3Bits.fromFloat((float) x);
            case FLOAT8_E5M2 -> Float8E5M2Bits.fromFloat((float) x);
            case INT32, INT64 -> (long) x;
            case BOOL -> throw new AssertionError(source);
        };
        return switch (target) {
            case FLOAT64 -> Double.longBitsToDouble(bits);
            case FLOAT32 -> Float.intBitsToFloat((int) bits);
            case FLOAT16 -> Float16Bits.toFloat((short) bits);
            case BFLOAT16 -> BFloat16Bits.toFloat((short) bits);
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat((byte) bits);
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat((byte) bits);
            case INT32 -> (int) bits;
            case INT64 -> bits;
            case BOOL -> throw new AssertionError(target);
        };
    }

    private static double acosh(double x) {
        if (x >= 0x1p512) return Math.log(x) + Math.log(2);
        double d = x - 1;
        return Math.log1p(d + Math.sqrt(d) * Math.sqrt(x + 1));
    }

    private static double asinh(double x) {
        double a = Math.abs(x);
        double magnitude = a >= 0x1p512 ? Math.log(a) + Math.log(2)
                : Math.log1p(a + a * (a / (1 + Math.hypot(a, 1))));
        return Math.copySign(magnitude, x);
    }

    private static double sigmoid(double x) {
        if (x >= 0) return 1 / (1 + Math.exp(-x));
        double exp = Math.exp(x);
        return exp / (1 + exp);
    }

    private static int project(int index, long[] expanded, long[] original) {
        long result = 0;
        long stride = 1;
        for (int axis = expanded.length - 1; axis >= 0; axis--) {
            long coordinate = index % expanded[axis];
            index /= Math.toIntExact(expanded[axis]);
            int sourceAxis = axis - (expanded.length - original.length);
            if (sourceAxis >= 0) {
                if (original[sourceAxis] != 1) result += coordinate * stride;
                stride *= original[sourceAxis];
            }
        }
        return Math.toIntExact(result);
    }

    private static double erf(double x) {
        if (Double.isNaN(x) || x == 0) return x;
        double absolute = Math.abs(x);
        // erfc(6) is below half an ulp at 1, and the series otherwise has only positive terms.
        if (absolute >= 6) return Math.copySign(1, x);
        double term = absolute;
        double sum = term;
        for (int n = 1; ; n++) {
            term *= (2 * absolute * absolute) / (2 * n + 1);
            double next = sum + term;
            if (next == sum) return Math.copySign((2 / Math.sqrt(Math.PI)) * Math.exp(-absolute * absolute) * sum, x);
            sum = next;
        }
    }
}
