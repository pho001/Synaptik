package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import java.util.Arrays;
import java.util.List;

/** Local derivatives composed entirely from ordinary public operations; traversal normalizes inputs. */
final class ElementwiseVjpRules {
    private ElementwiseVjpRules() {}

    static List<Tensor> apply(ElementwiseOperation operation, List<Tensor> inputs,
            List<Tensor> outputs, int outputIndex, Tensor gradient) {
        Tensor output = outputs.get(outputIndex);
        Tensor input = inputs.getFirst();
        DataType type = output.descriptor().dataType();
        return switch (operation) {
            case ElementwiseOperation.Minimum() -> {
                Tensor right = inputs.get(1);
                yield List.of(extrema(input.lessThan(right), input.equalTo(right), gradient, output),
                        extrema(right.lessThan(input), right.equalTo(input), gradient, output));
            }
            case ElementwiseOperation.Maximum() -> {
                Tensor right = inputs.get(1);
                yield List.of(extrema(input.greaterThan(right), input.equalTo(right), gradient, output),
                        extrema(right.greaterThan(input), right.equalTo(input), gradient, output));
            }
            case ElementwiseOperation.Pow() -> {
                Tensor right = inputs.get(1);
                Tensor zeroExponent = right.equalTo(zero(right));
                // Outside the positive-base domain exponent derivatives are not real-valued.
                // Neutralize the constant-power singularity there without changing mixed
                // derivatives on positive bases or negative-base integer-power derivatives.
                Tensor constantBranch = zeroExponent.logicalAnd(input.greaterThan(zero(input)).logicalNot());
                Tensor safeInput = Tensor.where(constantBranch, one(input), input);
                yield List.of(gradient.mul(right).mul(safeInput.pow(right.sub(one(right)))),
                        gradient.mul(output).mul(input.log()));
            }
            case ElementwiseOperation.NumericBinary binary -> switch (binary) {
                case MOD, FMOD -> Arrays.asList(type.isFloating() ? gradient : null, null);
                case POWER -> {
                    if (!type.isFloating()) yield Arrays.asList(null, null);
                    var right = inputs.getLast();
                    if (right.descriptor().dataType().isIntegral())
                        yield Arrays.asList(integerPowerBaseDerivative(input, right, output, gradient), null);
                    var work = type == DataType.FLOAT64 || right.descriptor().dataType() == DataType.FLOAT64
                            ? DataType.FLOAT64 : DataType.FLOAT32;
                    yield apply(new ElementwiseOperation.Pow(),
                            List.of(input.cast(work), right.cast(work)), List.of(output.cast(work)), 0, gradient.cast(work));
                }
                case TRUNCATE_DIVIDE, SHIFT_LEFT, SHIFT_RIGHT -> Arrays.asList(null, null);
            };
            case ElementwiseOperation.BitCast ignored -> Arrays.asList((Tensor) null);
            case ElementwiseOperation.ScalarAdd(var value) -> List.of(gradient);
            case ElementwiseOperation.ScalarSub(var value) -> List.of(gradient);
            case ElementwiseOperation.ScalarMul(var value) -> List.of(gradient.mul(value));
            case ElementwiseOperation.ScalarDiv(var value) -> List.of(gradient.div(value));
            case ElementwiseOperation.PositiveIntDivide ignored -> Arrays.asList((Tensor) null);
            case ElementwiseOperation.ScalarMinimum(var value) -> List.of(scalarExtrema(input, gradient, value, false));
            case ElementwiseOperation.ScalarMaximum(var value) -> List.of(scalarExtrema(input, gradient, value, true));
            case ElementwiseOperation.ScalarPow(var value) ->
                    List.of(isZero(value) ? zero(input) : gradient.mul(value).mul(input.pow(exponentMinusOne(value))));
            case ElementwiseOperation.Clamp(var min, var max) -> List.of(clamp(input, gradient, min, max));
            case ElementwiseOperation.Where() -> {
                Tensor zero = zero(output);
                yield Arrays.asList(null, Tensor.where(input, gradient, zero), Tensor.where(input, zero, gradient));
            }
            case ElementwiseOperation.Abs() -> List.of(Tensor.where(input.greaterThan(zero(input)), gradient,
                    Tensor.where(input.lessThan(zero(input)), gradient.neg(), zero(input))));
            case ElementwiseOperation.Log1p() -> List.of(gradient.div(input.add(one(input))));
            case ElementwiseOperation.Expm1() -> List.of(gradient.mul(input.exp()));
            case ElementwiseOperation.Sin() -> List.of(gradient.mul(input.cos()));
            case ElementwiseOperation.Cos() -> List.of(gradient.mul(input.sin()).neg());
            case ElementwiseOperation.FloatUnary unary -> List.of(unary == ElementwiseOperation.FloatUnary.ROUND
                    ? zero(input) : floatUnary(unary, activationWork(input), activationWork(gradient)));
            case ElementwiseOperation.Bitwise bitwise -> bitwise == ElementwiseOperation.Bitwise.NOT
                    ? Arrays.asList((Tensor) null) : Arrays.asList(null, null);
            case ElementwiseOperation.Rsqrt() -> List.of(gradient.mul(coefficient(type, Coefficient.NEGATIVE_HALF))
                    .mul(output).mul(output).mul(output));
            case ElementwiseOperation.Sigmoid() -> List.of(gradient.mul(output).mul(one(output).sub(output)));
            case ElementwiseOperation.Tanh() -> List.of(gradient.mul(one(output).sub(output.mul(output))));
            case ElementwiseOperation.Erf() -> List.of(gradient.mul(input.mul(input).neg().exp())
                    .mul(coefficient(type, Coefficient.ERF)));
            case ElementwiseOperation.Floor(), ElementwiseOperation.Ceil(), ElementwiseOperation.Sign() -> List.of(zero(input));
            case ElementwiseOperation.Relu() -> List.of(Tensor.where(input.greaterThan(zero(input)), gradient, zero(input)));
            case ElementwiseOperation.Gelu() -> List.of(gelu(activationWork(input), activationWork(gradient)));
            case ElementwiseOperation.GeluTanhApproximation() ->
                    List.of(geluTanhApproximation(activationWork(input), activationWork(gradient)));
            case ElementwiseOperation.Silu() -> List.of(silu(activationWork(input), activationWork(gradient)));
            case ElementwiseOperation.GreaterThan(), ElementwiseOperation.GreaterOrEqual(),
                 ElementwiseOperation.LessThan(), ElementwiseOperation.LessOrEqual(),
                 ElementwiseOperation.EqualTo(), ElementwiseOperation.NotEqualTo(),
                 ElementwiseOperation.LogicalAnd(), ElementwiseOperation.LogicalOr() -> Arrays.asList(null, null);
            case ElementwiseOperation.LogicalNot(), ElementwiseOperation.IsFinite(),
                 ElementwiseOperation.IsNaN(), ElementwiseOperation.IsInf() -> Arrays.asList((Tensor) null);
        };
    }

    private static Tensor integerPowerBaseDerivative(Tensor input, Tensor exponent, Tensor output, Tensor gradient) {
        var base = input.cast(DataType.FLOAT64);
        var exact = exponent.cast(DataType.INT64);
        var factor = gradient.cast(DataType.FLOAT64).mul(exact.cast(DataType.FLOAT64));
        var previous = exact.sub(ScalarValue.int64(1));
        var power = new TensorProducer(ElementwiseOperation.NumericBinary.POWER, List.of(base, previous)).output(0);
        var ordinary = factor.mul(power);
        // Decrement before the floating conversion to preserve parity; INT64_MIN - 1
        // does not fit, so use x^n / x for that exponent instead.
        var minimum = Tensor.scalar(ScalarValue.int64(Long.MIN_VALUE));
        var exceptional = factor.mul(output.cast(DataType.FLOAT64)).div(base);
        var derivative = Tensor.where(exact.equalTo(minimum), exceptional, ordinary);
        return Tensor.where(exact.equalTo(zero(exact)), zero(derivative), derivative);
    }

    private static Tensor floatUnary(ElementwiseOperation.FloatUnary operation, Tensor x, Tensor gradient) {
        return switch (operation) {
            case ACOS, ASIN, ATANH -> {
                Tensor one = one(x);
                Tensor denominator = one.sub(x).mul(one.add(x));
                if (operation != ElementwiseOperation.FloatUnary.ATANH) denominator = denominator.sqrt();
                Tensor derivative = gradient.div(denominator);
                yield operation == ElementwiseOperation.FloatUnary.ACOS ? derivative.neg() : derivative;
            }
            case ATAN, ASINH -> {
                // Scale before squaring so large finite inputs retain their small derivatives.
                Tensor one = one(x);
                Tensor magnitude = x.abs();
                Tensor scale = magnitude.maximum(one);
                Tensor a = magnitude.minimum(one), b = one.div(scale);
                Tensor squares = a.mul(a).add(b.mul(b));
                Tensor scaled = gradient.div(scale);
                yield operation == ElementwiseOperation.FloatUnary.ATAN
                        ? scaled.div(scale).div(squares) : scaled.div(squares.sqrt());
            }
            case ACOSH -> {
                Tensor one = one(x);
                yield gradient.div(x.sub(one).sqrt()).div(x.add(one).sqrt());
            }
            case COSH -> gradient.mul(x.sinh());
            case SINH -> gradient.mul(x.cosh());
            case TAN -> {
                Tensor cosine = x.cos();
                yield gradient.div(cosine).div(cosine);
            }
            case ROUND -> throw new AssertionError("Round has a zero derivative");
        };
    }

    private static Tensor zero(Tensor input) {
        return hasObservedExtents(input) ? valueLike(ScalarValue.zero(input.descriptor().dataType()), input)
                : CreationOps.zerosLike(input);
    }

    private static Tensor one(Tensor input) {
        return hasObservedExtents(input) ? valueLike(ScalarValue.one(input.descriptor().dataType()), input)
                : CreationOps.onesLike(input);
    }

    private static Tensor valueLike(ScalarValue value, Tensor input) {
        var shape = input.descriptor().shape();
        return hasObservedExtents(input) ? RuntimeShapeOps.full(RuntimeShapeOps.shape(input), value, shape)
                : Tensor.full(shape, value);
    }

    private static boolean hasObservedExtents(Tensor input) {
        var shape = input.descriptor().shape();
        return shape.isRanked() && shape.dimensions().stream().anyMatch(ExpressionDimension.class::isInstance);
    }

    private static Tensor extrema(Tensor ordered, Tensor equal, Tensor gradient, Tensor output) {
        return Tensor.where(ordered, gradient, Tensor.where(equal,
                gradient.mul(coefficient(output.descriptor().dataType(), Coefficient.HALF)), zero(output)));
    }

    private static Tensor scalarExtrema(Tensor input, Tensor gradient, ScalarValue bound, boolean maximum) {
        Tensor candidate = valueLike(bound, input);
        return extrema(maximum ? input.greaterThan(candidate) : input.lessThan(candidate),
                input.equalTo(candidate), gradient, input);
    }

    private static Tensor clamp(Tensor input, Tensor gradient, ScalarValue min, ScalarValue max) {
        Tensor lower = valueLike(min, input);
        Tensor upper = valueLike(max, input);
        ScalarValue half = coefficient(input.descriptor().dataType(), Coefficient.HALF);
        Tensor lowered = input.maximum(min);
        Tensor upperRouted = Tensor.where(lowered.lessThan(upper), gradient,
                Tensor.where(lowered.equalTo(upper), gradient.mul(half), zero(input)));
        return Tensor.where(input.greaterThan(lower), upperRouted,
                Tensor.where(input.equalTo(lower), upperRouted.mul(half), zero(input)));
    }

    /** Fused activation math stays wide; the dispatcher restores the public input-gradient dtype. */
    private static Tensor activationWork(Tensor tensor) {
        DataType type = tensor.descriptor().dataType();
        return type == DataType.FLOAT32 || type == DataType.FLOAT64 ? tensor : tensor.cast(DataType.FLOAT32);
    }

    private static Tensor gelu(Tensor input, Tensor gradient) {
        DataType type = input.descriptor().dataType();
        Tensor phiCdf = one(input).add(input.mul(coefficient(type, Coefficient.INV_SQRT_2)).erf())
                .mul(coefficient(type, Coefficient.HALF));
        Tensor phiPdfTerm = input.mul(input.mul(input).mul(coefficient(type, Coefficient.NEGATIVE_HALF)).exp())
                .mul(coefficient(type, Coefficient.INV_SQRT_2_PI));
        return activationInfinitySelection(input, gradient, gradient.mul(phiCdf.add(phiPdfTerm)));
    }

    private static Tensor geluTanhApproximation(Tensor input, Tensor gradient) {
        DataType type = input.descriptor().dataType();
        Tensor squared = input.mul(input);
        Tensor u = input.add(squared.mul(input).mul(coefficient(type, Coefficient.GELU_CUBIC)))
                .mul(coefficient(type, Coefficient.SQRT_2_OVER_PI));
        Tensor t = u.tanh();
        Tensor uPrime = one(input).add(squared.mul(coefficient(type, Coefficient.GELU_CUBIC_DERIVATIVE)))
                .mul(coefficient(type, Coefficient.SQRT_2_OVER_PI));
        Tensor regular = gradient.mul(one(input).add(t).mul(coefficient(type, Coefficient.HALF))
                .add(input.mul(one(input).sub(t.mul(t))).mul(uPrime).mul(coefficient(type, Coefficient.HALF))));
        return activationInfinitySelection(input, gradient, regular);
    }

    private static Tensor silu(Tensor input, Tensor gradient) {
        Tensor sigmoid = input.sigmoid();
        Tensor regular = gradient.mul(sigmoid).mul(one(input).add(input.mul(one(input).sub(sigmoid))));
        return activationInfinitySelection(input, gradient, regular);
    }

    private static Tensor activationInfinitySelection(Tensor input, Tensor gradient, Tensor regular) {
        return Tensor.where(input.isInf(), Tensor.where(input.greaterThan(zero(input)), gradient, zero(input)), regular);
    }

    private static boolean isZero(ScalarValue value) {
        return switch (value.dataType()) {
            case FLOAT8_E4M3 -> (value.float8E4m3Bits() & 0x7F) == 0;
            case FLOAT8_E5M2 -> (value.float8E5m2Bits() & 0x7F) == 0;
            case BFLOAT16 -> (value.bfloat16Bits() & 0x7FFF) == 0;
            case FLOAT16 -> (value.float16Bits() & 0x7FFF) == 0;
            case FLOAT32 -> value.float32Value() == 0.0f;
            case FLOAT64 -> value.float64Value() == 0.0d;
            case INT32, INT64, BOOL -> throw new IllegalStateException("non-floating scalar exponent");
        };
    }

    /** Exactly one subtraction in the exponent's represented type, including low-format rounding. */
    private static ScalarValue exponentMinusOne(ScalarValue exponent) {
        return switch (exponent.dataType()) {
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3(Float8E4M3Bits.toFloat(exponent.float8E4m3Bits()) - 1.0f);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2(Float8E5M2Bits.toFloat(exponent.float8E5m2Bits()) - 1.0f);
            case BFLOAT16 -> ScalarValue.bfloat16(BFloat16Bits.toFloat(exponent.bfloat16Bits()) - 1.0f);
            case FLOAT16 -> CastValueConversions.convert(
                    ScalarValue.float32(Float16Bits.toFloat(exponent.float16Bits()) - 1.0f), DataType.FLOAT16);
            case FLOAT32 -> ScalarValue.float32(exponent.float32Value() - 1.0f);
            case FLOAT64 -> ScalarValue.float64(exponent.float64Value() - 1.0d);
            case INT32, INT64, BOOL -> throw new IllegalStateException("non-floating scalar exponent");
        };
    }

    private static ScalarValue coefficient(DataType type, Coefficient coefficient) {
        return switch (type) {
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits(coefficient.e4m3);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits(coefficient.e5m2);
            case BFLOAT16 -> ScalarValue.bfloat16Bits(coefficient.bfloat16);
            case FLOAT16 -> ScalarValue.float16Bits(coefficient.float16);
            case FLOAT32 -> ScalarValue.float32(Float.intBitsToFloat(coefficient.float32));
            case FLOAT64 -> ScalarValue.float64(Double.longBitsToDouble(coefficient.float64));
            case INT32, INT64, BOOL -> throw new IllegalStateException("non-floating coefficient type: " + type);
        };
    }

    /** Fixed correctly rounded coefficients from the original elementwise gradient rules. */
    private enum Coefficient {
        HALF(0x30, 0x38, 0x3F00, 0x3800, 0x3F000000, 0x3FE0000000000000L),
        NEGATIVE_HALF(0xB0, 0xB8, 0xBF00, 0xB800, 0xBF000000, 0xBFE0000000000000L),
        INV_SQRT_2(0x33, 0x3A, 0x3F35, 0x39A8, 0x3F3504F3, 0x3FE6A09E667F3BCDL),
        INV_SQRT_2_PI(0x2D, 0x36, 0x3ECC, 0x3662, 0x3ECC422A, 0x3FD9884533D43651L),
        SQRT_2_OVER_PI(0x35, 0x3A, 0x3F4C, 0x3A62, 0x3F4C422A, 0x3FE9884533D43651L),
        GELU_CUBIC(0x13, 0x2A, 0x3D37, 0x29B9, 0x3D372713, 0x3FA6E4E26D4801F7L),
        GELU_CUBIC_DERIVATIVE(0x21, 0x30, 0x3E09, 0x304B, 0x3E095D4F, 0x3FC12BA9D1F60179L),
        ERF(0x39, 0x3D, 0x3F90, 0x3C83, 0x3F906EBB, 0x3FF20DD750429B6DL);

        private final byte e4m3;
        private final byte e5m2;
        private final short bfloat16;
        private final short float16;
        private final int float32;
        private final long float64;

        Coefficient(int e4m3, int e5m2, int bfloat16, int float16, int float32, long float64) {
            this.e4m3 = (byte) e4m3;
            this.e5m2 = (byte) e5m2;
            this.bfloat16 = (short) bfloat16;
            this.float16 = (short) float16;
            this.float32 = float32;
            this.float64 = float64;
        }
    }
}
