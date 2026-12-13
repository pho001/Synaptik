package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;

/** Activations with coefficients interpreted in the input storage dtype. */
public final class ActivationOps {
    private static final StaticDimension ONE = new StaticDimension(1);

    private ActivationOps() {}

    /** Exponential linear activation with an outer scale (SELU). Signed zeros and NaN select gamma times the input. */
    public static Tensor elu(Tensor input, float alpha, float gamma) {
        return elu(input, value(input, alpha), gamma);
    }

    /**
     * Applies ELU with a finite coefficient in the floating input's dtype.
     * FLOAT16 and BFLOAT16 round the coefficient to the input dtype and use FLOAT32 intermediates.
     * FLOAT64 retains the double coefficient. Signed zeros and NaN select the identity branch.
     */
    public static Tensor elu(Tensor input, double alpha) {
        var storage = coefficientType(input, alpha, "alpha");
        var coefficient = switch (storage) {
            // FP8 uses its existing float-to-storage coefficient conversion.
            case FLOAT8_E4M3, FLOAT8_E5M2 -> ScalarValue.float32((float) alpha);
            default -> ScalarValue.float64(alpha);
        };
        return elu(input, CastValueConversions.convert(coefficient, storage), 1f);
    }

    private static Tensor elu(Tensor input, ScalarValue alpha, float gamma) {
        var x = widen(input);
        var storage = input.descriptor().dataType();
        var work = x.descriptor().dataType();
        var zero = ScalarValue.zero(work);
        var negative = x.minimum(zero).expm1().mul(CastValueConversions.convert(alpha, work));
        var activation = Tensor.where(x.lessThan(Tensor.scalar(zero)), negative, x);
        return restore(scale(activation, rounded(storage, gamma)), storage);
    }

    /** Continuously differentiable exponential linear activation. */
    public static Tensor celu(Tensor input, float alpha) {
        var x = widen(input);
        var storage = input.descriptor().dataType();
        alpha = rounded(storage, alpha);
        boolean regular = Float.isFinite(alpha) && alpha != 0;
        var zero = value(x, 0);
        var negative = scaledExpm1(regular ? x.minimum(zero) : x, alpha);
        return restore(x.maximum(zero).add(regular ? negative : negative.minimum(zero)), storage);
    }

    /** Scales only negative inputs. */
    public static Tensor leakyRelu(Tensor x, float alpha) {
        return alpha == 1 ? x : leakyRelu(x, value(x, alpha));
    }

    /**
     * Scales negative inputs by a finite slope in the floating input's dtype.
     * FLOAT64 retains the double coefficient. Signed zeros and NaN select the identity branch.
     */
    public static Tensor leakyRelu(Tensor input, double negativeSlope) {
        var type = coefficientType(input, negativeSlope, "negativeSlope");
        var slope = type == DataType.FLOAT64 ? ScalarValue.float64(negativeSlope)
                : CastValueConversions.convert(ScalarValue.float32((float) negativeSlope), type);
        return leakyRelu(input, slope);
    }

    private static Tensor leakyRelu(Tensor x, ScalarValue slope) {
        return Tensor.where(x.lessThan(zero(x)), x.mul(slope), x);
    }

    private static DataType coefficientType(Tensor input, double value, String name) {
        var type = input.descriptor().dataType();
        if (!Double.isFinite(value)) throw new IllegalArgumentException(name + " must be finite");
        if (!type.isFloating()) throw new IllegalArgumentException("Activation requires a floating input, got " + type);
        return type;
    }

    /** Clamps an affine transform to [0, 1]. */
    public static Tensor hardSigmoid(Tensor x, float alpha, float beta) {
        return scale(x, alpha).add(value(x, beta)).minimum(value(x, 1)).maximum(value(x, 0));
    }

    /** Multiplies the input by hard sigmoid with slope 1/6 and offset 1/2. */
    public static Tensor hardSwish(Tensor x) {
        return x.mul(hardSigmoid(x, 1.0f / 6, 0.5f));
    }

    /** Selects the first maximum per slice and encodes it as one, with zeros elsewhere. */
    public static Tensor hardmax(Tensor input, int axis) {
        var descriptor = input.descriptor();
        var type = descriptor.dataType();
        if (!type.isFloating() || descriptor.hasLogicalFormat())
            throw new IllegalArgumentException("Hardmax requires an ordinary floating input");
        var shape = descriptor.shape();
        int selected = shape.normalizeAxis(axis);
        if (shape.knownElementCount().orElse(-1) == 0) return input.contiguous();
        var keys = ReductionOps.orderedKey(input, true, true);
        if (DimensionExpressions.minimum(shape.dimension(selected)) <= 0) {
            // The last lane cannot beat an original key and keeps the reduction defined on empty axes.
            var after = new long[shape.rank()];
            after[selected] = 1;
            keys = keys.pad(new long[shape.rank()], after, ReductionOps.keyLimit(keys.descriptor().dataType(), false));
        }
        return Tensor.iota(shape, selected, DataType.INT64).equalTo(keys.argMax(selected, true)).cast(type);
    }

    /** Evaluates x * sigmoid(alpha * x), using native SiLU when alpha is one. */
    public static Tensor swish(Tensor input, float alpha) {
        var storage = input.descriptor().dataType();
        if (!storage.isFloating()) throw new IllegalArgumentException("Swish requires a floating input");
        if (alpha == 1) return input.silu();
        var work = storage == DataType.FLOAT64 ? input : input.cast(DataType.FLOAT32);
        return work.mul(work.mul(value(work, alpha)).sigmoid()).cast(storage);
    }

    /** Evaluates log(1 + exp(x)) without overflow or cancellation of small results. */
    public static Tensor softplus(Tensor x) {
        return restore(softplusWork(widen(x)), x.descriptor().dataType());
    }

    /** Evaluates x / (1 + abs(x)). */
    public static Tensor softsign(Tensor x) {
        return x.div(x.abs().add(value(x, 1)));
    }

    /** Keeps only inputs strictly greater than the threshold. */
    public static Tensor thresholdedRelu(Tensor x, float threshold) {
        return Tensor.where(x.greaterThan(Tensor.scalar(value(x, threshold))), x, zero(x));
    }

    /** Evaluates x * tanh(softplus(x)), widening narrow floating intermediates. */
    public static Tensor mish(Tensor input) {
        var x = widen(input);
        return restore(x.mul(softplusWork(x).tanh()), input.descriptor().dataType());
    }

    /** Applies the signed bias strictly outside the symmetric threshold. */
    public static Tensor shrink(Tensor x, float thresholdValue, float bias) {
        var threshold = Tensor.scalar(value(x, thresholdValue));
        var offset = value(x, bias);
        var below = x.lessThan(threshold.neg());
        var above = x.greaterThan(threshold);
        var type = x.descriptor().dataType();
        var zeroValue = ScalarValue.zero(type);
        var zero = Tensor.scalar(zeroValue);
        if (offset.equals(zeroValue) && (type.isIntegral() || thresholdValue >= 0)) {
            return Tensor.where(below.logicalOr(above), x, zero);
        }
        return Tensor.where(below, x.add(offset), Tensor.where(above, x.sub(offset), zero));
    }

    /** Scales negative inputs by a slope that broadcasts unidirectionally to the input. */
    public static Tensor prelu(Tensor x, Tensor slope) {
        var target = x.descriptor().shape();
        var shape = slope.descriptor().shape();
        int offset = target.rank() - shape.rank();
        if (offset < 0) throw new IllegalArgumentException("PRelu slope must broadcast unidirectionally to X");
        boolean deferred = false;
        for (int axis = 0; axis < shape.rank(); axis++) {
            var from = shape.dimension(axis);
            var to = target.dimension(offset + axis);
            if (!from.equals(ONE) && !from.equals(to)) {
                if (from.isStatic() && to.isStatic()) {
                    throw new IllegalArgumentException("PRelu slope must broadcast unidirectionally to X");
                }
                deferred = true;
            }
        }
        if (deferred) slope = slope.expand(target);
        var format = x.descriptor().encodedDataType().orElse(null);
        if (format == null) return Tensor.where(x.lessThan(zero(x)), x.mul(slope), x);
        var unsignedZero = new TensorProducer(new IndexOperation.EncodedCast(null, format, null, true, CastRounding.UP),
                List.of(Tensor.scalar(ScalarValue.int32(0)))).output(0);
        var negative = new TensorProducer(new IndexOperation.UnsignedBinary(format, UnsignedKind.LESS),
                List.of(x, unsignedZero)).output(0);
        var product = new TensorProducer(new IndexOperation.UnsignedBinary(format, UnsignedKind.MUL),
                List.of(x, slope)).output(0);
        return Tensor.where(negative, product, x);
    }

    private static Tensor scaledExpm1(Tensor x, float scale) {
        var one = value(x, 1);
        var exp = (scale == 1 ? x : x.div(value(x, scale))).exp();
        var difference = exp.sub(one);
        var direct = scale(difference, scale);
        if (!Float.isFinite(scale) || scale == 0) return direct;

        // Close to one, recover lost precision with (exp(z) - 1) / log(exp(z)), z = x / scale.
        // Applying the ratio to x directly also avoids underflow in z losing an otherwise representable result.
        var near = exp.greaterThan(Tensor.scalar(value(x, 0.5f)));
        if (scale < 0) near = near.logicalAnd(exp.lessThan(Tensor.scalar(value(x, 2))));
        var roundedToOne = exp.equalTo(Tensor.scalar(one));
        var correction = near.logicalAnd(roundedToOne.logicalNot());
        var logInput = Tensor.where(correction, exp, Tensor.scalar(value(x, 2)));
        var corrected = Tensor.where(roundedToOne, x, x.mul(difference.div(logInput.log())));
        return Tensor.where(near, corrected, direct);
    }

    private static Tensor softplusWork(Tensor x) {
        var zero = zero(x);
        var nonnegative = x.greaterOrEqual(zero);
        // Select a smooth branch at zero and keep the exponential argument nonpositive.
        var exponent = Tensor.where(nonnegative, x.neg(), x);
        return Tensor.where(nonnegative, x, zero).add(exponent.exp().log1p());
    }

    private static Tensor restore(Tensor x, DataType storage) {
        return x.descriptor().dataType() == storage ? x : x.cast(storage);
    }

    private static Tensor widen(Tensor x) {
        return switch (x.descriptor().dataType()) {
            case FLOAT16, BFLOAT16 -> x.cast(DataType.FLOAT32);
            default -> x;
        };
    }

    private static float rounded(DataType type, float value) {
        return switch (type) {
            case FLOAT16 -> Float16Bits.toFloat(Float16Bits.fromFloat(value));
            case BFLOAT16 -> BFloat16Bits.toFloat(BFloat16Bits.fromFloat(value));
            default -> value;
        };
    }

    private static Tensor scale(Tensor x, float coefficient) {
        return coefficient == 1 ? x : x.mul(value(x, coefficient));
    }

    private static Tensor zero(Tensor x) {
        return Tensor.scalar(ScalarValue.zero(x.descriptor().dataType()));
    }

    private static ScalarValue value(Tensor x, float value) {
        var type = x.descriptor().dataType();
        return switch (type) {
            case INT32 -> ScalarValue.int32((int) value);
            case INT64 -> ScalarValue.int64((long) value);
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32(value);
            case FLOAT16 -> ScalarValue.float16(value);
            case BFLOAT16 -> ScalarValue.bfloat16(value);
            default -> throw new IllegalArgumentException("Unsupported activation dtype: " + type);
        };
    }
}
