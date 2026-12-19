package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.training.optimizer.Sgd;

/** A coefficient is validated and published in the exact representation of its working dtype. */
final class OptimizerScalars {
    enum Range { POSITIVE, NONNEGATIVE, UNIT, CLOSED_UNIT }
    enum MomentumRounding { DIRECT, LEGACY_BFLOAT16 }

    private OptimizerScalars() {}

    static ScalarValue momentum(Sgd optimizer, DataType type, MomentumRounding rounding) {
        double value = optimizer.momentum();
        if (type == DataType.BFLOAT16 && rounding == MomentumRounding.LEGACY_BFLOAT16) value = (float) value;
        var momentum = checked(type, "momentum", value, Range.UNIT);
        if (optimizer.nesterov() && isZero(momentum)) {
            throw new IllegalArgumentException("Nesterov is invalid after " + type + " rounding");
        }
        return momentum;
    }

    static ScalarValue checked(DataType type, String field, double value, Range range) {
        var scalar = round(type, value);
        double rounded = numeric(scalar);
        boolean inRange = switch (range) {
            case POSITIVE -> rounded > 0;
            case NONNEGATIVE -> rounded >= 0;
            case UNIT -> rounded >= 0 && rounded < 1;
            case CLOSED_UNIT -> rounded >= 0 && rounded <= 1;
        };
        if (!Double.isFinite(rounded) || !inRange) {
            throw new IllegalArgumentException(field + " is invalid after " + type + " rounding: " + rounded);
        }
        return scalar;
    }

    static ScalarValue one(DataType type) {
        return round(type, 1);
    }

    static Tensor nonzero(ScalarValue scalar) {
        return isZero(scalar) ? null : Tensor.scalar(scalar);
    }

    static boolean isZero(ScalarValue scalar) {
        return numeric(scalar) == 0;
    }

    private static ScalarValue round(DataType type, double value) {
        return switch (type) {
            case FLOAT16 -> ScalarValue.float16Bits(Float16Bits.fromDouble(value));
            case BFLOAT16 -> ScalarValue.bfloat16Bits(BFloat16Bits.fromDouble(value));
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT64 -> ScalarValue.float64(value);
            default -> throw new IllegalArgumentException("Unsupported optimizer dtype: " + type);
        };
    }

    private static double numeric(ScalarValue scalar) {
        return switch (scalar.dataType()) {
            case FLOAT16 -> Float16Bits.toFloat(scalar.float16Bits());
            case BFLOAT16 -> BFloat16Bits.toFloat(scalar.bfloat16Bits());
            case FLOAT32 -> scalar.float32Value();
            case FLOAT64 -> scalar.float64Value();
            default -> throw new IllegalArgumentException("Unsupported optimizer dtype: " + scalar.dataType());
        };
    }
}
