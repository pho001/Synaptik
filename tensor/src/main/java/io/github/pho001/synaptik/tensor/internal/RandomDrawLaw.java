package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation.RandomDraw;

/** Maps unit samples to configured intervals without changing their cursor consumption. */
public final class RandomDrawLaw {
    private RandomDrawLaw() {}

    public interface Arithmetic<V> {
        V number(double value);
        V add(V a, V b);
        V subtract(V a, V b);
        V multiply(V a, V b);
        V maximum(V a, V b);
        V minimum(V a, V b);
    }

    public static boolean constant(RandomDraw draw) {
        return draw.normal() ? draw.second() == 0 : draw.first() == draw.second();
    }

    public static long seedBits(float seed) {
        return Integer.toUnsignedLong(Float.floatToRawIntBits(seed));
    }

    public static <V> V rescale(RandomDraw draw, DataType work, V unit, Arithmetic<V> math) {
        if (!draw.normal() && draw.first() == 0 && draw.second() == 1 && work == draw.dataType()) return unit;
        var low = math.number(draw.first());
        if (draw.normal()) return math.add(low, math.multiply(math.number(draw.second()), unit));
        double span = (double) draw.second() - draw.first();
        V sample;
        if (work == DataType.FLOAT64 || span <= Float.MAX_VALUE) {
            sample = math.add(low, math.multiply(math.number(span), unit));
        } else {
            // Finite endpoints need not have a representable difference in binary32.
            sample = math.add(math.multiply(math.subtract(math.number(1), unit), low),
                    math.multiply(unit, math.number(draw.second())));
        }
        double lower = uniformBound(draw.dataType(), draw.first(), false);
        double upper = uniformBound(draw.dataType(), draw.second(), true);
        // Rounding is the only option if the interval contains no representable value.
        return lower <= upper ? math.minimum(math.maximum(sample, math.number(lower)), math.number(upper)) : sample;
    }

    private static double uniformBound(DataType type, float bound, boolean exclusiveUpper) {
        if (type == DataType.FLOAT64) return exclusiveUpper ? Math.nextDown((double) bound) : bound;
        if (type == DataType.FLOAT32) return exclusiveUpper ? Math.nextDown(bound) : bound;
        boolean half = type == DataType.FLOAT16;
        int bits = Short.toUnsignedInt(half ? Float16Bits.fromFloat(bound) : BFloat16Bits.fromFloat(bound));
        float rounded = half ? Float16Bits.toFloat((short) bits) : BFloat16Bits.toFloat((short) bits);
        if (exclusiveUpper ? rounded >= bound : rounded < bound) {
            // IEEE sign-magnitude order reverses for negatives. Step across zero explicitly.
            if ((bits & 0x7fff) == 0) bits = exclusiveUpper ? 0x8001 : 1;
            else bits += exclusiveUpper == ((bits & 0x8000) != 0) ? 1 : -1;
        }
        return half ? Float16Bits.toFloat((short) bits) : BFloat16Bits.toFloat((short) bits);
    }
}
