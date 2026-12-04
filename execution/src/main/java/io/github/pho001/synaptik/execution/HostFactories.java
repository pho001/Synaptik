package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.util.Objects;
import java.util.Random;

/** Cold host construction only: one private payload, with no tensor, runtime or shared RNG. */
final class HostFactories {
    private HostFactories() {}

    static HostValue range(DataType type, long start, long end, long step) {
        requireNumeric(type);
        requireDirection(Long.compare(start, end), Long.compare(step, 0));
        BigInteger first = BigInteger.valueOf(start);
        BigInteger increment = BigInteger.valueOf(step);
        BigInteger distance = BigInteger.valueOf(end).subtract(first).abs();
        BigInteger magnitude = increment.abs();
        int count = checkedCount(distance.add(magnitude).subtract(BigInteger.ONE).divide(magnitude));
        if (type == DataType.INT32) {
            BigInteger last = first.add(increment.multiply(BigInteger.valueOf(count - 1L)));
            if (start < Integer.MIN_VALUE || start > Integer.MAX_VALUE
                    || last.compareTo(BigInteger.valueOf(Integer.MIN_VALUE)) < 0
                    || last.compareTo(BigInteger.valueOf(Integer.MAX_VALUE)) > 0) {
                throw new IllegalArgumentException("Range values do not fit INT32");
            }
        }
        Output output = new Output(type, Shape.of(count));
        long value = start;
        for (int index = 0; index < count; index++) {
            output.putLong((long) index * output.width, value);
            // Every emitted value is in the signed-long interval. Do not compute the unused tail.
            if (index + 1 < count) value = Math.addExact(value, step);
        }
        return output.finish();
    }

    static HostValue range(DataType type, double start, double end, double step) {
        requireFloating(type);
        if (!Double.isFinite(start) || !Double.isFinite(end) || !Double.isFinite(step)) {
            throw new IllegalArgumentException("Floating range bounds and step must be finite");
        }
        requireDirection(start == end ? 0 : Double.compare(start, end), step > 0 ? 1 : step < 0 ? -1 : 0);
        // Exact binary64 inputs, not their shortened decimal renderings. Subtraction cannot overflow.
        BigDecimal distance = new BigDecimal(end).subtract(new BigDecimal(start)).abs();
        BigDecimal magnitude = new BigDecimal(step).abs();
        int count = checkedCount(distance.divide(magnitude, 0, RoundingMode.CEILING).toBigIntegerExact());
        // Rounding the last mathematical sample can hit end. Find the first rounded endpoint
        // without traversing or allocating the potentially oversized domain.
        int low = 0;
        int high = count;
        while (low < high) {
            int middle = low + (high - low) / 2;
            double value = Math.fma((double) middle, step, start);
            if (step > 0 ? value < end : value > end) low = middle + 1;
            else high = middle;
        }
        count = low;
        Output output = new Output(type, Shape.of(count));
        for (int index = 0; index < count; index++) {
            output.putDouble((long) index * output.width, index == 0 ? start : Math.fma((double) index, step, start));
        }
        return output.finish();
    }

    static HostValue randomNormal(DataType type, Shape shape, long seed, double mean, double std) {
        requireFloating(type);
        if (!Double.isFinite(mean) || !Double.isFinite(std) || std < 0) {
            throw new IllegalArgumentException("Normal mean must be finite and deviation finite and nonnegative");
        }
        Output output = new Output(type, shape);
        Random random = new Random(seed);
        for (long offset = 0; offset < output.bytes.length; offset += output.width) {
            output.putSample(offset, mean + random.nextGaussian() * std);
        }
        return output.finish();
    }

    static HostValue randomUniform(DataType type, Shape shape, long seed, double min, double max) {
        requireFloating(type);
        if (!Double.isFinite(min) || !Double.isFinite(max) || !(min < max)) {
            throw new IllegalArgumentException("Uniform bounds must be finite and strictly ordered");
        }
        Output output = new Output(type, shape);
        Random random = new Random(seed);
        for (long offset = 0; offset < output.bytes.length; offset += output.width) {
            output.putSample(offset, random.nextDouble(min, max));
        }
        return output.finish();
    }

    static HostValue randomInt(DataType type, Shape shape, long seed, long min, long max) {
        Objects.requireNonNull(type, "dataType");
        if (!type.isIntegral()) throw new IllegalArgumentException("Integer sampling requires INT32 or INT64");
        if (min >= max) throw new IllegalArgumentException("Integer bounds must be strictly ordered");
        if (type == DataType.INT32 && (min < Integer.MIN_VALUE || max > Integer.MAX_VALUE)) {
            throw new IllegalArgumentException("Integer bounds must both fit INT32");
        }
        Output output = new Output(type, shape);
        Random random = new Random(seed);
        if (type == DataType.INT32) {
            for (long offset = 0; offset < output.bytes.length; offset += Integer.BYTES) {
                output.data.set(ValueLayout.JAVA_INT_UNALIGNED, offset, random.nextInt((int) min, (int) max));
            }
        } else {
            for (long offset = 0; offset < output.bytes.length; offset += Long.BYTES) {
                output.data.set(ValueLayout.JAVA_LONG_UNALIGNED, offset, random.nextLong(min, max));
            }
        }
        return output.finish();
    }

    static HostValue randomBernoulli(DataType type, Shape shape, long seed, double probability) {
        Objects.requireNonNull(type, "dataType");
        if (!Double.isFinite(probability) || probability < 0 || probability > 1) {
            throw new IllegalArgumentException("Bernoulli probability must be finite and in [0,1]");
        }
        Output output = new Output(type, shape);
        Random random = new Random(seed);
        long one = switch (type) {
            case FLOAT64 -> Double.doubleToRawLongBits(1);
            case FLOAT32 -> Float.floatToRawIntBits(1);
            case BFLOAT16 -> BFloat16Bits.fromFloat(1);
            case FLOAT16 -> Float16Bits.fromFloat(1);
            case FLOAT8_E4M3 -> Float8E4M3Bits.fromFloat(1);
            case FLOAT8_E5M2 -> Float8E5M2Bits.fromFloat(1);
            case INT64, INT32, BOOL -> 1;
        };
        for (long offset = 0; offset < output.bytes.length; offset += output.width) {
            if (random.nextDouble() < probability) {
                switch (output.width) {
                    case 8 -> output.data.set(ValueLayout.JAVA_LONG_UNALIGNED, offset, one);
                    case 4 -> output.data.set(ValueLayout.JAVA_INT_UNALIGNED, offset, (int) one);
                    case 2 -> output.data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, (short) one);
                    case 1 -> output.data.set(ValueLayout.JAVA_BYTE, offset, (byte) one);
                    default -> throw new AssertionError("Unsupported dtype width");
                }
            }
        }
        return output.finish();
    }

    private static int checkedCount(BigInteger count) {
        if (count.compareTo(BigInteger.valueOf(Integer.MAX_VALUE)) > 0) {
            throw new IllegalArgumentException("Range exceeds the Java array ceiling");
        }
        return count.intValueExact();
    }

    private static void requireDirection(int bounds, int direction) {
        if (direction == 0) throw new IllegalArgumentException("Range step must not be zero");
        if (bounds == 0) throw new IllegalArgumentException("Range must contain at least one element");
        if (bounds == direction) throw new IllegalArgumentException("Range step must advance toward end");
    }

    private static void requireNumeric(DataType type) {
        Objects.requireNonNull(type, "dataType");
        if (type == DataType.BOOL) throw new IllegalArgumentException("Range does not support BOOL");
    }

    private static void requireFloating(DataType type) {
        Objects.requireNonNull(type, "dataType");
        if (!type.isFloating()) throw new IllegalArgumentException("Floating construction requires a floating dtype");
    }

    /** Private writable bytes transfer to HostValue exactly once after construction. */
    static final class Output {
        final TensorDescriptor descriptor;
        final DataType type;
        final int width;
        final byte[] bytes;
        final MemorySegment data;

        Output(DataType type, Shape shape) {
            this.type = Objects.requireNonNull(type, "dataType");
            descriptor = new TensorDescriptor(type, Objects.requireNonNull(shape, "shape"));
            width = type.bitWidth() / Byte.SIZE;
            bytes = new byte[HostValue.byteLength(descriptor)];
            data = MemorySegment.ofArray(bytes);
        }

        HostValue finish() {
            return HostValue.adopt(descriptor, bytes);
        }

        void putSample(long offset, double value) {
            if (type == DataType.BFLOAT16) {
                // Preserve the original TensorRandoms BF16 double-rounding convention.
                data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, BFloat16Bits.fromFloat((float) value));
            } else putDouble(offset, value);
        }

        void putLong(long offset, long value) {
            switch (type) {
                case INT64 -> data.set(ValueLayout.JAVA_LONG_UNALIGNED, offset, value);
                case INT32 -> data.set(ValueLayout.JAVA_INT_UNALIGNED, offset, (int) value);
                case BOOL -> data.set(ValueLayout.JAVA_BYTE, offset, (byte) (value == 0 ? 0 : 1));
                case FLOAT64 -> data.set(ValueLayout.JAVA_DOUBLE_UNALIGNED, offset, (double) value);
                case FLOAT32 -> data.set(ValueLayout.JAVA_FLOAT_UNALIGNED, offset, (float) value);
                case BFLOAT16 -> data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, value == 0 ? (short) 0
                        : value == 1 ? (short) 0x3F80
                        : CastValueConversions.convert(ScalarValue.int64(value), type).bfloat16Bits());
                // These formats' rounding boundaries are all exactly representable in binary64;
                // integers too large for exact binary64 representation already overflow the format.
                case FLOAT16 -> data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, Float16Bits.fromDouble((double) value));
                case FLOAT8_E4M3 -> data.set(ValueLayout.JAVA_BYTE, offset, Float8E4M3Bits.fromDouble((double) value));
                case FLOAT8_E5M2 -> data.set(ValueLayout.JAVA_BYTE, offset, Float8E5M2Bits.fromDouble((double) value));
            }
        }

        void putFloat(long offset, float value) {
            if (type == DataType.FLOAT32) {
                data.set(ValueLayout.JAVA_FLOAT_UNALIGNED, offset, value);
            } else if (type == DataType.FLOAT64 && Float.isNaN(value)) {
                // Widen NaN payloads exactly, including signaling bits; ordinary Java casts may quiet them.
                data.set(ValueLayout.JAVA_DOUBLE_UNALIGNED, offset,
                        CastValueConversions.convert(ScalarValue.float32(value), type).float64Value());
            } else if (type == DataType.BFLOAT16) {
                data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, BFloat16Bits.fromFloat(value));
            } else putDouble(offset, value);
        }

        void putDouble(long offset, double value) {
            switch (type) {
                case FLOAT64 -> data.set(ValueLayout.JAVA_DOUBLE_UNALIGNED, offset, value);
                case FLOAT32 -> data.set(ValueLayout.JAVA_FLOAT_UNALIGNED, offset,
                        Double.isNaN(value) ? Float.intBitsToFloat(0x7FC00000) : (float) value);
                case BFLOAT16 -> data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset,
                        CastValueConversions.convert(ScalarValue.float64(value), type).bfloat16Bits());
                case FLOAT16 -> data.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, Float16Bits.fromDouble(value));
                case FLOAT8_E4M3 -> data.set(ValueLayout.JAVA_BYTE, offset, Float8E4M3Bits.fromDouble(value));
                case FLOAT8_E5M2 -> data.set(ValueLayout.JAVA_BYTE, offset, Float8E5M2Bits.fromDouble(value));
                case INT64 -> data.set(ValueLayout.JAVA_LONG_UNALIGNED, offset, (long) value);
                case INT32 -> data.set(ValueLayout.JAVA_INT_UNALIGNED, offset, (int) value);
                case BOOL -> data.set(ValueLayout.JAVA_BYTE, offset, (byte) (value == 0 ? 0 : 1));
            }
        }
    }
}
