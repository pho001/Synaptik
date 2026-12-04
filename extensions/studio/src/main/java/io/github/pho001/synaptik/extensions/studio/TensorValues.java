package io.github.pho001.synaptik.extensions.studio;

import java.lang.foreign.ValueLayout;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Exact detached-value formatting shared by stored/live inspection and source previews. */
final class TensorValues {
    private TensorValues() {}

    static long offset(TensorDescriptor descriptor, String index) {
        Objects.requireNonNull(descriptor, "descriptor");
        Objects.requireNonNull(index, "index");
        if (!descriptor.shape().isFullyStatic()) throw new IllegalArgumentException("Coordinates require a concrete shape");
        String text = index.trim();
        if (text.startsWith("[") || text.endsWith("]")) {
            if (!text.startsWith("[") || !text.endsWith("]")) throw new IllegalArgumentException("Unmatched coordinate brackets");
            text = text.substring(1, text.length() - 1).trim();
        }
        String[] coordinates = text.isEmpty() ? new String[0] : text.split(",", -1);
        long[] sizes = descriptor.shape().toLongArray();
        if (coordinates.length != sizes.length) throw new IllegalArgumentException("Expected " + sizes.length + " coordinates");
        try {
            descriptor.shape().elementCount();
            long result = 0;
            for (int axis = 0; axis < sizes.length; axis++) {
                long coordinate = Long.parseLong(coordinates[axis].trim());
                if (coordinate < 0 || coordinate >= sizes[axis]) throw new IllegalArgumentException("Coordinate outside axis " + axis);
                result = Math.addExact(Math.multiplyExact(result, sizes[axis]), coordinate);
            }
            return result;
        } catch (NumberFormatException invalid) {
            throw new IllegalArgumentException("Coordinates must be signed-long integers", invalid);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Coordinate shape or offset exceeds the long range", overflow);
        }
    }

    static List<String> lines(StateSlice slice) {
        Objects.requireNonNull(slice, "slice");
        long count = slice.values().descriptor().shape().elementCount();
        var lines = new ArrayList<String>((int) count + 1);
        lines.add(slice.name() + " " + slice.descriptor() + " range [" + slice.offset() + ", "
                + (slice.offset() + count) + ") / " + slice.descriptor().shape().elementCount() + " source="
                + (slice.stateVersion().isPresent() ? "live version " + slice.stateVersion().getAsLong() : "saved"));
        appendValues(lines, slice.descriptor(), slice.offset(), slice.values().data(), (int) count);
        return List.copyOf(lines);
    }

    static List<String> preview(String name, HostValue value, int count) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(value, "value");
        if (count < 0 || count > 256) throw new IllegalArgumentException("Preview count must be between 0 and 256");
        int selected = (int) Math.min(count, value.descriptor().shape().elementCount());
        var lines = new ArrayList<String>(selected + 1);
        lines.add(name + " " + value.descriptor() + " preview [0, " + selected + ") / "
                + value.descriptor().shape().elementCount());
        appendValues(lines, value.descriptor(), 0, value.data(), selected);
        return List.copyOf(lines);
    }

    static double floatingValue(MemorySegment data, DataType type, long byteOffset) {
        return switch (type) {
            case FLOAT64 -> data.get(ValueLayout.JAVA_DOUBLE_UNALIGNED, byteOffset);
            case FLOAT32 -> data.get(ValueLayout.JAVA_FLOAT_UNALIGNED, byteOffset);
            case FLOAT16 -> Float16Bits.toFloat(data.get(ValueLayout.JAVA_SHORT_UNALIGNED, byteOffset));
            case BFLOAT16 -> BFloat16Bits.toFloat(data.get(ValueLayout.JAVA_SHORT_UNALIGNED, byteOffset));
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(data.get(ValueLayout.JAVA_BYTE, byteOffset));
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(data.get(ValueLayout.JAVA_BYTE, byteOffset));
            default -> throw new IllegalArgumentException("Expected a floating-point tensor, got " + type);
        };
    }

    private static void appendValues(List<String> lines, TensorDescriptor descriptor, long offset,
                                     MemorySegment data, int count) {
        long[] sizes = descriptor.shape().toLongArray();
        int width = descriptor.dataType().bitWidth() / Byte.SIZE;
        long[] coordinates = new long[sizes.length];
        for (int lane = 0; lane < count; lane++) {
            long flat = offset + lane;
            long remaining = flat;
            for (int axis = sizes.length - 1; axis >= 0; axis--) {
                coordinates[axis] = remaining % sizes[axis];
                remaining /= sizes[axis];
            }
            long byteOffset = (long) lane * width;
            String value = switch (descriptor.dataType()) {
                case FLOAT64 -> Double.toString(floatingValue(data, descriptor.dataType(), byteOffset));
                case FLOAT32, FLOAT16, BFLOAT16, FLOAT8_E4M3, FLOAT8_E5M2 ->
                        Float.toString((float) floatingValue(data, descriptor.dataType(), byteOffset));
                case INT32 -> Integer.toString(data.get(ValueLayout.JAVA_INT_UNALIGNED, byteOffset));
                case INT64 -> Long.toString(data.get(ValueLayout.JAVA_LONG_UNALIGNED, byteOffset));
                case BOOL -> Boolean.toString(data.get(ValueLayout.JAVA_BYTE, byteOffset) != 0);
            };
            lines.add(java.util.Arrays.toString(coordinates) + " = " + value);
        }
    }
}
