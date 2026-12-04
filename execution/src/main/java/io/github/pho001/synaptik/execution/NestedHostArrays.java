package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.reflect.Array;
import java.util.Objects;

/** Validates the complete primitive-array structure before allocating its one host payload. */
final class NestedHostArrays {
    private NestedHostArrays() {}

    static HostValue create(DataType requested, Object source) {
        Objects.requireNonNull(source, "source");
        Class<?> leaf = source.getClass();
        int rank = 0;
        while (leaf.isArray()) {
            rank++;
            leaf = leaf.getComponentType();
        }
        if (rank == 0) throw new IllegalArgumentException("Nested source must be a primitive array");
        DataType inferred = leafType(leaf);
        long[] sizes = new long[rank];
        boolean[] established = new boolean[rank];
        validate(source, 0, sizes, established);
        HostFactories.Output output = new HostFactories.Output(requested == null ? inferred : requested, Shape.of(sizes));
        flatten(source, 0, rank, leaf, inferred, output, 0);
        return output.finish();
    }

    private static DataType leafType(Class<?> leaf) {
        if (leaf == double.class) return DataType.FLOAT64;
        if (leaf == float.class) return DataType.FLOAT32;
        if (leaf == long.class) return DataType.INT64;
        if (leaf == int.class) return DataType.INT32;
        if (leaf == short.class) return DataType.BFLOAT16;
        if (leaf == byte.class || leaf == boolean.class) return DataType.BOOL;
        throw new IllegalArgumentException("Unsupported primitive leaf carrier: " + leaf.getTypeName());
    }

    private static void validate(Object array, int axis, long[] sizes, boolean[] established) {
        int length = Array.getLength(array);
        if (!established[axis]) {
            established[axis] = true;
            sizes[axis] = length;
        } else if (sizes[axis] != length) {
            throw new IllegalArgumentException("Ragged primitive array at axis " + axis);
        }
        if (axis + 1 == sizes.length) return;
        // Unobservable dimensions after an empty axis remain zero. Runtime rank is still known.
        for (Object child : (Object[]) array) {
            if (child == null) throw new IllegalArgumentException("Null primitive subarray at axis " + (axis + 1));
            validate(child, axis + 1, sizes, established);
        }
    }

    private static long flatten(Object array, int axis, int rank, Class<?> leaf, DataType inferred,
                                HostFactories.Output output, long offset) {
        if (axis + 1 < rank) {
            for (Object child : (Object[]) array) {
                offset = flatten(child, axis + 1, rank, leaf, inferred, output, offset);
            }
            return offset;
        }
        if (inferred == output.type && inferred != DataType.BOOL) {
            MemorySegment input = switch (inferred) {
                case FLOAT64 -> MemorySegment.ofArray((double[]) array);
                case FLOAT32 -> MemorySegment.ofArray((float[]) array);
                case INT64 -> MemorySegment.ofArray((long[]) array);
                case INT32 -> MemorySegment.ofArray((int[]) array);
                case BFLOAT16 -> MemorySegment.ofArray((short[]) array);
                default -> throw new AssertionError("Unsupported inferred carrier");
            };
            MemorySegment.copy(input, 0, output.data, offset, input.byteSize());
            return offset + input.byteSize();
        }
        if (leaf == long.class) {
            for (long value : (long[]) array) {
                output.putLong(offset, value);
                offset += output.width;
            }
        } else if (leaf == int.class) {
            for (int value : (int[]) array) {
                output.putLong(offset, value);
                offset += output.width;
            }
        } else if (leaf == double.class) {
            for (double value : (double[]) array) {
                output.putDouble(offset, value);
                offset += output.width;
            }
        } else if (leaf == float.class) {
            for (float value : (float[]) array) {
                output.putFloat(offset, value);
                offset += output.width;
            }
        } else if (leaf == short.class) {
            for (short value : (short[]) array) {
                output.putFloat(offset, BFloat16Bits.toFloat(value));
                offset += output.width;
            }
        } else if (leaf == byte.class) {
            for (byte value : (byte[]) array) {
                output.putLong(offset, value == 0 ? 0 : 1);
                offset += output.width;
            }
        } else if (leaf == boolean.class) {
            for (boolean value : (boolean[]) array) {
                output.putLong(offset, value ? 1 : 0);
                offset += output.width;
            }
        } else throw new AssertionError("Validated unsupported leaf carrier");
        return offset;
    }
}
