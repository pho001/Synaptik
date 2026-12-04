package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;

/** Dense host operations at the structured boundary; lane bytes are copied without conversion. */
final class StructuredTensors {
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final TensorDescriptor INT64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final HostValue TRUE = HostValue.adoptCanonical(BOOL, new byte[]{1});
    private static final HostValue FALSE = HostValue.adoptCanonical(BOOL, new byte[]{0});

    private StructuredTensors() {}

    static HostValue bool(boolean value) { return value ? TRUE : FALSE; }

    static HostValue index(long index) {
        var bytes = new byte[Long.BYTES];
        MemorySegment.ofArray(bytes).set(ValueLayout.JAVA_LONG_UNALIGNED, 0, index);
        return HostValue.adoptCanonical(INT64, bytes);
    }

    static HostValue tensor(Value value, String operation) {
        if (value instanceof HostValue tensor) return tensor;
        throw new IllegalArgumentException(operation + " requires a tensor, got " + value.type());
    }

    static boolean condition(Value value, String operation) {
        var actual = tensor(value, operation);
        if (!BOOL.equals(actual.descriptor())) throw new IllegalArgumentException(operation + " requires scalar BOOL");
        return actual.data().get(ValueLayout.JAVA_BYTE, 0) != 0;
    }

    static long integer(Value value, String operation) {
        var actual = tensor(value, operation);
        if (actual.descriptor().shape().rank() != 0) {
            throw new IllegalArgumentException(operation + " requires an integer scalar");
        }
        return integerAt(actual.data(), integerKind(actual, operation), 0);
    }

    static long position(Value value, String operation) {
        var actual = tensor(value, operation);
        var shape = actual.descriptor().shape();
        if (shape.rank() != 0 && (shape.rank() != 1 || shape.elementCount() != 1))
            throw new IllegalArgumentException(operation + " requires an integer scalar or one-element vector");
        return integerAt(actual.data(), integerKind(actual, operation), 0);
    }

    private static DataType integerKind(HostValue tensor, String operation) {
        var descriptor = tensor.descriptor();
        var kind = descriptor.dataType();
        if (descriptor.hasLogicalFormat() || kind != DataType.INT32 && kind != DataType.INT64) {
            throw new IllegalArgumentException(operation + " requires INT32 or INT64");
        }
        return kind;
    }

    private static long integerAt(MemorySegment data, DataType kind, int index) {
        return kind == DataType.INT32 ? data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, index)
                : data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index);
    }

    static HostValue concatenate(SequenceValue source, int axis, boolean newAxis) {
        if (source.size() == 0) throw new IllegalArgumentException("ConcatFromSequence requires a nonempty sequence");
        var elements = source.elements();
        var first = tensor(elements.getFirst(), "ConcatFromSequence");
        var descriptor = first.descriptor();
        long[] shape = descriptor.shape().toLongArray();
        axis = axis(axis, shape.length + (newAxis ? 1 : 0), "ConcatFromSequence");
        long[] result;
        if (newAxis) {
            result = new long[shape.length + 1];
            System.arraycopy(shape, 0, result, 0, axis);
            System.arraycopy(shape, axis, result, axis + 1, shape.length - axis);
            result[axis] = source.size();
        } else {
            result = shape.clone();
            result[axis] = 0;
        }
        for (var element : elements) {
            var current = tensor(element, "ConcatFromSequence").descriptor();
            if (!current.hasSameElementType(descriptor) || current.shape().rank() != shape.length) {
                throw new IllegalArgumentException("ConcatFromSequence element dtypes and ranks must agree");
            }
            for (int i = 0; i < shape.length; i++) {
                long size = extent(current.shape(), i);
                if (!newAxis && i == axis) result[axis] = Math.addExact(result[axis], size);
                else if (shape[i] != size) throw new IllegalArgumentException("ConcatFromSequence element shapes differ");
            }
        }
        var output = descriptor.withShape(Shape.of(result));
        if (source.size() == 1) return first.reshape(output.shape());
        var bytes = new byte[HostValue.byteLength(output)];
        if (bytes.length > 0) {
            int inner = blockBytes(output, axis);
            int row = Math.toIntExact(inner * result[axis]);
            int rows = bytes.length / row;
            int offset = 0;
            for (var element : elements) {
                var tensor = (HostValue) element;
                int width = newAxis ? inner : Math.toIntExact(inner * extent(tensor.descriptor().shape(), axis));
                if (width > 0) {
                    if (rows == 1) tensor.copyBytes(0, bytes, offset, width);
                    else for (int i = 0; i < rows; i++) tensor.copyBytes(i * width, bytes, i * row + offset, width);
                }
                offset += width;
            }
        }
        return HostValue.adoptCanonical(output, bytes);
    }

    static SequenceValue split(HostValue input, HostValue split, int axis, boolean keepdims, ValueType element) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape().toLongArray();
        axis = axis(axis, shape.length, "SplitToSequence");
        long extent = shape[axis];
        long uniform = 1;
        int count;
        DataType kind = null;
        MemorySegment lengths = null;
        boolean specified = split != null;
        if (specified) {
            kind = integerKind(split, "SplitToSequence split input");
            var splitShape = split.descriptor().shape();
            var data = split.data();
            switch (splitShape.rank()) {
                case 0 -> uniform = integerAt(data, kind, 0);
                case 1 -> lengths = data;
                default -> throw new IllegalArgumentException("SplitToSequence split input must be scalar or rank one");
            }
        }
        if (lengths == null) {
            if (uniform <= 0) throw new IllegalArgumentException("SplitToSequence scalar split must be positive");
            count = Math.toIntExact(extent / uniform + (extent % uniform == 0 ? 0 : 1));
        } else {
            count = Math.toIntExact(split.descriptor().shape().elementCount());
            long remaining = extent;
            for (int i = 0; i < count; i++) {
                long size = integerAt(lengths, kind, i);
                if (size < 0 || size > remaining) {
                    throw new IllegalArgumentException("SplitToSequence chunk lengths must be nonnegative and sum to the axis extent");
                }
                remaining -= size;
            }
            if (remaining != 0) throw new IllegalArgumentException("SplitToSequence chunk lengths do not sum to the axis extent");
        }
        if (count == 0) return SequenceValue.of(element, java.util.List.of());
        boolean squeeze = !specified && !keepdims;
        long[] chunkShape;
        if (squeeze) {
            chunkShape = new long[shape.length - 1];
            System.arraycopy(shape, 0, chunkShape, 0, axis);
            System.arraycopy(shape, axis + 1, chunkShape, axis, shape.length - axis - 1);
        } else chunkShape = shape.clone();
        if (count == 1) return SequenceValue.of(element, java.util.List.of(squeeze ? input.reshape(Shape.of(chunkShape)) : input));
        var values = new ArrayList<HostValue>(count);
        int inputSize = HostValue.byteLength(descriptor);
        int inner = inputSize == 0 ? 0 : blockBytes(descriptor, axis);
        int row = Math.toIntExact(inner * extent);
        long offset = 0;
        for (int i = 0; i < count; i++) {
            long size = lengths == null ? Math.min(uniform, extent - offset) : integerAt(lengths, kind, i);
            if (!squeeze) chunkShape[axis] = size;
            var chunk = descriptor.withShape(Shape.of(chunkShape));
            var bytes = new byte[HostValue.byteLength(chunk)];
            if (bytes.length > 0) {
                int width = Math.toIntExact(inner * size);
                int start = Math.toIntExact(inner * offset);
                int rows = bytes.length / width;
                if (rows == 1) input.copyBytes(start, bytes, 0, width);
                else for (int r = 0; r < rows; r++) input.copyBytes(r * row + start, bytes, r * width, width);
            }
            values.add(HostValue.adoptCanonical(chunk, bytes));
            offset += size;
        }
        return SequenceValue.of(element, values);
    }

    private static int axis(int axis, int rank, String operation) {
        int resolved = axis < 0 ? axis + rank : axis;
        if (resolved < 0 || resolved >= rank) throw new IllegalArgumentException(operation + " axis outside rank " + rank + ": " + axis);
        return resolved;
    }

    private static int blockBytes(TensorDescriptor descriptor, int axis) {
        int result = descriptor.dataType().bitWidth() / Byte.SIZE;
        var shape = descriptor.shape();
        for (int i = axis + 1; i < shape.rank(); i++) result = Math.toIntExact(result * extent(shape, i));
        return result;
    }

    private static long extent(Shape shape, int axis) { return ((StaticDimension) shape.dimension(axis)).size(); }
}
