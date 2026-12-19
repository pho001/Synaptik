package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;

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

    static DataType integerKind(HostValue tensor, String operation) {
        var descriptor = tensor.descriptor();
        var kind = descriptor.dataType();
        if (descriptor.hasLogicalFormat() || kind != DataType.INT32 && kind != DataType.INT64) {
            throw new IllegalArgumentException(operation + " requires INT32 or INT64");
        }
        return kind;
    }

    static long integerAt(MemorySegment data, DataType kind, int index) {
        return kind == DataType.INT32 ? data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, index)
                : data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index);
    }

    static HostValue concatenate(SequenceValue source, int axis, boolean newAxis) {
        var elements = source.elements();
        var geometry = SequenceGeometry.concatenate(elements, axis, newAxis, "ConcatFromSequence", (first, member) -> {
            var descriptor = tensor(member, "ConcatFromSequence").descriptor();
            if (!descriptor.hasSameElementType(((HostValue) first).descriptor())) {
                throw new IllegalArgumentException("ConcatFromSequence element dtypes must agree");
            }
            return descriptor.shape();
        });
        var first = (HostValue) geometry.first();
        if (source.size() == 1) return first.reshape(geometry.shape());
        var output = first.descriptor().withShape(geometry.shape());
        var bytes = new byte[HostValue.byteLength(output)];
        if (bytes.length > 0) {
            int inner = Math.multiplyExact(geometry.innerElements(), output.dataType().bitWidth() / Byte.SIZE);
            int row = geometry.rowWidth(inner);
            int rows = bytes.length / row;
            int offset = 0;
            for (var element : elements) {
                var tensor = (HostValue) element;
                int width = geometry.memberWidth(inner, tensor.descriptor().shape());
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
        var geometry = SequenceGeometry.split(descriptor.shape(), split, axis, keepdims);
        int count = geometry.count();
        if (count == 0) return SequenceValue.of(element, List.of());
        if (count == 1) return SequenceValue.of(element, List.of(input.reshape(geometry.chunkShape(geometry.extent()))));
        var values = new ArrayList<HostValue>(count);
        int inputSize = HostValue.byteLength(descriptor);
        int inner = inputSize == 0 ? 0
                : Math.multiplyExact(geometry.innerElements(), descriptor.dataType().bitWidth() / Byte.SIZE);
        int row = geometry.rowWidth(inner);
        long offset = 0;
        for (int i = 0; i < count; i++) {
            long size = geometry.size(i, offset);
            var chunk = descriptor.withShape(geometry.chunkShape(size));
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
}
