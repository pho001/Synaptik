package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/** An immutable tensor stored as increasing flat row-major indices and their values. */
public final class SparseTensorValue implements Value {
    private final ValueType.SparseTensor type;
    private final HostValue indices;
    private final Value values;

    private SparseTensorValue(ValueType.SparseTensor type, HostValue indices, Value values) {
        this.type = type;
        this.indices = indices;
        this.values = values;
    }

    /** Validates concrete dimensions and canonical sorted storage without allocating a dense tensor. */
    public static SparseTensorValue of(TensorDescriptor descriptor, HostValue indices, HostValue values) {
        return of(new ValueType.Sparse(descriptor), indices, values);
    }

    /** Constructs sparse numeric, UTF-8 string or complex storage from a vector of explicit elements. */
    public static SparseTensorValue of(ValueType.SparseTensor type, HostValue indices, Value values) {
        var indexType = indices.descriptor();
        if (indexType.dataType() != DataType.INT64 || indexType.hasLogicalFormat() || indexType.shape().rank() != 1)
            throw new IllegalArgumentException("Sparse tensor indices must be a rank-one INT64 tensor");
        var packed = indexType.shape();
        boolean matches = switch (type) {
            case ValueType.Sparse numeric -> values instanceof HostValue dense
                    && numeric.descriptor().hasSameElementType(dense.descriptor()) && packed.equals(dense.descriptor().shape());
            case ValueType.SparseSpecial special -> switch (special.tensor()) {
                case ValueType.Text ignored -> values instanceof StringTensorValue text && packed.equals(text.shape());
                case ValueType.Complex complex -> values instanceof ComplexTensorValue data
                        && complex.precision() == data.type().precision() && packed.equals(data.shape());
                default -> false;
            };
        };
        if (!matches) throw new IllegalArgumentException("Sparse tensor values must match the element type and index vector");

        long extent = ValueType.SparseTensor.indexLimit(type.shape());
        int count = Math.toIntExact(packed.elementCount());
        var positions = indices.data();
        long previous = -1;
        for (int i = 0; i < count; i++) {
            long index = positions.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
            if (index <= previous || (extent >= 0 && index >= extent))
                throw new IllegalArgumentException("Sparse tensor indices must be strictly increasing and in bounds");
            previous = index;
        }
        return new SparseTensorValue(type, indices, values);
    }

    @Override public ValueType.SparseTensor type() { return type; }

    /** {@return the logical shape, irrespective of the number of stored elements} */
    public Shape shape() { return type.shape(); }

    /** {@return the concrete numeric descriptor} @throws IllegalStateException for string or complex values */
    public TensorDescriptor descriptor() {
        if (type instanceof ValueType.Sparse numeric) return numeric.descriptor();
        throw new IllegalStateException("A string or complex sparse tensor has no numeric descriptor");
    }

    /** {@return the sorted flat INT64 indices} */
    public HostValue indices() { return indices; }

    /** {@return the stored numeric elements} @throws IllegalStateException for string or complex values */
    public HostValue values() {
        if (values instanceof HostValue numeric) return numeric;
        throw new IllegalStateException("Use storedValues() for string or complex sparse tensors");
    }

    /** {@return the stored elements as a rank-one tensor of the original logical dtype} */
    public Value storedValues() { return values; }

    /** Explicitly materializes a dense tensor, filling missing strings with empty strings and numbers with zero. */
    public Value toDenseValue() {
        int count = Math.toIntExact(indices.descriptor().shape().elementCount());
        var positions = indices.data();
        return switch (values) {
            case HostValue ignored -> dense();
            case StringTensorValue text -> {
                int length = denseLength(1);
                if (count == length) yield text.reshape(shape());
                var data = new String[length];
                Arrays.fill(data, "");
                for (int i = 0; i < count; i++) data[(int) positions.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i)] = text.strings().get(i);
                yield StringTensorValue.adoptCanonical(shape(), data);
            }
            case ComplexTensorValue complex -> {
                var precision = complex.type().precision();
                int width = precision == ValueType.ComplexPrecision.COMPLEX64 ? 2 * Float.BYTES : 2 * Double.BYTES;
                int bytes = denseLength(width);
                if (count == bytes / width) yield complex.reshape(shape());
                var data = new byte[bytes];
                for (int i = 0; i < count; i++)
                    complex.interleaved().copyBytes(i * width, data, (int) positions.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i) * width, width);
                var carrier = ComplexTensorValue.storage(precision, bytes / width);
                yield ComplexTensorValue.of(precision, shape(), HostValue.adoptCanonical(carrier, data));
            }
            default -> throw new AssertionError("Invalid sparse storage");
        };
    }

    private int denseLength(int width) {
        long elements = ValueType.SparseTensor.indexLimit(shape());
        if (elements < 0 || elements > (Integer.MAX_VALUE - 8) / width)
            throw new IllegalArgumentException("Sparse tensor exceeds the host dense storage limit");
        return (int) elements * width;
    }

    /** Explicitly materializes native dense bytes, rejecting shapes beyond the host storage limit. */
    public HostValue dense() {
        var descriptor = descriptor();
        int length;
        try {
            length = HostValue.byteLength(descriptor);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Sparse tensor exceeds the host dense storage limit", overflow);
        }
        int count = Math.toIntExact(indices.descriptor().shape().elementCount());
        int width = descriptor.dataType().bitWidth() / Byte.SIZE;
        var stored = values();
        if (count == length / width) return stored.reshape(descriptor.shape());
        if (descriptor.encodedDataType().orElse(null) == EncodedDataType.FLOAT8E8M0)
            throw new IllegalArgumentException("FLOAT8E8M0 has no representation for implicit sparse zeros");
        var bytes = new byte[length];
        var positions = indices.data();
        for (int i = 0; i < count; i++) {
            long index = positions.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
            stored.copyBytes(i * width, bytes, Math.toIntExact(index * width), width);
        }
        return HostValue.adoptCanonical(descriptor, bytes);
    }
}
