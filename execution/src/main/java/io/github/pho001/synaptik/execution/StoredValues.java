package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Converts detached little-endian state to the native-order host representation and back. */
final class StoredValues {
    private static final boolean SWAP = ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN;
    private static final StoredValue.Bytes EMPTY = StoredValue.Bytes.of(MemorySegment.ofArray(new byte[0]));

    private StoredValues() {}

    static Map<String, Value> decode(Map<String, StoredValue> stored) {
        if (stored.isEmpty()) return Map.of();
        var values = HashMap.<String, Value>newHashMap(stored.size());
        stored.forEach((name, value) -> values.put(name, decode(value)));
        return values;
    }

    static Map<String, StoredValue> encode(Map<String, Value> values) {
        if (values.isEmpty()) return Map.of();
        var stored = HashMap.<String, StoredValue>newHashMap(values.size());
        values.forEach((name, value) -> stored.put(name, encode(value)));
        return stored;
    }

    private static Value decode(StoredValue value) {
        return switch (value) {
            case StoredValue.Text text -> StringTensorValue.of(text.type().shape(), text.strings());
            case StoredValue.Sparse sparse -> {
                long count = sparse.indices().size() / Long.BYTES;
                var packed = Shape.of(count);
                var indices = decode(new TensorDescriptor(DataType.INT64, packed), sparse.indices());
                var elements = switch (sparse.type()) {
                    case ValueType.Sparse numeric -> decode(numeric.descriptor().withShape(packed), sparse.data());
                    case ValueType.SparseSpecial special -> switch (special.tensor()) {
                        case ValueType.Text ignored -> StringTensorValue.of(packed, sparse.text());
                        case ValueType.Complex complex -> ComplexTensorValue.of(complex.precision(), packed,
                                decode(ComplexTensorValue.storage(complex.precision(), count), sparse.data()));
                        default -> throw new AssertionError("Invalid sparse element type");
                    };
                };
                yield SparseTensorValue.of(sparse.type(), indices, elements);
            }
        };
    }

    private static StoredValue encode(Value value) {
        return switch (value) {
            case StringTensorValue text -> new StoredValue.Text(text.type(), text.strings());
            case SparseTensorValue sparse -> {
                var indices = encode(sparse.indices());
                yield switch (sparse.storedValues()) {
                    case HostValue numeric -> new StoredValue.Sparse(sparse.type(), indices, encode(numeric), List.of());
                    case ComplexTensorValue complex -> new StoredValue.Sparse(sparse.type(), indices,
                            encode(complex.interleaved()), List.of());
                    case StringTensorValue text -> new StoredValue.Sparse(sparse.type(), indices, EMPTY, text.strings());
                    default -> throw new AssertionError("Invalid sparse storage");
                };
            }
            default -> throw new IllegalArgumentException("Unsupported stored value type: " + value.type());
        };
    }

    private static HostValue decode(TensorDescriptor descriptor, StoredValue.Bytes stored) {
        var bytes = stored.data().toArray(ValueLayout.JAVA_BYTE);
        if (SWAP) reverseLanes(bytes, descriptor.dataType().bitWidth() / Byte.SIZE);
        return HostValue.adoptCanonical(descriptor, bytes);
    }

    private static StoredValue.Bytes encode(HostValue value) {
        var data = value.data();
        if (data.byteSize() == 0) return EMPTY;
        int width = value.descriptor().dataType().bitWidth() / Byte.SIZE;
        if (!SWAP || width == 1) return StoredValue.Bytes.of(data);
        var bytes = data.toArray(ValueLayout.JAVA_BYTE);
        reverseLanes(bytes, width);
        return StoredValue.Bytes.of(MemorySegment.ofArray(bytes));
    }

    private static void reverseLanes(byte[] bytes, int width) {
        if (width == 1) return;
        for (int offset = 0; offset < bytes.length; offset += width) {
            for (int left = offset, right = offset + width - 1; left < right; left++, right--) {
                byte swap = bytes[left];
                bytes[left] = bytes[right];
                bytes[right] = swap;
            }
        }
    }
}
