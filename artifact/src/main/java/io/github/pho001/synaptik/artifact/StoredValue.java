package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.io.DataInput;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** Detached exact value of a text or sparse state slot, independent of any execution runtime. */
public sealed interface StoredValue permits StoredValue.Text, StoredValue.Sparse {
    ValueType type();

    /** Dense, row-major strings with an exact concrete logical shape. */
    record Text(ValueType.Text type, List<String> strings) implements StoredValue {
        public Text {
            Objects.requireNonNull(type, "type");
            strings = checkedStrings(strings);
            if (ValueType.SparseTensor.indexLimit(type.shape()) != strings.size()) {
                throw new IllegalArgumentException("Stored string count differs from the logical shape");
            }
        }
    }

    /**
     * Sparse values with an exact logical type and shape. Indices are strictly increasing flat
     * row-major INT64 indices. Numeric data uses the tensor ABI carrier width; complex data
     * interleaves real and imaginary lanes. Indices and lanes use little-endian order. Sparse
     * strings have empty raw data; other sparse values have empty inline text.
     */
    record Sparse(ValueType.SparseTensor type, Bytes indices, Bytes data, List<String> text) implements StoredValue {
        public Sparse {
            Objects.requireNonNull(type, "type");
            Objects.requireNonNull(indices, "indices");
            Objects.requireNonNull(data, "data");
            text = checkedStrings(text);
            long limit = ValueType.SparseTensor.indexLimit(type.shape());
            if (indices.size() % Long.BYTES != 0) throw new IllegalArgumentException("Incomplete sparse index lane");
            long count = indices.size() / Long.BYTES;
            if (limit >= 0 && count > limit) throw new IllegalArgumentException("Too many stored sparse elements");
            switch (type) {
                case ValueType.Sparse numeric -> {
                    var descriptor = numeric.descriptor();
                    checkData(data, text, count * (descriptor.dataType().bitWidth() / Byte.SIZE));
                    validateNumericLanes(descriptor, data.data());
                }
                case ValueType.SparseSpecial special -> {
                    if (special.tensor() instanceof ValueType.Complex complex) {
                        int elementBytes = complex.precision() == ValueType.ComplexPrecision.COMPLEX64
                                ? 2 * Float.BYTES : 2 * Double.BYTES;
                        checkData(data, text, count * elementBytes);
                    } else if (data.size() != 0 || text.size() != count) {
                        throw new IllegalArgumentException("Sparse string data differs from the index count or dtype");
                    }
                }
            }
            var packed = indices.data();
            var lane = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
            long previous = -1;
            for (long i = 0; i < count; i++) {
                long index = packed.getAtIndex(lane, i);
                if (index <= previous || limit >= 0 && index >= limit) {
                    throw new IllegalArgumentException("Sparse indices must be strictly increasing and in bounds");
                }
                previous = index;
            }
        }

        private static void checkData(Bytes data, List<String> text, long expectedBytes) {
            if (!text.isEmpty() || data.size() != expectedBytes) {
                throw new IllegalArgumentException("Sparse raw data differs from the index count or dtype");
            }
        }

        private static void validateNumericLanes(TensorDescriptor descriptor, MemorySegment data) {
            var encoded = descriptor.encodedDataType().orElse(null);
            if (encoded != null) {
                if (encoded.bitWidth() != Long.SIZE && !encoded.hasCanonicalLanes(data, ByteOrder.LITTLE_ENDIAN)) {
                    throw new IllegalArgumentException("Noncanonical sparse " + encoded + " lane");
                }
                return;
            }
            var narrow = descriptor.narrowInteger().orElse(null);
            if (narrow != null) {
                var layout = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
                int min = narrow.minValue(), max = narrow.maxValue();
                for (long offset = 0; offset < data.byteSize(); offset += Integer.BYTES) {
                    int lane = data.get(layout, offset);
                    if (lane < min || lane > max) throw new IllegalArgumentException("Noncanonical sparse " + narrow + " lane");
                }
            } else if (descriptor.dataType() == DataType.BOOL) {
                for (long i = 0; i < data.byteSize(); i++) {
                    byte lane = data.get(ValueLayout.JAVA_BYTE, i);
                    if (lane != 0 && lane != 1) throw new IllegalArgumentException("Noncanonical sparse BOOL lane");
                }
            }
        }
    }

    /** Immutable heap-owned raw bytes, with content equality and no retained caller storage. */
    final class Bytes {
        private static final int MAX_BYTES = Integer.MAX_VALUE - 8;
        private final byte[] bytes;

        private Bytes(byte[] bytes) { this.bytes = bytes; }

        /** Copies the canonical little-endian bytes of a live, accessible source. */
        public static Bytes of(MemorySegment source) {
            Objects.requireNonNull(source, "source");
            if (source.byteSize() > MAX_BYTES) throw new IllegalArgumentException("Stored value exceeds JVM byte-array ceiling");
            return new Bytes(source.toArray(ValueLayout.JAVA_BYTE));
        }

        /** Reads exactly {@code size} canonical bytes without lending storage to the source. */
        public static Bytes read(DataInput source, int size) throws IOException {
            Objects.requireNonNull(source, "source");
            if (size < 0 || size > MAX_BYTES) throw new IOException("Invalid stored value byte length");
            byte[] data = new byte[size];
            if (size != 0) {
                byte[] chunk = new byte[Math.min(64 * 1024, size)];
                for (int offset = 0; offset < size; ) {
                    int count = Math.min(chunk.length, size - offset);
                    source.readFully(chunk, 0, count);
                    System.arraycopy(chunk, 0, data, offset, count);
                    offset += count;
                }
            }
            return new Bytes(data);
        }

        /** Borrows a read-only segment whose multibyte lanes use little-endian order. */
        public MemorySegment data() { return MemorySegment.ofArray(bytes).asReadOnly(); }

        /** Returns the exact uncompressed byte length. */
        public long size() { return bytes.length; }

        @Override public boolean equals(Object other) {
            return this == other || other instanceof Bytes value && Arrays.equals(bytes, value.bytes);
        }

        @Override public int hashCode() { return Arrays.hashCode(bytes); }
    }

    private static List<String> checkedStrings(List<String> values) {
        var copy = List.copyOf(values);
        for (var value : copy) {
            for (int i = 0; i < value.length(); i++) {
                char c = value.charAt(i);
                if (Character.isHighSurrogate(c) && i + 1 < value.length() && Character.isLowSurrogate(value.charAt(i + 1))) {
                    i++;
                } else if (Character.isSurrogate(c)) {
                    throw new IllegalArgumentException("Stored string is not valid UTF-8");
                }
            }
        }
        return copy;
    }

    static Map<String, StoredValue> freeze(Map<String, StoredValue> values) {
        var copy = new LinkedHashMap<>(values);
        copy.forEach((name, value) -> {
            StateEntry.validateName(name);
            Objects.requireNonNull(value, "stored value: " + name);
        });
        return Collections.unmodifiableMap(copy);
    }
}
