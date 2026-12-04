package io.github.pho001.synaptik.state;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.io.IOException;
import java.io.OutputStream;
import java.lang.WrongThreadException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Map;
import java.util.Objects;

/**
 * Detached, immutable native-order host values. Factories copy caller data; no caller-owned array,
 * arena, tensor or device allocation is retained. Projections share only internally owned immutable
 * bytes. Each value is limited to Integer.MAX_VALUE - 8 bytes, a conservative JVM byte-array ceiling.
 * This cold snapshot limit does not limit device APIs; sufficient aggregate heap is still required.
 * Narrow integers use native-order INT32 lanes and must contain values in the logical format's range.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 * <p>Raw byte-array construction and exact nonempty projection:
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="rawSnapshotProjection"}
 */
public final class StateSnapshot {
    private static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;
    private final StateSchema schema;
    private final byte[][] values;

    private StateSnapshot(StateSchema schema, byte[][] values) {
        this.schema = schema;
        this.values = values;
    }

    /**
     * Copies exact native-order raw lanes into detached immutable storage.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="rawSnapshotProjection"}
     * @param schema complete static declarations for these values
     * @param values exact name-to-bytes coverage; arrays are copied, each length must match its declaration
     * @return detached snapshot preserving raw floating bits, including NaN payloads
     * @throws IllegalArgumentException if coverage, lengths, heap-array ceiling or scalar lane encoding are invalid
     */
    public static StateSnapshot of(StateSchema schema, Map<String, byte[]> values) {
        validateKeys(schema, values);
        for (StateEntry entry : schema.entries()) {
            byte[] value = Objects.requireNonNull(values.get(entry.name()), "value: " + entry.name());
            validateLength(entry, value.length);
        }
        byte[][] copied = new byte[schema.entries().size()][];
        for (int index = 0; index < copied.length; index++) {
            StateEntry entry = schema.entries().get(index);
            byte[] value = values.get(entry.name()).clone();
            validateLength(entry, value.length);
            validateLanes(entry, value);
            copied[index] = value;
        }
        return new StateSnapshot(schema, copied);
    }

    /**
     * Copies live current-thread-accessible segments, including read-only sources.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
     * @param schema complete static declarations
     * @param values exact name-to-segment coverage in native lane order; nothing is retained
     * @return detached immutable snapshot independent of source arenas and arrays
     * @throws IllegalArgumentException if names, byte lengths or scalar lane encoding disagree
     * @throws IllegalStateException if a source scope has already closed
     * @throws WrongThreadException if a segment is inaccessible from the calling thread
     */
    public static StateSnapshot copyOf(StateSchema schema, Map<String, MemorySegment> values) {
        validateKeys(schema, values);
        for (StateEntry entry : schema.entries()) {
            MemorySegment value = Objects.requireNonNull(values.get(entry.name()), "value: " + entry.name());
            validateLength(entry, value.byteSize());
            validateAccess(value);
        }
        byte[][] copied = new byte[schema.entries().size()][];
        for (int index = 0; index < copied.length; index++) {
            StateEntry entry = schema.entries().get(index);
            MemorySegment source = values.get(entry.name());
            validateLength(entry, source.byteSize());
            validateAccess(source);
            byte[] value = new byte[(int) entry.byteSize()];
            MemorySegment.copy(source, 0, MemorySegment.ofArray(value), 0, value.length);
            validateLanes(entry, value);
            copied[index] = value;
        }
        return new StateSnapshot(schema, copied);
    }

    /**
     * Reads one exact native-order payload per entry into detached, immutable storage.
     * The writer is called in schema order, after checking every entry's allocation limit.
     * No second full-size copy of any value is required.
     *
     * @param schema complete static declarations
     * @param writer synchronous producer of each value's raw bytes
     * @return detached snapshot
     * @throws IOException if the writer fails or supplies the wrong number of bytes
     * @throws IllegalArgumentException if a declaration exceeds the array ceiling or lane encoding is noncanonical
     */
    public static StateSnapshot read(StateSchema schema, PayloadWriter writer) throws IOException {
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(writer, "writer");
        for (var entry : schema.entries()) validateLength(entry, entry.byteSize());
        var values = new byte[schema.entries().size()][];
        for (int i = 0; i < values.length; i++) {
            var entry = schema.entries().get(i);
            var value = new byte[(int) entry.byteSize()];
            try (var output = new PayloadOutput(value, entry.name())) {
                writer.write(entry, output);
                output.finish();
            }
            validateLanes(entry, value);
            values[i] = value;
        }
        return new StateSnapshot(schema, values);
    }

    /** Supplies raw state bytes without borrowing the snapshot's underlying storage. */
    @FunctionalInterface
    public interface PayloadWriter {
        /**
         * Writes exactly {@link StateEntry#byteSize()} native-order bytes.
         * The stream is valid only for this call; it never retains source arrays.
         * @param entry declaration of the next value
         * @param destination bounded stream for the value
         * @throws IOException if the payload cannot be supplied
         */
        void write(StateEntry entry, OutputStream destination) throws IOException;
    }

    private static final class PayloadOutput extends OutputStream {
        private final int length;
        private final String name;
        private byte[] data;
        private int written;
        private boolean overflow;

        PayloadOutput(byte[] data, String name) {
            length = data.length;
            this.data = data;
            this.name = name;
        }

        @Override public synchronized void write(int value) throws IOException {
            requireCapacity(1);
            data[written++] = (byte) value;
        }

        @Override public synchronized void write(byte[] source, int offset, int size) throws IOException {
            Objects.checkFromIndexSize(offset, size, source.length);
            requireCapacity(size);
            System.arraycopy(source, offset, data, written, size);
            written += size;
        }

        private void requireCapacity(int size) throws IOException {
            if (data == null) throw new IOException("State payload stream is closed: " + name);
            if (size > length - written) {
                overflow = true;
                throw new IOException("State payload exceeds its declared byte length: " + name);
            }
        }

        synchronized void finish() throws IOException {
            close();
            if (overflow || written != length) {
                throw new IOException("Incorrect state byte length: " + name + " (expected " + length + ", wrote " + written + ")");
            }
        }

        @Override public synchronized void close() { data = null; }
    }

    /** {@return immutable exact named declarations for this snapshot} */
    public StateSchema schema() {
        return schema;
    }

    /**
     * Borrows read-only snapshot-owned bytes; no arena or close operation is needed.
     * Byte-backed storage does not promise natural lane alignment: use unaligned value layouts
     * such as {@code ValueLayout.JAVA_FLOAT_UNALIGNED} when interpreting FLOAT32 bytes.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="rawSnapshotProjection"}
     * @param name exact schema path
     * @return read-only segment whose multibyte lanes use native byte order
     * @throws IllegalArgumentException if the name is absent
     */
    public MemorySegment data(String name) {
        return MemorySegment.ofArray(values[schema.indexOf(name)]).asReadOnly();
    }

    /**
     * Selects an exact name/role/descriptor subset without copying immutable value bytes.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="rawSnapshotProjection"}
     * @param projection schema containing only declarations identical to those in this snapshot
     * @return immutable projected snapshot; this object when the schemas are equal
     * @throws IllegalArgumentException if a path is missing or any declaration differs
     */
    public StateSnapshot project(StateSchema projection) {
        Objects.requireNonNull(projection, "projection");
        if (schema.equals(projection)) return this;
        byte[][] selected = new byte[projection.entries().size()][];
        for (int index = 0; index < selected.length; index++) {
            StateEntry entry = projection.entries().get(index);
            int source = schema.indexOf(entry.name());
            if (!entry.equals(schema.entries().get(source))) {
                throw new IllegalArgumentException("Projection state declaration differs: " + entry.name());
            }
            selected[index] = values[source];
        }
        return new StateSnapshot(projection, selected);
    }

    private static void validateKeys(StateSchema schema, Map<String, ?> values) {
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(values, "values");
        if (values.size() != schema.entries().size()) {
            throw new IllegalArgumentException("State values must exactly cover the schema");
        }
        for (StateEntry entry : schema.entries()) {
            if (!values.containsKey(entry.name())) {
                throw new IllegalArgumentException("Missing state value: " + entry.name());
            }
        }
    }

    private static void validateLength(StateEntry entry, long length) {
        if (entry.byteSize() > MAX_ARRAY_LENGTH) {
            throw new IllegalArgumentException("State snapshot value exceeds JVM byte-array ceiling: " + entry.name());
        }
        if (length != entry.byteSize()) {
            throw new IllegalArgumentException("Incorrect state byte length: " + entry.name());
        }
    }

    private static void validateAccess(MemorySegment value) {
        if (!value.scope().isAlive()) throw new IllegalStateException("State source segment is closed");
        if (!value.isAccessibleBy(Thread.currentThread())) {
            throw new WrongThreadException("State source segment belongs to another thread");
        }
    }

    private static void validateLanes(StateEntry entry, byte[] value) {
        var descriptor = entry.descriptor();
        var encoded = descriptor.encodedDataType().orElse(null);
        if (encoded != null) {
            if (encoded.bitWidth() != Long.SIZE
                    && !encoded.hasCanonicalLanes(MemorySegment.ofArray(value), java.nio.ByteOrder.nativeOrder()))
                throw new IllegalArgumentException("Noncanonical " + encoded + " state value: " + entry.name());
            return;
        }
        var narrow = descriptor.narrowInteger().orElse(null);
        if (narrow != null) {
            var lanes = MemorySegment.ofArray(value);
            int min = narrow.minValue(), max = narrow.maxValue();
            for (int offset = 0; offset < value.length; offset += Integer.BYTES) {
                int lane = lanes.get(ValueLayout.JAVA_INT_UNALIGNED, offset);
                if (lane < min || lane > max)
                    throw new IllegalArgumentException("Noncanonical " + narrow + " state value: " + entry.name());
            }
            return;
        }
        if (descriptor.dataType() != DataType.BOOL) return;
        for (byte element : value) {
            if (element != 0 && element != 1) {
                throw new IllegalArgumentException("Noncanonical BOOL state value: " + entry.name());
            }
        }
    }
}
