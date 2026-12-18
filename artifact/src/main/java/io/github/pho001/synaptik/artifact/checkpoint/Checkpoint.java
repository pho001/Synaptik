package io.github.pho001.synaptik.artifact.checkpoint;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Objects;

/**
 * Detached named-value checkpoints; not compatible with historical graph checkpoint artifacts.
 *
 * <h2>Frozen version 1 wire format</h2>
 * All integers and raw multi-byte value lanes are BIG_ENDIAN. Header: eight ASCII bytes
 * {@code SYNSTATE}, int32 version (1), int32 entry count. Then ALL entry metadata in ascending
 * Java String.compareTo name order: int32 UTF-8 name byte length, strict UTF-8 bytes (no terminator),
 * int32 role ID, int32 dtype ID, int32 rank, rank int64 nonnegative extents, int64 payload byte length.
 * Then dense row-major payloads in the same entry order, then exactly 32 SHA-256 bytes over every
 * preceding byte (header, metadata and payloads), then EOF. Names are not normalized.
 *
 * <p>Frozen role IDs: PARAMETER=1, BUFFER=2, RNG=3. Frozen dtype IDs: FLOAT64=1, FLOAT32=2,
 * BFLOAT16=3, FLOAT16=4, FLOAT8_E4M3=5, FLOAT8_E5M2=6, INT32=7, INT64=8, BOOL=9.
 * IDs 10..17 are INT2, UINT2, INT4, UINT4, INT8, UINT8, INT16 and UINT16, each stored in
 * a four-byte INT32 lane containing an in-range logical value.
 * These are explicit IDs, never enum ordinals. Values are byte-swapped as raw lanes only: no
 * floating-point conversion can quiet NaNs or change FP8 bits. BOOL bytes must be 0 or 1.
 *
 * <p>The entire expected schema is checked before reading any payload. Limits bound metadata,
 * individual payloads and the complete file before file-directed allocations. Heap snapshots have
 * an additional per-value ceiling of Integer.MAX_VALUE - 8 bytes; sufficient total heap for all
 * detached values is still required. I/O uses bounded 64 KiB chunks, not a whole-file
 * byte array. SHA-256 detects corruption, not malicious replacement by a party able to recompute it.
 *
 * <p>Save writes and forces a sibling temporary file, closes it, then requires an atomic replacement
 * of the target. No non-atomic fallback is used. Parent-directory power-loss durability is not claimed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 */
public final class Checkpoint {
    private static final long MAGIC = 0x53594e5354415445L;
    private static final int VERSION = 1;
    private static final int DIGEST_BYTES = 32;
    private static final int CHUNK_BYTES = 64 * 1024;
    private static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;
    private static final boolean SWAP_LANES = ByteOrder.nativeOrder() != ByteOrder.BIG_ENDIAN;

    private Checkpoint() {}

    /**
     * Atomically saves named values using {@link CheckpointLimits#defaults()}.
     * @param path destination in an existing writable directory
     * @param snapshot detached complete state to preserve
     * @throws IOException if encoding, forcing or atomic replacement fails
     */
    public static void save(Path path, StateSnapshot snapshot) throws IOException {
        save(path, snapshot, CheckpointLimits.defaults());
    }

    /**
     * Streams a V1 checkpoint to a forced sibling temporary file, then atomically replaces the target.
     * @param path destination; no directories are created and no non-atomic fallback is attempted
     * @param snapshot immutable state, including its exact schema
     * @param limits ceilings applied before file-directed allocations or publication
     * @throws IOException if limits, encoding, storage or atomic move requirements cannot be satisfied
     */
    public static void save(Path path, StateSnapshot snapshot, CheckpointLimits limits) throws IOException {
        Objects.requireNonNull(path, "path");
        byte[][] names = prepare(snapshot, limits);
        Path target = path.toAbsolutePath();
        Path temporary = Files.createTempFile(target.getParent(), ".synaptik-state-", ".tmp");
        try {
            try (FileChannel channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                    var output = new BufferedOutputStream(Channels.newOutputStream(channel), CHUNK_BYTES)) {
                writePrepared(output, snapshot, names);
                channel.force(true);
            }
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException | Error failure) {
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException cleanup) {
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
    }

    /**
     * Writes one complete V1 checkpoint, including its checksum, without closing the borrowed stream.
     * The caller supplies any enclosing framing, byte limit and atomic file publication.
     * @param output caller-owned destination; flushed, never closed
     * @param snapshot complete raw values and declarations
     * @param limits metadata, per-value and whole-block ceilings
     * @throws IOException if limits or output writes fail; partial bytes may already have been written
     */
    public static void writeTo(OutputStream output, StateSnapshot snapshot, CheckpointLimits limits) throws IOException {
        Objects.requireNonNull(output, "output");
        writePrepared(output, snapshot, prepare(snapshot, limits));
    }

    /**
     * Checks whether a schema fits the V1 checkpoint limits, including headers and checksum,
     * without allocating or inspecting the values.
     * @param schema complete state declarations
     * @param limits metadata, per-value and whole-block ceilings
     * @throws IOException if the encoded declarations or their projected values exceed the limits
     */
    public static void requireWritable(StateSchema schema, CheckpointLimits limits) throws IOException {
        prepare(schema, limits, false);
    }

    private static byte[][] prepare(StateSnapshot snapshot, CheckpointLimits limits) throws IOException {
        return prepare(Objects.requireNonNull(snapshot, "snapshot").schema(), limits, true);
    }

    private static byte[][] prepare(StateSchema schema, CheckpointLimits limits, boolean retainNames) throws IOException {
        Objects.requireNonNull(limits, "limits");
        var entries = schema.entries();
        checkCount(entries.size(), limits);
        byte[][] names = retainNames ? new byte[entries.size()][] : null;
        long fileBytes = 16L + DIGEST_BYTES;
        for (int index = 0; index < entries.size(); index++) {
            StateEntry entry = entries.get(index);
            checkEntry(entry, limits);
            if (entry.name().length() > limits.maxNameBytes()) throw invalid("Name exceeds byte limit");
            byte[] name = entry.name().getBytes(StandardCharsets.UTF_8);
            if (name.length > limits.maxNameBytes()) throw invalid("Name exceeds byte limit");
            if (retainNames) names[index] = name;
            fileBytes = addEntrySize(fileBytes, name.length, entry);
            if (fileBytes > limits.maxFileBytes()) throw invalid("Checkpoint exceeds file byte limit");
        }
        if (fileBytes > limits.maxFileBytes()) throw invalid("Checkpoint exceeds file byte limit");
        return names;
    }

    private static void writePrepared(OutputStream stream, StateSnapshot snapshot, byte[][] names) throws IOException {
        MessageDigest digest = sha256();
        var digested = new DigestOutputStream(stream, digest);
        var output = new DataOutputStream(digested);
        StateSchema schema = snapshot.schema();
        output.writeLong(MAGIC);
        output.writeInt(VERSION);
        output.writeInt(names.length);
        for (int index = 0; index < names.length; index++) {
            StateEntry entry = schema.entries().get(index);
            output.writeInt(names[index].length);
            output.write(names[index]);
            output.writeInt(roleId(entry.role()));
            output.writeInt(dtypeId(entry.descriptor()));
            output.writeInt(entry.descriptor().shape().rank());
            for (var dimension : entry.descriptor().shape().dimensions()) {
                output.writeLong(((StaticDimension) dimension).size());
            }
            output.writeLong(entry.byteSize());
        }
        byte[] chunk = new byte[CHUNK_BYTES];
        MemorySegment destination = MemorySegment.ofArray(chunk);
        for (StateEntry entry : schema.entries()) {
            MemorySegment source = snapshot.data(entry.name());
            int width = entry.descriptor().dataType().bitWidth() / Byte.SIZE;
            for (long offset = 0; offset < source.byteSize();) {
                int length = (int) Math.min(chunk.length, source.byteSize() - offset);
                MemorySegment.copy(source, offset, destination, 0, length);
                if (SWAP_LANES && width > 1) reverseLanes(chunk, 0, length, width);
                output.write(chunk, 0, length);
                offset += length;
            }
        }
        output.flush();
        digested.on(false);
        output.write(digest.digest());
        output.flush();
    }

    /**
     * Loads with default resource ceilings and requires EOF after the checksum.
     * @param path checkpoint file to open and close
     * @param expected exact schema required by the receiving model/session
     * @return detached validated values
     * @throws IOException if format, schema, integrity, EOF or I/O validation fails
     */
    public static StateSnapshot load(Path path, StateSchema expected) throws IOException {
        return load(path, expected, CheckpointLimits.defaults());
    }

    /**
     * Admits a complete file only after schema, payload, checksum and EOF validation.
     * @param path checkpoint file owned by this operation
     * @param expected exact canonical names, roles, dtypes and extents; no implicit conversion
     * @param limits independent metadata, value and total file ceilings
     * @return new detached immutable host snapshot
     * @throws IOException if the file is invalid, incompatible, oversized or unreadable
     */
    public static StateSnapshot load(Path path, StateSchema expected, CheckpointLimits limits) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(expected, "expected");
        Objects.requireNonNull(limits, "limits");
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            try (var input = new BufferedInputStream(
                    new BoundedInputStream(Channels.newInputStream(channel), limits.maxFileBytes()), CHUNK_BYTES)) {
                StateSnapshot snapshot = readFrom(input, size, expected, limits);
                if (input.read() != -1) throw invalid("Trailing checkpoint bytes");
                return snapshot;
            }
        }
    }

    /**
     * Reads exactly one known-size V1 checkpoint, leaving enclosing bytes and stream ownership
     * to the caller. Metadata and its computed total are checked before allocating value arrays.
     * Unlike file loading, this method does not require EOF after the checkpoint.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateProjectionAndStreams"}
     * @param stream caller-owned encoded checkpoint source; never closed
     * @param encodedBytes exact complete block length, including header, metadata, values and checksum
     * @param expected exact receiving schema, validated completely before payload allocation
     * @param limits metadata, per-value and entire-block admission ceilings
     * @return detached immutable validated native-order values
     * @throws IOException if framing, schema, limits, payload, checksum or source I/O is invalid
     */
    public static StateSnapshot readFrom(InputStream stream, long encodedBytes, StateSchema expected,
                                         CheckpointLimits limits) throws IOException {
        Objects.requireNonNull(stream, "stream");
        Objects.requireNonNull(expected, "expected");
        Objects.requireNonNull(limits, "limits");
        if (encodedBytes > limits.maxFileBytes()) throw invalid("Checkpoint exceeds file byte limit");
        if (encodedBytes < 16L + DIGEST_BYTES) throw invalid("Truncated checkpoint");
        MessageDigest digest = sha256();
        var digested = new DigestInputStream(stream, digest);
        var input = new DataInputStream(digested);
        if (input.readLong() != MAGIC) throw invalid("Unknown checkpoint magic");
        if (input.readInt() != VERSION) throw invalid("Unsupported checkpoint version");
        int count = input.readInt();
        checkCount(count, limits);
        if (count != expected.entries().size()) throw invalid("State schema entry count mismatch");
        long fileBytes = 16L + DIGEST_BYTES;
        String previousName = null;
        for (int index = 0; index < count; index++) {
            int nameLength = input.readInt();
            if (nameLength < 0 || nameLength > limits.maxNameBytes()
                    || nameLength > MAX_ARRAY_LENGTH || nameLength > encodedBytes - 16L - DIGEST_BYTES) {
                throw invalid("Invalid or oversized state name length");
            }
            byte[] nameBytes = new byte[nameLength];
            input.readFully(nameBytes);
            String name = decodeName(nameBytes);
            if (previousName != null && previousName.compareTo(name) >= 0) {
                throw invalid("State names must be unique and canonically ordered");
            }
            previousName = name;
            StateRole role = readRole(input.readInt());
            int dtype = input.readInt();
            int rank = input.readInt();
            if (rank < 0 || rank > limits.maxRank() || rank > encodedBytes / Long.BYTES) {
                throw invalid("Invalid or oversized state rank");
            }
            StateEntry entry = expected.entries().get(index);
            checkEntry(entry, limits);
            if (!entry.name().equals(name) || entry.role() != role
                    || dtypeId(entry.descriptor()) != dtype || entry.descriptor().shape().rank() != rank) {
                throw invalid("State schema mismatch: " + name);
            }
            for (var dimension : entry.descriptor().shape().dimensions()) {
                if (input.readLong() != ((StaticDimension) dimension).size()) {
                    throw invalid("State shape mismatch: " + name);
                }
            }
            long valueBytes = input.readLong();
            if (valueBytes < 0 || valueBytes > limits.maxValueBytes() || valueBytes > MAX_ARRAY_LENGTH
                    || valueBytes != entry.byteSize()) {
                throw invalid("Invalid, oversized or mismatched payload length: " + name);
            }
            fileBytes = addEntrySize(fileBytes, nameLength, entry);
            if (fileBytes > limits.maxFileBytes()) throw invalid("Checkpoint exceeds file byte limit");
        }
        if (fileBytes != encodedBytes) throw invalid("Truncated checkpoint or trailing bytes");

        StateSnapshot snapshot;
        try {
            var chunk = new byte[CHUNK_BYTES];
            snapshot = StateSnapshot.read(expected, (entry, destination) -> {
                int width = entry.descriptor().dataType().bitWidth() / Byte.SIZE;
                for (long remaining = entry.byteSize(); remaining > 0;) {
                    int length = (int) Math.min(chunk.length, remaining);
                    input.readFully(chunk, 0, length);
                    if (SWAP_LANES && width > 1) reverseLanes(chunk, 0, length, width);
                    destination.write(chunk, 0, length);
                    remaining -= length;
                }
            });
        } catch (IllegalArgumentException exception) {
            throw new IOException("Invalid checkpoint values", exception);
        }
        digested.on(false);
        byte[] checksum = new byte[DIGEST_BYTES];
        input.readFully(checksum);
        if (!MessageDigest.isEqual(digest.digest(), checksum)) throw invalid("Checkpoint SHA-256 mismatch");
        return snapshot;
    }

    private static void checkCount(int count, CheckpointLimits limits) throws IOException {
        if (count < 0 || count > limits.maxEntries()) throw invalid("Invalid or oversized state entry count");
    }

    private static void checkEntry(StateEntry entry, CheckpointLimits limits) throws IOException {
        if (entry.descriptor().shape().rank() > limits.maxRank()) throw invalid("State rank exceeds limit");
        if (entry.byteSize() > limits.maxValueBytes()) throw invalid("State value exceeds byte limit");
        if (entry.byteSize() > MAX_ARRAY_LENGTH) throw invalid("State value exceeds JVM byte-array ceiling");
    }

    private static long addEntrySize(long current, int nameBytes, StateEntry entry) throws IOException {
        try {
            long metadata = Math.addExact(24L + nameBytes, Math.multiplyExact(8L, entry.descriptor().shape().rank()));
            return Math.addExact(Math.addExact(current, metadata), entry.byteSize());
        } catch (ArithmeticException exception) {
            throw new IOException("Checkpoint byte size overflow", exception);
        }
    }

    private static String decodeName(byte[] bytes) throws IOException {
        try {
            return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException exception) {
            throw new IOException("Malformed UTF-8 state name", exception);
        }
    }

    private static void reverseLanes(byte[] bytes, int offset, int length, int width) {
        for (int lane = offset; lane < offset + length; lane += width) {
            for (int left = lane, right = lane + width - 1; left < right; left++, right--) {
                byte temporary = bytes[left];
                bytes[left] = bytes[right];
                bytes[right] = temporary;
            }
        }
    }

    private static int roleId(StateRole role) {
        return switch (role) {
            case PARAMETER -> 1;
            case BUFFER -> 2;
            case RNG -> 3;
        };
    }

    private static StateRole readRole(int id) throws IOException {
        return switch (id) {
            case 1 -> StateRole.PARAMETER;
            case 2 -> StateRole.BUFFER;
            case 3 -> StateRole.RNG;
            default -> throw invalid("Unknown state role ID: " + id);
        };
    }

    private static int dtypeId(TensorDescriptor descriptor) {
        if (descriptor.encodedDataType().isPresent()) return switch (descriptor.encodedDataType().orElseThrow()) {
            case UINT32 -> 18; case UINT64 -> 19;
            case FLOAT8E4M3FN -> 20; case FLOAT8E4M3FNUZ -> 21;
            case FLOAT8E5M2 -> 22; case FLOAT8E5M2FNUZ -> 23;
            case FLOAT4E2M1 -> 24; case FLOAT8E8M0 -> 25;
            case FLOAT6E2M3 -> 26; case FLOAT6E3M2 -> 27;
        };
        if (descriptor.narrowInteger().isPresent()) return switch (descriptor.narrowInteger().orElseThrow()) {
            case INT2 -> 10; case UINT2 -> 11; case INT4 -> 12; case UINT4 -> 13;
            case INT8 -> 14; case UINT8 -> 15; case INT16 -> 16; case UINT16 -> 17;
        };
        return switch (descriptor.dataType()) {
            case FLOAT64 -> 1;
            case FLOAT32 -> 2;
            case BFLOAT16 -> 3;
            case FLOAT16 -> 4;
            case FLOAT8_E4M3 -> 5;
            case FLOAT8_E5M2 -> 6;
            case INT32 -> 7;
            case INT64 -> 8;
            case BOOL -> 9;
        };
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException("Required SHA-256 implementation is unavailable", exception);
        }
    }

    private static IOException invalid(String message) {
        return new IOException(message);
    }

    /** Still bounds reads if the file grows after the initial size check. */
    private static final class BoundedInputStream extends FilterInputStream {
        private long remaining;

        BoundedInputStream(InputStream input, long maximum) {
            super(input);
            remaining = maximum;
        }

        @Override
        public int read() throws IOException {
            int value = in.read();
            if (value >= 0 && remaining-- == 0) throw invalid("Checkpoint exceeds file byte limit");
            return value;
        }

        @Override
        public int read(byte[] bytes, int offset, int length) throws IOException {
            if (length == 0) return 0;
            if (remaining == 0) return read() == -1 ? -1 : 0;
            int count = in.read(bytes, offset, (int) Math.min(length, remaining));
            if (count > 0) remaining -= count;
            return count;
        }
    }
}
