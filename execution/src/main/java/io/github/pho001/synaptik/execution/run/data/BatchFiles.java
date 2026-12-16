package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;

/**
 * SYNBATCH V1 uses big-endian integers: magic (8), version (int32), positive batch count (int64),
 * input count (int32), then each descriptor (frozen dtype ID int32, rank int32, int64 extents).
 * Fixed-stride records contain nonnegative examples (int64), each input's raw big-endian lanes,
 * and SHA-256 over that record's examples and lanes. V2 keeps the same magic and batch count
 * but moves the input count and descriptors into each record, between examples and lanes.
 * Its record checksum also covers these declarations. In both versions a final SHA-256 covers
 * everything preceding it, including record checksums; exactly EOF follows. IDs 1..9 are
 * FLOAT64, FLOAT32, BFLOAT16, FLOAT16, FLOAT8_E4M3, FLOAT8_E5M2, INT32, INT64, BOOL.
 * IDs 10..17 are INT2, UINT2, INT4, UINT4, INT8, UINT8, INT16 and UINT16. They use
 * four-byte INT32 lanes containing in-range values. BOOL bytes must be 0 or 1.
 * No numeric casts are performed. Checksums detect corruption, not tampering.
 * Files must remain immutable while open. Saves stream one batch at a time to an atomically
 * replaced sibling file; parent-directory power-loss durability is not claimed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class BatchFiles {
    static final long MAGIC = 0x53594e4241544348L;
    private static final int FIXED_VERSION = 1;
    private static final int VARIABLE_VERSION = 2;
    static final int DIGEST_BYTES = 32;
    private static final int HEADER_BYTES = Long.BYTES + Integer.BYTES + Long.BYTES;
    private static final int RECORD_BYTES = Long.BYTES + DIGEST_BYTES;
    private static final int VARIABLE_RECORD_BYTES = RECORD_BYTES + Integer.BYTES;
    private static final int CHUNK_BYTES = 64 * 1024;
    private static final ValueLayout.OfInt WIRE_INT32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private BatchFiles() {}

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param batches nonempty fixed host batches sharing the declared ordered input signature
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, List<TrainingBatch> batches) throws IOException {
        save(path, batches, BatchFileLimits.defaults());
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param batches nonempty fixed host batches sharing the declared ordered input signature
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, List<TrainingBatch> batches, BatchFileLimits limits) throws IOException {
        Objects.requireNonNull(batches, "batches");
        if (batches.isEmpty()) throw new IOException("Batch dataset must not be empty");
        write(path, batches.getFirst().inputs().stream().map(HostValue::descriptor).toList(),
                batches.size(), batches, limits);
    }

    /**
     * Streams a declared fixed number of exact-signature batches into a bounded checked file without retaining the entire dataset.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param inputs ordered concrete dense input declarations that every emitted fixed batch must match exactly
     * @param batchCount declared number of batches that the iterable must actually emit
     * @param batches iterable yielding exactly batchCount detached batches with input descriptors equal to inputs, in stored order
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void write(Path path, List<TensorDescriptor> inputs, long batchCount,
                             Iterable<TrainingBatch> batches) throws IOException {
        write(path, inputs, batchCount, batches, BatchFileLimits.defaults());
    }

    /**
     * Streams a declared fixed number of exact-signature batches into a bounded checked file without retaining the entire dataset.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param inputs ordered concrete dense input declarations that every emitted fixed batch must match exactly
     * @param batchCount declared number of batches that the iterable must actually emit
     * @param batches iterable yielding exactly batchCount detached batches with input descriptors equal to inputs, in stored order
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void write(Path path, List<TensorDescriptor> inputs, long batchCount,
                             Iterable<TrainingBatch> batches, BatchFileLimits limits) throws IOException {
        Objects.requireNonNull(limits, "limits");
        checkCount(batchCount, limits);
        writeFile(path, fixedLayout(signature(inputs, limits), batchCount, limits), batchCount, batches, limits);
    }

    /**
     * Streams self-describing batches. Each batch keeps its exact concrete input descriptors,
     * which need not match the descriptors of any other batch.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     *
     * @param path destination of the atomically published batch file
     * @param batchCount positive number of batches declared by the file
     * @param batches iterable yielding exactly batchCount detached batches in stored order
     * @throws IOException if bounded serialization or filesystem publication fails
     */
    public static void writeVariable(Path path, long batchCount, Iterable<TrainingBatch> batches) throws IOException {
        writeVariable(path, batchCount, batches, BatchFileLimits.defaults());
    }

    /**
     * Streams self-describing batches with explicit limits on the file and its nested values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     *
     * @param path destination of the atomically published batch file
     * @param batchCount positive number of batches declared by the file
     * @param batches iterable yielding exactly batchCount detached batches in stored order
     * @param limits admission ceilings for the file and each concrete batch
     * @throws IOException if bounded serialization or filesystem publication fails
     */
    public static void writeVariable(Path path, long batchCount, Iterable<TrainingBatch> batches,
                                     BatchFileLimits limits) throws IOException {
        Objects.requireNonNull(limits, "limits");
        checkCount(batchCount, limits);
        writeFile(path, null, batchCount, batches, limits);
    }

    private static void writeFile(Path path, FixedLayout fixed, long batchCount, Iterable<TrainingBatch> batches,
                                  BatchFileLimits limits) throws IOException {
        Objects.requireNonNull(batches, "batches");
        long fileBytes = fixed == null ? variableMinimumBytes(batchCount) : fixed.fileBytes;
        checkFileBytes(fileBytes, limits);
        Path target = path.toAbsolutePath();
        Path temporary = Files.createTempFile(target.getParent(), ".synaptik-batches-", ".tmp");
        try {
            MessageDigest whole = sha256();
            MessageDigest record = sha256();
            byte[] chunk = new byte[CHUNK_BYTES];
            MemorySegment chunkData = MemorySegment.ofArray(chunk);
            try (FileChannel channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                 var wholeStream = new DigestOutputStream(new BufferedOutputStream(Channels.newOutputStream(channel)), whole);
                 var header = new DataOutputStream(wholeStream)) {
                header.writeLong(MAGIC);
                header.writeInt(fixed == null ? VARIABLE_VERSION : FIXED_VERSION);
                header.writeLong(batchCount);
                if (fixed != null) {
                    header.writeInt(fixed.signature.inputs.size());
                    for (TensorDescriptor descriptor : fixed.signature.inputs) writeDescriptor(header, descriptor);
                }
                var recordStream = new DigestOutputStream(wholeStream, record);
                var output = new DataOutputStream(recordStream);
                var iterator = batches.iterator();
                long examples = 0;
                for (long index = 0; index < batchCount; index++) {
                    if (!iterator.hasNext()) throw new IOException("Fewer batches than declared");
                    TrainingBatch batch = Objects.requireNonNull(iterator.next(), "batch");
                    if (fixed == null) {
                        checkInputs(batch.inputs().size(), limits);
                    } else if (batch.inputs().size() != fixed.signature.inputs.size()) {
                        throw new IOException("Batch input count differs from signature");
                    }
                    record.reset();
                    recordStream.on(true);
                    output.writeLong(batch.examples());
                    examples = Math.addExact(examples, batch.examples());
                    if (fixed == null) {
                        output.writeInt(batch.inputs().size());
                        for (HostValue value : batch.inputs()) {
                            TensorDescriptor descriptor = value.descriptor();
                            fileBytes = Math.addExact(fileBytes, descriptorBytes(descriptor, limits));
                            checkFileBytes(fileBytes, limits);
                            writeDescriptor(output, descriptor);
                        }
                    }
                    long payloadBytes = 0;
                    for (int input = 0; input < batch.inputs().size(); input++) {
                        HostValue value = batch.inputs().get(input);
                        if (fixed != null && !value.descriptor().equals(fixed.signature.inputs.get(input))) {
                            throw new IOException("Batch descriptor differs from fixed signature");
                        }
                        int width = value.descriptor().dataType().bitWidth() / 8;
                        MemorySegment data = value.data();
                        long bytes = data.byteSize();
                        if (fixed == null) {
                            payloadBytes = checkedPayloadBytes(payloadBytes, bytes, limits);
                            fileBytes = Math.addExact(fileBytes, bytes);
                            checkFileBytes(fileBytes, limits);
                        }
                        for (long offset = 0; offset < bytes;) {
                            int length = (int) Math.min(chunk.length, bytes - offset);
                            MemorySegment.copy(data, offset, chunkData, 0, length);
                            canonicalize(chunk, length, width);
                            output.write(chunk, 0, length);
                            offset += length;
                        }
                    }
                    recordStream.on(false);
                    output.write(record.digest());
                }
                if (iterator.hasNext()) throw new IOException("More batches than declared");
                output.flush();
                wholeStream.on(false);
                header.write(whole.digest());
                header.flush();
                if (channel.position() != fileBytes) throw new IOException("Batch file size differs from declared layout");
                channel.force(true);
            }
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException | Error failure) {
            try { Files.deleteIfExists(temporary); }
            catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            if (failure instanceof ArithmeticException) throw new IOException("Batch layout or example count overflow", failure);
            throw failure;
        }
    }

    /**
     * Opens a bounded file/pipeline source without creating a native runtime; the returned source must be closed by its owner.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return an owned file-channel source with validated bounded metadata
     * @throws java.io.IOException if bounded file metadata, checksums or input declarations are invalid or unreadable
     */
    public static FileBatchSource open(Path path) throws IOException {
        return open(path, 0, false, BatchFileLimits.defaults());
    }
    /**
     * Opens a bounded file/pipeline source without creating a native runtime; the returned source must be closed by its owner.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @return an owned file-channel source with validated bounded metadata
     * @throws java.io.IOException if bounded file metadata, checksums or input declarations are invalid or unreadable
     */
    public static FileBatchSource open(Path path, BatchFileLimits limits) throws IOException {
        return open(path, 0, false, limits);
    }
    /**
     * Opens a bounded file/pipeline source without creating a native runtime; the returned source must be closed by its owner.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
     * @param shuffle whether to use deterministic seeded permutation rather than original order
     * @return an owned file-channel source with validated bounded metadata
     * @throws java.io.IOException if bounded file metadata, checksums or input declarations are invalid or unreadable
     */
    public static FileBatchSource open(Path path, long seed, boolean shuffle) throws IOException {
        return open(path, seed, shuffle, BatchFileLimits.defaults());
    }
    /**
     * Opens a bounded file/pipeline source without creating a native runtime; the returned source must be closed by its owner.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
     * @param shuffle whether to use deterministic seeded permutation rather than original order
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @return an owned file-channel source with validated bounded metadata
     * @throws java.io.IOException if bounded file metadata, checksums or input declarations are invalid or unreadable
     */
    public static FileBatchSource open(Path path, long seed, boolean shuffle, BatchFileLimits limits) throws IOException {
        return open(path, seed, shuffle, limits, false);
    }

    /** Retains the record digests authenticated by the whole-file fingerprint for physical splits. */
    static FileBatchSource openReviewed(Path path) throws IOException {
        return open(path, 0, false, BatchFileLimits.defaults(), true);
    }

    private static FileBatchSource open(Path path, long seed, boolean shuffle, BatchFileLimits limits,
                                        boolean retainRecordDigests) throws IOException {
        Objects.requireNonNull(limits, "limits");
        FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
        try {
            Metadata metadata = scan(channel, limits, retainRecordDigests);
            return new FileBatchSource(channel, metadata, limits, seed, shuffle);
        } catch (IOException | RuntimeException | Error failure) {
            try { channel.close(); }
            catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    static Metadata scan(FileChannel channel, BatchFileLimits limits) throws IOException {
        return scan(channel, limits, false);
    }

    private static Metadata scan(FileChannel channel, BatchFileLimits limits, boolean retainRecordDigests) throws IOException {
        long size = channel.size();
        checkFileBytes(size, limits);
        if (size < HEADER_BYTES + DIGEST_BYTES) throw new IOException("Truncated batch header");
        channel.position(0);
        MessageDigest whole = sha256();
        var wholeStream = new DigestInputStream(new BufferedInputStream(Channels.newInputStream(channel), CHUNK_BYTES), whole);
        var header = new DataInputStream(wholeStream);
        try {
            if (header.readLong() != MAGIC) throw new IOException("Unknown batch file magic");
            int version = header.readInt();
            if (version != FIXED_VERSION && version != VARIABLE_VERSION) throw new IOException("Unsupported batch file version");
            long count = header.readLong();
            checkCount(count, limits);
            FixedLayout fixed = null;
            long[] offsets = null;
            LinkedHashSet<List<TensorDescriptor>> signatures = null;
            long offset;
            if (version == FIXED_VERSION) {
                long available = size - HEADER_BYTES - DIGEST_BYTES - count * RECORD_BYTES;
                fixed = fixedLayout(readSignature(header, available, limits), count, limits);
                if (size != fixed.fileBytes) throw new IOException("Truncated or trailing batch data");
                offset = fixed.headerBytes;
            } else {
                if (size < variableMinimumBytes(count)) throw new IOException("Truncated batch records");
                offsets = new long[(int) count];
                signatures = new LinkedHashSet<>();
                offset = HEADER_BYTES;
            }
            MessageDigest record = sha256();
            var recordStream = new DigestInputStream(wholeStream, record);
            var input = new DataInputStream(recordStream);
            byte[] chunk = new byte[CHUNK_BYTES];
            var lanes = MemorySegment.ofArray(chunk);
            byte[] expected = new byte[DIGEST_BYTES];
            byte[] reviewed = retainRecordDigests ? new byte[Math.multiplyExact((int) count, DIGEST_BYTES)] : null;
            long examples = 0;
            for (int index = 0; index < count; index++) {
                record.reset();
                recordStream.on(true);
                long batchExamples = input.readLong();
                if (batchExamples < 0) throw new IOException("Negative batch examples");
                examples = Math.addExact(examples, batchExamples);
                Signature signature;
                if (fixed != null) {
                    signature = fixed.signature;
                } else {
                    offsets[index] = offset;
                    long available = size - DIGEST_BYTES - offset - RECORD_BYTES
                            - (count - index - 1) * VARIABLE_RECORD_BYTES;
                    signature = readSignature(input, available, limits);
                    offset += RECORD_BYTES + signature.recordContentBytes();
                    signatures.add(signature.inputs);
                }
                for (int slot = 0; slot < signature.inputs.size(); slot++) {
                    var descriptor = signature.inputs.get(slot);
                    var narrow = descriptor.narrowInteger().orElse(null);
                    var encoded = descriptor.encodedDataType().orElse(null);
                    long remaining = signature.valueBytes[slot];
                    while (remaining > 0) {
                        int length = (int) Math.min(chunk.length, remaining);
                        input.readFully(chunk, 0, length);
                        if (descriptor.dataType() == DataType.BOOL) validateBooleans(chunk, length);
                        else if (narrow != null) validateNarrow(lanes, length, narrow);
                        else if (encoded != null && encoded.bitWidth() != Long.SIZE
                                && !encoded.hasCanonicalLanes(lanes.asSlice(0, length), ByteOrder.BIG_ENDIAN))
                            throw new IOException("Noncanonical " + encoded + " batch lane");
                        remaining -= length;
                    }
                }
                recordStream.on(false);
                input.readFully(expected);
                if (!MessageDigest.isEqual(expected, record.digest())) throw new IOException("Batch record checksum mismatch");
                if (reviewed != null) System.arraycopy(expected, 0, reviewed, index * DIGEST_BYTES, DIGEST_BYTES);
            }
            if (fixed == null && offset != size - DIGEST_BYTES) throw new IOException("Truncated or trailing batch data");
            wholeStream.on(false);
            header.readFully(expected);
            byte[] fingerprint = whole.digest();
            if (!MessageDigest.isEqual(expected, fingerprint)) throw new IOException("Batch file checksum mismatch");
            if (header.read() != -1 || channel.size() != size) throw new IOException("Batch file changed while reading");
            var admitted = fixed == null ? List.copyOf(signatures) : List.of(fixed.signature.inputs);
            return new Metadata(fixed, admitted, offsets, count, size, examples,
                    "sha256:" + HexFormat.of().formatHex(fingerprint), reviewed);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid batch file metadata", failure);
        }
    }

    private static Signature signature(List<TensorDescriptor> descriptors, BatchFileLimits limits) throws IOException {
        checkInputs(descriptors.size(), limits);
        var inputs = List.copyOf(descriptors);
        long[] lengths = new long[inputs.size()];
        long descriptorBytes = Integer.BYTES;
        long payloadBytes = 0;
        try {
            for (int index = 0; index < inputs.size(); index++) {
                TensorDescriptor descriptor = inputs.get(index);
                descriptorBytes = Math.addExact(descriptorBytes, descriptorBytes(descriptor, limits));
                long bytes = Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / 8);
                lengths[index] = bytes;
                payloadBytes = checkedPayloadBytes(payloadBytes, bytes, limits);
            }
            return new Signature(inputs, lengths, descriptorBytes, payloadBytes);
        } catch (ArithmeticException failure) {
            throw new IOException("Batch layout overflow", failure);
        }
    }

    private static FixedLayout fixedLayout(Signature signature, long count, BatchFileLimits limits) throws IOException {
        long recordBytes = RECORD_BYTES + signature.payloadBytes;
        try {
            long headerBytes = Math.addExact(HEADER_BYTES, signature.descriptorBytes);
            long fileBytes = Math.addExact(Math.addExact(headerBytes, DIGEST_BYTES), Math.multiplyExact(count, recordBytes));
            checkFileBytes(fileBytes, limits);
            return new FixedLayout(signature, headerBytes, recordBytes, fileBytes);
        } catch (ArithmeticException failure) {
            throw new IOException("Batch layout overflow", failure);
        }
    }

    private static long variableMinimumBytes(long count) {
        return HEADER_BYTES + count * VARIABLE_RECORD_BYTES + DIGEST_BYTES;
    }

    private static void writeDescriptor(DataOutputStream output, TensorDescriptor descriptor) throws IOException {
        output.writeInt(typeId(descriptor));
        output.writeInt(descriptor.shape().rank());
        for (var dimension : descriptor.shape().dimensions()) output.writeLong(dimension.staticSize().orElseThrow());
    }

    // The enclosing file or indexed record bounds descriptor allocations as well as the dense lanes.
    private static Signature readSignature(DataInputStream input, long available, BatchFileLimits limits) throws IOException {
        if (available < Integer.BYTES) throw new IOException("Truncated input signature");
        int count = input.readInt();
        checkInputs(count, limits);
        if (count > (available - Integer.BYTES) / 8) throw new IOException("Truncated input signature");
        var inputs = new ArrayList<TensorDescriptor>(count);
        long[] lengths = new long[count];
        long descriptorBytes = Integer.BYTES;
        long payloadBytes = 0;
        for (int index = 0; index < count; index++) {
            if (descriptorBytes > available - payloadBytes - 8) throw new IOException("Truncated input signature");
            int typeId = input.readInt();
            int rank = input.readInt();
            if (rank < 0 || rank > limits.maxRank()) throw new IOException("Invalid tensor rank");
            descriptorBytes = Math.addExact(descriptorBytes, 8L + 8L * rank);
            if (descriptorBytes > available - payloadBytes) throw new IOException("Truncated tensor signature");
            long[] extents = new long[rank];
            for (int axis = 0; axis < rank; axis++) extents[axis] = input.readLong();
            var shape = Shape.of(extents);
            var narrow = narrowType(typeId);
            var encoded = encodedType(typeId);
            var descriptor = encoded != null ? new TensorDescriptor(encoded, shape)
                    : narrow != null ? new TensorDescriptor(narrow, shape) : new TensorDescriptor(type(typeId), shape);
            inputs.add(descriptor);
            long bytes = Math.multiplyExact(shape.elementCount(), descriptor.dataType().bitWidth() / Byte.SIZE);
            lengths[index] = bytes;
            payloadBytes = checkedPayloadBytes(payloadBytes, bytes, limits);
            if (descriptorBytes > available - payloadBytes) throw new IOException("Truncated batch data");
        }
        return new Signature(List.copyOf(inputs), lengths, descriptorBytes, payloadBytes);
    }

    static List<TensorDescriptor> readVariableInputs(DataInputStream input, long recordBytes, BatchFileLimits limits)
            throws IOException {
        long available = recordBytes - RECORD_BYTES;
        Signature signature = readSignature(input, available, limits);
        if (signature.recordContentBytes() != available) throw new IOException("Batch record size changed while open");
        return signature.inputs;
    }

    private static long descriptorBytes(TensorDescriptor descriptor, BatchFileLimits limits) throws IOException {
        if (!descriptor.shape().isFullyStatic() || descriptor.shape().rank() > limits.maxRank()) {
            throw new IOException("Batch signature requires bounded concrete shapes");
        }
        return 8L + 8L * descriptor.shape().rank();
    }

    private static long checkedPayloadBytes(long previous, long bytes, BatchFileLimits limits) throws IOException {
        if (bytes > limits.maxValueBytes() || bytes > Integer.MAX_VALUE - 8) throw new IOException("Batch value exceeds byte limit");
        long payloadBytes = Math.addExact(previous, bytes);
        if (payloadBytes > limits.maxBatchBytes()) throw new IOException("Batch payload exceeds byte limit");
        return payloadBytes;
    }

    private static void checkInputs(int count, BatchFileLimits limits) throws IOException {
        if (count < 0 || count > limits.maxInputs()) throw new IOException("Invalid input count");
    }

    private static void checkFileBytes(long size, BatchFileLimits limits) throws IOException {
        if (size > limits.maxFileBytes()) throw new IOException("Batch file exceeds file limit");
    }

    private static void checkCount(long count, BatchFileLimits limits) throws IOException {
        if (count <= 0 || count > limits.maxBatches()) throw new IOException("Invalid batch count");
    }

    static void canonicalize(byte[] bytes, int length, int width) {
        if (ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN || width == 1) return;
        for (int lane = 0; lane < length; lane += width) {
            for (int left = lane, right = lane + width - 1; left < right; left++, right--) {
                byte swap = bytes[left]; bytes[left] = bytes[right]; bytes[right] = swap;
            }
        }
    }

    static void validateBooleans(byte[] bytes, int length) throws IOException {
        for (int index = 0; index < length; index++) {
            if (bytes[index] != 0 && bytes[index] != 1) throw new IOException("Noncanonical BOOL lane");
        }
    }

    private static void validateNarrow(MemorySegment lanes, int length, NarrowInteger format) throws IOException {
        int min = format.minValue(), max = format.maxValue();
        for (int offset = 0; offset < length; offset += Integer.BYTES) {
            int lane = lanes.get(WIRE_INT32, offset);
            if (lane < min || lane > max) throw new IOException("Noncanonical " + format + " batch lane");
        }
    }

    static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    private static int typeId(TensorDescriptor descriptor) {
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
            case FLOAT64 -> 1; case FLOAT32 -> 2; case BFLOAT16 -> 3; case FLOAT16 -> 4;
            case FLOAT8_E4M3 -> 5; case FLOAT8_E5M2 -> 6; case INT32 -> 7; case INT64 -> 8; case BOOL -> 9;
        };
    }
    private static DataType type(int id) throws IOException {
        return switch (id) {
            case 1 -> DataType.FLOAT64; case 2 -> DataType.FLOAT32; case 3 -> DataType.BFLOAT16;
            case 4 -> DataType.FLOAT16; case 5 -> DataType.FLOAT8_E4M3; case 6 -> DataType.FLOAT8_E5M2;
            case 7 -> DataType.INT32; case 8 -> DataType.INT64; case 9 -> DataType.BOOL;
            default -> throw new IOException("Unknown batch dtype ID");
        };
    }

    private static NarrowInteger narrowType(int id) {
        return switch (id) {
            case 10 -> NarrowInteger.INT2; case 11 -> NarrowInteger.UINT2;
            case 12 -> NarrowInteger.INT4; case 13 -> NarrowInteger.UINT4;
            case 14 -> NarrowInteger.INT8; case 15 -> NarrowInteger.UINT8;
            case 16 -> NarrowInteger.INT16; case 17 -> NarrowInteger.UINT16;
            default -> null;
        };
    }

    private static EncodedDataType encodedType(int id) {
        return switch (id) {
            case 18 -> EncodedDataType.UINT32; case 19 -> EncodedDataType.UINT64;
            case 20 -> EncodedDataType.FLOAT8E4M3FN; case 21 -> EncodedDataType.FLOAT8E4M3FNUZ;
            case 22 -> EncodedDataType.FLOAT8E5M2; case 23 -> EncodedDataType.FLOAT8E5M2FNUZ;
            case 24 -> EncodedDataType.FLOAT4E2M1; case 25 -> EncodedDataType.FLOAT8E8M0;
            case 26 -> EncodedDataType.FLOAT6E2M3; case 27 -> EncodedDataType.FLOAT6E3M2;
            default -> null;
        };
    }

    private record Signature(List<TensorDescriptor> inputs, long[] valueBytes, long descriptorBytes, long payloadBytes) {
        long recordContentBytes() { return Math.addExact(descriptorBytes, payloadBytes); }
    }

    private record FixedLayout(Signature signature, long headerBytes, long recordBytes, long fileBytes) {}

    static final class Metadata {
        private final FixedLayout fixed;
        final List<List<TensorDescriptor>> signatures;
        private final long[] offsets;
        final long count, fileBytes, examples;
        final String identity;
        private final byte[] reviewedDigests;

        Metadata(FixedLayout fixed, List<List<TensorDescriptor>> signatures, long[] offsets,
                 long count, long fileBytes, long examples, String identity, byte[] reviewedDigests) {
            this.fixed = fixed; this.signatures = signatures; this.offsets = offsets;
            this.count = count; this.fileBytes = fileBytes; this.examples = examples; this.identity = identity;
            this.reviewedDigests = reviewedDigests;
        }

        boolean matchesReviewedDigest(int index, byte[] digest) {
            return reviewedDigests == null || java.util.Arrays.equals(reviewedDigests, index * DIGEST_BYTES,
                    (index + 1) * DIGEST_BYTES, digest, 0, DIGEST_BYTES);
        }

        boolean variable() { return fixed == null; }

        long offset(int index) {
            if (fixed != null) return fixed.headerBytes + fixed.recordBytes * index;
            return index == count ? fileBytes - DIGEST_BYTES : offsets[index];
        }
    }
}
