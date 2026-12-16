package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.sampling.Shuffles;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * One file owner, one cached host batch, and at most one int permutation per epoch.
 * Self-describing files also retain record offsets and distinct signatures, not tensor payloads.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class FileBatchSource implements BatchSource {
    private static final String KIND = "synaptik.fixed-batches.v1.splitmix64.v1";
    private static final String VARIABLE_KIND = "synaptik.variable-batches.v2.splitmix64.v1";
    private static final int SAMPLER_VERSION = 1;
    private final FileChannel channel;
    private final BatchFiles.Metadata metadata;
    private final BatchFileLimits limits;
    private long seed;
    private boolean shuffle;
    private long epoch;
    private int position;
    private int[] permutation;
    private TrainingBatch current;
    private boolean closed;

    FileBatchSource(FileChannel channel, BatchFiles.Metadata metadata, BatchFileLimits limits,
                    long seed, boolean shuffle) {
        this.channel = channel;
        this.metadata = metadata;
        this.limits = limits;
        this.seed = seed;
        this.shuffle = shuffle;
        this.permutation = permutation(seed, shuffle, 0);
    }

    /**
     * Returns the first stored batch's signature as a cursor-independent representative.
     * Use {@link #inputSignatures()} to preflight every concrete signature.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return the immutable ordered transient ABI declarations
     */
    @Override public List<TensorDescriptor> inputDescriptors() { ensureOpen(); return metadata.signatures.getFirst(); }

    /** {@inheritDoc} */
    @Override public List<List<TensorDescriptor>> inputSignatures() { ensureOpen(); return metadata.signatures; }

    long fileBytes() { ensureOpen(); return metadata.fileBytes; }

    /**
     * Returns the fixed declared batch count for one epoch, independent of the current cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return the declared fixed batch count for one epoch
     */
    @Override public long batchesPerEpoch() { ensureOpen(); return metadata.count; }
    /**
     * Returns the fixed declared consumed-example count per epoch after the configured tail policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return the declared example count after the tail policy is applied
     */
    @Override public long examplesPerEpoch() { ensureOpen(); return metadata.examples; }

    /**
     * Returns the same unacknowledged batch on repeated calls, or null at the declared epoch end; it never commits source progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return the unacknowledged current batch, or null at exact epoch exhaustion
     * @throws java.io.IOException if the current batch cannot be read, decoded or validated
     */
    @Override public TrainingBatch peek() throws IOException {
        ensureOpen();
        if (position == metadata.count) return null;
        if (current != null) return current;
        if (channel.size() != metadata.fileBytes) throw new IOException("Batch file size changed while open");
        int index = permutation == null ? position : permutation[position];
        long offset = metadata.offset(index);
        channel.position(offset);
        MessageDigest digest = BatchFiles.sha256();
        var digested = new DigestInputStream(Channels.newInputStream(channel), digest);
        var input = new DataInputStream(digested);
        long examples = input.readLong();
        if (examples < 0) throw new IOException("Negative batch examples");
        List<HostValue> values;
        try {
            var descriptors = metadata.variable()
                    ? BatchFiles.readVariableInputs(input, metadata.offset(index + 1) - offset, limits)
                    : metadata.signatures.getFirst();
            values = new ArrayList<>(descriptors.size());
            for (TensorDescriptor descriptor : descriptors) {
                values.add(HostValue.readFrom(descriptor, input, ByteOrder.BIG_ENDIAN));
            }
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid batch payload", failure);
        }
        digested.on(false);
        byte[] expected = new byte[BatchFiles.DIGEST_BYTES];
        input.readFully(expected);
        if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Batch record checksum mismatch");
        if (!metadata.matchesReviewedDigest(index, expected))
            throw new IOException("Batch record " + index + " changed since split review");
        TrainingBatch decoded = new TrainingBatch(values, examples);
        current = decoded;
        return decoded;
    }

    /** Rereads this epoch's sequence without replacing the open file's admitted metadata. */
    void rewindEpoch() {
        ensureOpen();
        position = 0;
        current = null;
    }

    /**
     * Acknowledges the successfully peeked current batch exactly once; source progress is separate from prefetch preparation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     */
    @Override public void advance() {
        ensureOpen();
        if (current == null) throw new IllegalStateException("advance requires a successful current peek");
        position++;
        current = null;
    }

    /**
     * Starts the next epoch only after exhaustion, resetting epoch-local position with deterministic sampler progression.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     */
    @Override public void nextEpoch() {
        ensureOpen();
        if (position != metadata.count) throw new IllegalStateException("nextEpoch requires end of epoch");
        long next = Math.incrementExact(epoch);
        int[] nextPermutation = permutation(seed, shuffle, next);
        permutation = nextPermutation;
        epoch = next;
        position = 0;
        current = null;
    }

    /**
     * Returns detached coherent progress/statistics or explicitly downloaded state as declared; device-state snapshots are cold transfers.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return the provider/version, identity, consumed epoch/position and defensive-copy opaque cursor payload
     */
    @Override public BatchSourceState snapshot() {
        ensureOpen();
        byte[] payload = ByteBuffer.allocate(13).putInt(SAMPLER_VERSION).putLong(seed)
                .put((byte) (shuffle ? 1 : 0)).array();
        return new BatchSourceState(kind(), metadata.identity, epoch, position, payload);
    }

    /**
     * Preflights the complete opaque provider state without mutation; custom resumable composite children must implement this meaningfully.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void validateRestore(BatchSourceState state) { candidate(state); }

    /**
     * Validates and restores a complete exact-schema replacement or matching source/profile recipe; no implicit retuning occurs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void restore(BatchSourceState state) {
        int[] savedPermutation = candidate(state);
        var saved = ByteBuffer.wrap(state.payload());
        saved.getInt();
        seed = saved.getLong();
        shuffle = saved.get() == 1;
        epoch = state.epoch();
        position = (int) state.position();
        permutation = savedPermutation;
        current = null;
    }

    private int[] candidate(BatchSourceState state) {
        ensureOpen();
        Objects.requireNonNull(state, "state");
        if (!kind().equals(state.kind()) || !metadata.identity.equals(state.identity())) {
            throw new IllegalArgumentException("Source state provider or dataset identity differs");
        }
        if (state.position() > metadata.count) throw new IllegalArgumentException("Source cursor exceeds epoch");
        byte[] payload = state.payload();
        if (payload.length != 13) throw new IllegalArgumentException("Invalid sampler state size");
        ByteBuffer sampler = ByteBuffer.wrap(payload);
        if (sampler.getInt() != SAMPLER_VERSION) throw new IllegalArgumentException("Unsupported sampler version");
        long savedSeed = sampler.getLong();
        int savedShuffle = sampler.get() & 0xff;
        if (savedShuffle > 1) throw new IllegalArgumentException("Noncanonical sampler shuffle flag");
        int[] savedPermutation = permutation(savedSeed, savedShuffle == 1, state.epoch());
        // Reverify the borrowed file before admitting a restored cursor, not merely its pathname.
        try {
            BatchFiles.Metadata verified = BatchFiles.scan(channel, limits);
            if (!metadata.identity.equals(verified.identity)) throw new IllegalArgumentException("Dataset content changed");
        } catch (IOException failure) {
            throw new IllegalArgumentException("Cannot verify restored dataset", failure);
        }
        return savedPermutation;
    }

    private String kind() { return metadata.variable() ? VARIABLE_KIND : KIND; }

    /**
     * Closes this source's file channel idempotently and discards its cached batch; detached values already returned remain valid.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @throws java.io.IOException if the documented bounded input/output operation fails
     */
    @Override public void close() throws IOException {
        if (closed) return;
        closed = true;
        current = null;
        permutation = null;
        channel.close();
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Batch source is closed");
    }

    private int[] permutation(long samplerSeed, boolean shuffled, long samplerEpoch) {
        return shuffled ? Shuffles.permutation((int) metadata.count, samplerSeed, samplerEpoch) : null;
    }

}
