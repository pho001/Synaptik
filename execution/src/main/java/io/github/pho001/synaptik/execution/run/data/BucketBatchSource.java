package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.sampling.Shuffles;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;

/**
 * One global, deterministically interleaved epoch owning every child source and cursor.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class BucketBatchSource implements BatchSource {
    private static final String KIND = "synaptik.buckets.v1.splitmix64.v1";
    private final List<BatchSource> children;
    private final List<List<TensorDescriptor>> signatures;
    private final List<BatchSourceState> admitted;
    private final long[] exampleCounts;
    private final long[] counts;
    private final String identity;
    private final int batches;
    private final long examples;
    private boolean shuffle;
    private long seed;
    private long epoch;
    private int position;
    private int[] schedule;
    private TrainingBatch current;
    private boolean closed;
    private boolean poisoned;

    BucketBatchSource(List<? extends BatchSource> sources, boolean shuffle, long seed) {
        if (sources.isEmpty()) throw new IllegalArgumentException("Buckets must not be empty");
        var seen = Collections.newSetFromMap(new IdentityHashMap<BatchSource, Boolean>());
        var family = new ArrayList<List<TensorDescriptor>>();
        var identities = new ArrayList<String>();
        var initialStates = new ArrayList<BatchSourceState>();
        exampleCounts = new long[sources.size()];
        counts = new long[sources.size()];
        long total = 0, exampleTotal = 0;
        for (int i = 0; i < sources.size(); i++) {
            BatchSource child = Objects.requireNonNull(sources.get(i), "child");
            if (!seen.add(child)) throw new IllegalArgumentException("Duplicate bucket source");
            var cursor = child.snapshot();
            initialStates.add(cursor);
            if (cursor.epoch() != 0 || cursor.position() != 0) throw new IllegalArgumentException("Buckets require pristine children");
            counts[i] = child.batchesPerEpoch();
            exampleCounts[i] = child.examplesPerEpoch();
            if (counts[i] <= 0 || child.examplesPerEpoch() <= 0) throw new IllegalArgumentException("Empty bucket geometry");
            total = Math.addExact(total, counts[i]);
            exampleTotal = Math.addExact(exampleTotal, child.examplesPerEpoch());
            identities.add(cursor.kind() + "\n" + cursor.identity() + "\n" + counts[i] + "\n" + child.examplesPerEpoch());
            if (child.inputSignatures().isEmpty()
                    || !child.inputDescriptors().equals(child.inputSignatures().getFirst())) {
                throw new IllegalArgumentException("Bucket signatures need a fixed first representative");
            }
            for (var signature : child.inputSignatures()) {
                var frozen = List.copyOf(signature);
                if (frozen.isEmpty()) throw new IllegalArgumentException("Empty bucket signature");
                for (var descriptor : frozen) {
                    if (!descriptor.shape().isFullyStatic()) throw new IllegalArgumentException("Bucket signatures must be concrete");
                }
                if (!family.isEmpty()) {
                    var first = family.getFirst();
                    if (first.size() != frozen.size()) throw new IllegalArgumentException("Bucket input counts differ");
                    for (int slot = 0; slot < first.size(); slot++) {
                        var expected = first.get(slot);
                        var actual = frozen.get(slot);
                        if (!expected.hasSameElementType(actual))
                            throw new IllegalArgumentException("Bucket dtypes differ");
                    }
                }
                if (!family.contains(frozen)) family.add(frozen);
            }
        }
        if (family.isEmpty() || total > Integer.MAX_VALUE - 8) throw new IllegalArgumentException("Bucket schedule exceeds array limits");
        children = List.copyOf(sources);
        admitted = List.copyOf(initialStates);
        signatures = List.copyOf(family);
        batches = (int) total;
        examples = exampleTotal;
        this.shuffle = shuffle;
        this.seed = seed;
        identity = identity(identities, signatures);
        schedule = schedule(shuffle, seed, 0);
    }

    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the immutable ordered transient ABI declarations
     */
    @Override public List<TensorDescriptor> inputDescriptors() { ensureOpen(); return signatures.getFirst(); }
    /**
     * Returns every admitted concrete input signature, with the fixed representative first.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return all immutable admitted concrete ABI signatures with the fixed representative first
     */
    @Override public List<List<TensorDescriptor>> inputSignatures() { ensureOpen(); return signatures; }
    /**
     * Returns the fixed declared batch count for one epoch, independent of the current cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared fixed batch count for one epoch
     */
    @Override public long batchesPerEpoch() { ensureOpen(); return batches; }
    /**
     * Returns the fixed declared consumed-example count per epoch after the configured tail policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared example count after the tail policy is applied
     */
    @Override public long examplesPerEpoch() { ensureOpen(); return examples; }

    /**
     * Returns the same unacknowledged batch on repeated calls, or null at the declared epoch end; it never commits source progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the unacknowledged current batch, or null at exact epoch exhaustion
     * @throws java.io.IOException if the current batch cannot be read, decoded or validated
     */
    @Override public TrainingBatch peek() throws IOException {
        ensureOpen();
        if (position == batches) {
            for (var child : children) {
                if (child.peek() != null) throw new IOException("Bucket exceeds its declared epoch geometry");
            }
            return null;
        }
        if (current == null) {
            current = children.get(schedule[position]).peek();
            if (current == null) throw new IllegalStateException("Bucket exhausted before its declared geometry");
        }
        return current;
    }

    /**
     * The selected child is already peeked: no scheduling, waiting, decoding or allocation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void advance() {
        ensureOpen();
        if (current == null) throw new IllegalStateException("No bucket batch to acknowledge");
        children.get(schedule[position]).advance();
        position++;
        current = null;
    }

    /**
     * Starts the next epoch only after exhaustion, resetting epoch-local position with deterministic sampler progression.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void nextEpoch() {
        ensureOpen();
        if (position != batches) throw new IllegalStateException("Global epoch is not exhausted");
        long nextEpoch = Math.incrementExact(epoch);
        int[] next = schedule(shuffle, seed, nextEpoch);
        var before = childStates();
        int attempted = -1;
        try {
            for (int i = 0; i < children.size(); i++) { attempted = i; children.get(i).nextEpoch(); }
        } catch (RuntimeException | Error failure) {
            rollback(before, attempted, failure);
            throw failure;
        }
        epoch = nextEpoch;
        position = 0;
        schedule = next;
        current = null;
    }

    /**
     * Returns detached coherent progress/statistics or explicitly downloaded state as declared; device-state snapshots are cold transfers.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the provider/version, identity, consumed epoch/position and defensive-copy opaque cursor payload
     */
    @Override public BatchSourceState snapshot() {
        ensureOpen();
        try {
            var bytes = new ByteArrayOutputStream();
            var output = new DataOutputStream(bytes);
            output.writeInt(1);
            output.writeLong(seed);
            output.writeBoolean(shuffle);
            output.writeInt(children.size());
            for (var state : childStates()) writeState(output, state);
            output.flush();
            return new BatchSourceState(KIND, identity, epoch, position, bytes.toByteArray());
        } catch (IOException impossible) { throw new UncheckedIOException(impossible); }
    }

    /**
     * Preflights the complete opaque provider state without mutation; custom resumable composite children must implement this meaningfully.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void validateRestore(BatchSourceState state) { candidate(state); }

    /**
     * Validates and restores a complete exact-schema replacement or matching source/profile recipe; no implicit retuning occurs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    @Override public void restore(BatchSourceState state) {
        Candidate candidate = candidate(state);
        var before = childStates();
        int attempted = -1;
        try {
            for (int i = 0; i < children.size(); i++) {
                attempted = i;
                children.get(i).restore(candidate.states().get(i));
                if (!children.get(i).snapshot().equals(candidate.states().get(i))) throw new IllegalStateException("Child did not restore all state");
            }
        } catch (RuntimeException | Error failure) {
            rollback(before, attempted, failure);
            throw failure;
        }
        seed = candidate.seed();
        shuffle = candidate.shuffle();
        epoch = state.epoch();
        position = Math.toIntExact(state.position());
        schedule = candidate.schedule();
        current = null;
    }

    private Candidate candidate(BatchSourceState state) {
        ensureOpen();
        if (!KIND.equals(state.kind()) || !identity.equals(state.identity()) || state.position() > batches) {
            throw new IllegalArgumentException("Bucket identity or cursor differs");
        }
        try {
            var input = new DataInputStream(new ByteArrayInputStream(state.payload()));
            if (input.readInt() != 1) throw new IllegalArgumentException("Unsupported bucket state version");
            long savedSeed = input.readLong();
            int flag = input.readUnsignedByte();
            if (flag > 1 || input.readInt() != children.size()) throw new IllegalArgumentException("Invalid bucket state header");
            int[] restoredSchedule = schedule(flag == 1, savedSeed, state.epoch());
            long[] prefix = new long[children.size()];
            for (int i = 0; i < state.position(); i++) prefix[restoredSchedule[i]]++;
            var states = new ArrayList<BatchSourceState>(children.size());
            for (int i = 0; i < children.size(); i++) {
                var child = readState(input);
                if (child.epoch() != state.epoch() || child.position() != prefix[i]) throw new IllegalArgumentException("Bucket child cursor differs from acknowledged prefix");
                children.get(i).validateRestore(child);
                states.add(child);
            }
            if (input.available() != 0) throw new IllegalArgumentException("Trailing bucket state bytes");
            return new Candidate(savedSeed, flag == 1, restoredSchedule, List.copyOf(states));
        } catch (IOException failure) { throw new IllegalArgumentException("Invalid bucket state", failure); }
    }

    private void rollback(List<BatchSourceState> before, int attempted, Throwable primary) {
        for (int i = attempted; i >= 0; i--) {
            try {
                children.get(i).restore(before.get(i));
                if (!children.get(i).snapshot().equals(before.get(i))) {
                    throw new IllegalStateException("Child rollback did not restore all state");
                }
            }
            catch (RuntimeException | Error failure) { poisoned = true; if (failure != primary) primary.addSuppressed(failure); }
        }
    }

    private List<BatchSourceState> childStates() {
        var result = new ArrayList<BatchSourceState>(children.size());
        long[] prefix = new long[children.size()];
        for (int i = 0; i < position; i++) prefix[schedule[i]]++;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var state = child.snapshot();
            var original = admitted.get(i);
            if (!original.kind().equals(state.kind()) || !original.identity().equals(state.identity())
                    || child.batchesPerEpoch() != counts[i] || child.examplesPerEpoch() != exampleCounts[i]
                    || state.epoch() != epoch || state.position() != prefix[i]) {
                throw new IllegalStateException("Owned bucket cursor or geometry changed outside the composite");
            }
            result.add(state);
        }
        return result;
    }

    private int[] schedule(boolean shuffled, long selectedSeed, long selectedEpoch) {
        int[] result = new int[batches];
        int position = 0;
        for (int child = 0; child < counts.length; child++) for (long n = 0; n < counts[child]; n++) result[position++] = child;
        if (!shuffled) return result;
        int[] permutation = Shuffles.permutation(batches, selectedSeed, selectedEpoch);
        for (int i = 0; i < batches; i++) permutation[i] = result[permutation[i]];
        return permutation;
    }

    /**
     * Closes every owned child idempotently and discards the cached batch; no native runtime is owned by this source.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @throws java.io.IOException if the documented bounded input/output operation fails
     */
    @Override public void close() throws IOException {
        if (closed) return;
        closed = true;
        Throwable failure = null;
        for (var child : children) {
            try { child.close(); }
            catch (IOException | RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup; else if (cleanup != failure) failure.addSuppressed(cleanup);
            }
        }
        current = null;
        if (failure instanceof IOException io) throw io;
        if (failure instanceof RuntimeException runtime) throw runtime;
        if (failure instanceof Error error) throw error;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Bucket source is closed");
        if (poisoned) throw new IllegalStateException("Bucket source restore rollback failed; close and reopen it");
    }

    private record Candidate(long seed, boolean shuffle, int[] schedule, List<BatchSourceState> states) {}

    private static void writeState(DataOutputStream output, BatchSourceState state) throws IOException {
        output.writeUTF(state.kind()); output.writeUTF(state.identity());
        output.writeLong(state.epoch()); output.writeLong(state.position());
        byte[] payload = state.payload(); output.writeInt(payload.length); output.write(payload);
    }

    private static BatchSourceState readState(DataInputStream input) throws IOException {
        String kind = input.readUTF(), identity = input.readUTF();
        long epoch = input.readLong(), position = input.readLong();
        int size = input.readInt();
        if (size < 0 || size > input.available()) throw new IOException("Invalid child payload size");
        return new BatchSourceState(kind, identity, epoch, position, input.readNBytes(size));
    }

    private static String identity(List<String> identities, List<List<TensorDescriptor>> signatures) {
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            for (String part : identities) {
                byte[] bytes = part.getBytes(StandardCharsets.UTF_8);
                digest.update(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array()); digest.update(bytes);
            }
            digest.update(signatures.toString().getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
}
