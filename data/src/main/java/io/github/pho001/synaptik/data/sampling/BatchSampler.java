package io.github.pho001.synaptik.data.sampling;

import java.util.Objects;

/**
 * A fixed-size, sample-level batch cursor. Ordered epochs need no permutation; shuffled epochs
 * retain one permutation of all samples, including any tail discarded by {@link LastBatch#DROP}.
 * Index lookup and advancing a valid current batch perform no allocation or IO.
 * This mutable cursor is not thread-safe.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
 * @see Shuffles
 */
public final class BatchSampler {
    private final int sampleCount;
    private final int batchSize;
    private final LastBatch lastBatch;
    private final long batchesPerEpoch;
    private final long examplesPerEpoch;
    private long seed;
    private boolean shuffled;
    private long epoch;
    private long position;
    private int[] permutation;

    /**
     * Creates a fixed plan at epoch/position zero.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param sampleCount positive immutable index-domain size, large enough for one full batch
     * @param batchSize positive examples per emitted batch
     * @param lastBatch REQUIRE_FULL rejects a remainder; DROP discards the ordered/shuffled tail
     * @param seed unrestricted signed-long shuffle seed, retained in snapshots
     * @param shuffled true allocates a full epoch permutation; false uses increasing sample order
     * @throws IllegalArgumentException if counts cannot produce the selected fixed-size plan
     */
    public BatchSampler(int sampleCount, int batchSize, LastBatch lastBatch, long seed, boolean shuffled) {
        int used = usedSamples(sampleCount, batchSize, lastBatch);
        this.sampleCount = sampleCount;
        this.batchSize = batchSize;
        this.lastBatch = lastBatch;
        this.batchesPerEpoch = used / batchSize;
        this.examplesPerEpoch = used;
        this.seed = seed;
        this.shuffled = shuffled;
        this.permutation = shuffled ? Shuffles.permutation(sampleCount, seed, 0) : null;
    }

    /**
     * Counts how many samples a nonempty domain contributes to one epoch of complete batches.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param sampleCount positive number of selected samples, including any tail
     * @param batchSize positive number of samples in a full batch
     * @param lastBatch whether to reject or discard a remainder
     * @return the number of used samples, excluding a dropped tail
     * @throws IllegalArgumentException if the domain cannot emit the requested complete batches
     */
    public static int usedSamples(int sampleCount, int batchSize, LastBatch lastBatch) {
        if (sampleCount <= 0) throw new IllegalArgumentException("Sample count must be positive");
        if (batchSize <= 0) throw new IllegalArgumentException("Batch size must be positive");
        int remainder = sampleCount % batchSize;
        if (Objects.requireNonNull(lastBatch, "lastBatch") == LastBatch.REQUIRE_FULL && remainder != 0) {
            throw new IllegalArgumentException("Sample count must be divisible by batch size");
        }
        int used = sampleCount - remainder;
        if (used == 0) throw new IllegalArgumentException("At least one full batch is required");
        return used;
    }

    /**
     * {@return immutable total sample domain, including a tail dropped by policy}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public int sampleCount() { return sampleCount; }
    /**
     * {@return fixed number of sample indices per batch}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public int batchSize() { return batchSize; }
    /**
     * {@return explicit treatment of incomplete tails}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public LastBatch lastBatch() { return lastBatch; }
    /**
     * {@return full batches per epoch, floor(sampleCount / batchSize)}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public long batchesPerEpoch() { return batchesPerEpoch; }
    /**
     * {@return batchSize times batchesPerEpoch, excluding a dropped tail}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public long examplesPerEpoch() { return examplesPerEpoch; }
    /**
     * {@return current nonnegative epoch number}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public long epoch() { return epoch; }
    /**
     * {@return next/current batch index; batchesPerEpoch denotes EOF}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public long position() { return position; }

    /**
     * Resolves an offset in the current batch without advancing.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param offset zero-based position strictly below batchSize
     * @return original dataset index
     * @throws IllegalStateException at epoch EOF
     * @throws IndexOutOfBoundsException if offset is outside this batch
     */
    public int sampleIndex(int offset) {
        ensureCurrent();
        return sampleIndex(position, offset);
    }

    /**
     * Read-only lookup in any batch of the current epoch, without changing the acknowledged
     * cursor. The caller must capture indices before handing work to another thread.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param batchPosition zero-based batch index strictly below batchesPerEpoch
     * @param offset zero-based position strictly below batchSize
     * @return original dataset sample index under the current epoch ordering
     * @throws IndexOutOfBoundsException if either coordinate is outside the fixed plan
     */
    public int sampleIndex(long batchPosition, int offset) {
        if (batchPosition < 0 || batchPosition >= batchesPerEpoch) {
            throw new IndexOutOfBoundsException("Batch position is outside the current epoch");
        }
        Objects.checkIndex(offset, batchSize);
        // The fixed plan bounds this product and sum below sampleCount, including in DROP mode.
        int index = (int) (batchPosition * batchSize + offset);
        return permutation == null ? index : permutation[index];
    }

    /**
     * Moves past current batch without I/O, collation or allocation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @throws IllegalStateException if already at EOF
     */
    public void advance() {
        ensureCurrent();
        position++;
    }

    /**
     * Starts the next epoch only at EOF, constructing ordering before changing the cursor.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @throws IllegalStateException if the current epoch is not exhausted
     * @throws ArithmeticException if incrementing epoch exceeds signed-long range
     */
    public void nextEpoch() {
        if (position != batchesPerEpoch) throw new IllegalStateException("Current epoch is not exhausted");
        long nextEpoch = Math.incrementExact(epoch);
        int[] nextPermutation = shuffled ? Shuffles.permutation(sampleCount, seed, nextEpoch) : null;
        epoch = nextEpoch;
        position = 0;
        permutation = nextPermutation;
    }

    /**
     * {@return complete mutable coordinates, without dataset identity or immutable fixed plan}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     */
    public State snapshot() { return new State(seed, shuffled, epoch, position); }

    /**
     * Restores all mutable sampler state, including seed and ordering, overriding opener defaults.
     * The state contains no dataset identity: its caller is responsible for matching the fixed plan.
     * Invalid state or a failed permutation allocation leaves all current state unchanged.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param state saved seed/order and nonnegative epoch/position, permitting EOF position
     * @throws IllegalArgumentException if epoch or position does not fit this sampler's plan
     */
    public void restore(State state) {
        Objects.requireNonNull(state, "state");
        if (state.epoch() < 0) throw new IllegalArgumentException("Epoch must be nonnegative");
        if (state.position() < 0 || state.position() > batchesPerEpoch) {
            throw new IllegalArgumentException("Position must be within the epoch, including EOF");
        }
        int[] restoredPermutation = state.shuffled()
                ? Shuffles.permutation(sampleCount, state.seed(), state.epoch()) : null;
        seed = state.seed();
        shuffled = state.shuffled();
        epoch = state.epoch();
        position = state.position();
        permutation = restoredPermutation;
    }

    private void ensureCurrent() {
        if (position == batchesPerEpoch) throw new IllegalStateException("Current epoch is exhausted");
    }

    /**
     * Mutable sampler coordinates as an immutable value; validated against a plan by restore.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
     * @param seed authoritative shuffle seed replacing opener defaults
     * @param shuffled whether ordering uses the frozen epoch permutation
     * @param epoch saved nonnegative epoch
     * @param position next batch index; batchesPerEpoch denotes EOF, not the last completed batch
     */
    public record State(long seed, boolean shuffled, long epoch, long position) {}
}
