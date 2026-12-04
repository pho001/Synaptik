package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Owns captured immutable samples and a sample-level sampler, never a runtime or dataset handle.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class MemoryBatchSource implements BatchSource {
    private static final String KIND = "synaptik.memory-samples.v1.splitmix64.v1";
    private static final int SAMPLER_VERSION = 1;
    private final List<TensorDescriptor> descriptors;
    private final String identity;
    private final HostValue[] scratch;
    private final List<HostValue> column;
    private List<List<HostValue>> samples;
    private BatchSampler sampler;
    private TrainingBatch current;
    private boolean closed;

    MemoryBatchSource(List<List<HostValue>> samples, List<TensorDescriptor> descriptors,
                      String identity, BatchSampler sampler) {
        this.samples = samples;
        this.descriptors = descriptors;
        this.identity = identity;
        this.sampler = sampler;
        scratch = new HostValue[descriptors.isEmpty() ? 0 : sampler.batchSize()];
        column = Arrays.asList(scratch);
    }

    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the immutable ordered transient ABI declarations
     */
    @Override public List<TensorDescriptor> inputDescriptors() { ensureOpen(); return descriptors; }
    /**
     * Returns the fixed declared batch count for one epoch, independent of the current cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared fixed batch count for one epoch
     */
    @Override public long batchesPerEpoch() { ensureOpen(); return sampler.batchesPerEpoch(); }
    /**
     * Returns the fixed declared consumed-example count per epoch after the configured tail policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared example count after the tail policy is applied
     */
    @Override public long examplesPerEpoch() { ensureOpen(); return sampler.examplesPerEpoch(); }

    /**
     * Returns the same unacknowledged batch on repeated calls, or null at the declared epoch end; it never commits source progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the unacknowledged current batch, or null at exact epoch exhaustion
     */
    @Override public TrainingBatch peek() {
        ensureOpen();
        if (sampler.position() == sampler.batchesPerEpoch()) return null;
        if (current != null) return current;
        var values = new ArrayList<HostValue>(descriptors.size());
        for (int slot = 0; slot < descriptors.size(); slot++) {
            for (int offset = 0; offset < scratch.length; offset++) {
                scratch[offset] = samples.get(sampler.sampleIndex(offset)).get(slot);
            }
            values.add(HostValue.stack(descriptors.get(slot), column));
        }
        current = new TrainingBatch(values, sampler.batchSize());
        return current;
    }

    /**
     * Acknowledges the successfully peeked current batch exactly once; source progress is separate from prefetch preparation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void advance() {
        ensureOpen();
        if (current == null) throw new IllegalStateException("advance requires a successful current peek");
        sampler.advance();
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
        sampler.nextEpoch();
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
        var state = sampler.snapshot();
        byte[] payload = ByteBuffer.allocate(13).putInt(SAMPLER_VERSION).putLong(state.seed())
                .put((byte) (state.shuffled() ? 1 : 0)).array();
        return new BatchSourceState(KIND, identity, state.epoch(), state.position(), payload);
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
        sampler = candidate(state);
        current = null;
    }

    private BatchSampler candidate(BatchSourceState state) {
        ensureOpen();
        Objects.requireNonNull(state, "state");
        if (!KIND.equals(state.kind()) || !identity.equals(state.identity())) {
            throw new IllegalArgumentException("Source provider, sample content or batching plan differs");
        }
        byte[] payload = state.payload();
        if (payload.length != 13) throw new IllegalArgumentException("Invalid sampler state size");
        var input = ByteBuffer.wrap(payload);
        if (input.getInt() != SAMPLER_VERSION) throw new IllegalArgumentException("Unsupported sampler version");
        long seed = input.getLong();
        int shuffled = input.get() & 0xff;
        if (shuffled > 1) throw new IllegalArgumentException("Noncanonical shuffle flag");
        var candidate = new BatchSampler(sampler.sampleCount(), sampler.batchSize(), sampler.lastBatch(), 0, false);
        candidate.restore(new BatchSampler.State(seed, shuffled == 1, state.epoch(), state.position()));
        return candidate;
    }

    /**
     * Marks this captured source closed and releases its current batch reference idempotently; the original dataset is neither retained nor closed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    @Override public void close() {
        if (closed) return;
        closed = true;
        samples = List.of();
        sampler = null;
        current = null;
        Arrays.fill(scratch, null);
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Batch source is closed");
    }
}
