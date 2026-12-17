package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.util.List;

/**
 * Owner-thread-only source with non-consuming peek and explicit batch acknowledgement.
 *
 * <p>Repeated peek returns the current unacknowledged batch; advance alone consumes it. Snapshot/restore describe the authoritative consumed position, not prefetched CPU work. Complete nonmutating restore preflight is required for children used by resumable composites. A source owns only resources documented by its provider, never an implicit native runtime.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public interface BatchSource extends AutoCloseable {
    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the immutable ordered transient ABI declarations
     */
    List<TensorDescriptor> inputDescriptors();
    /**
     * Every admitted concrete signature; the representative above never changes with the cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return all immutable admitted concrete ABI signatures with the fixed representative first
     */
    default List<List<TensorDescriptor>> inputSignatures() { return List.of(inputDescriptors()); }
    /**
     * Checks that exact restore can be prepared without changing the source.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    default void validateRestore(BatchSourceState state) { prepareRestore(state); }

    /**
     * Prepares a complete restore without changing the cursor, queue, or cached peek.
     * The owner must not use the source between preparation and commit. Preparation may
     * fail; the returned single-use commit must install the exact state without throwing.
     * @param state complete provider-owned cursor to admit without changing the source
     * @return single-use, nonthrowing commit, or throws if this provider cannot prepare a restore
     */
    default Runnable prepareRestore(BatchSourceState state) {
        throw new UnsupportedOperationException("Source does not support transactional restore");
    }
    /**
     * Returns the fixed declared batch count for one epoch, independent of the current cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared fixed batch count for one epoch
     */
    long batchesPerEpoch();
    /**
     * Returns the fixed declared consumed-example count per epoch after the configured tail policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the declared example count after the tail policy is applied
     */
    long examplesPerEpoch();
    /**
     * Returns null exactly at the current epoch boundary, without changing the cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the unacknowledged current batch, or null at exact epoch exhaustion
     * @throws IOException if preparing or reading the current batch fails
     */
    TrainingBatch peek() throws IOException;
    /**
     * Acknowledges the current peek; valid acknowledgment performs no I/O and cannot fail.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    void advance();
    /**
     * Admits the next epoch only at EOF; failure leaves the current boundary intact.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    void nextEpoch();
    /**
     * Captures the authoritative consumed cursor and provider payload, excluding prefetched but unacknowledged work.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @return the provider/version, identity, consumed epoch/position and defensive-copy opaque cursor payload
     */
    BatchSourceState snapshot();
    /**
     * Validates everything before replacing the cursor and all sampler configuration.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param state complete provider/version, content identity, consumed epoch/position and opaque payload to validate or restore
     */
    default void restore(BatchSourceState state) { prepareRestore(state).run(); }
    /**
     * Releases this provider's owned file/CPU preparation resources. Dataset borrowing and
     * composite-child ownership remain provider-specific; no native runtime is implicitly closed.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     *
     * @throws IOException if an owned source resource cannot be closed
     */
    @Override void close() throws IOException;
}
