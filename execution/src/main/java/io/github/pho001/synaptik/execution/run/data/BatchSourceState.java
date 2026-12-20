package io.github.pho001.synaptik.execution.run.data;

import java.util.Arrays;
import java.util.Objects;

/**
 * Content-addressed cursor and complete, provider-versioned opaque sampler state.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param kind nonblank source provider/version key that selects how opaque cursor payloads are interpreted
 * @param identity stable nonblank content/batching identity; a changed source must not masquerade as the same continuation
 * @param epoch nonnegative zero-based epoch identifier
 * @param position nonnegative count of acknowledged batches within the current source epoch
 * @param payload opaque provider-specific cursor bytes, defensively copied rather than an open handle or prefetch queue
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record BatchSourceState(String kind, String identity, long epoch, long position, byte[] payload) {
    /**
     * Validates and snapshots the immutable BatchSourceState components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param kind nonblank source provider/version key that selects how opaque cursor payloads are interpreted
     * @param identity stable nonblank content/batching identity; a changed source must not masquerade as the same continuation
     * @param epoch nonnegative zero-based epoch identifier
     * @param position nonnegative count of acknowledged batches within the current source epoch
     * @param payload opaque provider-specific cursor bytes, defensively copied rather than an open handle or prefetch queue
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public BatchSourceState {
        if (Objects.requireNonNull(kind, "kind").isBlank()
                || Objects.requireNonNull(identity, "identity").isBlank()) {
            throw new IllegalArgumentException("source kind and identity must be nonblank");
        }
        if (epoch < 0 || position < 0) throw new IllegalArgumentException("negative source cursor");
        payload = payload.clone();
    }

    /**
     * Returns a defensive copy of opaque provider-specific cursor bytes.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a fresh copy of provider-specific cursor bytes
     */
    @Override public byte[] payload() { return payload.clone(); }

    /**
     * Compares immutable fields, including opaque cursor bytes by content rather than array identity.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param other object to compare using this immutable value type's equality contract
     * @return true when all immutable fields and opaque payload contents are equal
     */
    @Override public boolean equals(Object other) {
        return other instanceof BatchSourceState state && kind.equals(state.kind)
                && identity.equals(state.identity) && epoch == state.epoch && position == state.position
                && Arrays.equals(payload, state.payload);
    }

    /**
     * Computes a hash consistent with immutable value equality, including opaque cursor bytes by content.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a hash consistent with complete immutable value equality
     */
    @Override public int hashCode() {
        return 31 * Objects.hash(kind, identity, epoch, position) + Arrays.hashCode(payload);
    }
}
