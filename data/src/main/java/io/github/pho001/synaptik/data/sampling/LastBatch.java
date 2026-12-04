package io.github.pho001.synaptik.data.sampling;

/**
 * Explicit treatment of samples that cannot fill a fixed-size final batch.
 * No policy emits a short batch or invents padding/masks.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
 * @see BatchSampler
 */
public enum LastBatch {
    /** Reject a sample count that is not divisible by the batch size. */
    REQUIRE_FULL,
    /** Discard the remaining tail after ordering or shuffling all samples for the epoch. */
    DROP
}
