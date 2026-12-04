package io.github.pho001.synaptik.execution.run.data;

/**
 * Resource ceilings checked before allocation on both write and open.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
 * @param maxFileBytes nonnegative ceiling on total encoded document bytes
 * @param maxBatches nonnegative ceiling on fixed batches described by a file
 * @param maxInputs nonnegative ceiling on transient input slots per batch
 * @param maxRank nonnegative maximum tensor rank accepted by the batch-file reader
 * @param maxValueBytes nonnegative maximum bytes in one dense host value
 * @param maxBatchBytes nonnegative maximum combined dense bytes in one batch
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record BatchFileLimits(long maxFileBytes, int maxBatches, int maxInputs, int maxRank,
                              long maxValueBytes, long maxBatchBytes) {
    /**
     * Validates and snapshots the immutable BatchFileLimits components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @param maxFileBytes nonnegative ceiling on total encoded document bytes
     * @param maxBatches nonnegative ceiling on fixed batches described by a file
     * @param maxInputs nonnegative ceiling on transient input slots per batch
     * @param maxRank nonnegative maximum tensor rank accepted by the batch-file reader
     * @param maxValueBytes nonnegative maximum bytes in one dense host value
     * @param maxBatchBytes nonnegative maximum combined dense bytes in one batch
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public BatchFileLimits {
        if (maxFileBytes < 0 || maxBatches < 0 || maxInputs < 0 || maxRank < 0
                || maxValueBytes < 0 || maxBatchBytes < 0) {
            throw new IllegalArgumentException("batch limits must be nonnegative");
        }
    }
    /**
     * 64 GiB file, 1M batches, 256 inputs, rank 64, 64 MiB/value, 256 MiB/batch.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="batchFiles"}
     * @return ceilings of 64 GiB/file, 1,000,000 batches, 256 inputs, rank 64, 64 MiB/value and 256 MiB/batch
     */
    public static BatchFileLimits defaults() {
        return new BatchFileLimits(64L << 30, 1_000_000, 256, 64, 64L << 20, 256L << 20);
    }
}
