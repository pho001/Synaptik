package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.OptionalDouble;

/**
 * Committed counts and observed scalar-batch losses; genuine nonfinite losses are preserved.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param completedBatches nonnegative total number of committed training batches
 * @param completedExamples nonnegative number of examples in acknowledged batches
 * @param activeNanos nonnegative accumulated active batch-work time, excluding paused waiting
 * @param lastLoss optional last materialized pre-update scalar objective; this need not describe the latest state after a later download failure
 * @param epochLossSum sum of materialized training batch objectives in the current epoch, not an example-weighted metric total
 * @param epochLossCount number of materialized batch objectives contributing to epochLossSum
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunProgress(long completedBatches, long completedExamples, long activeNanos,
                          OptionalDouble lastLoss, double epochLossSum, long epochLossCount) {
    /**
     * Validates and snapshots the immutable RunProgress components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param completedBatches nonnegative total number of committed training batches
     * @param completedExamples nonnegative number of examples in acknowledged batches
     * @param activeNanos nonnegative accumulated active batch-work time, excluding paused waiting
     * @param lastLoss optional last materialized pre-update scalar objective; this need not describe the latest state after a later download failure
     * @param epochLossSum sum of materialized training batch objectives in the current epoch, not an example-weighted metric total
     * @param epochLossCount number of materialized batch objectives contributing to epochLossSum
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunProgress {
        if (completedBatches < 0 || completedExamples < 0 || activeNanos < 0 || epochLossCount < 0) {
            throw new IllegalArgumentException("progress counters must be nonnegative");
        }
        Objects.requireNonNull(lastLoss, "lastLoss");
    }
}
