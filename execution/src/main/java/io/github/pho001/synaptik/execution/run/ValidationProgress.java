package io.github.pho001.synaptik.execution.run;

import java.util.Objects;

/**
 * Current or last validation epoch counters; cursor ownership remains with the source.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param position nonnegative count of acknowledged batches within the current source epoch
 * @param batchesPerEpoch declared number of batches in one source epoch
 * @param examplesPerEpoch declared number of examples represented by one source epoch
 * @param completedExamples nonnegative number of examples in acknowledged batches
 * @param activeNanos nonnegative accumulated active batch-work time, excluding paused waiting
 * @param metrics ordered named total/count accumulators and number of observed batches for this validation progress
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record ValidationProgress(long position, long batchesPerEpoch, long examplesPerEpoch,
                                 long completedExamples, long activeNanos, MetricProgress metrics) {
    /**
     * Validates and snapshots the immutable ValidationProgress components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param position nonnegative count of acknowledged batches within the current source epoch
     * @param batchesPerEpoch declared number of batches in one source epoch
     * @param examplesPerEpoch declared number of examples represented by one source epoch
     * @param completedExamples nonnegative number of examples in acknowledged batches
     * @param activeNanos nonnegative accumulated active batch-work time, excluding paused waiting
     * @param metrics ordered named total/count accumulators and number of observed batches for this validation progress
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public ValidationProgress {
        Objects.requireNonNull(metrics, "metrics");
        if (batchesPerEpoch <= 0 || position < 0 || position > batchesPerEpoch
                || examplesPerEpoch < 0 || completedExamples < 0 || completedExamples > examplesPerEpoch
                || activeNanos < 0 || metrics.observedBatches() != position) {
            throw new IllegalArgumentException("invalid validation progress");
        }
    }
}
