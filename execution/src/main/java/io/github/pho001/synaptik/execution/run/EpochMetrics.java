package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;

/**
 * Latest completed epoch; the raw scalar batch mean remains a separate diagnostic.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param epoch nonnegative zero-based epoch identifier
 * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
 * @param validation optional completed-epoch inference-mode validation total/count accumulators
 * @param trainingBatchMean optional unweighted mean of published training batch objectives for the completed epoch
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record EpochMetrics(long epoch, MetricProgress training, Optional<MetricProgress> validation,
                           OptionalDouble trainingBatchMean) {
    /**
     * Validates and snapshots the immutable EpochMetrics components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epoch nonnegative zero-based epoch identifier
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional completed-epoch inference-mode validation total/count accumulators
     * @param trainingBatchMean optional unweighted mean of published training batch objectives for the completed epoch
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public EpochMetrics {
        if (epoch < 0) throw new IllegalArgumentException("negative epoch");
        Objects.requireNonNull(training, "training");
        Objects.requireNonNull(validation, "validation");
        Objects.requireNonNull(trainingBatchMean, "trainingBatchMean");
    }
}
