package io.github.pho001.synaptik.execution.run;

import java.util.OptionalDouble;

/**
 * Weighted epoch loss; absent or nonfinite observations remain gaps in the chart.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param epoch nonnegative zero-based epoch identifier
 * @param training optional finite weighted training metric named loss for this zero-based epoch
 * @param validation optional finite weighted validation metric named loss for this zero-based epoch
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record LossPoint(long epoch, OptionalDouble training, OptionalDouble validation) {
    /**
     * Validates and snapshots the immutable LossPoint components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epoch nonnegative zero-based epoch identifier
     * @param training optional finite weighted training metric named loss for this zero-based epoch
     * @param validation optional finite weighted validation metric named loss for this zero-based epoch
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public LossPoint {
        if (epoch < 0) throw new IllegalArgumentException("negative loss epoch");
        java.util.Objects.requireNonNull(training);
        java.util.Objects.requireNonNull(validation);
        if (training.isPresent() && !Double.isFinite(training.getAsDouble())
                || validation.isPresent() && !Double.isFinite(validation.getAsDouble()))
            throw new IllegalArgumentException("nonfinite chart loss");
    }
    /**
     * Finds the finite weighted metric named exactly loss, returning absence rather than guessing another publication.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param metrics ordered named total/count accumulators and number of observed batches for this validation progress
     * @return finite weighted total/count mean of the metric named loss, or empty for absent, empty or nonfinite observations
     */
    public static OptionalDouble loss(MetricProgress metrics) {
        return metrics.totals().stream().filter(value -> value.name().equals("loss"))
                .map(MetricTotal::value).filter(OptionalDouble::isPresent)
                .filter(value -> Double.isFinite(value.getAsDouble())).findFirst().orElseGet(OptionalDouble::empty);
    }
    /**
     * Extracts finite optional weighted metrics named exactly loss from a completed epoch; raw batch means are not substituted.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param value completed epoch containing ordered weighted training/validation metrics; its raw batch mean is not used
     * @return finite optional training/validation weighted loss observations for this completed epoch
     */
    public static LossPoint from(EpochMetrics value) {
        return new LossPoint(value.epoch(), loss(value.training()),
                value.validation().map(LossPoint::loss).orElseGet(OptionalDouble::empty));
    }
}
