package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.OptionalDouble;

/**
 * Explicit numerator and exact contributing-element count, never a batch-mean average.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param name exact nonblank unique publication name used to match this weighted metric to policy and ABI order
 * @param total floating numerator for the weighted mean, zero when count is zero
 * @param count nonnegative denominator/weight count; zero requires a zero numerator
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record MetricTotal(String name, double total, long count) {
    /**
     * Validates and snapshots the immutable MetricTotal components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param name exact nonblank unique publication name used to match this weighted metric to policy and ABI order
     * @param total floating numerator for the weighted mean, zero when count is zero
     * @param count nonnegative denominator/weight count; zero requires a zero numerator
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public MetricTotal {
        if (Objects.requireNonNull(name, "name").isBlank()) throw new IllegalArgumentException("blank metric name");
        if (count < 0) throw new IllegalArgumentException("negative metric count");
        if (count == 0 && total != 0.0) throw new IllegalArgumentException("empty metric must have zero total");
    }

    /**
     * Returns total/count when count is nonzero, otherwise an empty observation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @return the weighted mean, or empty when the denominator is zero
     */
    public OptionalDouble value() {
        return count == 0 ? OptionalDouble.empty() : OptionalDouble.of(total / count);
    }
}
