package io.github.pho001.synaptik.execution.run;

import java.util.HashSet;
import java.util.List;

/**
 * Ordered bounded aggregate for the observed batches of one epoch.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param observedBatches nonnegative number of batches whose metric publications were materialized and committed
 * @param totals ordered uniquely named scalar total/count accumulators
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record MetricProgress(long observedBatches, List<MetricTotal> totals) {
    /**
     * Validates and snapshots the immutable MetricProgress components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param observedBatches nonnegative number of batches whose metric publications were materialized and committed
     * @param totals ordered uniquely named scalar total/count accumulators
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public MetricProgress {
        if (observedBatches < 0) throw new IllegalArgumentException("negative observed batches");
        totals = List.copyOf(totals);
        var seen = new HashSet<String>();
        for (var total : totals) {
            if (!seen.add(total.name())) throw new IllegalArgumentException("duplicate metric name");
        }
    }

    void requireNames(List<String> expected) {
        if (totals.size() != expected.size()) throw new IllegalArgumentException("Metric count differs from frozen program");
        for (int i = 0; i < totals.size(); i++) {
            if (!totals.get(i).name().equals(expected.get(i))) {
                throw new IllegalArgumentException("Expected metric " + expected.get(i) + " at index " + i);
            }
        }
    }

    /**
     * Creates immutable zero-observation total/count accumulators, optionally preserving an explicit ordered name set.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @return zero-observation immutable metric progress with ordered zero total/count pairs
     */
    public static MetricProgress empty() { return empty(List.of()); }

    /**
     * Creates immutable zero-observation total/count accumulators, optionally preserving an explicit ordered name set.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param names ordered unique names whose empty total/count accumulators should be created
     * @return zero-observation immutable metric progress with ordered zero total/count pairs
     */
    public static MetricProgress empty(List<String> names) {
        return new MetricProgress(0, names.stream().map(name -> new MetricTotal(name, 0.0, 0)).toList());
    }
}
