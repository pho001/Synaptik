package io.github.pho001.synaptik.execution.run;

/**
 * Direction of strict validation metric improvement; wire IDs are MIN=0 and MAX=1.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public enum MetricDirection {
    /**
     * Improvement requires best minus new observation to be strictly greater than the delta.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     */
    MIN,
    /**
     * Improvement requires new observation minus best to be strictly greater than the delta.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     */
    MAX;

    /**
     * Tests strict absolute improvement in the chosen direction; equality to minDelta does not improve.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param value newly observed scalar metric to compare against the previous best
     * @param best previous finite best metric against which strict absolute improvement is tested
     * @param minDelta finite nonnegative absolute improvement threshold; equality at the threshold is not improvement
     * @return true only when the absolute directed improvement is strictly greater than minDelta
     */
    public boolean improves(double value, double best, double minDelta) {
        return switch (this) {
            case MIN -> best - value > minDelta;
            case MAX -> value - best > minDelta;
        };
    }
}
