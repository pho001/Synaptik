package io.github.pho001.synaptik.execution.run;

import java.util.Objects;

/**
 * Validation-only reduction of the runtime base learning rate, independent of early stopping.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
 * @param metric exact nonblank name of the explicitly published validation total/count metric
 * @param direction whether strictly lower (MIN) or higher (MAX) metric values count as improvement
 * @param factor multiplicative schedule/reduction factor; the policy constructor validates its admissible range
 * @param patience positive completed-validation non-improvement count at which this policy acts
 * @param minDelta finite nonnegative absolute improvement threshold; equality at the threshold is not improvement
 * @param minRate finite nonnegative lower bound for plateau-controlled runtime base learning rate
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record ReduceLROnPlateau(String metric, MetricDirection direction, double factor,
                                long patience, double minDelta, double minRate) {
    /**
     * Validates and snapshots the immutable ReduceLROnPlateau components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @param direction whether strictly lower (MIN) or higher (MAX) metric values count as improvement
     * @param factor multiplicative schedule/reduction factor; the policy constructor validates its admissible range
     * @param patience positive completed-validation non-improvement count at which this policy acts
     * @param minDelta finite nonnegative absolute improvement threshold; equality at the threshold is not improvement
     * @param minRate finite nonnegative lower bound for plateau-controlled runtime base learning rate
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public ReduceLROnPlateau {
        if (Objects.requireNonNull(metric, "metric").isBlank()) throw new IllegalArgumentException("blank plateau metric");
        Objects.requireNonNull(direction, "direction");
        if (!Double.isFinite(factor) || factor <= 0 || factor >= 1) throw new IllegalArgumentException("factor must be finite and between zero and one");
        if (patience <= 0) throw new IllegalArgumentException("patience must be positive");
        if (!Double.isFinite(minDelta) || minDelta < 0) throw new IllegalArgumentException("minDelta must be finite and nonnegative");
        if (!Double.isFinite(minRate) || minRate < 0) throw new IllegalArgumentException("minRate must be finite and nonnegative");
    }

    /**
     * Creates a control policy where strictly lower named validation values improve; fluent methods supply nondefault thresholds/actions.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @return a new policy treating strictly lower named values as improvement
     */
    public static ReduceLROnPlateau minimize(String metric) {
        return new ReduceLROnPlateau(metric, MetricDirection.MIN, 0.5, 2, 0, 0);
    }

    /**
     * Creates a control policy where strictly higher named validation values improve; fluent methods supply nondefault thresholds/actions.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @return a new policy treating strictly higher named values as improvement
     */
    public static ReduceLROnPlateau maximize(String metric) {
        return new ReduceLROnPlateau(metric, MetricDirection.MAX, 0.5, 2, 0, 0);
    }

    /**
     * Returns a new plateau policy with a finite reduction multiplier strictly between zero and one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value finite plateau reduction multiplier strictly between zero and one
     * @return a new plateau policy with only the reduction multiplier replaced
     */
    public ReduceLROnPlateau factor(double value) { return new ReduceLROnPlateau(metric, direction, value, patience, minDelta, minRate); }
    /**
     * Returns a new policy acting after a positive number of completed non-improving validation epochs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value positive completed-validation non-improvement count before this policy acts
     * @return a new policy with only the positive non-improvement patience replaced
     */
    public ReduceLROnPlateau patience(long value) { return new ReduceLROnPlateau(metric, direction, factor, value, minDelta, minRate); }
    /**
     * Returns a new policy using a finite nonnegative absolute improvement threshold.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value finite nonnegative absolute improvement threshold; equality does not qualify
     * @return a new policy with only the absolute improvement threshold replaced
     */
    public ReduceLROnPlateau minDelta(double value) { return new ReduceLROnPlateau(metric, direction, factor, patience, value, minRate); }
    /**
     * Returns a new plateau policy with a finite nonnegative runtime-base floor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value finite nonnegative lower bound for the runtime base learning rate
     * @return a new plateau policy with only the runtime-base floor replaced
     */
    public ReduceLROnPlateau minRate(double value) { return new ReduceLROnPlateau(metric, direction, factor, patience, minDelta, value); }
}
