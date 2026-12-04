package io.github.pho001.synaptik.execution.run;

import java.util.Objects;

/**
 * Detached reduction history; no learning-rate mutation or checkpoint I/O occurs here.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
 * @param history independent completed-validation best value, last observed epoch and bad-epoch count for this plateau controller
 * @param reductions nonnegative number of actual base-rate reductions already made
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record PlateauState(MonitorState history, long reductions) {
    /**
     * Validates and snapshots the immutable PlateauState components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param history independent completed-validation best value, last observed epoch and bad-epoch count for this plateau controller
     * @param reductions nonnegative number of actual base-rate reductions already made
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public PlateauState {
        Objects.requireNonNull(history, "history");
        if (reductions < 0 || (reductions > 0 && reductions - 1 > history.lastEvaluatedEpoch())) {
            throw new IllegalArgumentException("invalid plateau reduction count");
        }
    }

    /**
     * Creates empty controller history with no best observation and last evaluated epoch -1.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @return empty detached history with last evaluated epoch -1 and no best observation
     */
    public static PlateauState initial() { return new PlateauState(MonitorState.initial(), 0); }

    /**
     * Returns a new ordered completed-validation history or plateau decision without changing device state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param epoch nonnegative zero-based epoch identifier
     * @param metric completed matching total/count observation; empty/nonfinite values cannot establish a finite best
     * @param policy matching named completed-validation reduction policy, independent of early stopping and native factor indexing
     * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
     * @return updated ordered controller history and proposed base learning rate
     */
    public Decision observe(long epoch, MetricTotal metric, ReduceLROnPlateau policy, double baseRate) {
        Objects.requireNonNull(policy, "policy");
        requireRate(baseRate);
        var next = history.observe(epoch, metric, policy.metric(), policy.direction(), policy.minDelta());
        long count = reductions;
        double rate = baseRate;
        if (metric.count() != 0 && next.badEpochs() >= policy.patience()) {
            rate = Math.min(baseRate, Math.max(policy.minRate(), baseRate * policy.factor()));
            if (rate < baseRate) count = Math.addExact(count, 1);
            next = new MonitorState(next.lastEvaluatedEpoch(), next.bestValue(), next.bestEpoch(), 0);
        }
        return new Decision(new PlateauState(next, count), rate);
    }

    private static void requireRate(double rate) {
        if (!Double.isFinite(rate) || rate < 0) throw new IllegalArgumentException("base rate must be finite and nonnegative");
    }

    /**
     * Pure plateau observation result containing updated history and the proposed runtime base rate.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param state updated detached independent plateau history after the completed epoch observation
     * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
     */
    public record Decision(PlateauState state, double baseRate) {
        /**
         * Validates and snapshots the immutable Decision components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
         * @param state updated detached independent plateau history after the completed epoch observation
         * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
         */
        public Decision {
            Objects.requireNonNull(state, "state");
            requireRate(baseRate);
        }
    }
}
