package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.OptionalDouble;
import java.util.OptionalLong;

/**
 * Bounded history of completed validation decisions, independent of live model weights.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
 * @param lastEvaluatedEpoch last completed observed epoch, or -1 before any observation
 * @param bestValue optional best finite observed validation metric, paired with bestEpoch
 * @param bestEpoch optional zero-based epoch of the best observation, paired with bestValue
 * @param badEpochs nonnegative number of completed observations since the last qualifying improvement
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record MonitorState(long lastEvaluatedEpoch, OptionalDouble bestValue,
                           OptionalLong bestEpoch, long badEpochs) {
    /**
     * Validates and snapshots the immutable MonitorState components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param lastEvaluatedEpoch last completed observed epoch, or -1 before any observation
     * @param bestValue optional best finite observed validation metric, paired with bestEpoch
     * @param bestEpoch optional zero-based epoch of the best observation, paired with bestValue
     * @param badEpochs nonnegative number of completed observations since the last qualifying improvement
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public MonitorState {
        Objects.requireNonNull(bestValue, "bestValue");
        Objects.requireNonNull(bestEpoch, "bestEpoch");
        if (lastEvaluatedEpoch < -1 || badEpochs < 0 || bestValue.isPresent() != bestEpoch.isPresent()) {
            throw new IllegalArgumentException("invalid monitor state");
        }
        if (bestValue.isPresent()) {
            long epoch = bestEpoch.getAsLong();
            if (!Double.isFinite(bestValue.getAsDouble()) || epoch < 0 || epoch > lastEvaluatedEpoch
                    || badEpochs > lastEvaluatedEpoch - epoch) {
                throw new IllegalArgumentException("invalid monitor best history");
            }
        } else if (lastEvaluatedEpoch == -1 ? badEpochs != 0 : badEpochs != 0 && badEpochs - 1 > lastEvaluatedEpoch) {
            throw new IllegalArgumentException("invalid monitor observation count");
        }
    }

    /**
     * Creates empty controller history with no best observation and last evaluated epoch -1.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @return empty detached history with last evaluated epoch -1 and no best observation
     */
    public static MonitorState initial() {
        return new MonitorState(-1, OptionalDouble.empty(), OptionalLong.empty(), 0);
    }

    /**
     * Returns a new ordered completed-validation history or plateau decision without changing device state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param epoch nonnegative zero-based epoch identifier
     * @param metric completed matching total/count observation; empty/nonfinite values cannot establish a finite best
     * @param policy matching named completed-validation strict-improvement policy, including optional patience and best-checkpoint destination
     * @return new consecutive-epoch monitor history, preserving patience for empty observations
     */
    public MonitorState observe(long epoch, MetricTotal metric, ValidationMonitor policy) {
        Objects.requireNonNull(policy, "policy");
        return observe(epoch, metric, policy.metric(), policy.direction(), policy.minDelta());
    }

    MonitorState observe(long epoch, MetricTotal metric, String name, MetricDirection direction, double minDelta) {
        Objects.requireNonNull(metric, "metric");
        if (epoch < 0 || epoch != Math.addExact(lastEvaluatedEpoch, 1)) {
            throw new IllegalArgumentException("monitor epochs must be consecutive");
        }
        if (!metric.name().equals(name)) throw new IllegalArgumentException("monitor metric differs from policy");
        var value = metric.value();
        if (value.isEmpty()) return new MonitorState(epoch, bestValue, bestEpoch, badEpochs);
        double scalar = value.getAsDouble();
        if (Double.isFinite(scalar) && (bestValue.isEmpty()
                || direction.improves(scalar, bestValue.getAsDouble(), minDelta))) {
            return new MonitorState(epoch, OptionalDouble.of(scalar), OptionalLong.of(epoch), 0);
        }
        return new MonitorState(epoch, bestValue, bestEpoch, Math.addExact(badEpochs, 1));
    }

    /**
     * Tests whether configured patience has been exhausted; no patience means observation only.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param policy matching named completed-validation strict-improvement policy, including optional patience and best-checkpoint destination
     * @return true when configured patience is present and the bad-epoch count reaches it
     */
    public boolean shouldStop(ValidationMonitor policy) {
        Objects.requireNonNull(policy, "policy");
        return policy.patience().isPresent() && badEpochs >= policy.patience().getAsLong();
    }
}
