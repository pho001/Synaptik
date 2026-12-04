package io.github.pho001.synaptik.execution.run;

import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;

/**
 * Validation-only policy; best checkpoint saving never restores live weights.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
 * @param metric exact nonblank name of the explicitly published validation total/count metric
 * @param direction whether strictly lower (MIN) or higher (MAX) metric values count as improvement
 * @param minDelta finite nonnegative absolute improvement threshold; equality at the threshold is not improvement
 * @param patience positive completed-validation non-improvement count at which this policy acts
 * @param bestCheckpoint optional destination for a full best run checkpoint; it does not request automatic best-weight restoration
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record ValidationMonitor(String metric, MetricDirection direction, double minDelta,
                                OptionalLong patience, Optional<Path> bestCheckpoint) {
    /**
     * Validates and snapshots the immutable ValidationMonitor components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @param direction whether strictly lower (MIN) or higher (MAX) metric values count as improvement
     * @param minDelta finite nonnegative absolute improvement threshold; equality at the threshold is not improvement
     * @param patience positive completed-validation non-improvement count at which this policy acts
     * @param bestCheckpoint optional destination for a full best run checkpoint; it does not request automatic best-weight restoration
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public ValidationMonitor {
        if (Objects.requireNonNull(metric, "metric").isBlank()) throw new IllegalArgumentException("blank monitor metric");
        Objects.requireNonNull(direction, "direction");
        Objects.requireNonNull(patience, "patience");
        Objects.requireNonNull(bestCheckpoint, "bestCheckpoint");
        if (!Double.isFinite(minDelta) || minDelta < 0) throw new IllegalArgumentException("minDelta must be finite and nonnegative");
        if (patience.isPresent() && patience.getAsLong() <= 0) throw new IllegalArgumentException("patience must be positive");
        bestCheckpoint = bestCheckpoint.map(path -> {
            Path normalized = path.toAbsolutePath().normalize();
            if (normalized.getFileName() == null) throw new IllegalArgumentException("best checkpoint requires a filename");
            return normalized;
        });
    }

    /**
     * Creates a control policy where strictly lower named validation values improve; fluent methods supply nondefault thresholds/actions.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @return a new policy treating strictly lower named values as improvement
     */
    public static ValidationMonitor minimize(String metric) {
        return new ValidationMonitor(metric, MetricDirection.MIN, 0, OptionalLong.empty(), Optional.empty());
    }

    /**
     * Creates a control policy where strictly higher named validation values improve; fluent methods supply nondefault thresholds/actions.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param metric exact nonblank name of the explicitly published validation total/count metric
     * @return a new policy treating strictly higher named values as improvement
     */
    public static ValidationMonitor maximize(String metric) {
        return new ValidationMonitor(metric, MetricDirection.MAX, 0, OptionalLong.empty(), Optional.empty());
    }

    /**
     * Returns a new policy using a finite nonnegative absolute improvement threshold.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value finite nonnegative absolute improvement threshold; equality does not qualify
     * @return a new policy with only the absolute improvement threshold replaced
     */
    public ValidationMonitor minDelta(double value) {
        return new ValidationMonitor(metric, direction, value, patience, bestCheckpoint);
    }

    /**
     * Returns a new policy acting after a positive number of completed non-improving validation epochs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param value positive completed-validation non-improvement count before this policy acts
     * @return a new policy with only the positive non-improvement patience replaced
     */
    public ValidationMonitor patience(long value) {
        return new ValidationMonitor(metric, direction, minDelta, OptionalLong.of(value), bestCheckpoint);
    }

    /**
     * Returns a monitor that saves a full run checkpoint on strict improvement, without automatically restoring its weights.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="validationControllers"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a new monitor with the full best-checkpoint destination recorded
     */
    public ValidationMonitor saveBest(Path path) {
        return new ValidationMonitor(metric, direction, minDelta, patience, Optional.of(path));
    }
}
