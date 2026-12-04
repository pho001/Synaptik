package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.util.Objects;
import java.util.Optional;

/**
 * Detached mathematical stage, current/latest metric aggregates and bounded epoch loss history.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param stage whether the current epoch is executing training or read-only validation
 * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
 * @param validation optional current read-only validation cursor, geometry, timing and metric observations
 * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
 * @param monitor optional detached best/early-stop observation history matching the saved policy
 * @param learningRate optional observed accepted-update count, runtime F64 base and next-update factor
 * @param plateau optional detached independent plateau history and reduction count matching the saved base rate
 * @param accumulation optional accepted-update and pending-gradient counts matching the persisted device state
 * @param lossHistory strictly ordered finite optional loss points, bounded by RunMetrics.MAX_LOSS_HISTORY
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunMetrics(RunStage stage, MetricProgress training,
                         Optional<ValidationProgress> validation, Optional<EpochMetrics> lastEpoch,
                         Optional<MonitorState> monitor, Optional<LearningRateState> learningRate,
                         Optional<PlateauState> plateau, Optional<AccumulationState> accumulation,
                         java.util.List<LossPoint> lossHistory) {
    /** Maximum retained ordered loss points; older completed-epoch points are removed when the history is full. */
    public static final int MAX_LOSS_HISTORY = 4096;
    /**
     * Validates and snapshots the immutable RunMetrics components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param stage whether the current epoch is executing training or read-only validation
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional current read-only validation cursor, geometry, timing and metric observations
     * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
     * @param monitor optional detached best/early-stop observation history matching the saved policy
     * @param learningRate optional observed accepted-update count, runtime F64 base and next-update factor
     * @param plateau optional detached independent plateau history and reduction count matching the saved base rate
     * @param accumulation optional accepted-update and pending-gradient counts matching the persisted device state
     * @param lossHistory strictly ordered finite optional loss points, bounded by RunMetrics.MAX_LOSS_HISTORY
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunMetrics {
        lossHistory = java.util.List.copyOf(lossHistory);
        if (lossHistory.size() > MAX_LOSS_HISTORY) throw new IllegalArgumentException("loss history too large");
        long previous = -1;
        for (var point : lossHistory) {
            if (point.epoch() <= previous) throw new IllegalArgumentException("loss epochs must increase");
            previous = point.epoch();
        }
        Objects.requireNonNull(stage, "stage");
        Objects.requireNonNull(training, "training");
        Objects.requireNonNull(validation, "validation");
        Objects.requireNonNull(lastEpoch, "lastEpoch");
        Objects.requireNonNull(monitor, "monitor");
        Objects.requireNonNull(learningRate, "learningRate");
        Objects.requireNonNull(plateau, "plateau");
        Objects.requireNonNull(accumulation, "accumulation");
        if (learningRate.isPresent() && accumulation.isPresent()
                && learningRate.orElseThrow().updates() != accumulation.orElseThrow().optimizerUpdates()) {
            throw new IllegalArgumentException("learning rate and accumulation optimizer counters differ");
        }
        if (plateau.isPresent() && (validation.isEmpty() || learningRate.isEmpty())) {
            throw new IllegalArgumentException("plateau requires validation and learning rate progress");
        }
        if (monitor.isPresent() && validation.isEmpty()) {
            throw new IllegalArgumentException("monitor requires validation progress");
        }
        if (stage == RunStage.VALIDATION && validation.isEmpty()) {
            throw new IllegalArgumentException("validation stage requires progress");
        }
    }

    /**
     * Creates detached metrics; omitted optional controllers/accumulation/history are absent or empty.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param stage whether the current epoch is executing training or read-only validation
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional current read-only validation cursor, geometry, timing and metric observations
     * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
     * @param monitor optional detached best/early-stop observation history matching the saved policy
     * @param learningRate optional observed accepted-update count, runtime F64 base and next-update factor
     * @param plateau optional detached independent plateau history and reduction count matching the saved base rate
     * @param accumulation optional accepted-update and pending-gradient counts matching the persisted device state
     */
    public RunMetrics(RunStage stage, MetricProgress training,
                      Optional<ValidationProgress> validation, Optional<EpochMetrics> lastEpoch,
                      Optional<MonitorState> monitor, Optional<LearningRateState> learningRate,
                      Optional<PlateauState> plateau, Optional<AccumulationState> accumulation) {
        this(stage, training, validation, lastEpoch, monitor, learningRate, plateau, accumulation,
                lastEpoch.map(value -> java.util.List.of(LossPoint.from(value))).orElseGet(java.util.List::of));
    }

    /**
     * Returns detached metrics with a replaced bounded ordered loss history and all current accumulators unchanged.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param history at most MAX_LOSS_HISTORY finite optional weighted-loss points in strictly increasing epoch order
     * @return new immutable metrics with only the bounded ordered loss-history list replaced
     */
    public RunMetrics withLossHistory(java.util.List<LossPoint> history) {
        return new RunMetrics(stage, training, validation, lastEpoch, monitor, learningRate, plateau, accumulation, history);
    }

    /**
     * Creates detached metrics; omitted optional controllers/accumulation/history are absent or empty.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param stage whether the current epoch is executing training or read-only validation
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional current read-only validation cursor, geometry, timing and metric observations
     * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
     * @param monitor optional detached best/early-stop observation history matching the saved policy
     * @param learningRate optional observed accepted-update count, runtime F64 base and next-update factor
     * @param plateau optional detached independent plateau history and reduction count matching the saved base rate
     */
    public RunMetrics(RunStage stage, MetricProgress training,
                      Optional<ValidationProgress> validation, Optional<EpochMetrics> lastEpoch,
                      Optional<MonitorState> monitor, Optional<LearningRateState> learningRate,
                      Optional<PlateauState> plateau) {
        this(stage, training, validation, lastEpoch, monitor, learningRate, plateau, Optional.empty());
    }

    /**
     * Creates detached metrics; omitted optional controllers/accumulation/history are absent or empty.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param stage whether the current epoch is executing training or read-only validation
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional current read-only validation cursor, geometry, timing and metric observations
     * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
     * @param monitor optional detached best/early-stop observation history matching the saved policy
     */
    public RunMetrics(RunStage stage, MetricProgress training,
                      Optional<ValidationProgress> validation, Optional<EpochMetrics> lastEpoch,
                      Optional<MonitorState> monitor) {
        this(stage, training, validation, lastEpoch, monitor, Optional.empty(), Optional.empty());
    }

    /**
     * Creates detached metrics; omitted optional controllers/accumulation/history are absent or empty.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param stage whether the current epoch is executing training or read-only validation
     * @param training detached current or completed training total/count accumulators, as identified by the enclosing record
     * @param validation optional current read-only validation cursor, geometry, timing and metric observations
     * @param lastEpoch optional completed-epoch metric summary, separate from current partial-epoch accumulators
     */
    public RunMetrics(RunStage stage, MetricProgress training,
                      Optional<ValidationProgress> validation, Optional<EpochMetrics> lastEpoch) {
        this(stage, training, validation, lastEpoch, Optional.empty());
    }

    /**
     * Creates empty detached training-stage metrics with no validation/controllers/history.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @return empty training-stage progress with no validation or controller history
     */
    public static RunMetrics trainingOnly() {
        return new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty());
    }
}
