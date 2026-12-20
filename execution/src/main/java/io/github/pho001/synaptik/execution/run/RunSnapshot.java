package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.Optional;

/**
 * Immutable telemetry; epoch and position identify the next source batch, both zero-based.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param phase lifecycle status of the published run
 * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
 * @param epoch nonnegative zero-based epoch identifier
 * @param position nonnegative count of acknowledged batches within the current source epoch
 * @param batchesPerEpoch declared number of batches in one source epoch
 * @param examplesPerEpoch declared number of examples represented by one source epoch
 * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
 * @param failure optional detached bounded failure diagnostic, not a rollback guarantee
 * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunSnapshot(RunPhase phase, RunOptions options, long epoch, long position,
                          long batchesPerEpoch, long examplesPerEpoch, RunProgress progress,
                          Optional<String> failure, RunMetrics metrics) {
    /**
     * Validates and snapshots the immutable RunSnapshot components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param phase lifecycle status of the published run
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param epoch nonnegative zero-based epoch identifier
     * @param position nonnegative count of acknowledged batches within the current source epoch
     * @param batchesPerEpoch declared number of batches in one source epoch
     * @param examplesPerEpoch declared number of examples represented by one source epoch
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     * @param failure optional detached bounded failure diagnostic, not a rollback guarantee
     * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunSnapshot {
        Objects.requireNonNull(phase, "phase");
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(progress, "progress");
        Objects.requireNonNull(failure, "failure");
        Objects.requireNonNull(metrics, "metrics");
        if (epoch < 0 || batchesPerEpoch <= 0 || position < 0 || position > batchesPerEpoch
                || examplesPerEpoch < 0) {
            throw new IllegalArgumentException("Invalid run cursor or epoch size");
        }
        RunValidation.validateDecisions(options, metrics, epoch, position == batchesPerEpoch);
        if (phase == RunPhase.EARLY_STOPPED && (metrics.monitor().isEmpty()
                || metrics.monitor().orElseThrow().lastEvaluatedEpoch() != epoch
                || !metrics.monitor().orElseThrow().shouldStop(options.monitor().orElseThrow()))) {
            throw new IllegalArgumentException("early stop requires exhausted monitor patience");
        }
    }

    /**
     * Creates a detached progress view; the short overload supplies empty training-only metrics.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param phase lifecycle status of the published run
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param epoch nonnegative zero-based epoch identifier
     * @param position nonnegative count of acknowledged batches within the current source epoch
     * @param batchesPerEpoch declared number of batches in one source epoch
     * @param examplesPerEpoch declared number of examples represented by one source epoch
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     * @param failure optional detached bounded failure diagnostic, not a rollback guarantee
     */
    public RunSnapshot(RunPhase phase, RunOptions options, long epoch, long position,
                       long batchesPerEpoch, long examplesPerEpoch, RunProgress progress,
                       Optional<String> failure) {
        this(phase, options, epoch, position, batchesPerEpoch, examplesPerEpoch, progress, failure,
                RunMetrics.trainingOnly());
    }
}
