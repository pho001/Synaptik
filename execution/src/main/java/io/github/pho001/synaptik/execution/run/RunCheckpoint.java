package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.util.Objects;
import java.util.List;
import java.util.Optional;

/**
 * Complete detached training model, cursor and progress from one coherent batch boundary.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param model detached frozen inference/training program and complete matching named values
 * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
 * @param source authoritative acknowledged training cursor and provider payload matching the frozen data/batching identity
 * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
 * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
 * @param validationSource optional independent validation cursor needed to resume a run in either numerical stage
 * @param configuration immutable string reopen/provenance properties retained with full run saves, not serialized Java callbacks
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                            RunProgress progress, RunMetrics metrics,
                            Optional<BatchSourceState> validationSource, java.util.Map<String, String> configuration) {
    /**
     * Validates and snapshots the immutable RunCheckpoint components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param model detached frozen inference/training program and complete matching named values
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param source authoritative acknowledged training cursor and provider payload matching the frozen data/batching identity
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
     * @param validationSource optional independent validation cursor needed to resume a run in either numerical stage
     * @param configuration immutable string reopen/provenance properties retained with full run saves, not serialized Java callbacks
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunCheckpoint {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(progress, "progress");
        Objects.requireNonNull(metrics, "metrics");
        Objects.requireNonNull(validationSource, "validationSource");
        if (!metrics.lossHistory().isEmpty() && (metrics.lastEpoch().isEmpty()
                || metrics.lossHistory().getLast().epoch() > metrics.lastEpoch().orElseThrow().epoch()))
            throw new IllegalArgumentException("loss history exceeds last completed epoch");
        configuration = java.util.Map.copyOf(configuration);
        if (configuration.size() > 4096 || configuration.keySet().stream().anyMatch(String::isBlank))
            throw new IllegalArgumentException("Invalid run configuration keys/count");
        if (model.program().training().isEmpty()) {
            throw new IllegalArgumentException("run checkpoint requires a training program");
        }
        var training = model.program().training().orElseThrow();
        if (training.learningRate().isPresent() != metrics.learningRate().isPresent()) {
            throw new IllegalArgumentException("learning rate progress differs from frozen program");
        }
        metrics.learningRate().ifPresent(value -> {
            if (!value.equals(LearningRateState.from(model.state(), training.optimizer()))) {
                throw new IllegalArgumentException("learning rate progress differs from raw model state");
            }
        });
        if (training.accumulationClear().isPresent() != metrics.accumulation().isPresent()) {
            throw new IllegalArgumentException("accumulation progress differs from frozen program");
        }
        if (options.accumulationSteps() > 1 && training.accumulationClear().isEmpty()) {
            throw new IllegalArgumentException("accumulation steps require captured gradient accumulation support");
        }
        metrics.accumulation().ifPresent(value -> {
            if (!value.equals(AccumulationState.from(model.state(), training.optimizer()))) {
                throw new IllegalArgumentException("accumulation progress differs from raw model state");
            }
        });
        requireNames(metrics.training(), training.metrics());
        if (metrics.validation().isPresent() != validationSource.isPresent()) {
            throw new IllegalArgumentException("validation source and progress must be present together");
        }
        if (validationSource.isPresent()) {
            var evaluation = model.program().evaluation().orElseThrow(
                    () -> new IllegalArgumentException("validation requires an evaluation program"));
            requireNames(metrics.validation().orElseThrow().metrics(), evaluation.metrics());
        }
        metrics.lastEpoch().ifPresent(epoch -> {
            requireNames(epoch.training(), training.metrics());
            if (epoch.validation().isPresent() != validationSource.isPresent()) {
                throw new IllegalArgumentException("epoch validation differs from run plan");
            }
            epoch.validation().ifPresent(value -> requireNames(value,
                    model.program().evaluation().orElseThrow().metrics()));
        });
        if (options.monitor().isPresent() != metrics.monitor().isPresent()) {
            throw new IllegalArgumentException("monitor policy and state must be present together");
        }
        if (options.plateau().isPresent() != metrics.plateau().isPresent()) {
            throw new IllegalArgumentException("plateau policy and state must be present together");
        }
        options.monitor().ifPresent(policy -> requireValidationMetric(model, validationSource, policy.metric()));
        options.plateau().ifPresent(policy -> {
            requireValidationMetric(model, validationSource, policy.metric());
            if (metrics.learningRate().isEmpty() || policy.minRate() > training.optimizer().learningRate()) {
                throw new IllegalArgumentException("plateau requires runtime learning rate and a floor no greater than initial rate");
            }
        });
        if (options.monitor().isPresent() || options.plateau().isPresent()) {
            var validation = metrics.validation().orElseThrow();
            var cursor = validationSource.orElseThrow();
            long validationEpoch = metrics.stage() == RunStage.VALIDATION ? source.epoch() : Math.max(0, source.epoch() - 1);
            if (cursor.epoch() != validationEpoch || cursor.position() != validation.position()) {
                throw new IllegalArgumentException("validation cursor differs from monitor progress");
            }
            boolean completed = metrics.stage() == RunStage.VALIDATION
                    && validation.position() == validation.batchesPerEpoch()
                    && metrics.lastEpoch().isPresent()
                    && metrics.lastEpoch().orElseThrow().epoch() == source.epoch();
            metrics.monitor().ifPresent(state -> requireDecision(state, source.epoch(), completed));
            metrics.plateau().ifPresent(state -> requireDecision(state.history(), source.epoch(), completed));
            if (metrics.monitor().isPresent() && metrics.plateau().isPresent()
                    && metrics.monitor().orElseThrow().lastEvaluatedEpoch()
                    > metrics.plateau().orElseThrow().history().lastEvaluatedEpoch()) {
                throw new IllegalArgumentException("monitor cannot precede plateau decision");
            }
            long expectedLastEpoch = completed ? source.epoch() : source.epoch() - 1;
            if (metrics.lastEpoch().isPresent() != (expectedLastEpoch >= 0)
                    || (metrics.lastEpoch().isPresent()
                    && metrics.lastEpoch().orElseThrow().epoch() != expectedLastEpoch)) {
                throw new IllegalArgumentException("completed epoch differs from monitor history");
            }
            if (metrics.monitor().isPresent()
                    && metrics.monitor().orElseThrow().shouldStop(options.monitor().orElseThrow())
                    && !(completed && metrics.monitor().orElseThrow().lastEvaluatedEpoch() == source.epoch())) {
                throw new IllegalArgumentException("exhausted monitor must remain at completed validation");
            }
        }
    }

    /**
     * Older callers may supply an external source without a reopen recipe.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param model detached frozen inference/training program and complete matching named values
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param source authoritative acknowledged training cursor and provider payload matching the frozen data/batching identity
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
     * @param validationSource optional independent validation cursor needed to resume a run in either numerical stage
     */
    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress, RunMetrics metrics, Optional<BatchSourceState> validationSource) {
        this(model, options, source, progress, metrics, validationSource, java.util.Map.of());
    }

    /**
     * Returns a detached checkpoint with replaced reopen/provenance properties and all numerical/cursor state unchanged.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param values detached immutable string properties used as saved reopen or selection provenance
     * @return a new checkpoint with replaced properties and identical program/state/cursors/progress
     */
    public RunCheckpoint withConfiguration(java.util.Map<String, String> values) {
        return new RunCheckpoint(model, options, source, progress, metrics, validationSource, values);
    }

    /**
     * Creates a complete continuation; short overloads omit configuration and, where stated, initialize training-only metric history.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param model detached frozen inference/training program and complete matching named values
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param source authoritative acknowledged training cursor and provider payload matching the frozen data/batching identity
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     */
    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress) {
        this(model, options, source, progress,
                initialMetrics(model), Optional.empty());
    }

    private static RunMetrics initialMetrics(ModelArtifact model) {
        var training = model.program().training().orElseThrow(
                () -> new IllegalArgumentException("run checkpoint requires training"));
        return new RunMetrics(RunStage.TRAINING, MetricProgress.empty(training.metrics()),
                Optional.empty(), Optional.empty(), Optional.empty(),
                training.learningRate().map(_ -> LearningRateState.from(model.state(), training.optimizer())),
                Optional.empty(),
                training.accumulationClear().map(_ -> AccumulationState.from(model.state(), training.optimizer())));
    }

    private static void requireValidationMetric(ModelArtifact model, Optional<BatchSourceState> source, String name) {
        if (source.isEmpty() || !model.program().evaluation().orElseThrow().metrics().contains(name)) {
            throw new IllegalArgumentException("controller requires a frozen validation metric");
        }
    }

    private static void requireDecision(MonitorState state, long epoch, boolean completed) {
        if (state.lastEvaluatedEpoch() != epoch - 1
                && !(state.lastEvaluatedEpoch() == epoch && completed)) {
            throw new IllegalArgumentException("controller decision differs from source epoch");
        }
    }

    private static void requireNames(MetricProgress progress, List<String> names) {
        if (!progress.totals().stream().map(MetricTotal::name).toList().equals(names)) {
            throw new IllegalArgumentException("metric names differ from frozen program");
        }
    }
}
