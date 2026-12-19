package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.nio.file.Path;
import java.util.Objects;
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
 * @param directory canonical origin for document-relative reopen references, when known
 * @param pendingBestSave unpublished best at this exact boundary, when a completed validation improved
 * @param opening document identity retained by a path load, not serialized as part of the continuation
 * @param publishedBest whether the stored snapshot was published as the automatic best
 * @param bestDestinationVersion last known version of the monitored destination when no publication is pending
 * @param requiresDirectory whether a streamed checkpoint lacks the origin needed for publication; not serialized
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                            RunProgress progress, RunMetrics metrics,
                            Optional<BatchSourceState> validationSource, java.util.Map<String, String> configuration,
                            Optional<Path> directory, Optional<PendingBestSave> pendingBestSave,
                            Optional<OpenedDocument> opening, boolean publishedBest, Optional<String> bestDestinationVersion,
                            boolean requiresDirectory) {
    /** Opening path, whole-document token and best destination if it aliased the input at load time. */
    public record OpenedDocument(Path path, String version, Optional<Path> bestAlias) {
        public OpenedDocument {
            path = path.toAbsolutePath();
            Objects.requireNonNull(version, "version");
            Objects.requireNonNull(bestAlias, "bestAlias");
        }
    }

    /** An unpublished best, optionally conditional on a complete artifact document version. */
    public record PendingBestSave(Optional<String> expectedVersion) {
        public PendingBestSave {
            Objects.requireNonNull(expectedVersion, "expectedVersion");
            if (expectedVersion.isPresent() && !expectedVersion.orElseThrow().matches("[0-9a-f]{64}")) {
                throw new IllegalArgumentException("Invalid best-checkpoint document version");
            }
        }
    }

    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress, RunMetrics metrics, Optional<BatchSourceState> validationSource,
                         java.util.Map<String, String> configuration, Optional<Path> directory,
                         Optional<PendingBestSave> pendingBestSave, Optional<OpenedDocument> opening,
                         boolean publishedBest, Optional<String> bestDestinationVersion) {
        this(model, options, source, progress, metrics, validationSource, configuration, directory, pendingBestSave,
                opening, publishedBest, bestDestinationVersion, false);
    }

    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress, RunMetrics metrics, Optional<BatchSourceState> validationSource,
                         java.util.Map<String, String> configuration, Optional<Path> directory,
                         Optional<PendingBestSave> pendingBestSave) {
        this(model, options, source, progress, metrics, validationSource, configuration, directory, pendingBestSave,
                Optional.empty(), false, Optional.empty());
    }

    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress, RunMetrics metrics, Optional<BatchSourceState> validationSource,
                         java.util.Map<String, String> configuration, Optional<Path> directory) {
        this(model, options, source, progress, metrics, validationSource, configuration, directory, Optional.empty());
    }

    public RunCheckpoint(ModelArtifact model, RunOptions options, BatchSourceState source,
                         RunProgress progress, RunMetrics metrics, Optional<BatchSourceState> validationSource,
                         java.util.Map<String, String> configuration) {
        this(model, options, source, progress, metrics, validationSource, configuration, Optional.empty());
    }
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
     * @param directory canonical origin for document-relative reopen references, when known
     * @param pendingBestSave unpublished best at this exact boundary, when a completed validation improved
     * @param opening document identity retained by a path load, not serialized as part of the continuation
     * @param publishedBest whether the stored snapshot was published as the automatic best
     * @param bestDestinationVersion last known version of the monitored destination when no publication is pending
     * @param requiresDirectory whether a streamed checkpoint lacks the origin needed for publication; not serialized
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunCheckpoint {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(progress, "progress");
        Objects.requireNonNull(metrics, "metrics");
        Objects.requireNonNull(validationSource, "validationSource");
        Objects.requireNonNull(opening, "opening");
        directory = directory.map(path -> path.toAbsolutePath().normalize());
        if (requiresDirectory && directory.isPresent())
            throw new IllegalArgumentException("A checkpoint with a known origin does not require a directory");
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
        metrics.training().requireNames(training.metrics());
        if (metrics.validation().isPresent() != validationSource.isPresent()) {
            throw new IllegalArgumentException("validation source and progress must be present together");
        }
        if (validationSource.isPresent()) {
            var evaluation = model.program().evaluation().orElseThrow(
                    () -> new IllegalArgumentException("validation requires an evaluation program"));
            metrics.validation().orElseThrow().metrics().requireNames(evaluation.metrics());
        }
        metrics.lastEpoch().ifPresent(epoch -> {
            epoch.training().requireNames(training.metrics());
            if (epoch.validation().isPresent() != validationSource.isPresent()) {
                throw new IllegalArgumentException("epoch validation differs from run plan");
            }
            epoch.validation().ifPresent(value -> value.requireNames(model.program().evaluation().orElseThrow().metrics()));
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
        Objects.requireNonNull(pendingBestSave, "pendingBestSave");
        Objects.requireNonNull(bestDestinationVersion, "bestDestinationVersion");
        if (bestDestinationVersion.isPresent() && (pendingBestSave.isPresent()
                || options.monitor().flatMap(ValidationMonitor::bestCheckpoint).isEmpty()
                || !bestDestinationVersion.orElseThrow().matches("[0-9a-f]{64}"))) {
            throw new IllegalArgumentException("Invalid best-checkpoint destination version");
        }
        if (publishedBest && pendingBestSave.isPresent())
            throw new IllegalArgumentException("A published best cannot also have a pending publication");
        if (publishedBest || pendingBestSave.isPresent()) {
            var state = metrics.monitor().orElseThrow(
                    () -> new IllegalArgumentException("Best publication requires a monitor"));
            if (options.monitor().flatMap(ValidationMonitor::bestCheckpoint).isEmpty()
                    || metrics.stage() != RunStage.VALIDATION
                    || metrics.lastEpoch().map(EpochMetrics::epoch).orElse(-1L) != source.epoch()
                    || state.lastEvaluatedEpoch() != source.epoch()
                    || state.bestEpoch().orElse(-1) != source.epoch()) {
                throw new IllegalArgumentException("Best publication requires the completed improving validation boundary");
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
        return withConfigurationAt(values, directory);
    }

    /** Updates only the opening token after replacing the opened document in place. */
    public RunCheckpoint withOpeningVersion(String version) {
        var opened = opening.orElseThrow();
        return atOrigin(directory, Optional.of(new OpenedDocument(opened.path(), version, opened.bestAlias())));
    }

    /** Replaces descriptive metadata while retaining the program, learned state and publication guards. */
    public RunCheckpoint withModelMetadata(ModelMetadata metadata) {
        var described = new ModelArtifact(model.program().withMetadata(metadata), model.state(),
                model.storedValues(), model.runSection());
        return new RunCheckpoint(described, options, source, progress, metrics, validationSource, configuration,
                directory, pendingBestSave, opening, publishedBest, bestDestinationVersion, requiresDirectory);
    }

    /** Replaces the run plan; a changed best destination does not inherit the previous destination's token. */
    public RunCheckpoint withOptions(RunOptions plan) {
        if (options.equals(plan)) return this;
        var oldTarget = options.monitor().flatMap(ValidationMonitor::bestCheckpoint);
        var target = plan.monitor().flatMap(ValidationMonitor::bestCheckpoint);
        boolean sameTarget = oldTarget.equals(target);
        var recipe = configuration;
        if (!sameTarget && recipe.containsKey(RunFiles.BEST_DESTINATION)) {
            var updated = new java.util.HashMap<>(recipe);
            if (target.isPresent()) updated.put(RunFiles.BEST_DESTINATION, target.orElseThrow().toString());
            else updated.remove(RunFiles.BEST_DESTINATION);
            recipe = updated;
        }
        var pending = target.isEmpty() ? Optional.<PendingBestSave>empty() : sameTarget ? pendingBestSave
                : pendingBestSave.map(ignored -> new PendingBestSave(Optional.empty()));
        return new RunCheckpoint(model, plan, source, progress, metrics, validationSource, recipe, directory,
                pending, opening, sameTarget && publishedBest, sameTarget ? bestDestinationVersion : Optional.empty(),
                requiresDirectory);
    }

    RunCheckpoint withResolvedBestDestination(Path target) {
        var policy = options.monitor().orElseThrow();
        if (policy.bestCheckpoint().filter(target::equals).isPresent()) return this;
        return new RunCheckpoint(model, options.monitor(policy.saveBest(target)), source, progress, metrics, validationSource,
                configuration, directory, pendingBestSave, opening, publishedBest, bestDestinationVersion, requiresDirectory);
    }

    RunCheckpoint asPublishedBest() {
        return new RunCheckpoint(model, options, source, progress, metrics, validationSource,
                configuration, directory, Optional.empty(), opening, true, Optional.empty(), requiresDirectory);
    }

    RunCheckpoint withBestPublicationVersion(Optional<String> token) {
        return new RunCheckpoint(model, options, source, progress, metrics, validationSource, configuration,
                directory, pendingBestSave.map(ignored -> new PendingBestSave(token)), opening,
                publishedBest, pendingBestSave.isEmpty() ? token : Optional.empty(), requiresDirectory);
    }

    RunCheckpoint requiringDirectory() {
        return requiresDirectory ? this : new RunCheckpoint(model, options, source, progress, metrics, validationSource,
                configuration, directory, pendingBestSave, opening, publishedBest, bestDestinationVersion, true);
    }

    RunCheckpoint atDirectory(Optional<Path> origin) {
        return withConfigurationAt(configuration, origin);
    }

    RunCheckpoint atOrigin(Optional<Path> origin, Optional<OpenedDocument> opened) {
        return directory.equals(origin) && opening.equals(opened) ? this
                : new RunCheckpoint(model, options, source, progress, metrics, validationSource, configuration,
                        origin, pendingBestSave, opened, publishedBest, bestDestinationVersion, requiresDirectory && origin.isEmpty());
    }

    RunCheckpoint withConfigurationAt(java.util.Map<String, String> values, Optional<Path> origin) {
        return configuration == values ? atOrigin(origin, opening)
                : new RunCheckpoint(model, options, source, progress, metrics, validationSource, values,
                        origin, pendingBestSave, opening, publishedBest, bestDestinationVersion, requiresDirectory && origin.isEmpty());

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
                training.accumulationClear().map(_ -> AccumulationState.from(model.state(), training.optimizer())),
                java.util.List.of());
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
}
