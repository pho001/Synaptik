package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.RunValidation;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.ReduceLROnPlateau;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.OptionalInt;
import java.util.Set;

/** Cold, owner-thread preparation. The runner alone later restores cursors and compiles native code. */
final class RunPreparation implements AutoCloseable {
    static final class InputMismatch extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        final int signatureIndex;
        final Execution.Phase phase;
        final OptionalInt inputIndex;

        InputMismatch(String label, int signatureIndex, Execution.InputMismatch cause) {
            super(label + " signature " + signatureIndex + " is incompatible: " + cause.getMessage(), cause);
            this.signatureIndex = signatureIndex;
            this.phase = cause.phase();
            this.inputIndex = cause.inputIndex();
        }
    }
    private final CliOptions options;
    private final java.util.Map<String, String> configuration;
    private final ModelArtifact model;
    private final Artifacts.Opened input;
    private final Artifacts.Opened openedBest;
    private final RunCheckpoint inputRun;
    private final RunCheckpoint saved;
    private final DataSources.Opened training;
    private final DataSources.Opened evaluation;
    private final RunOptions runOptions;
    private final List<String> summary;
    private final Set<Path> protectedInputs;
    private boolean closed;

    private RunPreparation(CliOptions options, ModelArtifact model, Artifacts.Opened input, Artifacts.Opened openedBest,
                           RunCheckpoint inputRun, RunCheckpoint saved, DataSources.Opened training, DataSources.Opened evaluation,
                           RunOptions runOptions, List<String> summary, Set<Path> protectedInputs, Path originalModel) throws IOException {
        this.options = options;
        var configuration = new java.util.TreeMap<String, String>();
        if (saved != null) saved.configuration().forEach((key, value) -> {
            if (key.startsWith("original.") || key.startsWith("execution.transition.")) configuration.put(key, value);
        });
        if (originalModel != null) configuration.put("original.model", originalModel.toString());
        configuration.putAll(TrainingConfiguration.capture(options, training, evaluation));
        runOptions.monitor().flatMap(ValidationMonitor::bestCheckpoint).ifPresent(path -> configuration.put("policy.best-checkpoint", path.toAbsolutePath().normalize().toString()));
        var experiment = Experiment.find(options.modelOrRun());
        Path anchor = Workflow.checkpointAnchor(options);
        if (experiment != null && experiment.contains(anchor)) {
            var portable = experiment.decorate(configuration, anchor, experiment.phase(options.modelOrRun()));
            configuration.clear(); configuration.putAll(portable);
        }
        this.configuration = java.util.Map.copyOf(configuration);
        this.model = model;
        this.input = input;
        this.openedBest = openedBest;
        this.inputRun = inputRun;
        this.saved = saved;
        this.training = training;
        this.evaluation = evaluation;
        this.runOptions = runOptions;
        this.summary = List.copyOf(summary);
        this.protectedInputs = Set.copyOf(protectedInputs);
    }

    static RunPreparation open(CliOptions options) throws IOException {
        return open(options, null);
    }

    static RunPreparation open(CliOptions options, ModelArtifact pendingModel) throws IOException {
        Artifacts.Opened input = null;
        if (pendingModel == null || options.run() != null) {
            Path document = StudioArtifact.modelPath(options.modelOrRun());
            options = options.run() == null ? options.withArtifact(document, null) : options.withArtifact(null, document);
            input = Artifacts.open(document);
        }
        Path location = options.modelOrRun();
        RunCheckpoint inputRun = input == null ? null : RunFiles.decode(input, location).orElse(null);
        RunCheckpoint saved = options.run() == null ? null : inputRun;
        if (options.run() != null && saved == null) throw TrainingConfiguration.noRun(location);
        if (saved != null) options = TrainingConfiguration.resolve(options, saved);
        if (saved != null && options.command().equals("resume") && options.epochs() != saved.options().epochs()) {
            var old = saved.options();
            saved = saved.withOptions(new RunOptions(options.epochs(), old.monitor(), old.plateau(), old.accumulationSteps()));
        }
        ModelArtifact model = saved != null ? saved.model() : pendingModel != null ? pendingModel : input.artifact();
        RunOptions plan = saved == null ? RunOptions.epochs(options.epochs()).accumulationSteps(options.accumulationSteps())
                : saved.options();
        if (saved == null && options.monitor() != null) plan = plan.monitor(options.monitor());
        if (saved == null && options.plateau() != null) plan = plan.reduceOnPlateau(options.plateau());
        var captured = model.program().training().orElseThrow(() ->
                new IllegalArgumentException("Training requires a captured training program"));
        if (plan.accumulationSteps() > 1 && captured.accumulationClear().isEmpty()) {
            throw new IllegalArgumentException("Accumulation requires an artifact captured with gradient accumulation support; the frozen graph cannot be retrofitted");
        }
        ValidationMonitor monitor = plan.monitor().orElse(null);
        Path best = plan.monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        Artifacts.Opened openedBest = saved != null && best != null && saved.bestDestinationVersion().isEmpty()
                && (saved.publishedBest() || ArtifactPaths.sameTarget(best, location)) ? input : null;
        var experiment = Experiment.find(options.modelOrRun());
        if (saved == null) {
            model = experiment != null && experiment.preservesOptimizer(options.model())
                    ? model.withoutRunSection() : model.resetTrainingState();
        }
        if (experiment != null) experiment.validateOutputs(options, monitor);
        Path originalModel = saved == null ? null : TrainingConfiguration.path(saved.configuration(), "original.model", location);
        var paths = new HashSet<Path>();
        if (originalModel != null) paths.add(originalModel);
        options.validateOutputs(paths, monitor);
        TextSequences.verifySharedVocabulary(options.data(), options.validationData());
        DataSources.Opened training = null;
        DataSources.Opened evaluation = null;
        try {
            training = TrainingConfiguration.open(options, saved, false);
            if (options.validationData() != null || options.validationPipeline() != null) {
                evaluation = TrainingConfiguration.open(options, saved, true);
            }
            paths.addAll(training.paths());
            if (evaluation != null) paths.addAll(evaluation.paths());
            // Do not pass --run as an ordinary source: existing admission deliberately permits a restored
            // best-checkpoint policy to write its own run input, while all explicit exports remain protected.
            options.validateOutputs(paths, monitor);
            options.validateArtifactDestinations(monitor);
            if (saved != null && saved.validationSource().isPresent() != (evaluation != null)) {
                throw new IllegalArgumentException(saved.validationSource().isPresent()
                        ? "This run requires --validation-data or --validation-pipeline with the saved evaluation inputs"
                        : "Cannot add validation to a run saved without validation");
            }
            validateEvaluation(model, evaluation == null ? null : evaluation.source(), monitor, plan.plateau().orElse(null));
            var lines = new ArrayList<String>();
            lines.add(saved == null ? "New training run; target epochs: " + plan.epochs()
                    : "Resume saved run; target epochs: " + plan.epochs());
            lines.addAll(training.description());
            lines.addAll(checkInputs(model, training.source(), false));
            if (evaluation != null) {
                lines.addAll(evaluation.description());
                lines.addAll(checkInputs(model, evaluation.source(), true));
            } else lines.add("Validation source: none");
            BatchSourceState cursor = saved == null ? pristine(training.source()) : saved.source();
            RunValidation.validateProgress(plan, cursor, saved == null ? new RunProgress(0, 0, 0,
                    java.util.OptionalDouble.empty(), 0, 0) : saved.progress(),
                    training.source().batchesPerEpoch(), training.source().examplesPerEpoch());
            if (evaluation != null) validateSizes(evaluation.source(), "Validation");
            if (saved != null) {
                training.source().prepareRestore(saved.source());
                if (evaluation != null) evaluation.source().prepareRestore(saved.validationSource().orElseThrow());
                RunValidation.validateMetrics(captured.metrics(),
                        model.program().evaluation().map(value -> value.metrics()).orElseGet(List::of),
                        saved.source(), saved.validationSource().orElse(null), training.source(),
                        evaluation == null ? null : evaluation.source(), saved.metrics());
                lines.add("Saved training source: " + sourceSummary(saved.source()));
                saved.validationSource().ifPresent(value -> lines.add("Saved validation source: " + sourceSummary(value)));
                lines.add("Saved progress: " + saved.progress());
                lines.add("Saved stage: " + saved.metrics().stage());
                lines.add("Saved training metrics: " + saved.metrics().training());
                saved.metrics().validation().ifPresent(value -> lines.add("Saved validation progress: " + value));
                saved.metrics().lastEpoch().ifPresent(value -> lines.add("Last completed epoch: " + value));
                saved.metrics().monitor().ifPresent(value -> lines.add("Saved monitor state: " + value));
                saved.metrics().plateau().ifPresent(value -> lines.add("Saved plateau state: " + value));
                saved.metrics().learningRate().ifPresent(value -> lines.add("Saved learning rate: " + value));
                saved.metrics().accumulation().ifPresent(value -> lines.add("Saved accumulation: " + value));
            } else {
                lines.add("Training source: " + sourceSummary(cursor));
                if (evaluation != null) lines.add("Validation source: " + sourceSummary(pristine(evaluation.source())));
            }
            lines.add("Optimizer (frozen): " + captured.optimizer());
            lines.add("Loss scaling (frozen): " + captured.lossScaling().map(Object::toString).orElse("none"));
            lines.add("Compiled learning rate schedule: " + captured.learningRate().map(Object::toString).orElse("fixed optimizer coefficient"));
            lines.add("Gradient accumulation: " + (captured.accumulationClear().isPresent()
                    ? "captured SUM capability; window " + plan.accumulationSteps() + " microbatches" : "not captured"));
            lines.add("Parameter groups (frozen): " + captured.parameterGroups());
            lines.add("Validation monitor: " + plan.monitor().map(Object::toString).orElse("none"));
            lines.add("Learning rate plateau policy: " + plan.plateau().map(Object::toString).orElse("none"));
            lines.add("Cold preflight only: no batches consumed, optimizer initialized, or native code compiled; runtime values remain unchecked.");
            if (options.model() != null) paths.add(options.model());
            if (options.run() != null) paths.add(options.run());
            return new RunPreparation(options, model, input, openedBest, inputRun, saved, training, evaluation,
                    plan, lines, paths, originalModel);
        } catch (IOException | RuntimeException | Error failure) {
            closeOnFailure(evaluation, failure);
            closeOnFailure(training, failure);
            throw failure;
        }
    }

    /** Checks every concrete data signature, including loss targets, against the state-excluded ABI. */
    static List<String> checkInputs(ModelArtifact model, BatchSource source, boolean validation) {
        var signatures = source.inputSignatures();
        var phase = validation ? Execution.Phase.EVALUATION : Execution.Phase.TRAINING;
        String label = validation ? "Validation" : "Training";
        if (signatures.isEmpty()) throw new IllegalArgumentException(label + " source has no signatures");
        var lines = new ArrayList<String>(signatures.size());
        for (int i = 0; i < signatures.size(); i++) {
            try {
                Execution.validateInputs(model.program(), phase, signatures.get(i));
            } catch (Execution.InputMismatch failure) {
                throw new InputMismatch(label, i, failure);
            }
            lines.add(label + " signature " + i + " compatible (including targets): " + signatures.get(i));
        }
        return List.copyOf(lines);
    }

    private static void validateEvaluation(ModelArtifact model, BatchSource validation, ValidationMonitor monitor,
                                           ReduceLROnPlateau plateau) {
        if (plateau != null) {
            var training = model.program().training().orElseThrow();
            if (training.learningRate().isEmpty()) {
                throw new IllegalArgumentException("Plateau requires an artifact captured with runtime learning rate support");
            }
            if (plateau.minRate() > training.optimizer().learningRate()) {
                throw new IllegalArgumentException("Plateau minimum rate exceeds the optimizer's initial learning rate");
            }
        }
        if (validation == null) {
            if (monitor != null || plateau != null) throw new IllegalArgumentException("Monitoring/plateau requires --validation-data or --validation-pipeline");
            return;
        }
        var evaluation = model.program().evaluation().orElseThrow(() -> new IllegalArgumentException(
                "Validation requires an artifact with a stored evaluation graph and named metrics"));
        if (monitor != null && !evaluation.metrics().contains(monitor.metric())) {
            throw new IllegalArgumentException("Unknown validation monitor metric: " + monitor.metric());
        }
        if (plateau != null && !evaluation.metrics().contains(plateau.metric())) {
            throw new IllegalArgumentException("Unknown validation plateau metric: " + plateau.metric());
        }
    }

    private static String sourceSummary(BatchSourceState state) {
        return state.kind() + " identity=" + state.identity() + " epoch=" + state.epoch() + " position=" + state.position();
    }

    private static BatchSourceState pristine(BatchSource source) {
        var cursor = source.snapshot();
        if (cursor.epoch() != 0 || cursor.position() != 0) {
            throw new IllegalArgumentException("A new run requires a pristine source at epoch 0, position 0");
        }
        return cursor;
    }

    private static void validateSizes(BatchSource source, String label) {
        if (source.batchesPerEpoch() <= 0 || source.examplesPerEpoch() < 0) {
            throw new IllegalArgumentException("Invalid " + label + " source epoch sizes");
        }
    }

    CliOptions options() { return options; }
    java.util.Map<String, String> configuration() { return configuration; }
    ModelArtifact model() { return model; }
    ArtifactInspection inspection() {
        return ArtifactInspection.loaded(input, options.modelOrRun(), inputRun);
    }
    RunCheckpoint saved() { return saved; }
    Artifacts.Opened openedBest() { return openedBest; }
    BatchSource source() { return training.source(); }
    BatchSource validation() { return evaluation == null ? null : evaluation.source(); }
    RunOptions runOptions() { return runOptions; }
    List<String> summary() { return summary; }
    Set<Path> protectedInputs() { return protectedInputs; }

    private static void closeOnFailure(DataSources.Opened opened, Throwable failure) {
        if (opened == null) return;
        try { opened.close(); }
        catch (IOException | RuntimeException | Error cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
    }

    @Override public void close() throws IOException {
        if (closed) return;
        closed = true;
        Throwable failure = null;
        try { if (evaluation != null) evaluation.close(); }
        catch (IOException | RuntimeException | Error cleanup) { failure = cleanup; }
        try { training.close(); }
        catch (IOException | RuntimeException | Error cleanup) {
            if (failure == null) failure = cleanup;
            else if (cleanup != failure) failure.addSuppressed(cleanup);
        }
        if (failure instanceof IOException io) throw io;
        if (failure instanceof RuntimeException runtime) throw runtime;
        if (failure instanceof Error error) throw error;
    }
}
