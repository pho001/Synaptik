package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.ArtifactInputValidation;
import io.github.pho001.synaptik.execution.run.RunValidation;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.ReduceLROnPlateau;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** Cold, owner-thread preparation. The runner alone later restores cursors and compiles native code. */
final class RunPreparation implements AutoCloseable {
    static final class InputMismatch extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        final int modelInput;
        final boolean validation;

        InputMismatch(String message, Throwable cause, int modelInput, boolean validation) {
            super(message, cause);
            this.modelInput = modelInput;
            this.validation = validation;
        }
    }
    private final CliOptions options;
    private final java.util.Map<String, String> configuration;
    private final ModelArtifact model;
    private final RunCheckpoint saved;
    private final DataSources.Opened training;
    private final DataSources.Opened evaluation;
    private final RunOptions runOptions;
    private final List<String> summary;
    private final Set<Path> protectedInputs;
    private boolean closed;

    private RunPreparation(CliOptions options, ModelArtifact model, RunCheckpoint saved, DataSources.Opened training,
                           DataSources.Opened evaluation, RunOptions runOptions,
                           List<String> summary, Set<Path> protectedInputs) throws IOException {
        this.options = options;
        var configuration = new java.util.TreeMap<String, String>();
        if (saved != null) saved.configuration().forEach((key, value) -> {
            if (key.startsWith("original.") || key.startsWith("execution.transition.")) configuration.put(key, value);
        });
        configuration.putAll(TrainingConfiguration.capture(options, training, evaluation));
        runOptions.monitor().flatMap(ValidationMonitor::bestCheckpoint).ifPresent(path -> configuration.put("policy.best-checkpoint", path.toAbsolutePath().normalize().toString()));
        var experiment = Experiment.find(options.modelOrRun());
        if (experiment != null && options.checkpoint() != null && options.checkpoint().toAbsolutePath().normalize().startsWith(experiment.root())) {
            var portable = experiment.decorate(configuration, options.checkpoint(), experiment.phase(options.modelOrRun()));
            configuration.clear(); configuration.putAll(portable);
        }
        this.configuration = java.util.Map.copyOf(configuration);
        this.model = model;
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
        RunCheckpoint saved = options.run() == null ? null : TrainingConfiguration.load(options.run());
        if (saved != null) options = TrainingConfiguration.resolve(options, saved);
        if (saved != null && options.command().equals("resume") && options.epochs() != saved.options().epochs()) {
            var old = saved.options();
            saved = new RunCheckpoint(saved.model(), new RunOptions(options.epochs(), old.monitor(), old.plateau(), old.accumulationSteps()),
                    saved.source(), saved.progress(), saved.metrics(), saved.validationSource(), saved.configuration());
        }
        ModelArtifact model = saved != null ? saved.model() : pendingModel != null ? pendingModel : StudioArtifact.loadModel(options.model());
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
        var experiment = Experiment.find(options.modelOrRun());
        if (experiment != null) experiment.validateOutputs(options, monitor);
        options.validateOutputs(Set.of(), monitor);
        TextSequences.verifySharedVocabulary(options.data(), options.validationData());
        DataSources.Opened training = null;
        DataSources.Opened evaluation = null;
        try {
            training = TrainingConfiguration.open(options, saved, false);
            if (options.validationData() != null || options.validationPipeline() != null) {
                evaluation = TrainingConfiguration.open(options, saved, true);
            }
            var paths = new HashSet<>(training.paths());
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
                preflightRestore(training.source(), saved.source());
                if (evaluation != null) preflightRestore(evaluation.source(), saved.validationSource().orElseThrow());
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
            return new RunPreparation(options, model, saved, training, evaluation, plan, lines, paths);
        } catch (IOException | RuntimeException | Error failure) {
            closeOnFailure(evaluation, failure);
            closeOnFailure(training, failure);
            throw failure;
        }
    }

    /** Checks every concrete data signature, including loss targets, against the state-excluded ABI. */
    static List<String> checkInputs(ModelArtifact model, BatchSource source, boolean validation) {
        var signatures = source.inputSignatures();
        String label = validation ? "Validation" : "Training";
        if (signatures.isEmpty()) throw new IllegalArgumentException(label + " source has no signatures");
        var lines = new ArrayList<String>(signatures.size());
        for (int i = 0; i < signatures.size(); i++) {
            try {
                ArtifactInputValidation.validate(model, signatures.get(i), validation);
            } catch (IllegalArgumentException failure) {
                var program = model.program();
                var graph = validation ? program.evaluation().map(value -> value.graph())
                        : program.training().map(value -> value.graph());
                var expected = graph.map(ArtifactInspection::publicInputs).orElseGet(List::of);
                if (!validation && program.training().filter(value -> value.accumulationClear().isPresent()).isPresent()
                        && !expected.isEmpty()) expected = expected.subList(0, expected.size() - 1);
                String descriptors = graph.isEmpty() ? "" : " | Expected " + expected + " | Data " + signatures.get(i);
                var modelInputs = ArtifactInspection.publicInputs(program.inference());
                var actual = signatures.get(i);
                int port = -1;
                for (int input = 0; input < Math.min(Math.min(modelInputs.size(), expected.size()), actual.size()); input++) {
                    var wanted = expected.get(input);
                    var found = actual.get(input);
                    if (wanted.dataType() != found.dataType() || wanted.shape().rank() != found.shape().rank()
                            || wanted.shape().isFullyStatic() && !wanted.shape().equals(found.shape())) { port = input; break; }
                }
                throw new InputMismatch(label + " signature " + i + " is incompatible: " + failure.getMessage() + descriptors,
                        failure, port, validation);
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

    private static void preflightRestore(BatchSource source, BatchSourceState target) {
        var before = source.snapshot();
        source.validateRestore(target);
        if (!before.equals(source.snapshot())) throw new IllegalStateException("Source restore preflight changed the cursor");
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
    RunCheckpoint saved() { return saved; }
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
