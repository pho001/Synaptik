package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.LossPoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.model.ModelProperties;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.DomainMarker;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FileOutput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.CharacterBatches;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Checkpoint;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Model;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.function.BiFunction;
import java.util.function.Supplier;

final class WorkflowLearning {
    private static final String OBJECTIVE = "workbench.objective";
    private static final String EPOCHS = "workbench.completedEpochs";
    private static final String TRAINING_TIME = "workbench.trainingElapsedNanos";
    private static final String TIMING_START = "workbench.trainingTimedAfterEpoch";
    private static final String TIMING_PROFILE = "workbench.trainingTimingProfile";
    private static final String BATCH = "workbench.batchSize";
    private static final String RUN_SUMMARY = "Latest training run";
    private static final int MAX_EVALUATION_PLOT_SAMPLES = 4096;

    private WorkflowLearning() {}

    static Node train(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var training = inputs.get(1);
        var validation = inputs.get(2) == null ? null : inputs.get(2);
        var characters = training instanceof CharacterBatches prepared ? prepared : null;
        if (validation != null && validation.type() != training.type())
            throw new IllegalArgumentException("Training and validation need the same data type.");
        if (characters != null && validation instanceof CharacterBatches other
                && (characters.batchSize() != other.batchSize() || characters.context() != other.context()
                || !characters.vocabulary().equals(other.vocabulary())))
            throw new IllegalArgumentException("Character batches must use the same batch size, context and vocabulary.");
        var last = context.lastTraining().get(block.id());
        if (last != null)
            return resume(block, context, last.checkpoint(), training, validation,
                    WorkflowBasic.integer(block, last.targetParameter()), last.node());
        if (!block.file().isBlank())
            return resume(block, context, RunCheckpoints.load(context.source(block)), training, validation,
                    WorkflowBasic.integer(block, "epoch"), null);
        if (inputs.get(0) == null)
            throw new IllegalArgumentException("Connect a Model or Model Builder.");
        var checkpoint = WorkflowModels.checkpoint(inputs.get(0));
        if (checkpoint != null)
            return resume(block, context, checkpoint, training, validation, WorkflowBasic.integer(block, "epoch"), null);

        WorkflowEncoding encoding = null;
        if (training instanceof DatasetValue data) {
            encoding = inputs.get(0) instanceof Model model ? WorkflowEncoding.saved(model.model()) : null;
            if (encoding == null) encoding = WorkflowEncoding.of(data);
            training = encoding.align(training);
            validation = encoding.align(validation);
        }
        int epochs = WorkflowBasic.integer(block, "epochs");
        int batchSize = characters != null ? characters.batchSize() : ((DatasetValue) training).batchSize();
        var tail = characters == null && block.parameters().get("lastBatch").equals("Drop") ? LastBatch.DROP : LastBatch.REQUIRE_FULL;
        context.progress().accept("Preparing training batches…");
        try (var train = batches(training, tail); var valid = validation == null ? null : batches(validation, tail);
             var preparation = new TrainingPreparation(block, context)) {
            Model model;
            if (inputs.get(0) instanceof WorkflowModels.Template template) {
                if (characters != null) throw new IllegalArgumentException("Connect a Dataset to resolve this model template.");
                var first = train.peek();
                if (first == null) throw new IllegalArgumentException("A model template needs at least one training batch.");
                model = WorkflowModels.bind(context, preparation::execution, template, first.inputs().getFirst().descriptor(),
                        block.parameters().get(WorkflowModels.BOUND_INPUT));
            } else model = WorkflowModels.model(inputs.get(0));
            var artifact = model.model();
            if (characters != null) WorkflowText.checkVocabulary(artifact, characters.vocabulary().tokens(), true);
            if (artifact.program().training().isPresent()) {
                var previous = artifact.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of);
                return run(block, context, model, artifact, train, valid, previous.get(OBJECTIVE), batchSize, epochs, encoding, preparation);
            }

            var definition = model.definition();
            if (definition == null) {
                var revision = ModelRevision.open(artifact);
                if (!revision.importDiagnostic().isEmpty())
                    throw new IllegalArgumentException("Starting training needs a supported Synaptik model definition. " + revision.importDiagnostic());
                var built = revision.build(true);
                definition = built.model().orElseThrow();
                artifact = built.artifact();
            }
            var builder = preparation.execution().training(definition)
                    .initialState(artifact.state().project(definition.schema())).optimizer(optimizer(block));
            String objective = characters == null ? block.parameters().get("loss") : "Masked cross entropy";
            if (characters == null) {
                if (definition.outputDescriptors().size() != 1)
                    throw new IllegalArgumentException("Training with editable parameters requires one tensor output.");
                var target = definition.outputDescriptors().getFirst();
                BiFunction<Tensor, Tensor, Tensor> losses = (p, t) -> loss(p, t, objective);
                if (objective.equals("Quantile")) {
                    var axes = target.shape().dimensions().toArray(Dimension[]::new);
                    if (axes.length < 2) throw new IllegalArgumentException("Quantile predictions need a final quantile axis.");
                    losses = quantileLoss(block, axes[axes.length - 1].staticSize().orElse(0));
                    axes[axes.length - 1] = new StaticDimension(1);
                    target = target.withShape(Shape.ofDimensions(axes));
                }
                var signature = new ArrayList<>(definition.inputDescriptors());
                signature.add(target);
                validateFreshData(1, train, signature);
                if (valid != null) validateFreshData(2, valid, signature);
                var terms = losses;
                builder.objective(target, (p, t) -> terms.apply(p, t).mean())
                        .metric("loss", (p, t) -> MetricValue.mean(terms.apply(p, t)));
            } else {
                var inputShape = Shape.of(batchSize, characters.context());
                var ids = new TensorDescriptor(DataType.INT64, inputShape);
                var mask = new TensorDescriptor(DataType.BOOL, inputShape);
                int count = characters.vocabulary().tokens().size();
                var logits = new TensorDescriptor(DataType.FLOAT32, Shape.of(batchSize, characters.context(), count));
                if (!definition.inputDescriptors().equals(List.of(ids, mask)) || !definition.outputDescriptors().equals(List.of(logits)))
                    throw new IllegalArgumentException("Character batches require inputs " + ids + " and " + mask + ", and output " + logits + ".");
                builder.objective(ids, (p, t) -> {
                    var masked = characterLoss(p, t, count);
                    return masked.total().div(masked.count().cast(DataType.FLOAT32).maximum(ScalarValue.float32(1)));
                }).metric("loss", (p, t) -> characterLoss(p, t, count));
            }
            ModelArtifact program;
            try (var session = builder.compilePolymorphic()) {
                program = session.artifact();
            }
            String description = objective.equals("Quantile") ? objective + " · " + block.parameters().get("quantiles") : objective;
            return run(block, context, new Model(model.model(), definition, model.structure()),
                    program, train, valid, description, batchSize, epochs, encoding, preparation);
        }
    }

    private static final class TrainingPreparation implements AutoCloseable {
        private final Workflow.Block block;
        private final Context context;
        private final RunTrace trace = new RunTrace();
        private RuntimeConfiguration target;
        private DeviceRuntime owned;
        private Execution execution;

        TrainingPreparation(Workflow.Block block, Context context) {
            this.block = block;
            this.context = context;
        }

        Execution execution() {
            if (execution != null) return execution;
            Throwable previous = null;
            var candidates = WorkflowCompiler.preparationTargets(block, context.configuration()).iterator();
            while (candidates.hasNext()) {
                context.observer().checkCancelled();
                var candidate = candidates.next();
                try {
                    owned = Runtimes.open(candidate, trace.context());
                } catch (CancellationException cancelled) {
                    throw cancelled;
                } catch (RuntimeException | LinkageError unavailable) {
                    if (previous != null && previous != unavailable) unavailable.addSuppressed(previous);
                    if (!candidates.hasNext()) throw unavailable;
                    previous = unavailable;
                    continue;
                }
                target = candidate;
                return execution = Execution.on(owned, trace.context());
            }
            return execution = context.execution();
        }

        DeviceRuntime reuse(RuntimeConfiguration selected) {
            if (owned != null && target.equals(selected)) return owned;
            close();
            return null;
        }

        @Override public void close() {
            if (owned != null) {
                var runtime = owned;
                owned = null;
                runtime.close();
            }
        }
    }

    private static void validateFreshData(int port, BatchSource source, List<TensorDescriptor> expected) {
        for (var signature : source.inputSignatures()) {
            if (signature.size() != expected.size())
                throw new WorkflowRun.InputMismatch(port, "Expected " + expected.size()
                        + " tensors in model input and target order, got " + signature.size() + ".");
            for (int i = 0; i < expected.size(); i++) {
                try {
                    WorkflowRun.validateTensor(port, expected.get(i), signature.get(i));
                } catch (WorkflowRun.InputMismatch error) {
                    if (expected.size() == 2 && i == 0) throw error;
                    String field = i == expected.size() - 1 ? "Target" : "Model input " + (i + 1);
                    throw new WorkflowRun.InputMismatch(port, field + " · " + error.getMessage());
                }
            }
        }
    }

    private static Optimizer optimizer(Workflow.Block block) {
        double rate = WorkflowBasic.number(block, "rate"), decay = WorkflowBasic.number(block, "weightDecay");
        if (block.parameters().get("optimizer").equals("SGD"))
            return new Sgd(rate, WorkflowBasic.number(block, "momentum"), decay);
        double b1 = WorkflowBasic.number(block, "beta1"), b2 = WorkflowBasic.number(block, "beta2");
        double epsilon = WorkflowBasic.number(block, "epsilon");
        return block.parameters().get("optimizer").equals("AdamW")
                ? new AdamW(rate, b1, b2, epsilon, decay) : new Adam(rate, b1, b2, epsilon, decay);
    }

    private static Node run(Workflow.Block block, Context context, Model source, ModelArtifact program,
                            BatchSource train, BatchSource valid, String objective, int batchSize, int epochs,
                            WorkflowEncoding encoding, TrainingPreparation preparation) throws IOException {
        if (encoding != null) program = encoding.bind(program);
        var definition = program.program();
        validateBatch(1, train, definition, Execution.Phase.TRAINING);
        if (valid != null) validateBatch(2, valid, definition, Execution.Phase.EVALUATION);
        var compiler = WorkflowCompiler.training(block, context, program, train, valid, 1, Map.of());
        var config = new LinkedHashMap<>(compiler.provenance());
        if (objective != null) config.put(OBJECTIVE, objective);
        config.put(BATCH, Integer.toString(batchSize));
        var trace = preparation.trace;
        var options = RunOptions.epochs(epochs);
        var prepared = preparation.reuse(compiler.target());
        try (var selected = prepared == null ? compiler.open(trace.context()) : null) {
            var runtime = prepared != null ? prepared : selected != null ? selected : context.execution().runtime();
            try (var runner = valid == null ? TrainingRunner.create(runtime, program, train, options, trace)
                    : TrainingRunner.create(runtime, program, train, valid, options, trace)) {
                runner.configuration(config);
                context.progress().accept("Training · " + epochs + " epochs…");
                context.observer().trainingStarted(block, liveLoss(runner, valid != null, config, 0, epochs));
                long started = System.nanoTime();
                runner.run();
                long elapsed = System.nanoTime() - started;
                var saved = runner.checkpoint();
                var input = source.model().program();
                var artifact = saved.model();
                var named = artifact.program().withPortNames(input.inputNames(), input.outputNames());
                if (input.metadata().isPresent()) named = named.withMetadata(input.metadata().orElseThrow());
                var model = new Model(new ModelArtifact(named, artifact.state(), artifact.storedValues()), source.definition(), source.structure());
                if (encoding != null) model = new Model(encoding.bind(model.model()), model.definition(), model.structure());
                return trainingResult(saved, model, null, elapsed, compiler.runtimeLabel(runtime),
                        compiler.reports(runtime), runner.snapshot().phase() == RunPhase.STOPPED);
            }
        }
    }

    private static void validateBatch(int port, BatchSource batch, ModelProgram program, Execution.Phase phase) {
        if (phase == Execution.Phase.EVALUATION && program.evaluation().isEmpty())
            throw new WorkflowRun.InputMismatch(port, "Validation requires a captured evaluation program.");
        for (var signature : batch.inputSignatures()) validateSignature(port, program, phase, signature);
    }

    private static void validateSignature(int port, ModelProgram program, Execution.Phase phase,
                                          List<TensorDescriptor> signature) {
        try {
            Execution.validateInputs(program, phase, signature);
        } catch (Execution.InputMismatch error) {
            throw new WorkflowRun.InputMismatch(port, error.getMessage());
        }
    }

    private static Node resume(Workflow.Block block, Context context, RunCheckpoint saved, WorkflowValue training,
                               WorkflowValue validation, long target, Node last) throws IOException {
        if (training instanceof CharacterBatches characters)
            WorkflowText.checkVocabulary(saved.model(), characters.vocabulary().tokens(), true);
        var encoding = WorkflowEncoding.saved(saved.model());
        if (encoding != null) {
            training = encoding.align(training);
            validation = encoding.align(validation);
        } else if (training instanceof DatasetValue data && !data.words().isEmpty()) {
            throw new IllegalArgumentException("This checkpoint has no saved word dictionary. Start a new text training run.");
        }
        long before = completedEpochs(saved);
        if (target == 0) target = saved.options().epochs();
        boolean reuse = last != null && !last.trainingStopped() && (target == before || target == saved.options().epochs());
        if (!reuse && target <= before)
            throw new IllegalArgumentException("Set Target epoch above the " + before + " completed epochs.");
        if (!reuse && target <= saved.source().epoch())
            throw new IllegalArgumentException("Set Target epoch to include the saved in-progress epoch " + (saved.source().epoch() + 1) + ".");
        if (saved.validationSource().isPresent() != (validation != null))
            throw new IllegalArgumentException(saved.validationSource().isPresent()
                    ? "Connect the original validation dataset." : "Disconnect the validation dataset for this checkpoint.");

        var options = saved.options();
        // A saved destination may refer to a different machine. Save buttons own all writes from this block.
        var monitor = options.monitor().map(m -> new ValidationMonitor(m.metric(), m.direction(), m.minDelta(), m.patience(), Optional.empty()));
        var plan = new RunOptions(target, monitor, options.plateau(), options.accumulationSteps());
        context.progress().accept("Matching datasets to checkpoint…");
        var program = saved.model().program();
        try (var train = resumeBatches(training, saved.source(), "Training", 1, program, Execution.Phase.TRAINING);
             var valid = validation == null ? null : resumeBatches(validation,
                     saved.validationSource().orElseThrow(), "Validation", 2, program, Execution.Phase.EVALUATION)) {
            if (reuse) {
                context.progress().accept("Using existing training result · no new batches");
                var figures = new ArrayList<>(last.figures());
                figures.removeIf(figure -> figure instanceof ValuesTable table && table.title().equals(RUN_SUMMARY));
                figures.add(1, runSummary(saved, saved, target, 0, "—"));
                return new Node(last.value(), null, figures, null, last.outlets());
            }
            var compiler = WorkflowCompiler.training(block, context, saved.model(), train, valid, plan.accumulationSteps(),
                    saved.configuration());
            var checkpoint = new RunCheckpoint(saved.model(), plan, saved.source(), saved.progress(), saved.metrics(),
                    saved.validationSource(), compiler.provenance());
            var trace = new RunTrace();
            try (var selected = compiler.open(trace.context())) {
                var runtime = selected == null ? context.execution().runtime() : selected;
                try (var runner = valid == null ? TrainingRunner.resume(runtime, checkpoint, train, trace)
                        : TrainingRunner.resume(runtime, checkpoint, train, valid, trace)) {
                    context.progress().accept("Resuming training through epoch " + target + "…");
                    context.observer().trainingStarted(block, liveLoss(runner, valid != null, saved.configuration(), before, target));
                    long started = System.nanoTime();
                    runner.run();
                    long elapsed = System.nanoTime() - started;
                    var continued = runner.checkpoint();
                    boolean stopped = runner.snapshot().phase() == RunPhase.STOPPED;
                    if (!stopped && completedEpochs(continued) <= before)
                        throw new IllegalArgumentException("The saved stopping policy ended the run before another epoch.");
                    return trainingResult(continued, new Model(continued.model()), saved, elapsed,
                            compiler.runtimeLabel(runtime), compiler.reports(runtime), stopped);
                }
            }
        }
    }

    static long completedEpochs(RunCheckpoint checkpoint) {
        return checkpoint.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(0L);
    }

    private static Node trainingResult(RunCheckpoint saved, Model model, RunCheckpoint previous, long elapsed, String profile,
                                       List<ValuesTable> compiler, boolean stopped) {
        long resumedAfter = previous == null ? 0 : completedEpochs(previous);
        var artifact = ModelProperties.update(model.model(), properties ->
                updateTrainingProperties(properties, saved, previous != null, resumedAfter, elapsed, profile));
        var trained = new Model(artifact, model.definition(), model.structure());
        var checkpoint = new RunCheckpoint(trained.model(), saved.options(), saved.source(), saved.progress(), saved.metrics(),
                saved.validationSource(), saved.configuration());
        var value = new Checkpoint(checkpoint);
        var file = new FileOutput("Save training checkpoint…", "training.synrun", path -> RunCheckpoints.save(path, checkpoint));
        var figures = new ArrayList<Figure>(List.of(lossHistory(checkpoint, resumedAfter),
                runSummary(checkpoint, previous, saved.options().epochs(), elapsed, profile),
                trainingTiming(trained.model()), savedSettings(value)));
        figures.addAll(compiler);
        figures.add(file);
        if (!ModelFile.inputBinding(trained.model()).isBlank())
            figures.add(new FileOutput("Save bound model…", "model.synmodel", path -> Artifacts.save(path, trained.model())));
        return new Node(trained, null, figures, null,
                Map.of("model", trained, "checkpoint", value), stopped);
    }

    private static void updateTrainingProperties(Map<String, String> properties, RunCheckpoint saved, boolean resumed,
                                                 long resumedAfter, long elapsed, String profile) {
        saved.configuration().entrySet().stream().filter(entry -> entry.getKey().equals(OBJECTIVE) || entry.getKey().equals(BATCH))
                .forEach(entry -> properties.put(entry.getKey(), entry.getValue()));
        long timedAfter = resumedAfter;
        long total = elapsed;
        var timingProfile = profile;
        if (resumed) {
            long earlier = timingValue(properties, TRAINING_TIME);
            long earlierStart = timingValue(properties, TIMING_START);
            if (earlier >= 0 && earlierStart >= 0 && earlierStart <= resumedAfter && earlier <= Long.MAX_VALUE - elapsed) {
                total += earlier;
                timedAfter = earlierStart;
                if (!profile.equals(properties.get(TIMING_PROFILE))) timingProfile = "Multiple or unrecorded profiles";
            }
        }
        properties.put(EPOCHS, Long.toString(completedEpochs(saved)));
        properties.put(TRAINING_TIME, Long.toString(total));
        properties.put(TIMING_START, Long.toString(timedAfter));
        properties.put(TIMING_PROFILE, timingProfile);
    }

    private static ValuesTable runSummary(RunCheckpoint current, RunCheckpoint previous, long target, long elapsed, String profile) {
        var now = current.progress();
        var before = previous == null ? null : previous.progress();
        long initialEpoch = previous == null ? 0 : completedEpochs(previous);
        long finalEpoch = completedEpochs(current);
        long batches = now.completedBatches() - (before == null ? 0 : before.completedBatches());
        long examples = now.completedExamples() - (before == null ? 0 : before.completedExamples());
        long activeNanos = now.activeNanos() - (before == null ? 0 : before.activeNanos());
        return new ValuesTable(RUN_SUMMARY, List.of("Metric", "Value"), List.of(
                List.of("Measured on", profile),
                List.of("Target epoch", Long.toString(target)),
                List.of("Completed epochs", initialEpoch + " → " + finalEpoch),
                List.of("New training batches", Long.toString(batches)),
                List.of("Training examples processed", Long.toString(examples)),
                List.of("Active training batch time (ms)", milliseconds(activeNanos)),
                List.of("Training + validation this run (ms)", milliseconds(elapsed)),
                List.of("Average per epoch this run (ms)", finalEpoch == initialEpoch ? "—"
                        : milliseconds(elapsed / (double) (finalEpoch - initialEpoch)))));
    }

    static ValuesTable trainingTiming(ModelArtifact artifact) {
        var properties = artifact.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of);
        long total = timingValue(properties, TRAINING_TIME);
        long start = timingValue(properties, TIMING_START);
        long completed = timingValue(properties, EPOCHS);
        if (total < 0 || start < 0 || completed < start) return null;
        long measured = completed - start;
        return new ValuesTable("Training timing", List.of("Metric", "Value"), List.of(
                List.of("Measured on", properties.getOrDefault(TIMING_PROFILE, "Unrecorded")),
                List.of("Epochs completed during measurement", measured == 0 ? "0" : (start + 1) + "–" + completed),
                List.of(start == 0 ? "Total training + validation (ms)" : "Measured training + validation (ms)", milliseconds(total)),
                List.of("Average per completed epoch (ms)", measured == 0 ? "—" : milliseconds(total / (double) measured))));
    }

    private static long timingValue(Map<String, String> properties, String key) {
        try { return Long.parseLong(properties.getOrDefault(key, "-1")); }
        catch (NumberFormatException ignored) { return -1; }
    }

    static String milliseconds(double nanos) {
        return String.format(Locale.ROOT, "%.3f", nanos / 1e6);
    }

    static ValuesTable savedSettings(WorkflowValue input) {
        var run = WorkflowModels.checkpoint(input);
        var artifact = run != null ? run.model() : input instanceof Model model ? model.model() : null;
        if (artifact == null || artifact.program().training().isEmpty()) return null;

        var training = artifact.program().training().orElseThrow();
        var optimizer = training.optimizer();
        var properties = new LinkedHashMap<>(artifact.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of));
        if (run != null) properties.putAll(run.configuration());
        var rows = new ArrayList<List<String>>();
        rows.add(List.of("Objective", properties.getOrDefault(OBJECTIVE, "Captured in training program")));
        rows.add(List.of("Optimizer", optimizer instanceof Sgd ? "SGD" : optimizer.getClass().getSimpleName()));
        setting(rows, "Learning rate", optimizer.learningRate());
        setting(rows, "Weight decay", optimizer.weightDecay());
        switch (optimizer) {
            case Adam adam -> adamSettings(rows, adam.beta1(), adam.beta2(), adam.epsilon());
            case AdamW adam -> adamSettings(rows, adam.beta1(), adam.beta2(), adam.epsilon());
            case Sgd sgd -> {
                setting(rows, "Momentum", sgd.momentum());
                setting(rows, "Dampening", sgd.dampening());
                rows.add(List.of("Nesterov", sgd.nesterov() ? "Yes" : "No"));
            }
        }
        if (properties.containsKey(BATCH)) rows.add(List.of("Saved batch size", properties.get(BATCH)));
        var binding = ModelFile.inputBinding(artifact);
        if (!binding.isBlank()) rows.add(List.of("Bound input dimensions", binding));
        if (run != null) {
            rows.add(List.of("Completed epochs", Long.toString(completedEpochs(run))));
            rows.add(List.of("Planned epochs", Long.toString(run.options().epochs())));
            rows.add(List.of("Completed batches", Long.toString(run.progress().completedBatches())));
            rows.add(List.of("Validation dataset", run.validationSource().isPresent() ? "Required" : "None"));
        } else if (properties.containsKey(EPOCHS)) rows.add(List.of("Completed epochs in saved run", properties.get(EPOCHS)));
        return new ValuesTable("Saved training settings", List.of("Parameter", "Value"), rows);
    }

    private static void adamSettings(List<List<String>> rows, double beta1, double beta2, double epsilon) {
        setting(rows, "Beta 1", beta1);
        setting(rows, "Beta 2", beta2);
        setting(rows, "Epsilon", epsilon);
    }

    private static void setting(List<List<String>> rows, String key, double value) {
        rows.add(List.of(key, Double.toString(value)));
    }

    static PlotLines lossHistory(RunCheckpoint saved, long resumedAfter) {
        return lossHistory(saved.metrics().lossHistory(), saved.validationSource().isPresent(),
                saved.configuration().getOrDefault(OBJECTIVE, "Loss"), resumedAfter);
    }

    record LiveLoss(Supplier<List<LossPoint>> history, boolean validation, String objective, long resumedAfter, long target,
                    Runnable stopAfterEpoch, Runnable stop) {
        PlotLines plot(List<LossPoint> points) { return lossHistory(points, validation, objective, resumedAfter); }
    }

    private static LiveLoss liveLoss(TrainingRunner runner, boolean validation, Map<String, String> config,
                                     long resumedAfter, long target) {
        return new LiveLoss(() -> runner.snapshot().metrics().lossHistory(), validation,
                config.getOrDefault(OBJECTIVE, "Loss"), resumedAfter, target, runner::requestStopAfterEpoch, runner::requestStop);
    }

    private static PlotLines lossHistory(List<LossPoint> history, boolean validation, String objective, long resumedAfter) {
        var epochs = history.stream().mapToDouble(point -> point.epoch() + 1).toArray();
        var train = history.stream().mapToDouble(point -> point.training().orElse(Double.NaN)).toArray();
        var valid = history.stream().mapToDouble(point -> point.validation().orElse(Double.NaN)).toArray();
        var marker = resumedAfter > 0 && epochs.length > 0 && epochs[0] <= resumedAfter
                ? new DomainMarker(resumedAfter + .5, "Resumed after epoch " + resumedAfter) : null;
        return new PlotLines("Loss across epochs", epochs, validation ? List.of("Train", "Validation") : List.of("Train"),
                validation ? new double[][]{train, valid} : new double[][]{train}, "Epoch", objective, marker);
    }

    private static BatchSource resumeBatches(WorkflowValue data, BatchSourceState saved, String role, int port,
                                             ModelProgram program, Execution.Phase phase) throws IOException {
        var builder = batchBuilder(data);
        IllegalArgumentException mismatch = null;
        for (var policy : LastBatch.values()) {
            BatchSource candidate = null;
            try {
                candidate = builder.lastBatch(policy).build();
                validateBatch(port, candidate, program, phase);
                candidate.validateRestore(saved);
                return candidate;
            } catch (WorkflowRun.InputMismatch error) {
                if (candidate != null) candidate.close();
                throw error;
            } catch (IllegalArgumentException error) {
                if (candidate != null) candidate.close();
                mismatch = error;
            }
        }
        throw new IllegalArgumentException(role + " data must match the checkpoint's source, sample order and batch size.", mismatch);
    }

    private static BatchSource batches(WorkflowValue data, LastBatch last) throws IOException {
        return batchBuilder(data).lastBatch(last).build();
    }

    private static BatchSources.Builder batchBuilder(WorkflowValue input) throws IOException {
        if (input instanceof CharacterBatches data)
            return BatchSources.from(data.rows()).batchSize(data.batchSize()).ordered();
        var data = (DatasetValue) input;
        var rows = new ArrayList<List<HostValue>>();
        for (int i = 0; i < data.dataset().size(); i++) {
            var row = data.dataset().get(i);
            if (row.target() == null) throw new IllegalArgumentException("Training and validation require a target per sample.");
            var arguments = new ArrayList<>(WorkflowData.modelInputs(row, data.padding()));
            arguments.add(row.target());
            rows.add(arguments);
        }
        return BatchSources.from(io.github.pho001.synaptik.data.Datasets.memory(rows))
                .batchSize(data.batchSize()).ordered();
    }

    private static MetricValue characterLoss(Tensor logits, Tensor targets, int classes) {
        var ids = Tensor.iota(Shape.of(classes), 0, DataType.INT64);
        var oneHot = targets.expandDims(-1).equalTo(ids).cast(DataType.FLOAT32);
        var losses = logits.categoricalCrossEntropyWithLogits(oneHot, -1, LossReduction.NONE);
        return MetricValue.mean(losses, targets.notEqualTo(Tensor.scalar(ScalarValue.int64(WorkflowText.PAD))));
    }

    private static Tensor loss(Tensor predicted, Tensor target, String objective) {
        return switch (objective) {
            case "Cross entropy" -> predicted.logSoftmax(-1).mul(target).sum(-1).neg();
            case "MAE" -> predicted.sub(target).abs();
            default -> { var error = predicted.sub(target); yield error.mul(error); }
        };
    }

    private static BiFunction<Tensor, Tensor, Tensor> quantileLoss(Workflow.Block block, long count) {
        var fields = block.parameters().get("quantiles").split(",", -1);
        if (fields.length != count) throw new IllegalArgumentException("Enter one quantile per output lane.");
        var quantiles = new float[fields.length];
        for (int i = 0; i < fields.length; i++) {
            float q;
            try { q = Float.parseFloat(fields[i].strip()); }
            catch (NumberFormatException failure) { throw new IllegalArgumentException("Enter numeric quantiles.", failure); }
            if (!(q > 0 && q < 1)) throw new IllegalArgumentException("Quantiles must be strictly between zero and one.");
            quantiles[i] = q;
        }
        return (predicted, target) -> {
            var actual = target.squeeze(-1);
            var terms = new Tensor[quantiles.length];
            for (int i = 0; i < terms.length; i++) {
                var error = actual.sub(predicted.select(-1, i));
                var dtype = error.descriptor().dataType();
                var q = Tensor.scalar(ScalarValue.float32(quantiles[i])).cast(dtype);
                var qMinusOne = Tensor.scalar(ScalarValue.float32(quantiles[i] - 1)).cast(dtype);
                terms[i] = error.mul(q).maximum(error.mul(qMinusOne));
            }
            return Tensor.stack(-1, terms);
        };
    }

    static Node evaluate(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var model = WorkflowModels.model(inputs.get(0)).model();
        var data = (DatasetValue) inputs.get(1);
        var encoding = WorkflowEncoding.saved(model);
        if (encoding != null) data = (DatasetValue) encoding.align(data);
        else if (!data.words().isEmpty())
            throw new IllegalArgumentException("This model has no saved word dictionary. Train it again before evaluating text.");
        boolean classes = block.parameters().get("metric").equals("Classification");
        int examples = data.dataset().size();
        if (examples == 0) throw new IllegalArgumentException("Evaluation requires a nonempty dataset.");
        int plottedTarget = classes ? 0 : WorkflowBasic.integer(block, "plottedTarget") - 1;
        int plotCount = classes ? 0 : Math.min(examples, MAX_EVALUATION_PLOT_SAMPLES);
        var samples = new double[plotCount];
        var actual = new double[plotCount];
        var predicted = new double[plotCount];
        for (int i = 0; i < plotCount; i++)
            samples[i] = 1 + (long) i * (examples - 1) / Math.max(1, plotCount - 1);
        int nextPoint = 0;
        double squared = 0, absolute = 0;
        long values = 0, correct = 0;
        var program = model.program();
        context.observer().checkCancelled();
        var first = WorkflowData.batch(data, 0, true);
        validateSignature(1, program, Execution.Phase.INFERENCE,
                first.subList(0, first.size() - 1).stream().map(HostValue::descriptor).toList());
        try (var session = context.execution().load(model).polymorphic().compileInference()) {
            for (int from = 0; from < examples;) {
                context.observer().checkCancelled();
                int count = Math.min(examples - from, data.batchSize());
                var batch = from == 0 ? first : WorkflowData.batch(data, from, true);
                var result = session.run(batch.subList(0, batch.size() - 1)).getFirst();
                var target = batch.getLast();
                if (!result.descriptor().shape().equals(target.descriptor().shape()))
                    throw new IllegalArgumentException("Prediction and target shapes must match. Use one-hot targets for classification.");
                var prediction = WorkflowData.asFloats(result);
                var expected = WorkflowData.asFloats(target);
                if (classes) {
                    int width = Math.toIntExact(((io.github.pho001.synaptik.tensor.shape.StaticDimension)
                            target.descriptor().shape().dimension(-1)).size());
                    if (width < 2) throw new IllegalArgumentException("Classification requires at least two scores per sample.");
                    for (int i = 0; i < prediction.length; i += width) {
                        if (maximum(prediction, i, width) == maximum(expected, i, width)) correct++;
                        values++;
                    }
                } else {
                    for (int i = 0; i < prediction.length; i++) {
                        double difference = prediction[i] - (double) expected[i];
                        squared += difference * difference;
                        absolute += Math.abs(difference);
                        values++;
                    }
                    int width = expected.length / count;
                    if (width > 0 && plottedTarget >= width)
                        throw new IllegalArgumentException("Plotted target must be between 1 and " + width + ".");
                    while (nextPoint < plotCount && samples[nextPoint] <= from + count) {
                        int index = ((int) samples[nextPoint] - 1 - from) * width + plottedTarget;
                        actual[nextPoint] = width == 0 ? Double.NaN : expected[index];
                        predicted[nextPoint] = width == 0 ? Double.NaN : prediction[index];
                        nextPoint++;
                    }
                }
                from += count;
            }
        } catch (Execution.InputMismatch error) {
            throw new WorkflowRun.InputMismatch(1, error.getMessage());
        }
        if (values == 0) throw new IllegalArgumentException("The model returned no predictions.");
        var report = new ArrayList<List<String>>();
        report.add(List.of("Samples", Integer.toString(examples)));
        if (classes) report.add(List.of("Accuracy", WorkflowBasic.format(correct / (double) values)));
        else {
            report.add(List.of("Mean squared error", WorkflowBasic.format(squared / values)));
            report.add(List.of("Mean absolute error", WorkflowBasic.format(absolute / values)));
        }
        var metrics = new ValuesTable("Evaluation", List.of("Metric", "Value"), report);
        if (classes) return new Node(null, null, List.of(metrics), null);
        String title = "Actual and predicted values";
        if (plotCount < examples) title += " · " + plotCount + " of " + examples + " samples";
        var comparison = new PlotLines(title, samples, List.of("Actual", "Predicted"),
                new double[][]{actual, predicted}, "Test sample", "Target " + (plottedTarget + 1));
        return new Node(null, null, List.of(metrics, comparison), null);
    }

    private static int maximum(float[] values, int first, int width) {
        int result = first;
        for (int i = first + 1; i < first + width; i++) if (values[i] > values[result]) result = i;
        return result - first;
    }
}
