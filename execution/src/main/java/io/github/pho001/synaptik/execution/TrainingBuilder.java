package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.execution.internal.TrainingSpecialization;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.ReduceLROnPlateau;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.ParameterGroup;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;
import java.util.function.Supplier;

/**
 * Cold, caller-coordinated training configuration; compilation does not retain this builder.
 *
 * <p>The model path captures TRAINING forward, scalar objective, selected gradients and explicit model updates, plus separate read-only INFERENCE/evaluation graphs. The prebuilt-step path retains its frozen objective/optimizer/group/control choices and requires explicit initial or resumed state. Initial model values create fresh auxiliary history; resume requires every full-schema value. Runner-only configuration must finish with {@link #compileRunner()}, not {@link #compile()}.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class TrainingBuilder {
    private final Execution execution;
    private final Model model;
    private final TrainingStep source;
    private TensorDescriptor target;
    private BiFunction<Tensor, Tensor, Tensor> objective;
    private Optimizer optimizer;
    private LossScaling lossScaling;
    private List<String> parameters;
    private StateSnapshot initial;
    private StateSnapshot resume;
    private StatefulGraph inference;
    private EvaluationProgram evaluation;
    private final LinkedHashMap<String, BiFunction<Tensor, Tensor, MetricValue>> metrics = new LinkedHashMap<>();
    private ShapeBindings shapes = ShapeBindings.empty();
    private BatchSource batches;
    private BatchSource validation;
    private RunOptions runOptions;
    private ValidationMonitor monitor;
    private LearningRateSchedule learningRate;
    private ReduceLROnPlateau plateau;
    private List<ParameterGroup> parameterGroups = List.of();
    private boolean gradientAccumulation;
    private int accumulationSteps;
    private int maxSpecializations;
    private boolean initializeOnDevice;

    /**
     * Executes fresh model and auxiliary initialization once; supplied/restored values win.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return this builder configured to evaluate fresh missing initializers once on the device
     */
    public TrainingBuilder initializeOnDevice() {
        execution.runtime().checkAccess();
        initializeOnDevice = true;
        return this;
    }

    /**
     * Enables bounded concrete shape specialization, using eight retained signatures when no bound is supplied.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return this builder with the positive specialization bound recorded
     */
    public TrainingBuilder polymorphic() { return polymorphic(8); }

    /**
     * Captures once and creates a bounded cache of concrete compiled signatures; the default bound is eight.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return an owned training session with bounded concrete signature reuse
     */
    public TrainingSession compilePolymorphic() { return polymorphic().compile(); }

    /**
     * Captures once and creates a bounded cache of concrete compiled signatures; the default bound is eight.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param maxSpecializations positive upper bound on retained concrete compiled signatures; eviction releases code leases, not logical training state
     * @return an owned training session with bounded concrete signature reuse
     */
    public TrainingSession compilePolymorphic(int maxSpecializations) {
        return polymorphic(maxSpecializations).compile();
    }

    /**
     * Enables bounded concrete shape specialization, using eight retained signatures when no bound is supplied.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param maxSpecializations positive upper bound on retained concrete compiled signatures; eviction releases code leases, not logical training state
     * @return this builder with the positive specialization bound recorded
     */
    public TrainingBuilder polymorphic(int maxSpecializations) {
        if (maxSpecializations <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        this.maxSpecializations = maxSpecializations;
        return this;
    }

    TrainingBuilder(Execution execution, Model model) {
        this.execution = Objects.requireNonNull(execution, "execution");
        this.model = Objects.requireNonNull(model, "model");
        this.source = null;
    }

    TrainingBuilder(Execution execution, TrainingStep step) {
        this.execution = Objects.requireNonNull(execution, "execution");
        this.source = Objects.requireNonNull(step, "step");
        this.model = null;
    }

    /**
     * The callback receives prediction followed by target, outside any ambient autocast.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param target logical descriptor for the additional target input appended after model inputs
     * @param objective symbolic callback receiving prediction then target outside ambient autocast and returning a floating rank-zero objective
     * @return this builder with target descriptor and prediction/target callback recorded
     */
    public TrainingBuilder objective(TensorDescriptor target, BiFunction<Tensor, Tensor, Tensor> objective) {
        requireModel();
        if (model.outputDescriptors().size() != 1) {
            throw new IllegalArgumentException("The simple objective requires a single-output Model");
        }
        this.target = Objects.requireNonNull(target, "target");
        this.objective = Objects.requireNonNull(objective, "objective");
        return this;
    }

    /**
     * Captures one TRAINING and one INFERENCE metric publication, outside ambient autocast.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param name exact nonblank publication or state-entry name; names are not pattern-matched
     * @param callback symbolic callback receiving prediction then target, returning a scalar metric total/count pair outside ambient autocast
     * @return this builder with the uniquely named training/evaluation total-count callback recorded
     */
    public TrainingBuilder metric(String name, BiFunction<Tensor, Tensor, MetricValue> callback) {
        requireModel();
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(callback, "callback");
        if (name.isBlank()) throw new IllegalArgumentException("Metric name must not be blank");
        if (metrics.putIfAbsent(name, callback) != null) {
            throw new IllegalArgumentException("Duplicate metric name: " + name);
        }
        return this;
    }

    /**
     * Configures the default optimizer for selected paths not assigned to an override group.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return this builder with its default optimizer recorded
     */
    public TrainingBuilder optimizer(Optimizer optimizer) {
        requireModel();
        this.optimizer = Objects.requireNonNull(optimizer, "optimizer");
        return this;
    }

    /**
     * Configures dynamic selected-gradient finite checks and persisted scale/history; forward overflow is not repaired.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     * @return this builder with its dynamic scale policy recorded
     */
    public TrainingBuilder lossScaling(LossScaling lossScaling) {
        requireModel();
        this.lossScaling = Objects.requireNonNull(lossScaling, "lossScaling");
        return this;
    }

    /**
     * Captures the runtime schedule once; prebuilt steps already have a frozen schedule.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param schedule frozen native factor policy indexed by accepted optimizer updates
     * @return this builder with the native factor policy recorded
     */
    public TrainingBuilder learningRate(LearningRateSchedule schedule) {
        requireModel();
        this.learningRate = Objects.requireNonNull(schedule, "schedule");
        return this;
    }

    /**
     * Selects or exposes the ordered exact model parameter paths owned by the optimizer.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @return this builder with its exact ordered trainable selection recorded
     */
    public TrainingBuilder parameters(List<String> parameters) {
        requireModel();
        this.parameters = List.copyOf(parameters);
        return this;
    }

    /**
     * Assigns ordered optimizer overrides to selected parameters; prebuilt groups are frozen.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param groups ordered disjoint optimizer overrides; ungrouped selected parameters keep the default optimizer
     * @return this builder with its ordered disjoint optimizer overrides replaced
     */
    public TrainingBuilder parameterGroups(List<ParameterGroup> groups) {
        requireModel();
        this.parameterGroups = List.copyOf(groups);
        return this;
    }

    /**
     * Appends one disjoint optimizer override; ungrouped selected paths retain the default optimizer.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param group one disjoint optimizer override whose paths must already be selected for training
     * @return this builder with the additional optimizer override appended
     */
    public TrainingBuilder parameterGroup(ParameterGroup group) {
        requireModel();
        var groups = new ArrayList<>(parameterGroups);
        groups.add(Objects.requireNonNull(group, "group"));
        this.parameterGroups = List.copyOf(groups);
        return this;
    }

    /**
     * Captures manual SUM-gradient controls without configuring a batch runner.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return this builder configured with persistent SUM-gradient controls
     */
    public TrainingBuilder gradientAccumulation() {
        requireModel();
        gradientAccumulation = true;
        return this;
    }

    /**
     * Runner-only microbatch window; even one explicitly enables Model accumulation support.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param steps positive number of microbatches in a runner application window
     * @return this builder with the explicit run control recorded
     */
    public TrainingBuilder accumulationSteps(int steps) {
        if (steps <= 0) throw new IllegalArgumentException("Accumulation steps must be positive");
        if (source != null && source.accumulationClear().isEmpty()) {
            throw new IllegalStateException("A prebuilt step requires frozen gradient accumulation support");
        }
        accumulationSteps = steps;
        if (model != null) gradientAccumulation = true;
        if (runOptions != null) runOptions = runOptions.accumulationSteps(steps);
        return this;
    }

    /**
     * Initializes fresh optimizer/scaler slots from exactly the model schema.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param modelValues detached values with exactly the model schema; auxiliary training history is initialized afresh
     * @return this builder with fresh exact-schema model values recorded
     */
    public TrainingBuilder initialState(StateSnapshot modelValues) {
        if (resume != null) throw new IllegalStateException("initialState and resume are mutually exclusive");
        this.initial = Objects.requireNonNull(modelValues, "modelValues");
        return this;
    }

    /**
     * Uses every checkpoint bit, including optimizer/scaler state; configuration is not restored.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param fullTrainingValues detached complete training values, including optimizer/scaler/schedule/accumulation slots; exact schema is required
     * @return this builder with full exact-schema training values recorded
     */
    public TrainingBuilder resume(StateSnapshot fullTrainingValues) {
        if (initial != null) throw new IllegalStateException("initialState and resume are mutually exclusive");
        this.resume = Objects.requireNonNull(fullTrainingValues, "fullTrainingValues");
        return this;
    }

    /**
     * Supplies optional read-only inference for a prebuilt TrainingStep.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param inference read-only frozen inference graph using an exact subset of the training state schema
     * @return a cold inference builder, or this training builder with its read-only graph recorded
     */
    public TrainingBuilder inference(StatefulGraph inference) {
        if (source == null) throw new IllegalStateException("Model inference is captured automatically");
        this.inference = Objects.requireNonNull(inference, "inference");
        return this;
    }

    /**
     * Supplies a frozen read-only evaluation program for a prebuilt TrainingStep.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param evaluation frozen read-only inference-mode metric program for validation
     * @return this builder with a frozen read-only metric program recorded
     */
    public TrainingBuilder evaluation(EvaluationProgram evaluation) {
        if (source == null) throw new IllegalStateException("Model evaluation is captured automatically");
        this.evaluation = Objects.requireNonNull(evaluation, "evaluation");
        return this;
    }

    /**
     * Fixes named dimensions for lowering and subsequent concrete-signature admission.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param shapes fixed named-dimension bindings used during concrete lowering and specialization admission
     * @return this builder with fixed named dimensions recorded
     */
    public TrainingBuilder shapes(ShapeBindings shapes) {
        this.shapes = Objects.requireNonNull(shapes, "shapes");
        return this;
    }

    /**
     * Borrows a source at epoch zero, before its first committed batch.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param batches borrowed training source at its pristine initial cursor; all declared signatures must match the training ABI
     * @return this builder borrowing the supplied unconsumed training source
     */
    public TrainingBuilder batches(BatchSource batches) {
        this.batches = Objects.requireNonNull(batches, "batches");
        return this;
    }

    /**
     * Borrows an independent validation source; requires explicit evaluation metrics.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param validation independent borrowed validation source whose inputs match the frozen inference-mode evaluation ABI
     * @return this builder borrowing the independent validation source
     */
    public TrainingBuilder validation(BatchSource validation) {
        this.validation = Objects.requireNonNull(validation, "validation");
        return this;
    }

    /**
     * Total target epochs for compileRunner; explicit rather than an implicit one-epoch run.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     * @return this builder with the explicit run control recorded
     */
    public TrainingBuilder epochs(long epochs) {
        this.runOptions = RunOptions.epochs(epochs);
        if (monitor != null) runOptions = runOptions.monitor(monitor);
        if (plateau != null) runOptions = runOptions.reduceOnPlateau(plateau);
        if (accumulationSteps != 0) runOptions = runOptions.accumulationSteps(accumulationSteps);
        return this;
    }

    /**
     * Tracks completed validation metrics without restoring best weights.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param policy matching named completed-validation strict-improvement policy, including optional patience and best-checkpoint destination
     * @return this builder with the explicit run control recorded
     */
    public TrainingBuilder monitor(ValidationMonitor policy) {
        this.monitor = Objects.requireNonNull(policy, "policy");
        if (runOptions != null) runOptions = runOptions.monitor(policy);
        return this;
    }

    /**
     * Reduces the runtime base rate independently of early-stopping patience.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param policy matching named completed-validation reduction policy, independent of early stopping and native factor indexing
     * @return this builder with the explicit run control recorded
     */
    public TrainingBuilder reduceOnPlateau(ReduceLROnPlateau policy) {
        this.plateau = Objects.requireNonNull(policy, "policy");
        if (runOptions != null) runOptions = runOptions.reduceOnPlateau(policy);
        return this;
    }

    /**
     * Captures/compiles once and transfers the resulting session directly to its runner.
     * No artifact, state readback or second upload is involved. The runtime/source stay borrowed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return an owned runner containing the directly transferred compiled session
     */
    public TrainingRunner compileRunner() {
        if (batches == null || runOptions == null) {
            throw new IllegalStateException("A training runner requires batches and epochs");
        }
        if (validation != null) {
            if (validation == batches) throw new IllegalArgumentException("Validation requires an independent source");
            if (model != null ? metrics.isEmpty() : evaluation == null) {
                throw new IllegalStateException("Validation requires evaluation metrics");
            }
        }
        if (monitor != null) {
            if (validation == null) throw new IllegalStateException("Monitoring requires validation");
            if (!(model != null ? metrics.containsKey(monitor.metric()) : evaluation.metrics().contains(monitor.metric()))) {
                throw new IllegalArgumentException("Unknown validation monitor metric: " + monitor.metric());
            }
        }
        if (plateau != null) {
            if (validation == null) throw new IllegalStateException("ReduceLROnPlateau requires validation");
            if (!(model != null ? metrics.containsKey(plateau.metric()) : evaluation.metrics().contains(plateau.metric()))) {
                throw new IllegalArgumentException("Unknown validation plateau metric: " + plateau.metric());
            }
            if (source != null && source.learningRate().isEmpty()) {
                throw new IllegalStateException("ReduceLROnPlateau requires a prebuilt step with runtime learning rate support");
            }
            Optimizer configured = model != null ? optimizer : source.optimizer();
            if (configured != null && plateau.minRate() > configured.learningRate()) {
                throw new IllegalArgumentException("Plateau minimum rate exceeds the optimizer's initial learning rate");
            }
        }
        TrainingSession session = compileSession();
        try {
            return validation == null ? TrainingRunner.create(session, batches, runOptions)
                    : TrainingRunner.create(session, batches, validation, runOptions);
        } catch (RuntimeException | Error failure) {
            closeOnFailure(session, failure);
            throw failure;
        }
    }

    /**
     * Captures and compiles the configured computation, returning ownership of its code/state lease to the caller.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the owned compiled function/session, borrowing its runtime
     */
    public TrainingSession compile() {
        if (batches != null || validation != null || runOptions != null || monitor != null || plateau != null
                || accumulationSteps != 0) {
            throw new IllegalStateException("Batch/epoch/monitor/plateau/accumulationSteps configuration requires compileRunner, not compile");
        }
        return compileSession();
    }

    private TrainingSession compileSession() {
        var runtime = execution.runtime();
        synchronized (runtime) {
            runtime.checkAccess();
            TrainingStep step = source;
            StatefulGraph inferenceGraph = inference;
            EvaluationProgram evaluationProgram = evaluation;
            if (model != null) {
                if (objective == null || optimizer == null) {
                    throw new IllegalStateException("Model training requires objective and optimizer");
                }
                validateParameterGroups();
                List<Tensor> data = model.inputDescriptors().stream().map(Tensor::input).toList();
                var training = model.forward(data, ForwardMode.TRAINING);
                Tensor targetInput = Tensor.input(target);
                Tensor loss = Autocast.disabled().call(() -> objective.apply(training.outputs().getFirst(), targetInput));
                var trainingInputs = new ArrayList<>(data);
                trainingInputs.add(targetInput);
                var request = new TrainingRequest(loss, trainingInputs, model.schema(), model.stateInputs(),
                        parameters == null ? model.trainableParameters() : parameters, training.updates(), Optional.ofNullable(lossScaling))
                        .withMetrics(captureMetrics(training.outputs().getFirst(), targetInput));
                request = request.withParameterGroups(parameterGroups);
                if (gradientAccumulation) request = request.withGradientAccumulation();
                if (learningRate != null || plateau != null) {
                    request = request.withLearningRate(learningRate != null ? learningRate : LearningRateSchedule.constant());
                }
                step = switch (optimizer) {
                    case Sgd sgd -> TrainingStep.sgd(request, sgd, execution.trace());
                    case AdamW adamW -> TrainingStep.adamW(request, adamW, execution.trace());
                    case Adam adam -> TrainingStep.adam(request, adam, execution.trace());
                };
                var inferenceInputs = new ArrayList<>(data);
                for (var entry : model.schema().entries()) inferenceInputs.add(model.stateInputs().get(entry.name()));
                var predictions = model.forward(data, ForwardMode.INFERENCE).outputs();
                inferenceGraph = StateCapture.capture(CaptureRequest.forward(predictions).withInputs(inferenceInputs),
                        model.schema(), model.stateInputs(), Map.of(), execution.trace());
                if (!metrics.isEmpty()) {
                    var publications = new ArrayList<Tensor>(2 * metrics.size());
                    for (var metric : captureMetrics(predictions.getFirst(), targetInput).values()) {
                        publications.add(metric.total());
                        publications.add(metric.count());
                    }
                    // Keep pair positions even when callbacks share totals or exact count tensors.
                    var published = new IdentityHashMap<Tensor, Boolean>();
                    for (int i = 0; i < publications.size(); i++) {
                        Tensor value = publications.get(i);
                        if (published.put(value, Boolean.TRUE) != null) {
                            publications.set(i, value.reshape(value.descriptor().shape()));
                        }
                    }
                    var evaluationInputs = new ArrayList<>(trainingInputs);
                    for (var entry : model.schema().entries()) {
                        evaluationInputs.add(model.stateInputs().get(entry.name()));
                    }
                    var graph = StateCapture.capture(CaptureRequest.forward(publications).withInputs(evaluationInputs),
                            model.schema(), model.stateInputs(), Map.of(), execution.trace());
                    evaluationProgram = new EvaluationProgram(graph, List.copyOf(metrics.keySet()));
                }
            }
            if (batches != null && maxSpecializations == 0
                    && TrainingSpecialization.required(step.graph(), inferenceGraph,
                    evaluationProgram == null ? null : evaluationProgram.graph(), shapes, batches, validation)) {
                maxSpecializations = 8;
            }
            if (resume == null && initial == null && model == null) {
                throw new IllegalStateException("A TrainingStep requires explicit initialState or resume values");
            }
            Supplier<DeviceState> initialization;
            if (resume != null) {
                if (!step.schema().equals(resume.schema())) {
                    throw new IllegalArgumentException("Resume values must exactly match the training schema");
                }
                initialization = () -> runtime.uploadState(resume);
            } else if (initializeOnDevice) {
                TrainingStep capturedStep = step;
                initialization = () -> DeviceInitialization.create(execution, capturedStep.schema(),
                        capturedStep.modelSchema(), model == null ? Map.of() : model.initializations(),
                        initial, capturedStep.initialAuxiliaryState());
            } else {
                StateSnapshot values = step.initialState(initial != null ? initial : model.initialState());
                initialization = () -> runtime.uploadState(values);
            }
            if (inferenceGraph != null) validateInference(step, inferenceGraph);
            if (evaluationProgram != null) validateInference(step, evaluationProgram.graph());
            var metadata = new TrainingProgram(step.graph(), step.modelSchema(), step.optimizer(),
                    step.parameters(), step.lossScaling(), step.metrics(), step.learningRate(),
                    step.parameterGroups(), step.accumulationClear());
            ModelProgram program = inferenceGraph == null ? null
                    : new ModelProgram(inferenceGraph, Optional.of(metadata), shapes.dimensions(),
                            Optional.ofNullable(evaluationProgram),
                            model == null ? Optional.empty() : Optional.of(model.structure()));
            if (maxSpecializations != 0) {
                DeviceState state = initialization.get();
                try {
                    return new TrainingSession(runtime, null, null, null, state, metadata, program,
                            evaluationProgram, execution.trace(), shapes, maxSpecializations);
                } catch (RuntimeException | Error failure) {
                    closeOnFailure(state, failure);
                    throw failure;
                }
            }
            var trainingModule = execution.runtime().lower(step.graph(), shapes, execution.trace());
            var inferenceModule = inferenceGraph == null ? null
                    : execution.runtime().lower(inferenceGraph, shapes, execution.trace());
            var evaluationModule = evaluationProgram == null ? null
                    : execution.runtime().lower(evaluationProgram.graph(), shapes, execution.trace());
            StatefulFunction trainingCode = null;
            StatefulFunction inferenceCode = null;
            StatefulFunction evaluationCode = null;
            DeviceState state = null;
            try {
                trainingCode = runtime.compile(trainingModule);
                if (inferenceModule != null) inferenceCode = runtime.compile(inferenceModule);
                if (evaluationModule != null) evaluationCode = runtime.compile(evaluationModule);
                state = initialization.get();
                return new TrainingSession(runtime, trainingCode, inferenceCode, evaluationCode, state, metadata, program,
                        evaluationProgram, execution.trace());
            } catch (RuntimeException | Error failure) {
                closeOnFailure(state, failure);
                closeOnFailure(evaluationCode, failure);
                closeOnFailure(inferenceCode, failure);
                closeOnFailure(trainingCode, failure);
                throw failure;
            }
        }
    }

    private void validateParameterGroups() {
        List<String> selected = parameters == null ? model.trainableParameters() : parameters;
        var available = new HashSet<>(model.parameters());
        var selectedPaths = new HashSet<String>();
        for (String path : selected) {
            if (!available.contains(path) || !selectedPaths.add(path)) {
                throw new IllegalArgumentException("Unknown or duplicate parameter: " + path);
            }
        }
        var assigned = new HashSet<String>();
        for (ParameterGroup group : parameterGroups) {
            for (String path : group.paths()) {
                if (!selectedPaths.contains(path) || !assigned.add(path)) {
                    throw new IllegalArgumentException("Unknown, unselected or multiply grouped parameter: " + path);
                }
            }
        }
    }

    private Map<String, MetricValue> captureMetrics(Tensor prediction, Tensor target) {
        return Autocast.disabled().call(() -> {
            var publications = new LinkedHashMap<String, MetricValue>();
            for (var metric : metrics.entrySet()) {
                publications.put(metric.getKey(), Objects.requireNonNull(metric.getValue().apply(prediction, target),
                        "metric callback result: " + metric.getKey()));
            }
            return publications;
        });
    }

    private static void validateInference(TrainingStep step, StatefulGraph graph) {
        for (var binding : graph.bindings()) {
            if (binding.updateIndex().isPresent()) throw new IllegalArgumentException("Inference must not update state");
        }
        for (var entry : graph.schema().entries()) {
            if (!entry.equals(step.schema().entry(entry.name()))) {
                throw new IllegalArgumentException("Inference state must be an exact subset of training state: " + entry.name());
            }
        }
    }

    private void requireModel() {
        if (model == null) throw new IllegalStateException("Configure a prebuilt TrainingStep before supplying it");
    }

    private static void closeOnFailure(AutoCloseable resource, Throwable failure) {
        if (resource == null) return;
        try { resource.close(); }
        catch (Throwable cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
    }
}
