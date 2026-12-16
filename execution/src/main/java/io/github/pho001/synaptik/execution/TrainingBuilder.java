package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelProgram;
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
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.ParameterGroup;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.function.BiFunction;
import java.util.function.Supplier;

/**
 * Cold, caller-coordinated training configuration; compilation does not retain this builder.
 *
 * <p>The model path captures TRAINING forward, scalar objective, selected gradients and explicit model updates, plus separate read-only INFERENCE/evaluation graphs. The prebuilt-step path retains its frozen objective/optimizer/group/control choices and requires explicit initial or resumed state. Initial model values create fresh auxiliary history; resume requires every full-schema value. The builder does not own batch sources or configure epochs.</p>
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
    private LearningRateSchedule learningRate;
    private List<ParameterGroup> parameterGroups = List.of();
    private boolean gradientAccumulation;
    private int maxSpecializations = StatefulSpecializations.DEFAULT_CACHE_LIMIT;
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
     * Limits the number of retained variants per graph when training needs specialization (default eight).
     * This does not select a compilation mode or discard training state on eviction.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param maxSpecializations positive upper bound on retained variants per graph
     * @return this builder with the cache capacity set
     */
    public TrainingBuilder specializationLimit(int maxSpecializations) {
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
     * Initializes fresh optimizer/scaler slots and retains every required model value.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param modelValues detached values matching the model's schema or, for a prebuilt step,
     *                    {@link TrainingStep#initialModelSchema()}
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
     * Required capabilities of one compiled step, independent of batches and run scheduling.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param gradientAccumulation whether persistent SUM-gradient controls must be available
     * @param minimumMutableRate if present, requires a runtime-mutable base rate whose initial value is at least this floor
     * @param evaluationMetrics if present, requires an evaluation graph exposing all listed names; an empty list accepts any evaluation metrics
     * @param exportable whether an inference graph is required to export a model or checkpoint
     */
    public record CompileRequirements(boolean gradientAccumulation, OptionalDouble minimumMutableRate,
                                      Optional<List<String>> evaluationMetrics, boolean exportable) {
        private static final CompileRequirements NONE = new CompileRequirements(
                false, OptionalDouble.empty(), Optional.empty(), false);

        /**
         * Creates immutable capability requirements for a single step.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
         * @param gradientAccumulation whether persistent SUM-gradient controls are required
         * @param minimumMutableRate optional finite nonnegative floor for a mutable initial base rate
         * @param evaluationMetrics optional copied list of required evaluation metric names
         * @param exportable whether the step must support model and checkpoint export
         */
        public CompileRequirements {
            Objects.requireNonNull(minimumMutableRate, "minimumMutableRate");
            if (minimumMutableRate.isPresent()) {
                double floor = minimumMutableRate.getAsDouble();
                if (!Double.isFinite(floor) || floor < 0) throw new IllegalArgumentException("Invalid minimum mutable rate");
            }
            evaluationMetrics = evaluationMetrics.map(List::copyOf);
        }
    }

    /**
     * Opens a training session. Graphs with unbound inputs or runtime shape requirements
     * use bounded specialization as concrete inputs arrive.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the owned compiled function/session, borrowing its runtime
     */
    public TrainingSession compile() {
        return compile(CompileRequirements.NONE);
    }

    /**
     * Opens a step with the required controls without mutating this builder. Missing controls are
     * added only when capturing a model; a prebuilt step must already support them.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param requirements capabilities the compiled step must provide
     * @return the owned compiled session, borrowing its runtime
     */
    public TrainingSession compile(CompileRequirements requirements) {
        Objects.requireNonNull(requirements, "requirements");
        var runtime = execution.runtime();
        return runtime.withOperation(() -> {
            validateRequirements(requirements);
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
                if (gradientAccumulation || requirements.gradientAccumulation()) request = request.withGradientAccumulation();
                if (learningRate != null) {
                    request = request.withLearningRate(learningRate);
                } else if (requirements.minimumMutableRate().isPresent()) {
                    request = request.withLearningRate(LearningRateSchedule.constant());
                }
                step = TrainingStep.capture(request, optimizer, execution.trace());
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
                    var evaluationInputs = new ArrayList<>(trainingInputs);
                    for (var entry : model.schema().entries()) {
                        evaluationInputs.add(model.stateInputs().get(entry.name()));
                    }
                    var graph = StateCapture.capture(CaptureRequest.forward(publications).withInputs(evaluationInputs),
                            model.schema(), model.stateInputs(), Map.of(), execution.trace());
                    evaluationProgram = new EvaluationProgram(graph, List.copyOf(metrics.keySet()));
                }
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
                        capturedStep.initialModelSchema(), model == null ? Map.of() : model.initializations(),
                        initial, capturedStep.initialAuxiliaryState());
            } else {
                StateSnapshot values = step.initialState(initial != null ? initial : model.initialState());
                initialization = () -> runtime.uploadState(values);
            }
            if (inferenceGraph != null) validateInference(step, inferenceGraph);
            if (evaluationProgram != null) validateInference(step, evaluationProgram.graph());
            ModelProgram program = inferenceGraph == null ? null
                    : new ModelProgram(inferenceGraph, Optional.of(step), shapes.dimensions(),
                            Optional.ofNullable(evaluationProgram),
                            model == null ? Optional.empty() : Optional.of(model.structure()));
            return TrainingSession.open(execution, step, program, evaluationProgram, shapes, maxSpecializations, initialization);
        });
    }

    private void validateRequirements(CompileRequirements requirements) {
        if (source != null && requirements.exportable() && inference == null) {
            throw new IllegalArgumentException("Export requires an inference graph for the prebuilt step");
        }
        if (source != null && requirements.gradientAccumulation() && source.accumulationClear().isEmpty()) {
            throw new IllegalArgumentException("Accumulation requires a prebuilt step with gradient accumulation support");
        }
        var minimum = requirements.minimumMutableRate();
        if (minimum.isPresent()) {
            if (source != null && source.learningRate().isEmpty()) {
                throw new IllegalArgumentException("A mutable rate requires a prebuilt step with runtime learning rate support");
            }
            Optimizer configured = source == null ? optimizer : source.optimizer();
            if (configured != null && minimum.getAsDouble() > configured.learningRate()) {
                throw new IllegalArgumentException("Required minimum exceeds the optimizer's initial learning rate");
            }
        }
        if (requirements.evaluationMetrics().isPresent()) {
            var names = source == null ? metrics.keySet() : evaluation == null ? List.of() : evaluation.metrics();
            if (names.isEmpty()) throw new IllegalArgumentException("Validation requires a captured evaluation program");
            for (String required : requirements.evaluationMetrics().orElseThrow()) {
                if (!names.contains(required)) throw new IllegalArgumentException("Unknown evaluation metric: " + required);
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
}
