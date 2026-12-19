package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSpan;
import io.github.pho001.synaptik.training.internal.MetricAbi;
import io.github.pho001.synaptik.training.internal.StatePaths;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;

import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * A backend-independent, Tensor-free optimizer state transition. User forward outputs are loss
 * followed by optional named metric total/count pairs, then optional next learning-rate factor and
 * accepted update count; parameter and optimizer updates are internal named state publications.
 * Capture performs one ordinary reverse-mode pass, not numerical execution. Runtime schedules
 * store their base and next factor alongside optimizer state. Rebuilding a raw value checkpoint
 * requires the same optimizer, loss-scaling and schedule configuration. The public loss is unscaled.
 * Derivative and optimizer assembly suspend autocast; the constructed forward retains its actual types.
 *
 * <p>Capture freezes the selected objective, groups, schedule and optimizer updates after coefficient conversion checks in each working dtype. Loss scaling guards selected optimizer acceptance, not explicit model updates. Gradient accumulation stores SUMs. Forward publications are pre-update objective, ordered metric total/count pairs, then configured committed control telemetry. Fresh-state initialization and full exact continuation have different invariants.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
 * <p>The execution module's {@code TrainingSession} runs a captured step without rebuilding it.</p>
 *
 * @param graph frozen training graph, full generated state and ordered publications
 * @param modelSchema exact model-state subset, excluding generated optimizer/training namespaces
 * @param optimizer immutable optimizer policy describing already captured equations
 * @param parameters nonempty unique ordered selected static floating PARAMETER paths, copied
 * @param lossScaling optional frozen scaling policy matching graph slots
 * @param metrics ordered unique nonblank metric names; publications after scalar loss are total/count pairs
 * @param learningRate optional captured schedule policy requiring matching slots and publications
 * @param parameterGroups copied nonoverlapping groups whose paths belong to selected parameters
 * @param accumulationClear optional frozen clear graph matching full state and accumulation-mode ABI
 */
public record TrainingStep(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                           List<String> parameters, Optional<LossScaling> lossScaling, List<String> metrics,
                           Optional<LearningRateSchedule> learningRate, List<ParameterGroup> parameterGroups,
                           Optional<StatefulGraph> accumulationClear) {
    /**
     * Validates parameter selection, metric publications and configured generated-state relationships
     * for an already frozen graph. Does not rebuild the graph or verify numerical coefficients
     * inside its equations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
     * @param graph frozen training graph and complete generated state schema
     * @param modelSchema exact model-state subset excluding generated namespaces
     * @param optimizer policy matching the captured optimizer equations
     * @param parameters copied ordered unique selected floating static PARAMETER paths
     * @param lossScaling optional frozen scaling policy matching generated slots
     * @param metrics ordered unique nonblank total/count metric names after scalar loss
     * @param learningRate optional captured schedule with matching state and publications
     * @param parameterGroups copied nonoverlapping selected-path groups
     * @param accumulationClear optional frozen clear graph with compatible full state/mode ABI
     * @throws IllegalArgumentException if schema, selected paths, loss/metric ABI or optional metadata disagree
     */
    public TrainingStep {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(modelSchema, "modelSchema");
        Objects.requireNonNull(optimizer, "optimizer");
        parameters = List.copyOf(parameters);
        Objects.requireNonNull(lossScaling, "lossScaling");
        metrics = MetricAbi.names(metrics);
        Objects.requireNonNull(learningRate, "learningRate");
        parameterGroups = List.copyOf(parameterGroups);
        Objects.requireNonNull(accumulationClear, "accumulationClear");

        for (var entry : modelSchema.entries()) {
            if (!entry.equals(graph.schema().entry(entry.name()))) {
                throw new IllegalArgumentException("state schema entry differs: " + entry.name());
            }
        }
        if (parameters.isEmpty()) throw new IllegalArgumentException("training requires selected parameters");
        var selected = new HashSet<String>();
        for (String name : parameters) {
            if (!selected.add(name)) throw new IllegalArgumentException("duplicate selected parameter: " + name);
            var entry = modelSchema.entry(name);
            if (entry.role() != StateRole.PARAMETER || !entry.descriptor().dataType().isFloating()
                    || !entry.descriptor().shape().isFullyStatic()) {
                throw new IllegalArgumentException("selected state must be floating static PARAMETER state: " + name);
            }
        }
        if (!parameterGroups.isEmpty()) {
            var grouped = new HashSet<String>();
            for (ParameterGroup group : parameterGroups) {
                for (String name : group.paths()) {
                    if (!selected.contains(name)) throw new IllegalArgumentException("group path is not selected: " + name);
                    if (!grouped.add(name)) throw new IllegalArgumentException("overlapping parameter group: " + name);
                }
            }
        }

        boolean scheduled = learningRate.isPresent();
        boolean accumulation = accumulationClear.isPresent();
        TrainingState.validateGeneratedState(graph, modelSchema, optimizer, parameters, parameterGroups,
                lossScaling.isPresent(), scheduled, accumulation);
        int telemetry = (scheduled ? 1 : 0) + (accumulation ? 1 : 0) + (scheduled || accumulation ? 1 : 0);
        MetricAbi.requirePairs(graph, metrics, 1, telemetry);
        if (scheduled || accumulation) {
            int offset = 1 + 2 * metrics.size();
            if (scheduled) {
                requireTelemetry(graph, LearningRateState.FACTOR_STATE, offset++);
                requireTelemetry(graph, LearningRateState.stepState(optimizer), offset++);
            }
            if (accumulation) {
                requireTelemetry(graph, AccumulationState.PENDING_STATE, offset++);
                if (!scheduled) requireTelemetry(graph, LearningRateState.stepState(optimizer), offset);
                requireModeInput(graph);
                requireClear(graph, accumulationClear.orElseThrow());
            }
        }
        var captured = graph.graph();
        var loss = captured.graph().value(captured.forwardOutputs().getFirst()).descriptor();
        if (!loss.dataType().isFloating() || loss.shape().rank() != 0) {
            throw new IllegalArgumentException("training loss must be a floating scalar");
        }
    }

    /**
     * Differentiates the objective and freezes optimizer updates without emitting capture traces.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request objective, ordered inputs, named model state, selected parameters and training controls
     * @param optimizer default optimizer; explicit group overrides in the request take precedence
     * @return a tensor-free training step with coefficients validated in each working dtype
     */
    public static TrainingStep capture(TrainingRequest request, Optimizer optimizer) {
        return capture(request, optimizer, TraceContext.disabled());
    }

    /**
     * Differentiates the objective and freezes optimizer updates. An enabled context records one
     * CAPTURE span covering differentiation, update construction and structural capture.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request objective, ordered inputs, named model state, selected parameters and training controls
     * @param optimizer default optimizer; explicit group overrides in the request take precedence
     * @param trace synchronous context for this capture
     * @return a tensor-free training step with coefficients validated in each working dtype
     */
    public static TrainingStep capture(TrainingRequest request, Optimizer optimizer, TraceContext trace) {
        Objects.requireNonNull(trace, "trace");
        TraceSpan span = trace.start(TracePhase.CAPTURE);
        TrainingStep step;
        try {
            step = build(Objects.requireNonNull(request, "request"), Objects.requireNonNull(optimizer, "optimizer"));
        } catch (RuntimeException | Error failure) {
            if (span != null) span.failure(failure);
            throw failure;
        }
        if (span != null) {
            var captured = step.graph().graph().graph();
            span.success(new TracePayload.Graph(captured.inputs().size(), captured.nodes().size(),
                    captured.outputs().size()));
        }
        return step;
    }

    /**
     * Returns the frozen stateful training graph, including objective, updates, and optional metric/control publications.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the frozen stateful graph, including selected updates and optional metric/control publications
     */
    public StatefulGraph graph() {
        return graph;
    }

    /**
     * Returns the complete named schema represented by this step/session, including generated training slots where applicable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the complete exact named state schema represented by this object
     */
    public StateSchema schema() {
        return graph.schema();
    }

    /**
     * Returns only original model declarations, excluding optimizer/scaler/schedule/accumulation slots.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return original model entries without generated optimizer/control slots
     */
    public StateSchema modelSchema() {
        return modelSchema;
    }

    /**
     * Returns the frozen default optimizer configuration used to construct this graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the frozen default optimizer coefficients, not the current scheduled effective rate
     */
    public Optimizer optimizer() {
        return optimizer;
    }

    /**
     * Returns ordered exact parameter paths optimized by this frozen graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return immutable ordered exact parameter paths optimized by this graph
     */
    public List<String> parameters() {
        return parameters;
    }

    /**
     * Returns the optional frozen dynamic loss-scaling policy captured into this graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the optional frozen scale policy, separate from the persisted current scale/history
     */
    public Optional<LossScaling> lossScaling() {
        return lossScaling;
    }

    /**
     * Ordered names for the total/count pairs following loss in forward publications.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return immutable ordered metric names following the objective in total/count publication pairs
     */
    public List<String> metrics() { return metrics; }

    /**
     * Configures or exposes the frozen native factor policy; its base and factor live in runtime state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the optional frozen native factor policy
     */
    public Optional<LearningRateSchedule> learningRate() { return learningRate; }

    /**
     * Returns immutable ordered optimizer overrides frozen into the graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return immutable ordered optimizer overrides frozen into this graph
     */
    public List<ParameterGroup> parameterGroups() { return parameterGroups; }

    /**
     * Returns the optional frozen state-only graph that clears pending SUM buffers and count.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return the optional state-only graph clearing pending SUM gradients and their count
     */
    public Optional<StatefulGraph> accumulationClear() { return accumulationClear; }

    /**
     * Copies the exact model bits and initializes generated slots to zero, except the configured
     * initial loss scale and runtime learning-rate base/factor. FLOAT16/BFLOAT16/FLOAT32/FLOAT64
     * optimizers use the parameter dtype without masters; FP8 masters initialize from the logical
     * parameter inside the first successful optimizer step.
     * As with {@link StateSnapshot}, each value is limited to Integer.MAX_VALUE - 8 bytes and the
     * caller must have sufficient host memory for a detached snapshot and temporary zero storage.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param modelValues detached values with exactly {@link #initialModelSchema()}; auxiliary training history is initialized afresh
     * @return fresh complete training values preserving exact model bits and initializing generated slots
     */
    public StateSnapshot initialState(StateSnapshot modelValues) {
        return TrainingState.initialize(schema(), initialModelSchema(), modelValues, optimizer, lossScaling, learningRate);
    }

    /**
     * Includes every non-generated value required for a fresh start, including retained inference
     * or evaluation buffers that are not declared in {@link #modelSchema()}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactStateTransforms"}
     * @return the exact schema of user-supplied values for {@link #initialState(StateSnapshot)}
     */
    public StateSchema initialModelSchema() {
        var entries = schema().entries();
        int modelCount = 0;
        for (var entry : entries) {
            if (!TrainingState.isGeneratedState(entry.name())) modelCount++;
        }
        if (modelCount == modelSchema.entries().size()) return modelSchema;
        return new StateSchema(entries.stream().filter(entry -> !TrainingState.isGeneratedState(entry.name())).toList());
    }

    /**
     * Symbolic initial values for generated optimizer, accumulation, scaler and schedule slots.
     * Model parameters are deliberately excluded: no host parameter storage is needed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return immutable symbolic initial expressions only for generated training slots
     */
    public Map<String, Tensor> initialAuxiliaryState() {
        return TrainingState.initialAuxiliaryState(schema(), optimizer, lossScaling, learningRate);
    }

    private static void requireTelemetry(StatefulGraph graph, String name, int publication) {
        int update = graph.bindings().get(graph.schema().indexOf(name)).updateIndex().orElseThrow();
        var outputs = graph.graph().forwardOutputs();
        if (!outputs.get(publication).equals(outputs.get(update))) {
            throw new IllegalArgumentException("Training telemetry must publish guarded state: " + name);
        }
    }

    private static void requireModeInput(StatefulGraph graph) {
        var logical = graph.graph().graph();
        int stateStart = logical.inputs().size() - graph.bindings().size();
        if (stateStart < 1 || !logical.value(logical.inputs().get(stateStart - 1)).descriptor()
                .equals(new TensorDescriptor(DataType.INT32, Shape.scalar()))) {
            throw new IllegalArgumentException("accumulation requires a trailing hidden INT32 scalar mode input");
        }
        for (int i = 0; i < graph.bindings().size(); i++) {
            if (graph.bindings().get(i).inputIndex() != stateStart + i) {
                throw new IllegalArgumentException("accumulation state inputs must follow the hidden mode input");
            }
        }
    }

    private static void requireClear(StatefulGraph training, StatefulGraph clear) {
        if (!clear.schema().equals(training.schema()) || clear.forwardOutputCount() != 0
                || !clear.graph().gradients().isEmpty()
                || clear.graph().graph().inputs().size() != clear.bindings().size()) {
            throw new IllegalArgumentException("accumulation clear must have the full schema and no data/public outputs");
        }
        int updates = 0;
        for (int i = 0; i < clear.bindings().size(); i++) {
            String name = clear.schema().entries().get(i).name();
            boolean accumulation = StatePaths.isAccumulationSlot(name);
            var binding = clear.bindings().get(i);
            if (binding.inputIndex() != i || binding.updateIndex().isPresent() != accumulation) {
                throw new IllegalArgumentException("clear may update only accumulation state: " + name);
            }
            if (accumulation) updates++;
        }
        if (clear.graph().forwardOutputs().size() != updates) {
            throw new IllegalArgumentException("clear contains undeclared publications");
        }
        var zeroOutputs = new HashSet<ValueId>();
        for (var node : clear.graph().graph().nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                    || !(primitive.operation() instanceof Operation.Full full)
                    || !full.value().equals(ScalarValue.zero(full.value().dataType()))) {
                throw new IllegalArgumentException("clear may contain only frozen zero constants");
            }
            zeroOutputs.addAll(node.outputs());
        }
        for (var binding : clear.bindings()) {
            if (binding.updateIndex().isPresent()
                    && !zeroOutputs.contains(clear.graph().forwardOutputs().get(binding.updateIndex().getAsInt()))) {
                throw new IllegalArgumentException("clear updates must publish zero constants");
            }
        }
    }

    private static TrainingStep build(TrainingRequest request, Optimizer optimizer) {
        if (Autocast.isEnabled()) {
            return Autocast.disabled().call(() -> build(request, optimizer));
        }
        var assignments = TrainingLayout.assignments(optimizer, request.parameters(), request.parameterGroups());
        var assembly = new TrainingGraph(request, optimizer, assignments);
        for (var assignment : assignments) {
            assembly.append(assignment.optimizer(), assignment.root(), assignment.parameters());
        }
        StatefulGraph graph = assembly.capture();
        Optional<StatefulGraph> clear = request.gradientAccumulation()
                ? Optional.of(assembly.captureClear()) : Optional.empty();
        return new TrainingStep(graph, request.schema(), optimizer, request.parameters(), request.lossScaling(),
                List.copyOf(request.metrics().keySet()), request.learningRate(), request.parameterGroups(), clear);
    }
}
