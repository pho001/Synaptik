package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSpan;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.List;
import java.util.HashSet;
import java.util.Objects;
import java.util.Optional;

/**
 * A backend-independent, Tensor-free optimizer state transition. User forward outputs are loss
 * followed by optional named metric total/count pairs, then optional next learning-rate factor and
 * accepted update count; parameter and optimizer updates are internal named state publications.
 * Construction performs one ordinary reverse-mode pass, not numerical execution. Runtime schedules
 * store their base and next factor alongside optimizer state. Rebuilding a raw value checkpoint
 * requires the same optimizer, loss-scaling and schedule configuration. The public loss is unscaled.
 * Derivative and optimizer assembly suspend autocast; the constructed forward retains its actual types.
 *
 * <p>Factories freeze the selected objective, groups, schedule and optimizer updates after coefficient conversion checks in each working dtype. Loss scaling guards selected optimizer acceptance, not explicit model updates. Gradient accumulation stores SUMs. Forward publications are pre-update objective, ordered metric total/count pairs, then configured committed control telemetry. Fresh-state initialization and full exact continuation have different invariants.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
 * <p>The execution module's {@code TrainingSession} runs a captured step without rebuilding it.</p>
 */
public final class TrainingStep {
    private final StatefulGraph graph;
    private final StateSchema modelSchema;
    private final Optimizer optimizer;
    private final List<String> parameters;
    private final Optional<LossScaling> lossScaling;
    private final List<String> metrics;
    private final Optional<LearningRateSchedule> learningRate;
    private final List<ParameterGroup> parameterGroups;
    private final Optional<StatefulGraph> accumulationClear;

    private TrainingStep(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer, List<String> parameters,
                         Optional<LossScaling> lossScaling, List<String> metrics,
                         Optional<LearningRateSchedule> learningRate, List<ParameterGroup> parameterGroups,
                         Optional<StatefulGraph> accumulationClear) {
        this.graph = graph;
        this.modelSchema = modelSchema;
        this.optimizer = optimizer;
        this.parameters = List.copyOf(parameters);
        this.lossScaling = lossScaling;
        this.metrics = List.copyOf(metrics);
        this.learningRate = learningRate;
        this.parameterGroups = List.copyOf(parameterGroups);
        this.accumulationClear = accumulationClear;
    }

    /**
     * Differentiates the scalar objective and freezes SGD update expressions, validating coefficient representation in each selected working dtype.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return a tensor-free captured SGD training step with validated coefficient representation
     */
    public static TrainingStep sgd(TrainingRequest request, Sgd optimizer) {
        return sgd(request, optimizer, TraceContext.disabled());
    }

    /**
     * Differentiates the scalar objective and freezes SGD update expressions, validating coefficient representation in each selected working dtype.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @param trace synchronous capture/lowering context; supply the same context at runtime creation for native stages
     * @return a tensor-free captured SGD training step with validated coefficient representation
     */
    public static TrainingStep sgd(TrainingRequest request, Sgd optimizer, TraceContext trace) {
        return capture(request, optimizer, trace);
    }

    /**
     * Differentiates the scalar objective and freezes decoupled-decay AdamW with bias-corrected moments and epsilon outside the square root.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return a tensor-free captured decoupled-decay AdamW step
     */
    public static TrainingStep adamW(TrainingRequest request, AdamW optimizer) {
        return adamW(request, optimizer, TraceContext.disabled());
    }

    /**
     * Differentiates the scalar objective and freezes decoupled-decay AdamW with bias-corrected moments and epsilon outside the square root.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @param trace synchronous capture/lowering context; supply the same context at runtime creation for native stages
     * @return a tensor-free captured decoupled-decay AdamW step
     */
    public static TrainingStep adamW(TrainingRequest request, AdamW optimizer, TraceContext trace) {
        return capture(request, optimizer, trace);
    }

    /**
     * Differentiates the scalar objective and freezes coupled-decay Adam with bias-corrected moments and epsilon outside the square root.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return a tensor-free captured coupled-decay Adam step
     */
    public static TrainingStep adam(TrainingRequest request, Adam optimizer) {
        return adam(request, optimizer, TraceContext.disabled());
    }

    /**
     * Differentiates the scalar objective and freezes coupled-decay Adam with bias-corrected moments and epsilon outside the square root.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param request explicit {@link TrainingRequest} containing the scalar objective, ordered transient inputs, complete named model state, selected parameter paths, explicit model updates and optional training controls
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @param trace synchronous capture/lowering context; supply the same context at runtime creation for native stages
     * @return a tensor-free captured coupled-decay Adam step
     */
    public static TrainingStep adam(TrainingRequest request, Adam optimizer, TraceContext trace) {
        return capture(request, optimizer, trace);
    }

    /** Emits one CAPTURE span covering differentiation, update construction and structural capture. */
    private static TrainingStep capture(TrainingRequest request, Optimizer optimizer, TraceContext trace) {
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
     * @param modelValues detached values with exactly the model schema; auxiliary training history is initialized afresh
     * @return fresh complete training values preserving exact model bits and initializing generated slots
     */
    public StateSnapshot initialState(StateSnapshot modelValues) {
        Objects.requireNonNull(modelValues, "modelValues");
        if (!modelSchema.equals(modelValues.schema())) {
            throw new IllegalArgumentException("initial values must have exactly the model schema");
        }
        return TrainingState.initialize(schema(), modelValues, optimizer, lossScaling, learningRate);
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
        var values = new LinkedHashMap<String, Tensor>();
        var modelNames = new HashSet<String>();
        for (var entry : modelSchema.entries()) modelNames.add(entry.name());
        for (var entry : schema().entries()) {
            if (!modelNames.contains(entry.name())) {
                ScalarValue value;
                if (lossScaling.isPresent() && entry.name().equals(TrainingRequest.LOSS_SCALE_STATE)) {
                    value = ScalarValue.float32(lossScaling.orElseThrow().initialScale());
                } else if (learningRate.isPresent() && entry.name().equals(LearningRateState.BASE_STATE)) {
                    value = ScalarValue.float64(optimizer.learningRate());
                } else if (learningRate.isPresent() && entry.name().equals(LearningRateState.FACTOR_STATE)) {
                    value = ScalarValue.float64(learningRate.orElseThrow().initialFactor());
                } else {
                    value = ScalarValue.zero(entry.descriptor().dataType());
                }
                values.put(entry.name(), Tensor.full(entry.descriptor().shape(), value));
            }
        }
        return java.util.Collections.unmodifiableMap(values);
    }

    private static TrainingStep build(TrainingRequest request, Optimizer optimizer) {
        if (Autocast.isEnabled()) {
            return Autocast.disabled().call(() -> build(request, optimizer));
        }
        var assembly = new TrainingGraph(request, optimizer);
        List<String> defaults = request.parameters();
        if (!request.parameterGroups().isEmpty()) {
            var grouped = new HashSet<String>();
            for (ParameterGroup group : request.parameterGroups()) grouped.addAll(group.paths());
            defaults = defaults.stream().filter(name -> !grouped.contains(name)).toList();
        }
        assembly.append(optimizer, optimizerRoot(optimizer), defaults);
        for (int i = 0; i < request.parameterGroups().size(); i++) {
            ParameterGroup group = request.parameterGroups().get(i);
            String algorithm = optimizerRoot(group.optimizer()).substring("optimizer/".length());
            assembly.append(group.optimizer(), "optimizer/groups/" + i + "/" + algorithm, group.paths());
        }
        StatefulGraph graph = assembly.capture();
        Optional<StatefulGraph> clear = request.gradientAccumulation()
                ? Optional.of(assembly.captureClear()) : Optional.empty();
        return new TrainingStep(graph, request.schema(), optimizer, request.parameters(), request.lossScaling(),
                List.copyOf(request.metrics().keySet()), request.learningRate(), request.parameterGroups(), clear);
    }

    private static String optimizerRoot(Optimizer optimizer) {
        String step = LearningRateState.stepState(optimizer);
        return step.substring(0, step.length() - "/step".length());
    }

}
