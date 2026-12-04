package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * One floating scalar loss, explicitly ordered transient inputs, and complete named model state.
 * Only the explicitly selected parameter names receive optimizer updates. Other model state carries
 * unchanged unless an update is supplied. Optional loss scaling skips optimizer updates atomically
 * on non-finite selected gradients, without skipping explicit model updates.
 * A learning-rate policy adds runtime F64 base/factor slots and advances only on accepted updates.
 * All collections are immutable defensive snapshots.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
 *
 * <p>State and transient input tensor identities must be distinct leaves. Reserved optimizer/training namespaces cannot be model state. Selected parameters are floating static PARAMETER entries; explicit updates cannot overwrite them, and disjoint groups only override already-selected paths. Copies returned by with-methods cannot mutate an existing captured step.</p>
 *
 * @param loss floating rank-zero objective evaluated on the pre-update state
 * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
 * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
 * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
 * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
 * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
 * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
 * @param metrics insertion-ordered unique nonblank metric names mapped to floating scalar totals and integer scalar counts
 * @param learningRate optional frozen native next-update factor policy, separate from mutable runtime base/factor slots
 * @param parameterGroups ordered disjoint optimizer overrides over the selected parameter paths
 * @param gradientAccumulation whether to capture SUM-gradient buffers, pending count, and explicit application controls
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                              Map<String, Tensor> stateInputs, List<String> parameters,
                              Map<String, Tensor> updates, Optional<LossScaling> lossScaling,
                              Map<String, MetricValue> metrics, Optional<LearningRateSchedule> learningRate,
                              List<ParameterGroup> parameterGroups, boolean gradientAccumulation) {
    static final String SGD_STATE_ROOT = "optimizer/sgd";
    static final String ADAMW_STATE_ROOT = "optimizer/adamw";
    static final String ADAM_STATE_ROOT = "optimizer/adam";
    static final String GROUPS_STATE_ROOT = "optimizer/groups";
    static final String ACCUMULATION_STATE_ROOT = "training/accumulation";
    static final String LOSS_SCALE_STATE_ROOT = "training/loss_scale";
    static final String LOSS_SCALE_STATE = LOSS_SCALE_STATE_ROOT + "/scale";
    static final String FINITE_STEPS_STATE = LOSS_SCALE_STATE_ROOT + "/finite_steps";

    /**
     * Validates and snapshots the immutable TrainingRequest components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     * @param metrics insertion-ordered unique nonblank metric names mapped to floating scalar totals and integer scalar counts
     * @param learningRate optional frozen native next-update factor policy, separate from mutable runtime base/factor slots
     * @param parameterGroups ordered disjoint optimizer overrides over the selected parameter paths
     * @param gradientAccumulation whether to capture SUM-gradient buffers, pending count, and explicit application controls
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public TrainingRequest {
        Objects.requireNonNull(loss, "loss");
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(lossScaling, "lossScaling");
        Objects.requireNonNull(learningRate, "learningRate");
        dataInputs = List.copyOf(dataInputs);
        stateInputs = Map.copyOf(stateInputs);
        parameters = List.copyOf(parameters);
        updates = Map.copyOf(updates);
        parameterGroups = List.copyOf(parameterGroups);
        var orderedMetrics = new LinkedHashMap<String, MetricValue>();
        for (var metric : metrics.entrySet()) {
            String name = Objects.requireNonNull(metric.getKey(), "metric name");
            if (name.isBlank()) throw new IllegalArgumentException("Metric name must not be blank");
            orderedMetrics.put(name, Objects.requireNonNull(metric.getValue(), "metric value"));
        }
        metrics = Collections.unmodifiableMap(orderedMetrics);
        if (!loss.descriptor().dataType().isFloating() || loss.descriptor().shape().rank() != 0) {
            throw new IllegalArgumentException("loss must be a floating scalar");
        }
        if (stateInputs.size() != schema.entries().size()) {
            throw new IllegalArgumentException("stateInputs must exactly cover the model schema");
        }
        var identities = new IdentityHashMap<Tensor, Boolean>();
        for (Tensor input : dataInputs) requireDistinctInput(input, identities);
        for (var entry : schema.entries()) {
            String name = entry.name();
            if (TrainingState.isGeneratedState(name)) {
                throw new IllegalArgumentException("reserved training state name: " + name);
            }
            Tensor input = stateInputs.get(name);
            if (input == null) throw new IllegalArgumentException("missing state input: " + name);
            requireDistinctInput(input, identities);
            if (!entry.descriptor().equals(input.descriptor())) {
                throw new IllegalArgumentException("state input descriptor differs from schema: " + name);
            }
        }
        if (parameters.isEmpty()) throw new IllegalArgumentException("parameters must not be empty");
        var selected = new HashSet<String>();
        for (String name : parameters) {
            if (!selected.add(name)) throw new IllegalArgumentException("duplicate selected parameter: " + name);
            var entry = schema.entry(name);
            if (entry.role() != StateRole.PARAMETER || !entry.descriptor().dataType().isFloating()
                    || !entry.descriptor().shape().isFullyStatic()) {
                throw new IllegalArgumentException("selected parameter must be floating static PARAMETER state: " + name);
            }
        }
        var grouped = new HashSet<String>();
        for (ParameterGroup group : parameterGroups) {
            for (String name : group.paths()) {
                if (!selected.contains(name)) {
                    throw new IllegalArgumentException("group path is not a selected parameter: " + name);
                }
                if (!grouped.add(name)) throw new IllegalArgumentException("overlapping parameter group: " + name);
            }
        }
        for (var update : updates.entrySet()) {
            String name = update.getKey();
            var entry = schema.entry(name);
            if (selected.contains(name)) {
                throw new IllegalArgumentException("explicit update overwrites a selected parameter: " + name);
            }
            if (!entry.descriptor().equals(update.getValue().descriptor())) {
                throw new IllegalArgumentException("state update descriptor differs from schema: " + name);
            }
        }
    }

    /**
     * Creates an immutable request; omitted updates/metrics/groups are empty, scaling/schedule absent, and accumulation disabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     * @param metrics insertion-ordered unique nonblank metric names mapped to floating scalar totals and integer scalar counts
     * @param learningRate optional frozen native next-update factor policy, separate from mutable runtime base/factor slots
     */
    public TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                           Map<String, Tensor> stateInputs, List<String> parameters,
                           Map<String, Tensor> updates, Optional<LossScaling> lossScaling,
                           Map<String, MetricValue> metrics, Optional<LearningRateSchedule> learningRate) {
        this(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics, learningRate,
                List.of(), false);
    }

    /**
     * Creates an immutable request; omitted updates/metrics/groups are empty, scaling/schedule absent, and accumulation disabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     * @param metrics insertion-ordered unique nonblank metric names mapped to floating scalar totals and integer scalar counts
     */
    public TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                           Map<String, Tensor> stateInputs, List<String> parameters,
                           Map<String, Tensor> updates, Optional<LossScaling> lossScaling,
                           Map<String, MetricValue> metrics) {
        this(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics, Optional.empty());
    }

    /**
     * Creates an immutable request; omitted updates/metrics/groups are empty, scaling/schedule absent, and accumulation disabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     */
    public TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                           Map<String, Tensor> stateInputs, List<String> parameters,
                           Map<String, Tensor> updates, Optional<LossScaling> lossScaling) {
        this(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, Map.of());
    }

    /**
     * Creates an immutable request; omitted updates/metrics/groups are empty, scaling/schedule absent, and accumulation disabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     * @param updates explicit next-state expressions for unselected model entries; selected optimizer parameters cannot be overwritten
     */
    public TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                           Map<String, Tensor> stateInputs, List<String> parameters,
                           Map<String, Tensor> updates) {
        this(loss, dataInputs, schema, stateInputs, parameters, updates, Optional.empty());
    }

    /**
     * Creates an immutable request; omitted updates/metrics/groups are empty, scaling/schedule absent, and accumulation disabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param dataInputs ordered distinct transient input leaves, excluding named state and synthetic accumulation controls
     * @param schema exact named state declarations, including each entry role, logical dtype, and concrete shape
     * @param stateInputs exact schema-name to distinct input-leaf mapping with matching logical descriptors
     * @param parameters ordered unique parameter-state paths whose gradients and optimizer updates are requested
     */
    public TrainingRequest(Tensor loss, List<Tensor> dataInputs, StateSchema schema,
                           Map<String, Tensor> stateInputs, List<String> parameters) {
        this(loss, dataInputs, schema, stateInputs, parameters, Map.of());
    }

    /**
     * Returns a new request retaining all unrelated fields and replacing its frozen scaling policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param lossScaling optional frozen dynamic scaling policy; the scale and finite-step history themselves live in state
     * @return a new validated request with only the frozen scaling policy replaced
     */
    public TrainingRequest withLossScaling(LossScaling lossScaling) {
        return new TrainingRequest(loss, dataInputs, schema, stateInputs, parameters, updates,
                Optional.of(lossScaling), metrics, learningRate, parameterGroups, gradientAccumulation);
    }

    /**
     * Returns a new request with immutable insertion-ordered metric publications and all update configuration preserved.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param metrics insertion-ordered unique nonblank metric names mapped to floating scalar totals and integer scalar counts
     * @return a new validated request with immutable ordered metric publications replaced
     */
    public TrainingRequest withMetrics(Map<String, MetricValue> metrics) {
        return new TrainingRequest(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics,
                learningRate, parameterGroups, gradientAccumulation);
    }

    /**
     * Returns a new request with a frozen native factor policy and runtime base/factor support.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param schedule frozen native factor policy indexed by accepted optimizer updates
     * @return a new validated request with the supplied frozen factor policy
     */
    public TrainingRequest withLearningRate(LearningRateSchedule schedule) {
        return new TrainingRequest(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics,
                Optional.of(schedule), parameterGroups, gradientAccumulation);
    }

    /**
     * Returns a new request with validated ordered disjoint optimizer overrides.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param groups ordered disjoint optimizer overrides; ungrouped selected parameters keep the default optimizer
     * @return a new validated request with the ordered disjoint optimizer overrides replaced
     */
    public TrainingRequest withParameterGroups(List<ParameterGroup> groups) {
        return new TrainingRequest(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics,
                learningRate, groups, gradientAccumulation);
    }

    /**
     * Returns a new request with persistent SUM-gradient buffers and explicit runtime mode control enabled.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @return a new request with persistent SUM-gradient control support enabled
     */
    public TrainingRequest withGradientAccumulation() {
        return new TrainingRequest(loss, dataInputs, schema, stateInputs, parameters, updates, lossScaling, metrics,
                learningRate, parameterGroups, true);
    }

    private static void requireDistinctInput(Tensor input, IdentityHashMap<Tensor, Boolean> identities) {
        if (input.provenance().isPresent()) {
            throw new IllegalArgumentException("data and state inputs must be input leaves");
        }
        if (identities.put(input, Boolean.TRUE) != null) {
            throw new IllegalArgumentException("data and state inputs must have distinct identities");
        }
    }
}
