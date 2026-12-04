package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.TrainingState;
import io.github.pho001.synaptik.training.ParameterGroup;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import java.util.LinkedHashMap;
import java.util.Map;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable metadata for an already captured training graph and its complete state schema.
 * Optimizer, parameter selection, loss scaling and learning-rate policy describe frozen graph semantics;
 * they are not instructions to reconstruct the graph or reconfigure a loaded training session.
 * No model, tensor, callback, native executable or runtime is retained.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
 * @param graph frozen training graph, full generated state and ordered publications
 * @param modelSchema exact model-state subset, excluding generated optimizer/training namespaces
 * @param optimizer immutable optimizer policy describing already captured equations
 * @param parameters nonempty unique ordered selected static floating PARAMETER paths, copied
 * @param lossScaling optional frozen scaling policy matching graph slots/equations
 * @param metrics ordered unique nonblank metric names; publications after scalar loss are total/count pairs
 * @param learningRate optional captured schedule policy requiring matching slots and publications
 * @param parameterGroups copied nonoverlapping groups whose paths belong to selected parameters
 * @param accumulationClear optional frozen clear graph matching full state and accumulation-mode ABI
 */
public record TrainingProgram(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                              List<String> parameters, Optional<LossScaling> lossScaling,
                              List<String> metrics, Optional<LearningRateSchedule> learningRate,
                              List<ParameterGroup> parameterGroups, Optional<StatefulGraph> accumulationClear) {
    /**
     * Validates parameter selection, metric publications and configured generated-state relationships.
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
    public TrainingProgram {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(modelSchema, "modelSchema");
        Objects.requireNonNull(optimizer, "optimizer");
        parameters = List.copyOf(parameters);
        Objects.requireNonNull(lossScaling, "lossScaling");
        metrics = EvaluationProgram.metricNames(metrics);
        Objects.requireNonNull(learningRate, "learningRate");
        parameterGroups = List.copyOf(parameterGroups);
        Objects.requireNonNull(accumulationClear, "accumulationClear");
        requireSubset(modelSchema, graph.schema());
        TrainingState.validateLossScaling(graph, modelSchema, lossScaling.isPresent());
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
        var grouped = new HashSet<String>();
        for (ParameterGroup group : parameterGroups) {
            for (String name : group.paths()) {
                if (!selected.contains(name)) throw new IllegalArgumentException("group path is not selected: " + name);
                if (!grouped.add(name)) throw new IllegalArgumentException("overlapping parameter group: " + name);
            }
        }
        boolean accumulation = accumulationClear.isPresent();
        for (var entry : graph.schema().entries()) {
            String name = entry.name();
            if (!accumulation && (name.equals("training/accumulation") || name.startsWith("training/accumulation/"))) {
                throw new IllegalArgumentException("accumulation state requires frozen clear metadata");
            }
            if (parameterGroups.isEmpty() && (name.equals("optimizer/groups") || name.startsWith("optimizer/groups/"))) {
                throw new IllegalArgumentException("group optimizer slots require parameter group metadata");
            }
        }
        EvaluationProgram.requirePairs(graph, metrics, 1,
                (learningRate.isPresent() ? 2 : 0) + (accumulation ? learningRate.isPresent() ? 1 : 2 : 0));
        if (learningRate.isPresent()) {
            int offset = 1 + 2 * metrics.size();
            requireSlot(graph, LearningRateState.BASE_STATE, DataType.FLOAT64, -1);
            requireSlot(graph, LearningRateState.FACTOR_STATE, DataType.FLOAT64, offset);
            requireSlot(graph, LearningRateState.stepState(optimizer), DataType.INT64, offset + 1);
            for (var entry : modelSchema.entries()) {
                if (entry.name().equals("training/learning_rate")
                        || entry.name().startsWith("training/learning_rate/")) {
                    throw new IllegalArgumentException("learning rate slots must not be model state");
                }
            }
        } else if (graph.schema().entries().stream().anyMatch(entry ->
                entry.name().equals("training/learning_rate") || entry.name().startsWith("training/learning_rate/"))) {
            throw new IllegalArgumentException("learning rate slots require schedule metadata");
        }
        if (accumulation) {
            int offset = 1 + 2 * metrics.size() + (learningRate.isPresent() ? 2 : 0);
            requireSlot(graph, AccumulationState.PENDING_STATE, DataType.INT64, offset);
            if (learningRate.isEmpty()) {
                requireSlot(graph, LearningRateState.stepState(optimizer), DataType.INT64, offset + 1);
            }
            requireModeInput(graph);
            requireClear(graph, accumulationClear.orElseThrow());
        }
        if (!parameterGroups.isEmpty() || accumulation) {
            requireGeneratedSchema(graph, modelSchema, optimizer, parameters, parameterGroups, lossScaling,
                    learningRate.isPresent(), accumulation);
        }
        var captured = graph.graph();
        var loss = captured.graph().value(captured.forwardOutputs().getFirst()).descriptor();
        if (!loss.dataType().isFloating() || loss.shape().rank() != 0) {
            throw new IllegalArgumentException("training loss must be a floating scalar");
        }
    }

    /**
     * Creates metadata without parameter groups or accumulation-clear support.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
     * @param graph already captured training graph with full state
     * @param modelSchema exact model-state subset
     * @param optimizer policy matching frozen update equations
     * @param parameters nonempty unique static floating parameter paths
     * @param lossScaling optional captured scaling policy
     * @param metrics ordered total/count metric names after loss
     * @param learningRate optional captured schedule with matching raw state
     */
    public TrainingProgram(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                           List<String> parameters, Optional<LossScaling> lossScaling, List<String> metrics,
                           Optional<LearningRateSchedule> learningRate) {
        this(graph, modelSchema, optimizer, parameters, lossScaling, metrics, learningRate, List.of(), Optional.empty());
    }

    /**
     * Creates unscheduled metadata without parameter groups or accumulation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
     * @param graph already captured training graph and scalar-loss publications
     * @param modelSchema exact model-state subset
     * @param optimizer policy matching frozen update equations
     * @param parameters nonempty unique selected floating parameter paths
     * @param lossScaling optional captured scaling policy
     * @param metrics ordered unique nonblank total/count metric names
     */
    public TrainingProgram(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                           List<String> parameters, Optional<LossScaling> lossScaling, List<String> metrics) {
        this(graph, modelSchema, optimizer, parameters, lossScaling, metrics, Optional.empty());
    }

    private static void requireSlot(StatefulGraph graph, String name, DataType type, int publication) {
        var slot = graph.schema().entry(name);
        if (slot.role() != StateRole.BUFFER
                || !slot.descriptor().equals(new TensorDescriptor(type, Shape.scalar()))) {
            throw new IllegalArgumentException("invalid learning rate slot: " + name);
        }
        var binding = graph.bindings().get(graph.schema().indexOf(name));
        if (publication < 0) {
            if (binding.updateIndex().isPresent()) {
                throw new IllegalArgumentException("learning rate base must be read-only");
            }
        } else {
            var captured = graph.graph();
            if (binding.updateIndex().isEmpty() || !captured.forwardOutputs().get(publication).equals(
                    captured.forwardOutputs().get(binding.updateIndex().getAsInt()))) {
                throw new IllegalArgumentException("learning rate telemetry must publish guarded state: " + name);
            }
        }
    }

    /**
     * Creates minimal metadata without metrics, schedule, groups or accumulation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
     * @param graph already captured training graph whose first publication is scalar floating loss
     * @param modelSchema exact model-state subset
     * @param optimizer frozen optimizer configuration
     * @param parameters nonempty unique selected static floating parameter paths
     * @param lossScaling optional captured loss-scaling policy
     */
    public TrainingProgram(StatefulGraph graph, StateSchema modelSchema, Optimizer optimizer,
                           List<String> parameters, Optional<LossScaling> lossScaling) {
        this(graph, modelSchema, optimizer, parameters, lossScaling, List.of());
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
            boolean accumulation = name.startsWith("training/accumulation/");
            var binding = clear.bindings().get(i);
            if (binding.inputIndex() != i || binding.updateIndex().isPresent() != accumulation) {
                throw new IllegalArgumentException("clear may update only accumulation state: " + name);
            }
            if (accumulation) updates++;
        }
        if (clear.graph().forwardOutputs().size() != updates) {
            throw new IllegalArgumentException("clear contains undeclared publications");
        }
        var zeroOutputs = new HashSet<io.github.pho001.synaptik.graph.ir.ValueId>();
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

    private static void requireGeneratedSchema(StatefulGraph graph, StateSchema model, Optimizer optimizer,
                                               List<String> parameters, List<ParameterGroup> groups,
                                               Optional<LossScaling> scaling, boolean scheduled, boolean accumulation) {
        var expected = new LinkedHashMap<String, TensorDescriptor>();
        expected.put(LearningRateState.stepState(optimizer), new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var assigned = new HashSet<String>();
        for (int i = 0; i < groups.size(); i++) {
            ParameterGroup group = groups.get(i);
            assigned.addAll(group.paths());
            addOptimizerSlots(expected, model, group.optimizer(), "optimizer/groups/" + i + "/"
                    + algorithm(group.optimizer()), group.paths());
        }
        addOptimizerSlots(expected, model, optimizer, "optimizer/" + algorithm(optimizer),
                parameters.stream().filter(name -> !assigned.contains(name)).toList());
        if (scaling.isPresent()) {
            expected.put("training/loss_scale/scale", new TensorDescriptor(DataType.FLOAT32, Shape.scalar()));
            expected.put("training/loss_scale/finite_steps", new TensorDescriptor(DataType.INT64, Shape.scalar()));
        }
        if (scheduled) {
            expected.put(LearningRateState.BASE_STATE, new TensorDescriptor(DataType.FLOAT64, Shape.scalar()));
            expected.put(LearningRateState.FACTOR_STATE, new TensorDescriptor(DataType.FLOAT64, Shape.scalar()));
        }
        if (accumulation) {
            expected.put(AccumulationState.PENDING_STATE, new TensorDescriptor(DataType.INT64, Shape.scalar()));
            for (String name : parameters) {
                var descriptor = model.entry(name).descriptor();
                expected.put(AccumulationState.gradientState(name),
                        new TensorDescriptor(workingType(descriptor.dataType()), descriptor.shape()));
            }
        }
        if (graph.schema().entries().size() != model.entries().size() + expected.size()) {
            throw new IllegalArgumentException("training state inventory differs from frozen optimizer metadata");
        }
        for (var entry : model.entries()) {
            String name = entry.name();
            if (TrainingState.isGeneratedState(name)) {
                throw new IllegalArgumentException("generated training slots must not be model state: " + name);
            }
        }
        for (var slot : expected.entrySet()) {
            StateEntry entry = graph.schema().entry(slot.getKey());
            if (entry.role() != StateRole.BUFFER || !entry.descriptor().equals(slot.getValue())) {
                throw new IllegalArgumentException("invalid generated training slot: " + slot.getKey());
            }
            if (!slot.getKey().equals(LearningRateState.BASE_STATE)
                    && graph.bindings().get(graph.schema().indexOf(slot.getKey())).updateIndex().isEmpty()) {
                throw new IllegalArgumentException("generated training slot must be updated: " + slot.getKey());
            }
        }
    }

    private static void addOptimizerSlots(Map<String, TensorDescriptor> slots, StateSchema model, Optimizer optimizer,
                                          String root, List<String> parameters) {
        for (String name : parameters) {
            var logical = model.entry(name).descriptor();
            DataType type = workingType(logical.dataType());
            var working = new TensorDescriptor(type, logical.shape());
            if (type != logical.dataType()) slots.put(root + "/master/" + name, working);
            if (optimizer instanceof Sgd sgd) {
                double momentum = switch (type) {
                    case FLOAT16 -> Float16Bits.toFloat(Float16Bits.fromDouble(sgd.momentum()));
                    case BFLOAT16 -> BFloat16Bits.toFloat(BFloat16Bits.fromFloat((float) sgd.momentum()));
                    case FLOAT32 -> (float) sgd.momentum();
                    default -> sgd.momentum();
                };
                if (momentum != 0) slots.put(root + "/momentum/" + name, working);
            } else {
                slots.put(root + "/first/" + name, working);
                slots.put(root + "/second/" + name, working);
            }
        }
    }

    private static DataType workingType(DataType type) {
        return switch (type) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> type;
            default -> DataType.FLOAT32;
        };
    }

    private static String algorithm(Optimizer optimizer) {
        return switch (optimizer) {
            case Sgd ignored -> "sgd";
            case AdamW ignored -> "adamw";
            case Adam ignored -> "adam";
        };
    }

    static void requireSubset(StateSchema subset, StateSchema full) {
        for (var entry : subset.entries()) {
            if (!entry.equals(full.entry(entry.name()))) {
                throw new IllegalArgumentException("state schema entry differs: " + entry.name());
            }
        }
    }
}
