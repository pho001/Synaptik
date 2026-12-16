package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Cold initialization of the auxiliary state of an already captured training program.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public final class TrainingState {
    private static final List<String> GENERATED_ROOTS = List.of(
            "optimizer/sgd", "optimizer/adam", "optimizer/adamw", TrainingRequest.GROUPS_STATE_ROOT,
            TrainingRequest.ACCUMULATION_STATE_ROOT, TrainingRequest.LOSS_SCALE_STATE_ROOT,
            "training/learning_rate");

    private TrainingState() {}

    /** Returns whether a path belongs to a namespace reserved for generated training state.
     * @param name canonical state entry name
     * @return whether training owns the path
     */
    public static boolean isGeneratedState(String name) {
        for (String root : GENERATED_ROOTS) {
            if (name.startsWith(root) && (name.length() == root.length() || name.charAt(root.length()) == '/')) return true;
        }
        return false;
    }

    /**
     * Checks the exact generated state inventory against compiled training metadata. Values outside
     * the reserved training namespaces, including inference-only buffers, are not optimizer slots.
     * This checks structure and bindings, not the numerical coefficients inside update equations.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenTrainingPrograms"}
     * @param graph complete training graph and state bindings
     * @param model model state subset
     * @param optimizer frozen default optimizer metadata
     * @param parameters validated selection of model parameters
     * @param groups validated overrides for disjoint parameter groups
     * @param scaling whether the captured program declares a loss scaler
     * @param scheduled whether the captured program declares a learning rate schedule
     * @param accumulation whether the captured program supports accumulating gradients
     * @throws IllegalArgumentException if a generated slot is unexpected, missing or disagrees with metadata
     */
    public static void validateGeneratedState(StatefulGraph graph, StateSchema model, Optimizer optimizer,
                                              List<String> parameters, List<ParameterGroup> groups,
                                              boolean scaling, boolean scheduled, boolean accumulation) {
        for (var entry : model.entries()) {
            if (isGeneratedState(entry.name())) {
                throw new IllegalArgumentException("Generated training slot must not be model state: " + entry.name());
            }
        }
        var assignments = TrainingLayout.assignments(optimizer, parameters, groups);
        var expected = TrainingLayout.auxiliary(model, optimizer, assignments, parameters, scaling, scheduled, accumulation,
                OptimizerScalars.MomentumRounding.DIRECT);
        long generatedCount = graph.schema().entries().stream().filter(e -> isGeneratedState(e.name())).count();
        if (generatedCount != expected.size()) {
            // Frozen graphs already contain their constants. Consider the old BFLOAT16 policy only for
            // the complete inventory: a mixture of the two layouts never described a captured step.
            var legacy = TrainingLayout.auxiliary(model, optimizer, assignments, parameters, scaling, scheduled, accumulation,
                    OptimizerScalars.MomentumRounding.LEGACY_BFLOAT16);
            if (generatedCount == legacy.size()) expected = legacy;
        }
        var names = new HashSet<String>(expected.size());
        for (var slot : expected) {
            String name = slot.name();
            names.add(name);
            int index = graph.schema().indexOf(name);
            if (!slot.equals(graph.schema().entries().get(index))) {
                throw new IllegalArgumentException("Invalid generated training slot: " + name);
            }
            var update = graph.bindings().get(index).updateIndex();
            if (name.equals(LearningRateState.BASE_STATE)) {
                if (update.isPresent()) throw new IllegalArgumentException("Learning rate base must be read-only");
            } else if (update.isEmpty()) {
                throw new IllegalArgumentException("Invalid generated training slot update: " + name);
            }
        }
        for (var entry : graph.schema().entries()) {
            if (isGeneratedState(entry.name()) && !names.contains(entry.name())) {
                throw new IllegalArgumentException("Unexpected generated training slot: " + entry.name());
            }
        }
    }

    /**
     * Assembles detached complete training values from exact model bits and matching generated-slot configuration.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param complete full generated training schema, including model and auxiliary optimizer/control entries
     * @param modelSchema complete declaration of model-owned slots, independent of the supplied values
     * @param model exact values matching the declared model schema, without any generated training history
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @param scaling optional frozen loss-scaling policy used to seed generated scale state
     * @param schedule frozen native factor policy indexed by accepted optimizer updates
     * @return detached full-schema values preserving model bits and initializing generated slots
     * @throws IllegalArgumentException if the model values or declared initializer slots do not match the schemas
     */
    public static StateSnapshot initialize(StateSchema complete, StateSchema modelSchema, StateSnapshot model,
                                           Optimizer optimizer, Optional<LossScaling> scaling,
                                           Optional<LearningRateSchedule> schedule) {
        if (!modelSchema.equals(model.schema()))
            throw new IllegalArgumentException("Initial values must exactly match the declared model schema");
        var values = new HashMap<String, MemorySegment>();
        for (var entry : modelSchema.entries()) {
            if (isGeneratedState(entry.name()) || !complete.entry(entry.name()).equals(entry))
                throw new IllegalArgumentException("Invalid model state declaration for training: " + entry.name());
            values.put(entry.name(), model.data(entry.name()));
        }
        var seeds = auxiliarySeeds(optimizer, scaling, schedule);
        for (var seed : seeds.entrySet()) {
            var entry = complete.entry(seed.getKey());
            if (!entry.descriptor().equals(new TensorDescriptor(seed.getValue().dataType(), Shape.scalar())))
                throw new IllegalArgumentException("Invalid generated state seed descriptor: " + entry.name());
        }
        long bytes = 0;
        for (var entry : complete.entries()) if (!values.containsKey(entry.name())) {
            if (!isGeneratedState(entry.name()))
                throw new IllegalArgumentException("Missing model state value: " + entry.name());
            if (entry.role() != StateRole.BUFFER)
                throw new IllegalArgumentException("Generated training state must be a buffer: " + entry.name());
            long size = entry.byteSize();
            if (size > Integer.MAX_VALUE - 8)
                throw new IllegalArgumentException("State value exceeds JVM byte-array ceiling: " + entry.name());
            if (!seeds.containsKey(entry.name())) {
                switch (entry.name()) {
                    case TrainingRequest.LOSS_SCALE_STATE, LearningRateState.BASE_STATE, LearningRateState.FACTOR_STATE ->
                            throw new IllegalArgumentException("Missing initializer policy for training state: " + entry.name());
                    default -> bytes = Math.max(bytes, size);
                }
            }
        }
        if (values.size() == complete.entries().size()) return model;
        try (var arena = Arena.ofConfined()) {
            var zeros = arena.allocate(bytes);
            for (var entry : complete.entries()) {
                if (values.containsKey(entry.name())) continue;
                var seed = seeds.get(entry.name());
                values.put(entry.name(), seed == null ? zeros.asSlice(0, entry.byteSize()) : seedBytes(arena, seed));
            }
            return StateSnapshot.copyOf(complete, values);
        }
    }

    static Map<String, ScalarValue> auxiliarySeeds(Optimizer optimizer, Optional<LossScaling> scaling,
                                                   Optional<LearningRateSchedule> schedule) {
        if (scaling.isEmpty() && schedule.isEmpty()) return Map.of();
        var seeds = new HashMap<String, ScalarValue>(3);
        scaling.ifPresent(value -> seeds.put(TrainingRequest.LOSS_SCALE_STATE, ScalarValue.float32(value.initialScale())));
        schedule.ifPresent(value -> {
            seeds.put(LearningRateState.BASE_STATE, ScalarValue.float64(optimizer.learningRate()));
            seeds.put(LearningRateState.FACTOR_STATE, ScalarValue.float64(value.initialFactor()));
        });
        return seeds;
    }

    private static MemorySegment seedBytes(Arena arena, ScalarValue seed) {
        return switch (seed.dataType()) {
            case FLOAT32 -> arena.allocateFrom(ValueLayout.JAVA_FLOAT, seed.float32Value());
            case FLOAT64 -> arena.allocateFrom(ValueLayout.JAVA_DOUBLE, seed.float64Value());
            default -> throw new AssertionError("Unexpected generated state seed: " + seed.dataType());
        };
    }
}
