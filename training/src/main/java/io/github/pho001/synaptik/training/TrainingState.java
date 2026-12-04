package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.HashMap;
import java.util.List;
import java.util.Optional;

/**
 * Cold initialization of the auxiliary state of an already captured training program.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public final class TrainingState {
    private static final List<String> GENERATED_ROOTS = List.of(
            TrainingRequest.SGD_STATE_ROOT, TrainingRequest.ADAMW_STATE_ROOT,
            TrainingRequest.ADAM_STATE_ROOT, TrainingRequest.GROUPS_STATE_ROOT,
            TrainingRequest.ACCUMULATION_STATE_ROOT, TrainingRequest.LOSS_SCALE_STATE_ROOT,
            "training/learning_rate");

    private TrainingState() {}

    /** Returns whether a path belongs to a namespace reserved for generated training state.
     * @param name canonical state entry name
     * @return whether training owns the path
     */
    public static boolean isGeneratedState(String name) {
        for (String root : GENERATED_ROOTS) {
            if (name.equals(root) || name.startsWith(root + "/")) return true;
        }
        return false;
    }

    /** Checks the two mutable state entries belonging to a captured loss scaler.
     * @param graph complete training graph and state bindings
     * @param model model state subset
     * @param scaling whether the captured program declares a loss scaler
     * @throws IllegalArgumentException if loss scaler metadata and state disagree
     */
    public static void validateLossScaling(StatefulGraph graph, StateSchema model, boolean scaling) {
        for (var entry : graph.schema().entries()) {
            String name = entry.name();
            if (name.equals(TrainingRequest.LOSS_SCALE_STATE_ROOT)
                    || name.startsWith(TrainingRequest.LOSS_SCALE_STATE_ROOT + "/")) {
                if (!scaling || !(name.equals(TrainingRequest.LOSS_SCALE_STATE)
                        || name.equals(TrainingRequest.FINITE_STEPS_STATE))) {
                    throw new IllegalArgumentException("Unexpected loss scaling state: " + name);
                }
            }
        }
        if (scaling) {
            requireScalingSlot(graph, model, TrainingRequest.LOSS_SCALE_STATE, DataType.FLOAT32);
            requireScalingSlot(graph, model, TrainingRequest.FINITE_STEPS_STATE, DataType.INT64);
        }
    }

    private static void requireScalingSlot(StatefulGraph graph, StateSchema model, String name, DataType type) {
        int index = graph.schema().indexOf(name);
        var entry = graph.schema().entries().get(index);
        if (model.entries().contains(entry) || entry.role() != StateRole.BUFFER
                || !entry.descriptor().equals(new TensorDescriptor(type, Shape.scalar()))
                || graph.bindings().get(index).updateIndex().isEmpty()) {
            throw new IllegalArgumentException("Invalid generated loss scaling slot: " + name);
        }
    }

    /**
     * Assembles detached complete training values from exact model bits and matching generated-slot configuration.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="capturedStep"}
     * @param complete full generated training schema, including model and auxiliary optimizer/control entries
     * @param model exact original model-schema values whose bytes are preserved while generated training slots are initialized
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @param scaling optional frozen loss-scaling policy used to seed generated scale state
     * @param schedule frozen native factor policy indexed by accepted optimizer updates
     * @return detached full-schema values preserving model bits and initializing generated slots
     */
    public static StateSnapshot initialize(StateSchema complete, StateSnapshot model, Optimizer optimizer,
                                           Optional<LossScaling> scaling, Optional<LearningRateSchedule> schedule) {
        var values = new HashMap<String, MemorySegment>();
        for (var entry : model.schema().entries()) {
            if (!complete.entry(entry.name()).equals(entry)) throw new IllegalArgumentException("Model schema differs from training schema");
            values.put(entry.name(), model.data(entry.name()));
        }
        long bytes = 0;
        for (var entry : complete.entries()) if (!values.containsKey(entry.name())) {
            if (entry.byteSize() > Integer.MAX_VALUE - 8) throw new IllegalArgumentException("State value exceeds JVM byte-array ceiling: " + entry.name());
            bytes = Math.max(bytes, entry.byteSize());
        }
        try (var arena = Arena.ofConfined()) {
            var zeros = arena.allocate(bytes);
            for (var entry : complete.entries()) if (!values.containsKey(entry.name())) values.put(entry.name(), zeros.asSlice(0, entry.byteSize()));
            scaling.ifPresent(value -> {
                var scale = arena.allocate(ValueLayout.JAVA_FLOAT);
                scale.set(ValueLayout.JAVA_FLOAT, 0, value.initialScale());
                values.put(TrainingRequest.LOSS_SCALE_STATE, scale);
            });
            schedule.ifPresent(value -> {
                var base = arena.allocate(ValueLayout.JAVA_DOUBLE); base.set(ValueLayout.JAVA_DOUBLE, 0, optimizer.learningRate());
                var factor = arena.allocate(ValueLayout.JAVA_DOUBLE); factor.set(ValueLayout.JAVA_DOUBLE, 0, value.initialFactor());
                values.put(LearningRateState.BASE_STATE, base); values.put(LearningRateState.FACTOR_STATE, factor);
            });
            return StateSnapshot.copyOf(complete, values);
        }
    }
}
