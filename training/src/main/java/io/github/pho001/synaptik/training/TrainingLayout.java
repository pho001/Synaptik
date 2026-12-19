package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.internal.StatePaths;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateState;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashSet;
import java.util.List;

/** Generated state and optimizer assignments shared by symbolic assembly and artifact admission. */
final class TrainingLayout {
    private static final TensorDescriptor COUNTER = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor RATE = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor SCALE = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());

    private TrainingLayout() {}

    record Assignment(Optimizer optimizer, String root, List<String> parameters) {}

    static List<Assignment> assignments(Optimizer optimizer, List<String> parameters, List<ParameterGroup> groups) {
        String root = StatePaths.optimizerRoot(optimizer);
        if (groups.isEmpty()) return List.of(new Assignment(optimizer, root, parameters));
        var grouped = new HashSet<String>();
        for (var group : groups) grouped.addAll(group.paths());
        var result = new ArrayList<Assignment>(groups.size() + 1);
        result.add(new Assignment(optimizer, root, parameters.stream().filter(name -> !grouped.contains(name)).toList()));
        for (int i = 0; i < groups.size(); i++) {
            var group = groups.get(i);
            result.add(new Assignment(group.optimizer(), StatePaths.groupRoot(i, group.optimizer()), group.paths()));
        }
        return result;
    }

    static List<StateEntry> auxiliary(StateSchema model, Optimizer optimizer, List<Assignment> assignments,
                                      List<String> parameters, boolean scaling, boolean scheduled, boolean accumulation,
                                      OptimizerScalars.MomentumRounding rounding) {
        var slots = new ArrayList<StateEntry>();
        add(slots, LearningRateState.stepState(optimizer), COUNTER);
        if (scheduled) {
            add(slots, LearningRateState.BASE_STATE, RATE);
            add(slots, LearningRateState.FACTOR_STATE, RATE);
        }
        if (scaling) {
            add(slots, StatePaths.SCALE, SCALE);
            add(slots, StatePaths.FINITE_STEPS, COUNTER);
        }
        if (accumulation) {
            add(slots, AccumulationState.PENDING_STATE, COUNTER);
            for (String name : parameters) {
                add(slots, AccumulationState.gradientState(name), working(model.entry(name).descriptor()));
            }
        }
        for (var assignment : assignments) {
            String root = assignment.root();
            var momentum = assignment.optimizer() instanceof Sgd sgd && sgd.momentum() != 0
                    ? new EnumMap<DataType, Boolean>(DataType.class) : null;
            for (String name : assignment.parameters()) {
                var logical = model.entry(name).descriptor();
                var working = working(logical);
                if (logical.dataType() != working.dataType()) {
                    add(slots, StatePaths.optimizerSlot(root, StatePaths.MASTER, name), working);
                }
                if (assignment.optimizer() instanceof Sgd sgd) {
                    if (momentum != null && momentum.computeIfAbsent(working.dataType(),
                            type -> !OptimizerScalars.isZero(OptimizerScalars.momentum(sgd, type, rounding)))) {
                        add(slots, StatePaths.optimizerSlot(root, StatePaths.MOMENTUM, name), working);
                    }
                } else {
                    add(slots, StatePaths.optimizerSlot(root, StatePaths.FIRST, name), working);
                    add(slots, StatePaths.optimizerSlot(root, StatePaths.SECOND, name), working);
                }
            }
        }
        return slots;
    }

    static TensorDescriptor working(TensorDescriptor logical) {
        DataType type = workingType(logical.dataType());
        return type == logical.dataType() ? logical : new TensorDescriptor(type, logical.shape());
    }

    static DataType workingType(DataType logical) {
        return switch (logical) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> logical;
            default -> DataType.FLOAT32;
        };
    }

    private static void add(List<StateEntry> slots, String name, TensorDescriptor descriptor) {
        slots.add(new StateEntry(name, StateRole.BUFFER, descriptor));
    }
}
