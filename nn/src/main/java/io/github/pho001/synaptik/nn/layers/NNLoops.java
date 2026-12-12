package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** Closed tensor loop templates with explicit, mode-specific mutable state carry. */
final class NNLoops {
    private NNLoops() {}

    static Model whileLoop(String name, int carryCount, Model condition, Model body) {
        StateEntry.validateName(name);
        Objects.requireNonNull(condition, "condition");
        Objects.requireNonNull(body, "body");
        if (carryCount < 1 || carryCount > body.inputDescriptors().size()
                || body.outputDescriptors().size() != carryCount)
            throw new IllegalArgumentException("whileLoop requires at least one carry and exactly next-carry outputs");
        requireCarry(body, carryCount);
        if (!condition.inputDescriptors().equals(body.inputDescriptors()))
            throw new IllegalArgumentException("whileLoop condition and body inputs must match");
        if (!condition.outputDescriptors().equals(List.of(new TensorDescriptor(DataType.BOOL, Shape.scalar()))))
            throw new IllegalArgumentException("whileLoop condition must return exactly one scalar BOOL");

        var state = new ControlState(body.precision());
        state.add(name + "/body", body);
        state.add(name + "/condition", condition);
        return state.finish(name, "While", body.inputDescriptors(), (actualInputs, actualState, mode) -> {
            List<Tensor> inputs = ControlState.inputs(body.inputDescriptors());
            Map<String, Tensor> values = state.formals();
            List<Tensor> conditionInputs = ControlState.inputs(body.inputDescriptors());
            Map<String, Tensor> conditionValues = state.formals();
            var conditionUpdates = new LinkedHashMap<String, Tensor>();
            ForwardResult predicate = state.forward(condition, conditionInputs, conditionValues, mode, conditionUpdates);
            if (!conditionUpdates.isEmpty())
                throw new IllegalArgumentException("whileLoop condition must not publish state updates");
            var updates = new LinkedHashMap<String, Tensor>();
            ForwardResult next = state.forward(body, inputs, values, mode, updates);
            StatePartition partition = partition(state, updates);
            var formals = new ArrayList<>(inputs.subList(0, carryCount));
            appendState(formals, partition.updated(), values);
            formals.addAll(inputs.subList(carryCount, inputs.size()));
            appendState(formals, partition.invariant(), values);
            var outputs = new ArrayList<>(next.outputs());
            appendState(outputs, partition.updated(), updates);
            var conditionFormals = new ArrayList<>(conditionInputs.subList(0, carryCount));
            appendState(conditionFormals, partition.updated(), conditionValues);
            conditionFormals.addAll(conditionInputs.subList(carryCount, conditionInputs.size()));
            appendState(conditionFormals, partition.invariant(), conditionValues);
            FunctionBody conditionBody = new FunctionBody(conditionFormals, TensorExpressions.isolate(predicate.outputs()));
            FunctionBody loopBody = new FunctionBody(formals, TensorExpressions.isolate(outputs));
            var carry = new ArrayList<>(actualInputs.subList(0, carryCount));
            appendState(carry, partition.updated(), actualState);
            var invariants = new ArrayList<>(actualInputs.subList(carryCount, actualInputs.size()));
            appendState(invariants, partition.invariant(), actualState);
            List<Tensor> result = While.apply(carry, invariants, conditionBody, loopBody);
            return new ForwardResult(result.subList(0, carryCount),
                    finalUpdates(partition.updated(), result, carryCount));
        }, List.of(state.child(name + "/condition", condition), state.child(name + "/body", body)),
                Map.of("carryCount", Integer.toString(carryCount)));
    }

    /** Full sequences may use any time axis; every emission is returned time-major. */
    static Model scan(String name, Model step, int carryCount, List<TensorDescriptor> sequences,
                      int sequenceAxis, boolean reverse) {
        StateEntry.validateName(name);
        Objects.requireNonNull(step, "step");
        sequences = List.copyOf(sequences);
        if (carryCount < 0 || sequences.isEmpty()
                || carryCount > step.outputDescriptors().size()
                || carryCount > step.inputDescriptors().size() - sequences.size())
            throw new IllegalArgumentException("scan requires sequences and matching carry inputs/outputs");
        requireCarry(step, carryCount);
        var descriptors = new ArrayList<>(step.inputDescriptors());
        var permutations = new ArrayList<int[]>();
        long time = -1;
        for (int index = 0; index < sequences.size(); index++) {
            TensorDescriptor sequence = sequences.get(index);
            Shape shape = sequence.shape();
            if (sequenceAxis < -shape.rank() || sequenceAxis >= shape.rank())
                throw new IllegalArgumentException("scan time axis is outside sequence rank at " + index);
            int axis = shape.normalizeAxis(sequenceAxis);
            Dimension extent = shape.dimension(axis);
            if (!extent.isStatic()) throw new IllegalArgumentException("scan requires a static time extent");
            long size = extent.staticSize().orElseThrow();
            if (time != -1 && size != time)
                throw new IllegalArgumentException("scan sequences must have the same time extent");
            time = size;
            var dimensions = new ArrayList<>(shape.dimensions());
            dimensions.remove(axis);
            TensorDescriptor sliced = new TensorDescriptor(sequence.dataType(),
                    Shape.ofDimensions(dimensions.toArray(Dimension[]::new)));
            if (!sliced.equals(step.inputDescriptors().get(carryCount + index)))
                throw new IllegalArgumentException("scan sequence slice descriptor mismatch at " + index);
            descriptors.set(carryCount + index, sequence);
            int[] permutation = new int[shape.rank()];
            permutation[0] = axis;
            for (int source = 0, target = 1; source < shape.rank(); source++)
                if (source != axis) permutation[target++] = source;
            permutations.add(permutation);
        }
        int sequenceCount = sequences.size();
        int invariantStart = carryCount + sequenceCount;
        var state = new ControlState(step.precision());
        state.add(name + "/step", step);
        return state.finish(name, "Scan", List.copyOf(descriptors), (actualInputs, actualState, mode) -> {
            List<Tensor> inputs = ControlState.inputs(step.inputDescriptors());
            Map<String, Tensor> values = state.formals();
            var updates = new LinkedHashMap<String, Tensor>();
            ForwardResult next = state.forward(step, inputs, values, mode, updates);
            StatePartition partition = partition(state, updates);
            var carry = new ArrayList<>(inputs.subList(0, carryCount));
            appendState(carry, partition.updated(), values);
            var invariants = new ArrayList<>(inputs.subList(invariantStart, inputs.size()));
            appendState(invariants, partition.invariant(), values);
            var nextCarry = new ArrayList<>(next.outputs().subList(0, carryCount));
            appendState(nextCarry, partition.updated(), updates);
            var roots = new ArrayList<>(nextCarry);
            roots.addAll(next.outputs().subList(carryCount, next.outputs().size()));
            List<Tensor> isolated = TensorExpressions.isolate(roots);
            var body = new ScanBody(carry, inputs.subList(carryCount, invariantStart), invariants,
                    isolated.subList(0, nextCarry.size()), isolated.subList(nextCarry.size(), isolated.size()));
            var actualCarry = new ArrayList<>(actualInputs.subList(0, carryCount));
            appendState(actualCarry, partition.updated(), actualState);
            var fullSequences = new ArrayList<Tensor>(sequenceCount);
            for (int index = 0; index < sequenceCount; index++) {
                Tensor sequence = actualInputs.get(carryCount + index);
                int[] permutation = permutations.get(index);
                fullSequences.add(permutation[0] == 0 ? sequence : sequence.permute(permutation));
            }
            var actualInvariants = new ArrayList<>(actualInputs.subList(invariantStart, actualInputs.size()));
            appendState(actualInvariants, partition.invariant(), actualState);
            var result = Scan.apply(actualCarry, fullSequences, actualInvariants, body, reverse);
            var outputs = new ArrayList<>(result.finalCarry().subList(0, carryCount));
            outputs.addAll(result.outputs());
            return new ForwardResult(outputs,
                    finalUpdates(partition.updated(), result.finalCarry(), carryCount));
        }, List.of(state.child(name + "/step", step)), Map.of("carryCount", Integer.toString(carryCount),
                "sequenceCount", Integer.toString(sequenceCount), "sequenceAxis", Integer.toString(sequenceAxis),
                "reverse", Boolean.toString(reverse), "emissionAxis", "0"));
    }

    private static void requireCarry(Model body, int carryCount) {
        for (int index = 0; index < carryCount; index++)
            if (!body.inputDescriptors().get(index).equals(body.outputDescriptors().get(index)))
                throw new IllegalArgumentException("Loop carry descriptor mismatch at " + index);
    }

    private static StatePartition partition(ControlState state, Map<String, Tensor> updates) {
        List<String> updated = state.updatedNames(updates);
        var changed = new HashSet<>(updated);
        List<String> invariant = state.entries().stream().map(StateEntry::name)
                .filter(name -> !changed.contains(name)).toList();
        return new StatePartition(updated, invariant);
    }

    private static void appendState(List<Tensor> target, List<String> names, Map<String, Tensor> values) {
        for (String name : names) target.add(Objects.requireNonNull(values.get(name), "Missing state: " + name));
    }

    private static Map<String, Tensor> finalUpdates(List<String> names, List<Tensor> result, int offset) {
        var updates = new LinkedHashMap<String, Tensor>();
        for (int index = 0; index < names.size(); index++) updates.put(names.get(index), result.get(offset + index));
        return updates;
    }

    private record StatePartition(List<String> updated, List<String> invariant) {}
}
