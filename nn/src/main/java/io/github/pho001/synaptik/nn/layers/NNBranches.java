package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.IntFunction;

/** Cold NN composition over tensor conditionals and statically unrolled repetition. */
final class NNBranches {
    private NNBranches() {}

    static Model conditional(String name, Model predicate, Model whenTrue, Model whenFalse) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(predicate, "predicate");
        Objects.requireNonNull(whenTrue, "whenTrue");
        Objects.requireNonNull(whenFalse, "whenFalse");
        if (!whenTrue.inputDescriptors().equals(whenFalse.inputDescriptors())
                || !whenTrue.outputDescriptors().equals(whenFalse.outputDescriptors()))
            throw new IllegalArgumentException("Conditional branches must have identical input/output descriptors");
        if (!predicate.inputDescriptors().equals(whenTrue.inputDescriptors()))
            throw new IllegalArgumentException("Conditional predicate inputs must match the branches");
        if (predicate.outputDescriptors().size() != 1
                || predicate.outputDescriptor().dataType() != DataType.BOOL
                || predicate.outputDescriptor().shape().rank() != 0)
            throw new IllegalArgumentException("Conditional predicate must return one scalar BOOL");
        var state = new ControlState(whenTrue.precision());
        state.add(name + "/predicate", predicate);
        state.add(name + "/true", whenTrue);
        state.add(name + "/false", whenFalse);
        Model.Definition definition = (inputs, bindings, mode) -> {
            var predicateUpdates = new LinkedHashMap<String, Tensor>();
            Tensor condition = state.forward(predicate, inputs, bindings, mode, predicateUpdates).output();
            if (!predicateUpdates.isEmpty())
                throw new IllegalArgumentException("Conditional predicate cannot publish state updates");
            Branch trueBranch = trace(state, whenTrue, mode);
            Branch falseBranch = trace(state, whenFalse, mode);
            var merged = new LinkedHashMap<>(trueBranch.updates());
            merged.putAll(falseBranch.updates());
            List<String> updated = state.updatedNames(merged);
            var operands = new ArrayList<>(inputs);
            for (StateEntry entry : state.entries()) operands.add(bindings.get(entry.name()));
            List<Tensor> results = If.apply(condition, operands,
                    trueBranch.body(updated), falseBranch.body(updated));
            int outputCount = whenTrue.outputDescriptors().size();
            var updates = new LinkedHashMap<String, Tensor>();
            for (int i = 0; i < updated.size(); i++) updates.put(updated.get(i), results.get(outputCount + i));
            return new ForwardResult(results.subList(0, outputCount), updates);
        };
        return state.finish(name, "Conditional", whenTrue.inputDescriptors(), definition,
                List.of(state.child(name + "/predicate", predicate), state.child(name + "/true", whenTrue),
                        state.child(name + "/false", whenFalse)), Map.of());
    }

    static Model repeat(String name, int count, Model block) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(block, "block");
        if (count < 0) throw new IllegalArgumentException("Repeat count must be nonnegative");
        requireRepeatBoundary(name, block);
        return repeat(name, Collections.nCopies(count, block), block, "shared");
    }

    static Model repeat(String name, int count, IntFunction<Model> factory) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(factory, "factory");
        if (count <= 0) throw new IllegalArgumentException("Factory repeat count must be positive");
        var blocks = new ArrayList<Model>(count);
        for (int i = 0; i < count; i++) blocks.add(Objects.requireNonNull(factory.apply(i), "factory result"));
        return repeat(name, List.copyOf(blocks), blocks.getFirst(), "factory");
    }

    private static Model repeat(String name, List<Model> blocks, Model boundary, String sharing) {
        var state = new ControlState(boundary.precision());
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < blocks.size(); i++) {
            Model block = blocks.get(i);
            requireRepeatBoundary(name, block);
            if (!block.inputDescriptors().equals(boundary.inputDescriptors()))
                throw new IllegalArgumentException("Repeat blocks must have identical tuple descriptors");
            String scope = name + "/" + i;
            state.add(scope, block);
            children.add(state.child(scope, block));
        }
        Model.Definition definition = (inputs, bindings, mode) -> {
            List<Tensor> values = inputs;
            var updates = new LinkedHashMap<String, Tensor>();
            for (Model block : blocks) values = state.forward(block, values, bindings, mode, updates).outputs();
            return new ForwardResult(values, updates);
        };
        return state.finish(name, "Repeat", boundary.inputDescriptors(), definition, children,
                Map.of("count", Integer.toString(blocks.size()), "sharing", sharing));
    }

    private static void requireRepeatBoundary(String name, Model block) {
        var inputs = block.inputDescriptors();
        var outputs = block.outputDescriptors();
        if (!inputs.equals(outputs))
            throw new IllegalArgumentException("Repeat " + name + " takes " + describePorts(inputs) + " and returns " + describePorts(outputs)
                    + ". The output must match the input for the next repetition.");
    }

    private static List<String> describePorts(List<TensorDescriptor> descriptors) {
        return descriptors.stream().map(port -> port.dataType() + " " + port.shape()).toList();
    }

    private static Branch trace(ControlState state, Model model, ForwardMode mode) {
        List<Tensor> inputs = ControlState.inputs(model.inputDescriptors());
        Map<String, Tensor> values = state.formals();
        var formals = new ArrayList<>(inputs);
        formals.addAll(values.values());
        var updates = new LinkedHashMap<String, Tensor>();
        ForwardResult result = state.forward(model, inputs, values, mode, updates);
        return new Branch(formals, values, result.outputs(), updates);
    }

    private record Branch(List<Tensor> formals, Map<String, Tensor> values, List<Tensor> outputs,
                          Map<String, Tensor> updates) {
        FunctionBody body(List<String> updated) {
            var results = new ArrayList<>(outputs);
            for (String name : updated) results.add(updates.getOrDefault(name, values.get(name)));
            return new FunctionBody(formals, TensorExpressions.isolate(results));
        }
    }
}
