package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.ConditionalPlan;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.ScanPlan;
import io.github.pho001.synaptik.nn.internal.WhilePlan;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import java.util.*;
import java.util.function.Function;

/** Construction-time state binding shared by NN control-flow blocks. */
final class ControlState {
    private final LayerState state;

    ControlState(PrecisionPolicy precision) { state = new LayerState(precision); }

    void add(String scope, Model child) { state.add(scope + "/", child); }

    List<StateEntry> entries() { return state.entries(); }

    Map<String, Tensor> formals() {
        var result = new LinkedHashMap<String, Tensor>();
        for (StateEntry entry : entries()) result.put(entry.name(), Tensor.input(entry.descriptor()));
        return result;
    }

    ForwardResult forward(Model child, List<Tensor> inputs, Map<String, Tensor> values,
                          ForwardMode mode, Map<String, Tensor> updates) {
        ForwardResult result = state.forward(child, inputs, values, mode, updates);
        for (String name : result.updates().keySet())
            LayerState.requireMutableControlState(child.schema().entry(name));
        return result;
    }

    List<String> updatedNames(Map<String, Tensor> updates) {
        var names = new ArrayList<String>();
        for (StateEntry entry : entries()) if (updates.containsKey(entry.name())) {
            LayerState.requireMutableControlState(entry);
            names.add(entry.name());
        }
        if (names.size() != updates.size()) throw new IllegalArgumentException("Undeclared control-flow state update");
        return List.copyOf(names);
    }

    Model conditional(String name, Model predicate, Model whenTrue, Model whenFalse, Model.Definition definition) {
        return state.model(whenTrue.inputDescriptors(), new ConditionalPlan(name, predicate, whenTrue, whenFalse, state, definition));
    }

    Model whileLoop(String name, int carryCount, Model condition, Model body, Model.Definition definition) {
        return state.model(body.inputDescriptors(), new WhilePlan(name, carryCount, condition, body, state, definition));
    }

    Model scan(String name, Model step, List<TensorDescriptor> inputs, int carryCount, int sequenceAxis,
               boolean reverse, List<int[]> permutations, Model.Definition definition) {
        return state.model(inputs, new ScanPlan(name, step, carryCount, sequenceAxis, reverse, permutations, state, definition));
    }

    static List<Tensor> inputs(List<TensorDescriptor> descriptors) {
        return descriptors.stream().map(Tensor::input).toList();
    }

    static Model predicate(Model body, Function<List<Tensor>, Tensor> predicate) {
        Objects.requireNonNull(predicate, "predicate");
        return Model.define(body.precision(), body.inputDescriptors(), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(Objects.requireNonNull(predicate.apply(inputs), "predicate result")));
    }
}
