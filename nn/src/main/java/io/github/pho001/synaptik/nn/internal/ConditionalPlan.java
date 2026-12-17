package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;

/** A checked conditional declaration with the same canonical slot bindings in both branches. */
public record ConditionalPlan(String name, Model predicate, Model whenTrue, Model whenFalse,
                              LayerState state, Model.Definition definition) implements Model.Definition {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    public Model inspect(Model model) {
        var layer = new LayerInfo(name, "Conditional", model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        return model.withInspection(List.of(layer), new ModelStructure(layer, List.of(
                child("predicate", predicate), child("true", whenTrue), child("false", whenFalse)), Map.of()));
    }

    private ModelStructure child(String suffix, Model model) {
        return model.structure().rebase(name + "/" + suffix + "/", state.names(model));
    }
}
