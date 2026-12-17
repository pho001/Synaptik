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

/** A checked pre-test loop and its canonical bindings for the condition and body. */
public record WhilePlan(String name, int carryCount, Model condition, Model body,
                        LayerState state, Model.Definition definition) implements Model.Definition {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    public Model inspect(Model model) {
        var layer = new LayerInfo(name, "While", model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        var check = condition.structure().rebase(name + "/condition/", state.names(condition));
        var step = body.structure().rebase(name + "/body/", state.names(body));
        return model.withInspection(List.of(layer), new ModelStructure(layer, List.of(check, step),
                Map.of("carryCount", Integer.toString(carryCount))));
    }
}
