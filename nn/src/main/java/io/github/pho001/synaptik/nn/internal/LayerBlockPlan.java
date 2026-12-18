package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;

/** A built-in block's explicit boundary and its single Java forward definition. */
public record LayerBlockPlan(String name, String kind, Map<String, String> options, List<String> inputs,
                             List<String> outputs, LayerState state, Model.Definition forward) implements DeclaredPlan {
    public LayerBlockPlan {
        options = Map.copyOf(options);
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
    }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> bindings, ForwardMode mode) {
        return forward.apply(inputs, bindings, mode);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        return declaration(boundary, name, kind, options);
    }

    static ModelStructure declaration(LayerInfo boundary, String name, String kind, Map<String, String> options) {
        var layer = new LayerInfo(name, kind, boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(layer, List.of(), options);
    }
}
