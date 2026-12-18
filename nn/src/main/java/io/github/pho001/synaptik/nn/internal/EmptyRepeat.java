package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;
import java.util.Map;

/** A zero-iteration shared repeat has a tuple boundary but no block or state. */
public record EmptyRepeat(String name) implements DeclaredPlan {
    public static Model model(String name, PrecisionPolicy precision, List<TensorDescriptor> inputs) {
        return Model.define(precision, inputs, new StateSchema(List.of()), Map.of(), Map.of(), new EmptyRepeat(name));
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var layer = new LayerInfo(name, "Repeat", boundary.inputs(), boundary.outputs(), List.of());
        return new ModelStructure(layer, List.of(), Map.of("count", "0", "sharing", "shared"));
    }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode) {
        return ForwardResult.of(inputs);
    }
}
