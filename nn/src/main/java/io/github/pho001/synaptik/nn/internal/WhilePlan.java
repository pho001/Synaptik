package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;

/** A checked pre-test loop and its canonical bindings for the condition and body. */
public record WhilePlan(String name, int carryCount, Model condition, Model body,
                        LayerState state, Model.Definition definition) implements DeclaredPlan {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var layer = new LayerInfo(name, "While", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(layer, children(null), Map.of("carryCount", Integer.toString(carryCount)));
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        return new ModelStructure(boundary.layer(), children(presentation), boundary.attributes());
    }

    private List<ModelStructure> children(Presentation presentation) {
        var check = DeclaredPlan.scopedDeclaration(condition, name + "/condition/", state.names(condition), presentation);
        var step = DeclaredPlan.scopedDeclaration(body, name + "/body/", state.names(body), presentation);
        return List.of(check, step);
    }
}
