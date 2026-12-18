package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;

/** A checked conditional declaration with the same canonical slot bindings in both branches. */
public record ConditionalPlan(String name, Model predicate, Model whenTrue, Model whenFalse,
                              LayerState state, Model.Definition definition) implements DeclaredPlan {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var layer = new LayerInfo(name, "Conditional", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(layer, children(null), Map.of());
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        return new ModelStructure(boundary.layer(), children(presentation), boundary.attributes());
    }

    private List<ModelStructure> children(Presentation presentation) {
        return List.of(child("predicate", predicate, presentation), child("true", whenTrue, presentation),
                child("false", whenFalse, presentation));
    }

    private ModelStructure child(String suffix, Model model, Presentation presentation) {
        return DeclaredPlan.scopedDeclaration(model, name + "/" + suffix + "/", state.names(model), presentation);
    }
}
