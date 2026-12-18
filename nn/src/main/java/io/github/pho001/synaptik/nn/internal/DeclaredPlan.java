package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.List;
import java.util.Map;

/** A built-in computation with a declaration at its inferred boundary. */
public interface DeclaredPlan extends Model.Definition {
    ModelStructure declaration(LayerInfo boundary);

    @FunctionalInterface
    interface Presentation {
        ModelStructure describe(Model model, ModelStructure boundary);

        default ModelStructure describe(Model model) { return describe(model, model.structure()); }
    }

    /** Completes any presentation-only children when a portable source cannot be captured. */
    default ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        return boundary;
    }

    static LayerInfo scopedLayer(LayerInfo layer, String prefix, Map<String, String> names) {
        return new LayerInfo(prefix + layer.name(), layer.kind(), layer.inputs(), layer.outputs(),
                layer.stateNames().stream().map(names::get).toList());
    }

    static ModelStructure scopedDeclaration(Model child, String prefix, Map<String, String> names,
                                            Presentation presentation) {
        return presentation != null ? presentation.describe(child).rebase(prefix, names)
                : new ModelStructure(scopedLayer(child.structure().layer(), prefix, names), List.of(), Map.of());
    }
}
