package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** A checked positive repeat declaration shared by Java forward and authored capture. */
public record RepeatPlan(String name, List<Model> blocks, String sharing, LayerState state)
        implements DeclaredPlan {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> bindings, ForwardMode mode) {
        List<Tensor> values = inputs;
        var updates = new LinkedHashMap<String, Tensor>();
        for (Model block : blocks) {
            ForwardResult result = state.forward(block, values, bindings, mode, updates);
            for (String updated : result.updates().keySet())
                LayerState.requireMutableControlState(block.schema().entry(updated));
            values = result.outputs();
        }
        return new ForwardResult(values, updates);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var layer = new LayerInfo(name, "Repeat", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(layer, List.of(), Map.of("count", Integer.toString(blocks.size()), "sharing", sharing));
    }

    public String iterationPrefix(int index) {
        return name + "/" + index + "/";
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        var children = new ArrayList<ModelStructure>(blocks.size());
        for (int i = 0; i < blocks.size(); i++) {
            Model block = blocks.get(i);
            children.add(presentation.describe(block).rebase(iterationPrefix(i), state.names(block)));
        }
        return new ModelStructure(boundary.layer(), children, boundary.attributes());
    }
}
