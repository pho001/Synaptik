package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** A checked scan declaration used by both Java tracing and authored capture. */
public record ScanPlan(String name, Model step, int carryCount, int sequenceAxis, boolean reverse,
                       List<int[]> permutations, LayerState state, Model.Definition definition) implements DeclaredPlan {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    public int sequenceCount() { return permutations.size(); }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var layer = new LayerInfo(name, "Scan", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(layer, List.of(child(null)),
                Map.of("carryCount", Integer.toString(carryCount), "sequenceCount", Integer.toString(sequenceCount()),
                        "sequenceAxis", Integer.toString(sequenceAxis), "reverse", Boolean.toString(reverse), "emissionAxis", "0"));
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        return new ModelStructure(boundary.layer(), List.of(child(presentation)), boundary.attributes());
    }

    private ModelStructure child(Presentation presentation) {
        return DeclaredPlan.scopedDeclaration(step, name + "/step/", state.names(step), presentation);
    }

    public static List<Tensor> timeMajor(List<Tensor> inputs, int carryCount, List<int[]> permutations) {
        var sequences = new ArrayList<Tensor>(permutations.size());
        for (int i = 0; i < permutations.size(); i++) {
            var sequence = inputs.get(carryCount + i);
            var permutation = permutations.get(i);
            sequences.add(permutation[0] == 0 ? sequence : sequence.permute(permutation));
        }
        return sequences;
    }
}
