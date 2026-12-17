package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** A checked scan declaration used by both Java tracing and authored capture. */
public record ScanPlan(String name, Model step, int carryCount, int sequenceAxis, boolean reverse,
                       List<int[]> permutations, LayerState state, Model.Definition definition) implements Model.Definition {
    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        return definition.apply(inputs, values, mode);
    }

    public int sequenceCount() { return permutations.size(); }

    public Model inspect(Model model) {
        var layer = new LayerInfo(name, "Scan", model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        var child = step.structure().rebase(name + "/step/", state.names(step));
        return model.withInspection(List.of(layer), new ModelStructure(layer, List.of(child),
                Map.of("carryCount", Integer.toString(carryCount), "sequenceCount", Integer.toString(sequenceCount()),
                        "sequenceAxis", Integer.toString(sequenceAxis), "reverse", Boolean.toString(reverse), "emissionAxis", "0")));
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
