package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** A checked fork declaration shared by the Java forward and authored capture. */
public record MergePlan(String name, Operation operation, int axis, List<Merging.Branch> branches, LayerState state)
        implements Model.Definition {
    public enum Operation { CONCAT, STACK, ADD, MULTIPLY }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
        Tensor[] outputs = new Tensor[branches.size()];
        for (int i = 0; i < branches.size(); i++)
            outputs[i] = state.forward(branches.get(i).model(), inputs, values, mode, updates).output();
        return new ForwardResult(List.of(combine(outputs)), updates);
    }

    public Model inspect(Model model) {
        var rows = new ArrayList<LayerInfo>();
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < branches.size(); i++) {
            var branch = branches.get(i);
            Model child = branch.model();
            String scope = name + "/" + branch.name();
            Map<String, String> canonical = state.names(child);
            ModelStructure rebased = child.structure().rebase(scope + "/", canonical);
            LayerInfo boundary = new LayerInfo(scope, "Branch", child.inputDescriptors(), child.outputDescriptors(),
                    child.schema().entries().stream().map(entry -> canonical.get(entry.name())).toList());
            children.add(new ModelStructure(boundary, List.of(rebased),
                    LayerState.metadata("name", branch.name(), "order", i)));
            for (LayerInfo row : child.layers())
                rows.add(new LayerInfo(scope + "/" + row.name(), row.kind(), row.inputs(), row.outputs(),
                        row.stateNames().stream().map(canonical::get).toList()));
        }
        Map<String, String> attributes = operation == Operation.CONCAT || operation == Operation.STACK
                ? LayerState.metadata("operation", operation.name(), "axis", axis)
                : LayerState.metadata("operation", operation.name());
        LayerInfo merge = new LayerInfo(name + "/merge", operation.name(),
                branches.stream().map(branch -> branch.model().outputDescriptor()).toList(),
                model.outputDescriptors(), List.of());
        rows.add(merge);
        children.add(new ModelStructure(merge, List.of(), attributes));
        LayerInfo boundary = new LayerInfo(name, "Merging", model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        return model.withInspection(rows, new ModelStructure(boundary, children, attributes));
    }

    public Tensor combine(Tensor[] outputs) {
        return switch (operation) {
            case CONCAT -> Tensor.concat(axis, outputs);
            case STACK -> Tensor.stack(axis, outputs);
            case ADD, MULTIPLY -> {
                Tensor result = outputs[0];
                for (int i = 1; i < outputs.length; i++)
                    result = operation == Operation.ADD ? result.add(outputs[i]) : result.mul(outputs[i]);
                yield result;
            }
        };
    }
}
