package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.layers.control.Merging;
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

/** A checked fork declaration shared by the Java forward and authored capture. */
public record MergePlan(String name, Operation operation, int axis, List<Merging.Branch> branches, LayerState state)
        implements DeclaredPlan {
    public enum Operation { CONCAT, STACK, ADD, MULTIPLY }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> values, ForwardMode mode) {
        Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
        Tensor[] outputs = new Tensor[branches.size()];
        for (int i = 0; i < branches.size(); i++)
            outputs[i] = state.forward(branches.get(i).model(), inputs, values, mode, updates).output();
        return new ForwardResult(List.of(combine(outputs)), updates);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var children = new ArrayList<ModelStructure>(branches.size() + 1);
        for (int i = 0; i < branches.size(); i++) {
            var branch = branches.get(i);
            Model child = branch.model();
            String scope = name + "/" + branch.name();
            Map<String, String> canonical = state.names(child);
            LayerInfo inlet = new LayerInfo(scope, "Branch", child.inputDescriptors(), child.outputDescriptors(),
                    child.schema().entries().stream().map(entry -> canonical.get(entry.name())).toList());
            children.add(new ModelStructure(inlet, List.of(),
                    Map.of("name", branch.name(), "order", Integer.toString(i))));
        }
        Map<String, String> attributes = operation == Operation.CONCAT || operation == Operation.STACK
                ? Map.of("operation", operation.name(), "axis", Integer.toString(axis))
                : Map.of("operation", operation.name());
        LayerInfo merge = new LayerInfo(name + "/merge", operation.name(),
                branches.stream().map(branch -> branch.model().outputDescriptor()).toList(),
                boundary.outputs(), List.of());
        children.add(new ModelStructure(merge, List.of(), attributes));
        var root = new LayerInfo(name, "Merging", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(root, children, attributes);
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        var children = new ArrayList<ModelStructure>(boundary.children().size());
        for (int i = 0; i < branches.size(); i++) {
            var inlet = boundary.children().get(i);
            var child = branches.get(i).model();
            children.add(new ModelStructure(inlet.layer(),
                    List.of(presentation.describe(child).rebase(inlet.layer().name() + "/", state.names(child))),
                    inlet.attributes()));
        }
        children.add(boundary.children().getLast());
        return new ModelStructure(boundary.layer(), children, boundary.attributes());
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
