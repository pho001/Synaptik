package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Unpacks the legacy Gusty declaration whose branch connections were implicit. */
final class RevisionGusty {
    private static final List<String> BRANCHES = List.of("station", "nwpHistory", "nwpOutlook");

    private RevisionGusty() {}

    static ModelStructure expand(ModelArtifact source, ModelStructure root) {
        if (!root.layer().kind().equals("Sequential") || root.children().size() != 2
                || !root.children().getFirst().layer().kind().equals("Gusty")
                || !root.children().getLast().layer().kind().equals("Transform")) return root;
        var gusty = root.children().getFirst();
        if (gusty.layer().inputs().size() != BRANCHES.size() || gusty.layer().outputs().size() != 1)
            throw new IllegalArgumentException("Gusty needs station history, NWP history and NWP outlook");
        var wired = new ArrayList<ModelStructure>();
        var branches = new ArrayList<String>();
        for (String branch : BRANCHES) {
            String previous = "in:" + branches.size();
            for (var layer : gusty.children()) {
                if (!layer.layer().name().startsWith(branch + "/")) continue;
                wired.add(connect(layer, previous));
                previous = output(layer);
            }
            if (previous.startsWith("in:")) throw new IllegalArgumentException("Missing Gusty branch: " + branch);
            branches.add(previous);
        }
        var head = gusty.children().stream().filter(child -> child.layer().name().startsWith("head/")).toList();
        if (head.isEmpty() || wired.size() + head.size() != gusty.children().size())
            throw new IllegalArgumentException("Unrecognized Gusty layer topology");
        var join = new ModelStructure(new LayerInfo("head/concat", "Concat",
                wired.stream().filter(layer -> branches.contains(output(layer)))
                        .map(layer -> layer.layer().outputs().getFirst()).toList(),
                head.getFirst().layer().inputs(), List.of()), List.of(), Map.of("axis", "1"));
        wired.add(connect(join, branches.toArray(String[]::new)));
        String previous = output(join);
        for (var layer : head) {
            wired.add(connect(layer, previous));
            previous = output(layer);
        }
        var transform = inverseTransform(source, root.children().getLast());
        wired.add(connect(transform, previous));
        var layer = root.layer();
        var options = new LinkedHashMap<>(root.attributes());
        options.put("output/0", output(transform));
        options.put("architecture", "Gusty");
        return new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(),
                layer.stateNames()), wired, options);
    }

    private static ModelStructure inverseTransform(ModelArtifact source, ModelStructure transform) {
        var graph = source.program().inference().graph().graph();
        var nodes = graph.nodes();
        if (nodes.size() < 3) throw new IllegalArgumentException("Missing Gusty output transform");
        var tail = nodes.subList(nodes.size() - 3, nodes.size());
        if (!(tail.get(0).operation() instanceof GraphOperation.Primitive multiply
                && multiply.operation() instanceof ElementwiseOperation.ScalarMul scale
                && tail.get(1).operation() instanceof GraphOperation.Primitive add
                && add.operation() instanceof ElementwiseOperation.ScalarAdd offset
                && tail.get(2).operation() instanceof GraphOperation.Primitive exp
                && exp.operation() instanceof ElementwiseOperation.Expm1
                && tail.get(0).outputs().equals(tail.get(1).inputs())
                && tail.get(1).outputs().equals(tail.get(2).inputs())))
            throw new IllegalArgumentException("Unrecognized Gusty output transform");
        var layer = transform.layer();
        return new ModelStructure(new LayerInfo(layer.name(), "InverseLogStandardization", layer.inputs(),
                layer.outputs(), List.of()), List.of(), Map.of("scale", Float.toString(scale.value().float32Value()),
                "offset", Float.toString(offset.value().float32Value())));
    }

    private static String output(ModelStructure layer) {
        return "out:0:" + layer.layer().name();
    }

    private static ModelStructure connect(ModelStructure layer, String... inputs) {
        var options = new LinkedHashMap<>(layer.attributes());
        for (int i = 0; i < inputs.length; i++) options.put("input/" + i, inputs[i]);
        return new ModelStructure(layer.layer(), layer.children(), options);
    }
}
