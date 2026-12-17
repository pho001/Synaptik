package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import java.util.LinkedHashMap;
import java.util.List;

/** Edits the one native producer, never an independently reconstructed values or indices result. */
final class AuthoredTopK {
    private AuthoredTopK() {}

    static Model.Source revise(Model.Source source, ModelStructure use, long k, int axis) {
        var selected = switch (use.layer().kind()) {
            case "topK" -> selectTuple(source, use);
            case "topKValues", "topKIndices" -> AuthoredModelEdit.find(source, use.useId().orElseThrow());
            default -> throw invalid();
        };
        if (!(selected.node().operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof ReductionOperation.TopK current)) throw invalid();
        var data = selected.node().inputs().getFirst();
        var graph = AuthoredModelEdit.region(source.graph(), selected.region());
        var ports = new AuthoredPorts(graph);
        var logical = ports.inputs(selected.declaration());
        boolean indices = use.layer().kind().equals("topKIndices");
        var result = selected.declaration().anchor().orElseThrow().result();
        if (logical.size() != 1 || !reachesInlet(ports, data, logical.getFirst())
                || !selected.node().outputs().get(indices ? 1 : 0).equals(result)) throw invalid();
        var shape = graph.value(data).descriptor().shape();
        var next = new ReductionOperation.TopK(shape.normalizeAxis(axis), k, current.largest(), current.sorted());
        var count = Long.toString(k);
        var dimension = Integer.toString(axis);
        if (next.equals(current) && count.equals(use.attributes().get("k")) && dimension.equals(use.attributes().get("axis")))
            return source;
        var attributes = new LinkedHashMap<>(use.attributes());
        attributes.put("k", count);
        attributes.put("axis", dimension);
        var tree = AuthoredModelEdit.editUse(source.structure(), use.useId().orElseThrow(), node -> {
            var children = node.children();
            if (isTuple(node)) children = children.stream().map(port -> {
                if (!port.layer().kind().equals("TopKOutput")) return port;
                var options = new LinkedHashMap<>(port.attributes());
                options.put("axis", dimension);
                return new ModelStructure(port.layer(), port.children(), options, port.useId(), port.stateUses(), port.anchor());
            }).toList();
            return new ModelStructure(node.layer(), children, attributes, node.useId(), node.stateUses(), node.anchor());
        });
        return next.equals(current) ? AuthoredModelEdit.withStructure(source, tree)
                : AuthoredModelEdit.replace(source, tree, selected, new GraphOperation.Primitive(next), List.of(data));
    }

    private static boolean reachesInlet(AuthoredPorts ports, ValueId operand, ValueId inlet) {
        while (!operand.equals(inlet)) {
            var node = ports.producer(operand);
            if (node == null || !(node.operation() instanceof GraphOperation.Alias)) return false;
            operand = node.inputs().getFirst();
        }
        return true;
    }

    static void validateChangedInput(ModelStructure use, AuthoredPorts ports, List<TensorDescriptor> inputs) {
        if (!use.attributes().containsKey("selectionPrecision") && !use.layer().kind().equals("TopKOutput")) return;
        var axis = use.attributes().get("axis");
        if (axis == null) return;
        var oldInput = use.layer().inputs().getFirst();
        var newInput = inputs.getFirst();
        int declaredAxis = Integer.parseInt(axis);
        if (!oldInput.shape().isRanked() || !newInput.shape().isRanked()
                || oldInput.shape().normalizeAxis(declaredAxis) != newInput.shape().normalizeAxis(declaredAxis))
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared TopK axis");
        if (oldInput.hasSameElementType(newInput)) return;
        var node = ports.producer(use.anchor().orElseThrow().result());
        if (oldInput.encodedDataType().isEmpty() && newInput.encodedDataType().isEmpty()
                && node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof ReductionOperation.TopK) return;
        throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its TopK ordering representation");
    }

    private static AuthoredModelEdit.Use selectTuple(Model.Source source, ModelStructure use) {
        if (!isTuple(use)) throw invalid();
        var valuePort = use.children().getFirst();
        var indexPort = use.children().get(1);
        var values = AuthoredModelEdit.find(source, valuePort.useId().orElseThrow());
        var indices = AuthoredModelEdit.find(source, indexPort.useId().orElseThrow());
        if (!values.region().equals(indices.region()) || !values.node().equals(indices.node())
                || !values.node().outputs().equals(List.of(valuePort.anchor().orElseThrow().result(),
                        indexPort.anchor().orElseThrow().result()))) throw invalid();
        return values;
    }

    static boolean isTuple(ModelStructure use) {
        return use.layer().kind().equals("topK") && use.children().size() >= 2
                && port(use.children().getFirst(), "values") && port(use.children().get(1), "indices");
    }

    static LayerInfo tupleLayer(LayerInfo layer, List<ModelStructure> children) {
        var values = children.getFirst().layer();
        var indices = children.get(1).layer();
        if (!values.inputs().equals(indices.inputs()))
            throw new IllegalArgumentException("The TopK port inputs no longer match at " + layer.name());
        var outputs = List.of(values.outputs().getFirst(), indices.outputs().getFirst());
        return layer.inputs().equals(values.inputs()) && layer.outputs().equals(outputs) ? layer
                : new LayerInfo(layer.name(), layer.kind(), values.inputs(), outputs, layer.stateNames());
    }

    private static boolean port(ModelStructure use, String role) {
        return use.layer().kind().equals("TopKOutput") && use.anchor().isPresent() && role.equals(use.attributes().get("outputRole"));
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("Expected the two ordered ports of a native TopK producer");
    }
}
