package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.List;

/** Resolves the authored uses and logical data boundaries within one graph region. */
public final class AuthoredPorts {
    private final Graph graph;
    private final GraphNode[] producers;

    /** @param graph independently scoped authored graph region to index */
    public AuthoredPorts(Graph graph) {
        this.graph = graph;
        producers = new GraphNode[graph.values().size()];
        for (var node : graph.nodes())
            for (var result : node.outputs()) producers[result.value()] = node;
    }

    /**
     * @param value value ID in the indexed region
     * @return its defining node, or null for a region input
     */
    public GraphNode producer(ValueId value) { return producers[value.value()]; }

    /**
     * @param use anchored authored use in the indexed region
     * @return ordered graph values at its logical data inlets, not implicit state or mode operands;
     *         empty if the graph does not encode a recognized data boundary for this use
     */
    public List<ValueId> inputs(ModelStructure use) {
        var value = use.anchor().orElseThrow().result();
        var producer = producer(value);
        if (producer == null) return List.of(value);
        var layer = use.layer();
        // Alias is a data edge for Identity. For Branch and Opaque it only names the final result.
        if (producer.operation() instanceof GraphOperation.Alias && !layer.kind().equalsIgnoreCase("identity")) return List.of();
        var values = producer.inputs();
        int arity = layer.inputs().size();
        if (arity > 2 && layer.kind().equals(use.attributes().get("operation"))) {
            if (layer.kind().equals("ADD")) return foldInputs(producer, arity, Operation.Add.class);
            if (layer.kind().equals("MULTIPLY")) return foldInputs(producer, arity, Operation.Mul.class);
        }
        if (layer.kind().equals("Linear") && arity == 1) {
            var input = affineInput(producer, layer.inputs().getFirst());
            if (input != null) return List.of(input);
        }
        // These authored If wrappers take mode, then data, then state.
        if (producer.operation() instanceof GraphOperation.If
                && (layer.kind().equalsIgnoreCase("dropout") || layer.kind().equals("Opaque"))) {
            int end = 1 + arity;
            if (end <= values.size()) return values.subList(1, end);
        }
        return values;
    }

    /**
     * @param use authored use that consumes the operand
     * @param index zero-based operand index
     * @return stable diagnostic role of that data operand
     */
    public static String inputRole(ModelStructure use, int index) {
        if (use.layer().kind().equalsIgnoreCase("gather")) {
            if (index == 0) return "data";
            if (index == 1) return "indices";
        }
        return "input/" + index;
    }

    private List<ValueId> foldInputs(GraphNode node, int arity, Class<? extends Operation> operation) {
        var operands = new ValueId[arity];
        // Peel only the merge's left spine. A branch itself may end in the same primitive.
        for (int i = arity - 1; i > 0; i--) {
            if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive)
                    || !operation.isInstance(primitive.operation()) || node.inputs().size() != 2) return List.of();
            operands[i] = node.inputs().getLast();
            var left = node.inputs().getFirst();
            if (i == 1) operands[0] = left;
            else node = producer(left);
        }
        return List.of(operands);
    }

    private ValueId affineInput(GraphNode node, TensorDescriptor inputType) {
        if (isAdd(node)) {
            node = producer(node.inputs().getFirst());
            while (isCast(node)) node = producer(node.inputs().getFirst());
        }
        if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof LinearOperation.Matmul)) return null;
        var input = node.inputs().getFirst();
        var uncast = input;
        while (!graph.value(uncast).descriptor().hasSameElementType(inputType)) {
            var cast = producer(uncast);
            if (!isCast(cast)) return input;
            uncast = cast.inputs().getFirst();
        }
        return uncast;
    }

    private static boolean isAdd(GraphNode node) {
        return node.operation() instanceof GraphOperation.Primitive primitive && primitive.operation() instanceof Operation.Add;
    }

    private static boolean isCast(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Cast;
    }
}
