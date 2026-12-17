package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.ArrayList;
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
        if (layer.kind().equals("RecurrentOutput")) return List.of();
        // Alias is a data edge for single-input selections. For Branch and Opaque it only names the result.
        if (producer.operation() instanceof GraphOperation.Alias) {
            if (layer.kind().equals("Sequential")) return scopeInputs(use);
            if (!isDataAlias(layer.kind())) return List.of();
        }
        var values = producer.inputs();
        int arity = layer.inputs().size();
        if (recurrent(use) && producer.operation() instanceof GraphOperation.Primitive primitive
                && (primitive.operation() instanceof StructuredOperation.Rnn
                    || primitive.operation() instanceof StructuredOperation.Gru
                    || primitive.operation() instanceof StructuredOperation.Lstm)) {
            boolean shared = sharedLengths(use);
            boolean initial = explicitInitialState(use);
            boolean hasCell = primitive.operation() instanceof StructuredOperation.Lstm;
            int side = shared ? 2 : 1;
            if (arity != side + (!initial ? 0 : hasCell ? 2 : 1)) return List.of();
            var data = beforeCast(values.getFirst(), layer.inputs().getFirst());
            if (!initial) return shared ? List.of(data, values.get(1)) : List.of(data);
            var hidden = beforeCast(values.get(2), layer.inputs().get(side));
            if (!hasCell) return shared ? List.of(data, values.get(1), hidden) : List.of(data, hidden);
            var cell = beforeCast(values.get(3), layer.inputs().get(side + 1));
            return shared ? List.of(data, values.get(1), hidden, cell) : List.of(data, hidden, cell);
        }
        if (arity > 2 && layer.kind().equals(use.attributes().get("operation"))) {
            if (layer.kind().equals("ADD")) return foldInputs(producer, arity, Operation.Add.class);
            if (layer.kind().equals("MULTIPLY")) return foldInputs(producer, arity, Operation.Mul.class);
        }
        if (layer.kind().equals("Linear") && arity == 1) {
            var input = affineInput(producer, layer.inputs().getFirst());
            if (input != null) return List.of(input);
        }
        if (producer.operation() instanceof GraphOperation.While loop && layer.kind().equals("While"))
            return loopInputs(use, values, loop.carryCount());
        // These authored If wrappers take mode, then data, then state.
        if (producer.operation() instanceof GraphOperation.If
                && (layer.kind().equalsIgnoreCase("dropout") || layer.kind().equals("Opaque")
                    || layer.kind().equals("OpaqueOutput") || layer.kind().equals("Conditional"))) {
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
        if (recurrent(use) && index >= 0 && index < use.layer().inputs().size()) {
            if (index == 0) return "data";
            if (sharedLengths(use)) {
                if (index == 1) return "lengths";
                index--;
            }
            return index == 1 ? "initialHidden" : "initialCell";
        }
        return "input/" + index;
    }

    private static List<ValueId> loopInputs(ModelStructure use, List<ValueId> values, int allCarry) {
        int arity = use.layer().inputs().size();
        int carry;
        try {
            carry = Integer.parseInt(use.attributes().getOrDefault("carryCount", "0"));
        } catch (NumberFormatException invalid) {
            return List.of();
        }
        if (carry < 1 || carry > arity || carry > allCarry || arity - carry > values.size() - allCarry)
            return List.of();
        var data = new ArrayList<ValueId>(arity);
        data.addAll(values.subList(0, carry));
        data.addAll(values.subList(allCarry, allCarry + arity - carry));
        return List.copyOf(data);
    }

    private static boolean isDataAlias(String kind) {
        return kind.equalsIgnoreCase("identity") || kind.equals("FinalHidden")
                || kind.equals("Projection") || kind.equals("RepeatPort") || kind.equals("ScopeInput")
                || kind.equals("ScopeOutput");
    }

    private List<ValueId> scopeInputs(ModelStructure use) {
        ArrayList<ValueId> inputs = null;
        var scope = use.anchor().orElseThrow().region();
        for (var child : use.children()) {
            if (!child.layer().kind().equals("ScopeInput")) continue;
            var anchor = child.anchor().orElse(null);
            if (anchor == null || !scope.equals(anchor.region())) return List.of();
            var inlet = producer(anchor.result());
            if (inlet == null || !(inlet.operation() instanceof GraphOperation.Alias)) return List.of();
            if (inputs == null) inputs = new ArrayList<>(use.layer().inputs().size());
            inputs.add(inlet.inputs().getFirst());
        }
        return inputs != null && inputs.size() == use.layer().inputs().size() ? List.copyOf(inputs) : List.of();
    }

    private static boolean recurrent(ModelStructure use) {
        return switch (use.layer().kind()) {
            case "RNN", "GRU", "LSTM", "RNNScan", "GRUScan", "LSTMScan" -> true;
            default -> false;
        };
    }

    private static boolean sharedLengths(ModelStructure use) {
        return Boolean.parseBoolean(use.attributes().get("lengthAware"));
    }

    private static boolean explicitInitialState(ModelStructure use) {
        return "INPUT".equals(use.attributes().get("initialState"));
    }

    private ValueId beforeCast(ValueId input, TensorDescriptor logical) {
        var value = input;
        while (!graph.value(value).descriptor().hasSameElementType(logical)) {
            var node = producer(value);
            if (!isCast(node)) return input;
            value = node.inputs().getFirst();
        }
        return value;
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
        return beforeCast(node.inputs().getFirst(), inputType);
    }

    private static boolean isAdd(GraphNode node) {
        return node.operation() instanceof GraphOperation.Primitive primitive && primitive.operation() instanceof Operation.Add;
    }

    private static boolean isCast(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Cast;
    }
}
