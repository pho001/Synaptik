package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Proves that every consumer of a stored value uses it in the same affine role. */
final class AffineBuffers {
    private AffineBuffers() {}

    static Set<String> eligible(Model.Source source, ModelProgram saved) {
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);
        var counts = new int[graph.values().size()];
        for (var node : graph.nodes()) for (var input : node.inputs()) counts[input.value()]++;
        for (var output : graph.outputs()) counts[output.value()]++;

        var remaining = new HashMap<String, Integer>();
        var candidates = new HashMap<String, ValueId>();
        var original = saved.source().orElseThrow();
        var schema = original.computation().schema();
        var state = source.computation();
        for (var entry : state.schema().entries()) {
            var name = entry.name();
            var slot = source.stateSlots().get(name);
            var binding = state.bindings().get(state.schema().indexOf(name));
            if (entry.role() != StateRole.BUFFER || binding.updateIndex().isPresent()
                    || entry.descriptor().hasLogicalFormat() || !entry.descriptor().dataType().isFloating()
                    || !slot.equals(original.stateSlots().get(name)) || !entry.equals(schema.entry(name))) continue;
            var input = graph.inputs().get(binding.inputIndex());
            if (counts[input.value()] == 0) continue;
            candidates.put(name, input);
            remaining.put(name, counts[input.value()]);
        }
        for (var input : saved.inputDefaults()) remaining.remove(input.stateName());
        var pending = new ArrayDeque<ModelStructure>();
        pending.push(source.structure());
        var verified = new HashSet<ValueId>();
        while (!pending.isEmpty()) {
            var use = pending.pop();
            pending.addAll(use.children());
            if (use.stateUses().isEmpty()) continue;
            var roles = match(use, graph, ports, counts);
            for (var stateUse : use.stateUses()) {
                var name = stateUse.slot();
                if (!remaining.containsKey(name)) continue;
                var operand = roles.get(stateUse.role());
                if (operand == null || !stateUse.role().equals(source.stateSlots().get(name).localName())
                        || !candidates.get(name).equals(operand.value()) || !verified.add(operand.consumer())) {
                    remaining.remove(name);
                } else {
                    remaining.computeIfPresent(name, (_, count) -> count - 1);
                }
            }
        }
        remaining.values().removeIf(count -> count != 0);
        return Set.copyOf(remaining.keySet());
    }

    private record Operand(ValueId value, ValueId consumer) {}

    private static Map<String, Operand> match(ModelStructure use, Graph graph, AuthoredPorts ports, int[] counts) {
        if (use.anchor().isEmpty() || !use.anchor().get().region().isEmpty() || use.children().size() != 1
                || !use.children().getFirst().layer().kind().equals("ScopeInput")
                || use.children().getFirst().anchor().isEmpty()) return Map.of();
        var result = use.anchor().get().result();
        var output = ports.producer(result);
        var sum = primitive(output) instanceof Operation.Add;
        var product = sum ? ports.producer(output.inputs().getFirst()) : output;
        if (primitive(product) instanceof ElementwiseOperation.ScalarMul)
            product = ports.producer(product.inputs().getFirst());
        if (!(primitive(product) instanceof LinearOperation.Matmul)) return Map.of();
        var inlet = use.children().getFirst().anchor().get();
        if (!inlet.region().isEmpty()) return Map.of();
        var data = inlet.result();
        if (!transpose(ports, product.inputs().getFirst(), counts).equals(data)
                || !(operation(ports, data) instanceof GraphOperation.Alias)) return Map.of();
        var weight = transpose(ports, product.inputs().getLast(), counts);
        var matrix = new Operand(weight, product.outputs().getFirst());
        if (!sum) return Map.of("weight", matrix);
        var bias = output.inputs().getLast();
        if (primitive(ports.producer(bias)) instanceof ElementwiseOperation.ScalarMul && counts[bias.value()] == 1)
            bias = ports.producer(bias).inputs().getFirst();
        if (primitive(ports.producer(bias)) instanceof Operation.Expand && counts[bias.value()] == 1)
            bias = ports.producer(bias).inputs().getFirst();
        // Exact-shape affine bias may include a shape assertion before broadcasting.
        var assertion = ports.producer(bias);
        if (primitive(assertion) instanceof Operation.Reshape reshape && counts[bias.value()] == 1
                && reshape.targetShape().equals(graph.value(assertion.inputs().getFirst()).descriptor().shape()))
            bias = assertion.inputs().getFirst();
        return Map.of("weight", matrix, "bias", new Operand(bias, result));
    }

    private static GraphOperation operation(AuthoredPorts ports, ValueId id) {
        var node = ports.producer(id);
        return node == null ? null : node.operation();
    }

    private static ValueId transpose(AuthoredPorts ports, ValueId id, int[] counts) {
        var node = ports.producer(id);
        return counts[id.value()] == 1 && primitive(node) instanceof IndexOperation.Permute permute
                && permute.axes().equals(List.of(1, 0)) ? node.inputs().getFirst() : id;
    }

    private static Operation primitive(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive p ? p.operation() : null;
    }
}
