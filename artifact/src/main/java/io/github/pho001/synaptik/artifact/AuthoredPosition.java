package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;

final class AuthoredPosition {
    private AuthoredPosition() {}

    static boolean supports(ModelStructure use) {
        return use.attributes().containsKey("positionPrecision");
    }

    static Model.Source base(Model.Source source, AuthoredModelEdit.Use use, double base) {
        var declaration = use.declaration();
        if (!supports(declaration) || !declaration.layer().kind().equals("RotaryPositions"))
            throw new IllegalArgumentException("Expected an authored rotary position use");
        if (!Double.isFinite(base) || base <= 0) throw new IllegalArgumentException("rotary base must be positive and finite");
        double previous = Double.parseDouble(declaration.attributes().get("base"));
        var scope = AuthoredModelEdit.region(source.graph(), use.region());
        var ports = new AuthoredPorts(scope);
        var result = declaration.anchor().orElseThrow().result();
        var visited = ancestors(ports, inlets(ports, declaration), result);
        var width = declaration.layer().inputs().getFirst().shape().dimension(-1).staticSize().orElseThrow();
        GraphNode coefficient = null;
        for (int id = visited.nextSetBit(0); id >= 0; id = visited.nextSetBit(id + 1)) {
            var node = ports.producer(new ValueId(id));
            if (operation(node) instanceof Operation.Exp) {
                var multiply = ports.producer(node.inputs().getFirst());
                if (operation(multiply) instanceof ElementwiseOperation.ScalarMul step
                        && step.value().equals(logStep(previous, width, step.value().dataType()))) {
                    var cast = ports.producer(multiply.inputs().getFirst());
                    if (operation(cast) instanceof Operation.Cast
                            && operation(ports.producer(cast.inputs().getFirst())) instanceof IndexOperation.Iota iota
                            && iota.shape().equals(Shape.of(width / 2)) && iota.axis() == 0 && iota.dataType() == DataType.INT64) {
                        if (coefficient != null) throw new IllegalArgumentException("Ambiguous rotary frequency coefficient");
                        coefficient = multiply;
                    }
                }
            }
        }
        if (coefficient == null) throw new IllegalArgumentException("Native rotary frequency does not match the saved base");
        if (Double.compare(base, previous) == 0) return source;
        var old = (ElementwiseOperation.ScalarMul) operation(coefficient);
        var operation = new ElementwiseOperation.ScalarMul(logStep(base, width, old.value().dataType()));
        var tree = option(source, declaration, "base", Double.toString(base));
        if (operation.equals(old)) return AuthoredModelEdit.withStructure(source, tree);
        UnaryFragmentPrivacy.requireAffectedPath(source, scope, use.region(), coefficient.outputs().getFirst(), result, visited, ports);
        return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(declaration, coefficient),
                new GraphOperation.Primitive(operation), coefficient.inputs());
    }

    private static ScalarValue logStep(double base, long width, DataType type) {
        double value = -2.0 * Math.log(base) / width;
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }

    static Model.Source capacity(Model.Source source, AuthoredModelEdit.Use use, long capacity) {
        var declaration = use.declaration();
        if (!supports(declaration) || !declaration.layer().kind().equals("LearnedPositions") || !use.region().isEmpty())
            throw new IllegalArgumentException("Expected an authored learned position use in the root region");
        if (capacity <= 0) throw new IllegalArgumentException("maxLength must be positive");
        var slot = declaration.stateUses().stream().filter(state -> state.role().equals("weight"))
                .findFirst().orElseThrow().slot();
        var schema = source.computation().schema();
        var old = schema.entry(slot);
        var shape = old.descriptor().shape();
        if (shape.dimension(0).staticSize().orElseThrow() == capacity) return source;
        var activation = declaration.layer().inputs().getFirst().shape();
        if (!Boolean.parseBoolean(declaration.attributes().get("explicitPositions"))
                && !Boolean.parseBoolean(declaration.attributes().get("mask")) && activation.dimension(0).staticSize().orElse(1) != 0
                && capacity < activation.dimension(1).staticSize().orElse(0))
            throw new IllegalArgumentException("maxLength cannot be smaller than the automatic position count");
        if (hasAnotherConsumer(source.structure(), declaration, slot))
            throw new IllegalArgumentException("Cannot resize shared position table: " + slot);
        var entries = new ArrayList<>(schema.entries());
        int index = entries.indexOf(old);
        var descriptor = new TensorDescriptor(old.descriptor().dataType(),
                Shape.of(capacity, shape.dimension(1).staticSize().orElseThrow()));
        entries.set(index, new StateEntry(slot, old.role(), descriptor));
        var graph = source.graph();
        int slotPort = source.computation().bindings().get(index).inputIndex();
        requirePrivateTable(source, use, graph, graph.inputs().get(slotPort));
        var inputs = new ArrayList<>(graph.inputs().stream().map(id -> graph.value(id).descriptor()).toList());
        inputs.set(slotPort, descriptor);
        var edited = GraphEdit.retypeInputs(graph, inputs);
        return AuthoredHead.revised(source, edited, option(source, declaration, "maxLength", Long.toString(capacity)),
                entries, source.stateSlots());
    }

    private static void requirePrivateTable(Model.Source source, AuthoredModelEdit.Use use, Graph graph, ValueId table) {
        var ports = new AuthoredPorts(graph);
        var result = use.declaration().anchor().orElseThrow().result();
        var ancestors = ancestors(ports, inlets(ports, use.declaration()), result);
        if (!ancestors.get(table.value())) throw new IllegalArgumentException("Missing the native position table operand");
        UnaryFragmentPrivacy.requireAffectedPath(source, graph, use.region(), table, result, ancestors, ports);
    }

    private static BitSet ancestors(AuthoredPorts ports, List<ModelStructure> markers, ValueId result) {
        var visited = new BitSet();
        var pending = new ArrayDeque<ValueId>();
        var inlets = markers.stream().map(child -> child.anchor().orElseThrow().result()).toList();
        pending.add(result);
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (visited.get(value.value())) continue;
            visited.set(value.value());
            if (inlets.contains(value)) continue;
            var node = ports.producer(value);
            if (node != null) pending.addAll(node.inputs());
        }
        return visited;
    }

    private static boolean hasAnotherConsumer(ModelStructure root, ModelStructure use, String slot) {
        if (root != use && root.stateUses().stream().anyMatch(state -> state.slot().equals(slot))) return true;
        for (var child : root.children()) if (hasAnotherConsumer(child, use, slot)) return true;
        return false;
    }

    static Model.Source rewire(Model.Source source, AuthoredModelEdit.Use use, int operand, ModelStructure.Anchor from) {
        if (!from.region().equals(use.region())) throw new IllegalArgumentException("source belongs to a different region");
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var ports = new AuthoredPorts(local);
        var markers = inlets(ports, use.declaration());
        if (operand < 0 || operand >= markers.size()) throw new IllegalArgumentException("operand is outside the port range");
        var marker = markers.get(operand);
        var inlet = marker.anchor().orElseThrow().result();
        var node = ports.producer(inlet);
        if (node.inputs().getFirst().equals(from.result())) return source;
        if (!marker.layer().inputs().getFirst().equals(local.value(from.result()).descriptor()))
            throw new IllegalArgumentException("position port requires the same logical descriptor");
        var result = use.declaration().anchor().orElseThrow().result();
        UnaryFragmentPrivacy.requireAffectedPath(source, local, use.region(), inlet, result,
                ancestors(ports, markers, result), ports, marker);
        return AuthoredModelEdit.replace(source, new AuthoredModelEdit.Use(marker, node), node.operation(), List.of(from.result()));
    }

    private static List<ModelStructure> inlets(AuthoredPorts ports, ModelStructure use) {
        var operands = ports.inputs(use);
        if (operands.isEmpty() || operands.size() != use.layer().inputs().size())
            throw new IllegalArgumentException("Missing position inlet aliases in the selected region");
        return use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
    }

    private static Operation operation(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : null;
    }

    private static ModelStructure option(Model.Source source, ModelStructure use, String key, String value) {
        return AuthoredModelEdit.editUse(source.structure(), use.useId().orElseThrow(), current -> {
            var attributes = new HashMap<>(current.attributes());
            attributes.put(key, value);
            return new ModelStructure(current.layer(), current.children(), attributes,
                    current.useId(), current.stateUses(), current.anchor());
        });
    }
}
