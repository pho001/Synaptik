package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Producer/consumer indexes are built once for this immutable lexical graph. */
final class IrDiagrams {
    private record Use(int operation, int operand) {}

    private final ArtifactInspection.Region region;
    private final Graph graph;
    private final int[] producers;
    private final int[] resultSlots;
    private final int[] inputSlots;
    private final List<List<Use>> consumers;
    private final ArtifactInspection.DiagramPorts ports;

    IrDiagrams(ArtifactInspection document, ArtifactInspection.Region region) {
        this.region = region;
        graph = region.graph();
        ports = document.diagramPorts(region);
        producers = new int[graph.values().size()];
        resultSlots = new int[producers.length];
        inputSlots = new int[producers.length];
        Arrays.fill(producers, -1);
        Arrays.fill(inputSlots, -1);
        consumers = new ArrayList<>(producers.length);
        for (int i = 0; i < producers.length; i++) consumers.add(new ArrayList<>());
        for (int i = 0; i < graph.inputs().size(); i++) inputSlots[graph.inputs().get(i).value()] = i;
        for (int operation = 0; operation < graph.nodes().size(); operation++) {
            GraphNode node = graph.nodes().get(operation);
            for (int slot = 0; slot < node.outputs().size(); slot++) {
                int value = node.outputs().get(slot).value();
                producers[value] = operation;
                resultSlots[value] = slot;
            }
            for (int slot = 0; slot < node.inputs().size(); slot++)
                consumers.get(node.inputs().get(slot).value()).add(new Use(operation, slot));
        }
    }

    int nodeCount() { return graph.nodes().size(); }

    MermaidDiagram page(int firstNode, int count) {
        if (firstNode < 0 || firstNode > nodeCount() || count <= 0 || firstNode == nodeCount() && nodeCount() != 0)
            throw new IllegalArgumentException("IR page requires an existing first operation and a positive count");
        int end = (int) Math.min(nodeCount(), (long) firstNode + count);
        if (end - firstNode > 256 || (long) graph.inputs().size() + graph.outputs().size() > 256)
            throw tooLarge();
        return new Page(firstNode, end).diagram();
    }

    private final class Page {
        private final int first;
        private final int end;
        private final List<MermaidDiagram.Node> nodes = new ArrayList<>();
        private final List<MermaidDiagram.Edge> edges = new ArrayList<>();
        private final Map<Integer, Integer> operations = new LinkedHashMap<>();
        private final Map<ValueId, Integer> values = new LinkedHashMap<>();

        Page(int first, int end) { this.first = first; this.end = end; }

        MermaidDiagram diagram() {
            var relevant = new LinkedHashSet<ValueId>();
            relevant.addAll(graph.inputs());
            relevant.addAll(graph.outputs());
            for (int i = first; i < end; i++) {
                operation(i);
                relevant.addAll(graph.nodes().get(i).inputs());
                relevant.addAll(graph.nodes().get(i).outputs());
            }
            for (ValueId value : relevant) value(value);
            for (ValueId value : relevant) {
                int source = producers[value.value()];
                int port = values.get(value);
                if (source >= 0) {
                    edge(operation(source), port, (inside(source) ? "result " : "import result ")
                            + resultSlots[value.value()] + " = %" + value.value(), resultSlots[value.value()]);
                }
                if (inside(source)) {
                    for (Use use : consumers.get(value.value())) {
                        if (!inside(use.operation()))
                            edge(port, operation(use.operation()), "export to operand " + use.operand() + " = %" + value.value());
                    }
                }
            }
            for (int index = first; index < end; index++) {
                List<ValueId> inputs = graph.nodes().get(index).inputs();
                for (int slot = 0; slot < inputs.size(); slot++)
                    edge(values.get(inputs.get(slot)), operation(index), "operand " + slot + " = %" + inputs.get(slot).value());
            }
            for (int slot = 0; slot < graph.outputs().size(); slot++) {
                ValueId value = graph.outputs().get(slot);
                String role = "region output " + slot + role(value);
                int publication = add("Publication " + slot + " = %" + value.value() + role(value), MermaidDiagram.Shape.BOX,
                        new MermaidDiagram.Port(region, value, role, state(value)));
                edge(values.get(value), publication, inputSlots[value.value()] >= 0 ? "input-output alias" : "publication");
            }
            String range = nodeCount() == 0 ? "no operations / 0" : "operations " + first + "-" + (end - 1) + " / " + nodeCount();
            return new MermaidDiagram("IR: " + region.path() + " | " + range,
                    "Exact local ValueId dependencies, with ordered operand/result ports. External operations are explicit window boundaries; only incident ports are shown. All region inputs/publications remain visible. No activation values.",
                    nodes, edges);
        }

        private int value(ValueId value) {
            int index = value.value();
            String origin = inputSlots[index] >= 0 ? "Input " + inputSlots[index] : inside(producers[index]) ? "Value" : "External value";
            String role = (inputSlots[index] >= 0 ? "region input " + inputSlots[index]
                    : "result " + resultSlots[index] + " from operation " + producers[index]) + role(value);
            int node = add(origin + " %" + index + role(value), MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Port(region, value, role, state(value)));
            values.put(value, node);
            return node;
        }

        private int operation(int index) {
            Integer known = operations.get(index);
            if (known != null) return known;
            GraphNode node = graph.nodes().get(index);
            GraphOperation operation = node.operation();
            String name = operation instanceof GraphOperation.Primitive primitive
                    ? primitive.operation().getClass().getSimpleName() : operation.getClass().getSimpleName();
            String label = inside(index) ? "Operation " + index + ": " + name
                    : "External operation " + index + " (" + (index < first ? "before" : "after") + " window): " + name;
            boolean conditional = operation instanceof GraphOperation.If || operation instanceof GraphOperation.RuntimeIf;
            int id = add(label, conditional ? MermaidDiagram.Shape.DECISION : MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Operation(region, index));
            operations.put(index, id);
            return id;
        }

        private boolean inside(int operation) { return operation >= first && operation < end; }

        private int add(String label, MermaidDiagram.Shape shape, MermaidDiagram.Target target) {
            if (nodes.size() >= 256) throw tooLarge();
            int id = nodes.size();
            nodes.add(new MermaidDiagram.Node(label, shape, target));
            return id;
        }

        private void edge(int from, int to, String label) {
            edge(from, to, label, 0);
        }

        private void edge(int from, int to, String label, int outputPort) {
            if (edges.size() >= 1024) throw tooLarge();
            edges.add(new MermaidDiagram.Edge(from, to, label, false, false, outputPort));
        }
    }

    private String role(ValueId value) {
        String role = ports.roles().get(value);
        return role == null ? "" : "; " + role;
    }

    private Optional<String> state(ValueId value) { return Optional.ofNullable(ports.stateInputs().get(value)); }

    private static IllegalArgumentException tooLarge() {
        return new IllegalArgumentException("IR dependency window exceeds 256 boxes or 1024 edges; choose a smaller operation window or child region. No dependencies were omitted.");
    }
}
