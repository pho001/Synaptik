package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.Font;
import java.awt.font.FontRenderContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import org.eclipse.elk.alg.layered.options.LayeredOptions;
import org.eclipse.elk.core.RecursiveGraphLayoutEngine;
import org.eclipse.elk.core.math.ElkPadding;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.core.options.EdgeRouting;
import org.eclipse.elk.core.options.PortConstraints;
import org.eclipse.elk.core.options.PortSide;
import org.eclipse.elk.core.util.BasicProgressMonitor;
import org.eclipse.elk.graph.ElkEdge;
import org.eclipse.elk.graph.ElkNode;
import org.eclipse.elk.graph.ElkPort;
import org.eclipse.elk.graph.util.ElkGraphUtil;

/** Builds one scope from declared NN metadata and asks ELK to lay it out. */
final class NetworkLayout {
    static final Font EDGE_FONT = new Font(Font.SANS_SERIF, Font.PLAIN, 11);

    private final ElkNode graph = ElkGraphUtil.createGraph();
    private final List<Node> nodes = new ArrayList<>();
    private final Set<ElkEdge> annotations = new HashSet<>();
    private final PortSide inSide;
    private final PortSide outSide;

    private NetworkLayout(Direction direction) {
        inSide = direction == Direction.RIGHT ? PortSide.WEST : PortSide.NORTH;
        outSide = direction == Direction.RIGHT ? PortSide.EAST : PortSide.SOUTH;
        graph.setProperty(CoreOptions.ALGORITHM, LayeredOptions.ALGORITHM_ID);
        graph.setProperty(CoreOptions.DIRECTION, direction);
        graph.setProperty(CoreOptions.EDGE_ROUTING, EdgeRouting.ORTHOGONAL);
        graph.setProperty(CoreOptions.PADDING, new ElkPadding(18));
        graph.setProperty(CoreOptions.SPACING_NODE_NODE, 22.0);
        graph.setProperty(LayeredOptions.SPACING_NODE_NODE_BETWEEN_LAYERS, 19.0);
    }

    static Result compute(ModelStructure scope, Direction direction) {
        var layout = new NetworkLayout(direction);
        layout.build(scope);
        new RecursiveGraphLayoutEngine().layout(layout.graph, new BasicProgressMonitor() {
            @Override public boolean isCanceled() { return Thread.currentThread().isInterrupted(); }
        });
        return new Result(layout.graph, List.copyOf(layout.nodes), Set.copyOf(layout.annotations));
    }

    private void build(ModelStructure scope) {
        var layer = scope.layer();
        Node input = node("Input", layer.inputs(), true);
        Node output = node("Output", layer.outputs(), false);
        var blocks = scope.children().stream().map(this::block).toList();
        switch (layer.kind()) {
            case "Sequential", "Repeat", "Branch" -> sequence(scope, input, output, blocks);
            case "Residual" -> {
                if (blocks.size() == 2 && "0".equals(scope.attributes().get("skipInput"))) {
                    var body = blocks.getFirst();
                    var add = blocks.getLast();
                    tuple(input, body);
                    link(input, 0, add, 0, "skip");
                    link(body, 0, add, 1, "");
                    tuple(add, output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Merging" -> {
                if (blocks.size() >= 3 && blocks.getLast().structure().layer().kind()
                        .equals(scope.attributes().get("operation"))) {
                    var merge = blocks.getLast();
                    for (int i = 0; i < blocks.size() - 1; i++) {
                        var branch = blocks.get(i);
                        tuple(input, branch);
                        link(branch, 0, merge, i, "");
                    }
                    tuple(merge, output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Conditional" -> {
                if (blocks.size() == 3) conditional(scope, input, output, blocks);
                else opaque(scope, input, output, blocks);
            }
            case "Projection" -> {
                if (blocks.size() == 2 && number(scope.attributes().get("outputIndex")) >= 0) {
                    tuple(input, blocks.getFirst());
                    link(blocks.getFirst(), number(scope.attributes().get("outputIndex")), blocks.getLast(), 0, "");
                    tuple(blocks.getLast(), output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Wired" -> wired(scope, input, output, blocks);
            default -> opaque(scope, input, output, blocks);
        }
    }

    private void sequence(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        if (scope.layer().kind().equals("Sequential") && !blocks.isEmpty()) {
            Node previous = input;
            var auxiliary = new HashMap<String, Node>();
            for (var block : blocks) {
                link(previous, 0, block, 0, "");
                for (int port = 1; port < block.inputs().size(); port++) {
                    String name = block.structure().attributes().get("input/" + port);
                    if (name == null) continue;
                    var descriptor = block.inputs().get(port);
                    var source = auxiliary.computeIfAbsent(name, key -> node(key, List.of(descriptor), true));
                    link(source, 0, block, port, "");
                }
                previous = block;
            }
            tuple(previous, output);
        } else {
            Node previous = input;
            for (var block : blocks) {
                tuple(previous, block);
                previous = block;
            }
            tuple(previous, output);
        }
    }

    private void conditional(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var predicate = blocks.getFirst();
        var outputs = scope.layer().outputs();
        var alternatives = new ArrayList<>(outputs);
        alternatives.addAll(outputs);
        var select = add("Select", "", alternatives, outputs, null);
        tuple(input, predicate);
        for (int i = 1; i < blocks.size(); i++) {
            var branch = blocks.get(i);
            tuple(input, branch);
            if (!predicate.outputs().isEmpty())
                edge(predicate.output(0), port(branch.geometry(), inSide), i == 1 ? "true" : "false");
            for (int j = 0; j < outputs.size(); j++) link(branch, j, select, (i - 1) * outputs.size() + j, "");
        }
        tuple(select, output);
    }

    private void wired(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var previous = new HashMap<String, Node>();
        String scopeName = scope.layer().name();
        String prefix = scopeName.substring(0, scopeName.lastIndexOf('/') + 1);
        for (var block : blocks) {
            for (int i = 0; i < block.inputs().size(); i++)
                wire(block.structure().attributes().get("input/" + i), input, previous, block, i);
            String name = block.structure().layer().name();
            previous.put(name.startsWith(prefix) ? name.substring(prefix.length()) : name, block);
        }
        for (int i = 0; i < output.inputs().size(); i++)
            wire(scope.attributes().get("output/" + i), input, previous, output, i);
    }

    private void wire(String reference, Node input, Map<String, Node> blocks, Node target, int port) {
        if (reference == null) return;
        String[] parts = reference.split(":", 3);
        if (parts.length == 2 && parts[0].equals("in")) {
            link(input, number(parts[1]), target, port, "");
        } else if (parts.length == 3 && parts[0].equals("out")) {
            Node source = blocks.get(parts[2]);
            if (source != null) link(source, number(parts[1]), target, port, "");
        }
    }

    private void opaque(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var operation = block(scope);
        tuple(input, operation);
        tuple(operation, output);
        // shortcut: treat unsupported scope kinds as opaque until their port bindings can be represented exactly
        for (var child : blocks) {
            ensureEdgeLimit();
            var edge = ElkGraphUtil.createSimpleEdge(operation.geometry(), child.geometry());
            label(edge, "contains");
            annotations.add(edge);
        }
    }

    private Node node(String title, List<TensorDescriptor> values, boolean source) {
        return add(title, "", source ? List.of() : values, source ? values : List.of(), null);
    }

    private Node block(ModelStructure structure) {
        var layer = structure.layer();
        String name = layer.name();
        if (name.endsWith("/model")) name = name.substring(0, name.length() - "/model".length());
        String title = name.substring(name.lastIndexOf('/') + 1);
        String kind = switch (layer.kind()) {
            case "ResidualAdd", "ADD" -> "Add";
            case "CONCAT" -> "Concat";
            case "STACK" -> "Stack";
            case "MULTIPLY" -> "Multiply";
            default -> layer.kind();
        };
        if (layer.kind().equals("ResidualAdd") || title.equals("merge")) title = kind;
        return add(title, kind, layer.inputs(), layer.outputs(), structure);
    }

    private Node add(String title, String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                     ModelStructure structure) {
        if (nodes.size() >= 256)
            throw new IllegalArgumentException("This scope exceeds 256 nodes.");
        var geometry = ElkGraphUtil.createNode(graph);
        geometry.setIdentifier("n" + nodes.size());
        double portSpan = 9.0 * Math.max(inputs.size(), outputs.size()) + 8;
        if (inSide == PortSide.WEST) geometry.setDimensions(112, Math.max(54, portSpan));
        else geometry.setDimensions(Math.max(112, portSpan), 54);
        geometry.setProperty(CoreOptions.PORT_CONSTRAINTS, PortConstraints.FIXED_SIDE);
        for (var ignored : inputs) port(geometry, inSide);
        for (var ignored : outputs) port(geometry, outSide);
        var node = new Node(geometry, title, kind, inputs, outputs, structure);
        nodes.add(node);
        return node;
    }

    private static ElkPort port(ElkNode node, PortSide side) {
        var port = ElkGraphUtil.createPort(node);
        port.setIdentifier(node.getIdentifier() + "." + node.getPorts().size());
        port.setProperty(CoreOptions.PORT_SIDE, side);
        port.setDimensions(5, 5);
        return port;
    }

    private void tuple(Node from, Node to) {
        for (int i = 0; i < Math.min(from.outputs().size(), to.inputs().size()); i++) link(from, i, to, i, "");
    }

    private void link(Node from, int output, Node to, int input, String caption) {
        if (output < 0 || output >= from.outputs().size() || input < 0 || input >= to.inputs().size()) return;
        var shape = from.outputs().get(output).shape();
        String text = shape.isFullyStatic()
                ? (shape.rank() == 0 ? "scalar" : Arrays.stream(shape.toLongArray()).mapToObj(Long::toString)
                        .collect(Collectors.joining("×")))
                : shape.toString();
        edge(from.output(output), to.geometry().getPorts().get(input), caption.isEmpty() ? text : caption + " · " + text);
    }

    private void edge(ElkPort from, ElkPort to, String caption) {
        ensureEdgeLimit();
        label(ElkGraphUtil.createSimpleEdge(from, to), caption);
    }

    private void ensureEdgeLimit() {
        if (graph.getContainedEdges().size() >= 1024)
            throw new IllegalArgumentException("This scope exceeds 1024 connections.");
    }

    private static void label(ElkEdge edge, String caption) {
        String text = caption.length() > 28 ? caption.substring(0, 27) + "…" : caption;
        var bounds = EDGE_FONT.getStringBounds(text, new FontRenderContext(null, true, true));
        ElkGraphUtil.createLabel(text, edge).setDimensions(Math.ceil(bounds.getWidth()), 14);
    }

    private static int number(String value) {
        try { return Integer.parseInt(value); }
        catch (NumberFormatException ignored) { return -1; }
    }

    record Node(ElkNode geometry, String title, String kind, List<TensorDescriptor> inputs,
                List<TensorDescriptor> outputs, ModelStructure structure) {
        ElkPort output(int index) { return geometry.getPorts().get(inputs.size() + index); }
    }

    record Result(ElkNode graph, List<Node> nodes, Set<ElkEdge> annotations) {}
}
