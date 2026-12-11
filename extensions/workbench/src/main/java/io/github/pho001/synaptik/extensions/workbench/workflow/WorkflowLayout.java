package io.github.pho001.synaptik.extensions.workbench.workflow;

import java.awt.Point;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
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

final class WorkflowLayout {
    private static final int OUTLET_SPACING = 20;

    private WorkflowLayout() {}

    record Outlet(ElkPort port, Workflow.Port definition, Workflow.Wire wire) {}

    record Node(ElkNode geometry, List<ElkPort> inputs, List<Outlet> outlets) {}

    record Layout(ElkNode graph, Map<String, Node> nodes, Map<Workflow.Wire, ElkEdge> edges) {
        Point location(String id) {
            var node = nodes.get(id).geometry();
            return new Point((int) Math.round(node.getX()), (int) Math.round(node.getY()));
        }

        boolean placed(List<Workflow.Block> blocks) {
            return blocks.size() == nodes.size() && blocks.stream().allMatch(block -> {
                var point = nodes.containsKey(block.id()) ? location(block.id()) : null;
                return point != null && point.x == block.x() && point.y == block.y();
            });
        }
    }

    static Layout compute(Workflow.Snapshot snapshot) {
        return compute(snapshot, snapshot.vertical());
    }

    static Layout compute(Workflow.Snapshot snapshot, boolean vertical) {
        var outgoing = new LinkedHashMap<String, List<Workflow.Wire>>();
        for (var wire : snapshot.wires()) outgoing.computeIfAbsent(wire.from(), id -> new ArrayList<>()).add(wire);

        var layout = layout(snapshot, vertical, outgoing, true);
        if (layout.nodes().values().stream().allMatch(node -> orderedInputs(node.inputs(), vertical))) return layout;

        // Keep named inputs in their original order if the free-port pass reordered them.
        for (var wires : outgoing.values()) {
            wires.sort(Comparator.comparingDouble(wire -> crossAxis(
                    (ElkPort) layout.edges().get(wire).getSources().getFirst(), vertical)));
        }
        return layout(snapshot, vertical, outgoing, false);
    }

    private static Layout layout(Workflow.Snapshot snapshot, boolean vertical,
                                 Map<String, List<Workflow.Wire>> outgoing, boolean freeOutlets) {
        var graph = ElkGraphUtil.createGraph();
        graph.setProperty(CoreOptions.ALGORITHM, LayeredOptions.ALGORITHM_ID);
        graph.setProperty(CoreOptions.DIRECTION, vertical ? Direction.DOWN : Direction.RIGHT);
        graph.setProperty(CoreOptions.EDGE_ROUTING, EdgeRouting.ORTHOGONAL);
        graph.setProperty(CoreOptions.PADDING, new ElkPadding(18));
        graph.setProperty(CoreOptions.SPACING_NODE_NODE, 23.0);
        graph.setProperty(LayeredOptions.SPACING_NODE_NODE_BETWEEN_LAYERS, 32.0);
        var sources = new LinkedHashMap<Workflow.Wire, ElkPort>();
        var nodes = new LinkedHashMap<String, Node>();
        for (var block : snapshot.blocks()) {
            var kind = block.kind();
            var node = ElkGraphUtil.createNode(graph);
            node.setIdentifier(block.id());
            var wires = outgoing.getOrDefault(block.id(), List.of());
            var definitions = new ArrayList<Workflow.Port>();
            var connections = new ArrayList<Workflow.Wire>();
            for (var definition : kind.outputs) {
                var branches = wires.stream().filter(wire -> wire.output().equals(definition.id())).toList();
                if (branches.isEmpty()) {
                    definitions.add(definition);
                    connections.add(null);
                } else {
                    for (var branch : branches) {
                        definitions.add(definition);
                        connections.add(branch);
                    }
                }
            }
            int count = definitions.size();
            int span = (count + 1) * OUTLET_SPACING;
            int width = vertical ? Math.max(width(kind), span) : width(kind);
            int height = vertical ? height(kind) : Math.max(height(kind), span);
            node.setDimensions(width, height);
            node.setProperty(CoreOptions.PORT_CONSTRAINTS,
                    freeOutlets && count > 1 ? PortConstraints.FIXED_SIDE : PortConstraints.FIXED_POS);
            var inputs = new ArrayList<ElkPort>();
            for (int index = 0; index < kind.inputs.size(); index++)
                inputs.add(port(node, index, kind.inputs.size(), vertical, false));
            var outlets = new ArrayList<Outlet>();
            // Routing outlets separate branches without changing the source block's value.
            for (int index = 0; index < count; index++) {
                var port = port(node, index, count, vertical, true);
                var wire = connections.get(index);
                if (wire != null) sources.put(wire, port);
                outlets.add(new Outlet(port, definitions.get(index), wire));
            }
            nodes.put(block.id(), new Node(node, inputs, outlets));
        }
        var edges = new LinkedHashMap<Workflow.Wire, ElkEdge>();
        for (var wire : snapshot.wires()) {
            var target = nodes.get(wire.to()).inputs().get(wire.input());
            edges.put(wire, ElkGraphUtil.createSimpleEdge(sources.get(wire), target));
        }
        if (!nodes.isEmpty()) new RecursiveGraphLayoutEngine().layout(graph, new BasicProgressMonitor());
        for (var node : nodes.values())
            node.outlets().sort(Comparator.comparingDouble(outlet -> crossAxis(outlet.port(), vertical)));
        return new Layout(graph, nodes, edges);
    }

    private static boolean orderedInputs(List<ElkPort> ports, boolean vertical) {
        for (int i = 1; i < ports.size(); i++)
            if (crossAxis(ports.get(i - 1), vertical) > crossAxis(ports.get(i), vertical)) return false;
        return true;
    }

    private static double crossAxis(ElkPort port, boolean vertical) { return vertical ? port.getX() : port.getY(); }

    private static int width(WorkflowCatalog kind) {
        return switch (kind) {
            case CAST -> 170;
            case PLAYBACK, BUTTERWORTH, KALMAN_FILTER, KALMAN_SMOOTHER -> 152;
            case DISCRETIZE -> 144;
            case INVERSE_REAL_TRANSFORM, WHITTAKER -> 170;
            case SPECTRUM -> 116;
            default -> 126;
        };
    }

    private static int height(WorkflowCatalog kind) { return kind.ui.exportOnTile() ? 78 : 58; }

    private static ElkPort port(ElkNode node, int index, int count, boolean vertical, boolean output) {
        var port = ElkGraphUtil.createPort(node);
        port.setIdentifier(node.getIdentifier() + (output ? "-out-" : "-in-") + index);
        port.setProperty(CoreOptions.PORT_SIDE, vertical
                ? (output ? PortSide.SOUTH : PortSide.NORTH)
                : (output ? PortSide.EAST : PortSide.WEST));
        int width = (int) node.getWidth(), height = (int) node.getHeight();
        int offset = (vertical ? width : height) * (index + 1) / (count + 1);
        if (vertical) port.setLocation(offset, output ? height : 0);
        else port.setLocation(output ? width : 0, offset);
        return port;
    }
}
