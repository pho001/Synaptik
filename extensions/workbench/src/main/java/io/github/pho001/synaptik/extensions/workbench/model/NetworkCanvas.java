package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.DiagramStyle;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.GraphCanvas;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Graphics;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Path2D;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import java.util.function.BiPredicate;
import java.util.function.Consumer;
import java.util.function.Predicate;
import javax.swing.JButton;
import javax.swing.JPopupMenu;
import javax.swing.SwingUtilities;
import javax.swing.ToolTipManager;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.graph.ElkEdge;
import org.eclipse.elk.graph.ElkPort;

@SuppressWarnings("serial")
final class NetworkCanvas extends GraphCanvas {
    private static final Font NODE_TITLE = new Font(Font.SANS_SERIF, Font.BOLD, 13);
    private static final int PORT_RADIUS = 9;
    private static final int MARGIN = 18;
    private final NetworkLayout.Result result;
    private final List<NodeButton> blocks = new ArrayList<>();
    private final List<PortButton> ports = new ArrayList<>();
    private final Map<ElkPort, Port> byGeometry = new IdentityHashMap<>();
    private List<Port> labeledBoundaryPorts;
    private final Map<String, Point> positions = new LinkedHashMap<>();
    private final Editing editing;
    private boolean layerDetails = true;
    private Map<ElkEdge, Path2D.Double> routes = Map.of();
    private Map<ElkEdge, Point> routeOffsets = Map.of();
    private ElkEdge selectedEdge;
    private Set<String> marked = Set.of();
    private Set<String> conflicts = Set.of();
    private Map<String, String> groupTitles = Map.of();
    private NetworkLayout.Node selected;
    private Port source;
    private Port snapped;
    private Port catalogInlet;
    private WireDrag<PortButton> wireDrag;
    private Set<NetworkLayout.Node> upstream = Set.of();

    record Editing(BiConsumer<Port, Port> connect, Consumer<Port> disconnect, Consumer<NetworkLayout.Node> delete,
                   Consumer<Map<String, Point>> place, BiPredicate<Port, Port> accepts,
                   Predicate<Port> disconnected, Predicate<NetworkLayout.Node> movable, Predicate<Port> disconnectable) {}

    record Port(NetworkLayout.Node node, boolean output, int index) {
        ElkPort geometry() { return output ? node.output(index) : node.geometry().getPorts().get(index); }
        TensorDescriptor descriptor() { return (output ? node.outputs() : node.inputs()).get(index); }
    }

    NetworkCanvas(NetworkLayout.Result result, NetworkLayout.Node selection, Consumer<NetworkLayout.Node> inspect,
                  Map<String, Point> positions, Editing editing) {
        this(result, selection, inspect, positions, editing, null);
    }

    NetworkCanvas(NetworkLayout.Result result, NetworkLayout.Node selection, Consumer<NetworkLayout.Node> inspect,
                  Map<String, Point> positions, Editing editing, Consumer<NetworkLayout.Node> open) {
        this.result = result;
        this.editing = editing;
        selected = selection;
        this.positions.putAll(positions);
        WorkbenchTheme.style(this, theme -> setBackground(theme.chart));
        for (var node : result.nodes()) {
            var button = new NodeButton(node, inspect);
            if (open != null && node.structure() != null && !node.structure().children().isEmpty()) {
                button.addMouseListener(new MouseAdapter() {
                    @Override public void mouseClicked(MouseEvent event) {
                        if (event.getClickCount() == 2 && SwingUtilities.isLeftMouseButton(event)) open.accept(node);
                    }
                });
            }
            blocks.add(button);
            add(button);
            for (int i = 0; i < node.inputs().size(); i++) addPort(new Port(node, false, i));
            for (int i = 0; i < node.outputs().size(); i++) addPort(new Port(node, true, i));
        }
        if (labeledBoundaryPorts != null) ToolTipManager.sharedInstance().registerComponent(this);
        if (editing != null) enableEditing(inspect);
        else resizeCanvas();
    }

    private void enableEditing(Consumer<NetworkLayout.Node> inspect) {
        for (var node : result.nodes()) {
            for (int i = 0; i < node.inputs().size(); i++) ports.add(new PortButton(new Port(node, false, i)));
            for (int i = 0; i < node.outputs().size(); i++) ports.add(new PortButton(new Port(node, true, i)));
        }
        for (var button : ports) {
            add(button, 0);
        }
        blocks.forEach(NodeButton::enableMove);
        resizeCanvas();
        reroute(true);
        setFocusable(true);
        canvasKey("cancelWire", () -> {
            clearWire();
            selectedEdge = null;
            repaint();
        }, 0, KeyEvent.VK_ESCAPE);
        deleteSelection(() -> {
            if (wireDrag != null) return;
            if (selectedEdge != null) disconnect(inlet(selectedEdge));
            else if (editing.delete() != null && selected != null && selected.structure() != null) editing.delete().accept(selected);
        });
        addMouseListener(new MouseAdapter() {
            @Override public void mousePressed(MouseEvent event) {
                if (!SwingUtilities.isLeftMouseButton(event)) return;
                requestFocusInWindow();
                clearWire();
                selectedEdge = edgeAt(event.getPoint());
                selected = null;
                inspect.accept(null);
                repaint();
            }
        });
    }

    private void addPort(Port port) {
        byGeometry.put(port.geometry(), port);
        if (!port.node().boundaryNames().isEmpty()) {
            if (labeledBoundaryPorts == null) labeledBoundaryPorts = new ArrayList<>();
            labeledBoundaryPorts.add(port);
        }
    }

    @Override public String getToolTipText(MouseEvent event) {
        var label = boundaryToolTip(event.getPoint());
        return label == null ? super.getToolTipText(event) : label;
    }

    private String boundaryToolTip(Point point) {
        if (labeledBoundaryPorts == null || editing != null) return null;
        Port nearest = null;
        double limit = PORT_RADIUS * PORT_RADIUS;
        for (var port : labeledBoundaryPorts) {
            double distance = anchor(port).distanceSq(point);
            if (distance >= limit) continue;
            nearest = port;
            limit = distance;
        }
        if (nearest == null) return null;
        var node = nearest.node();
        return node.title() + " · " + node.portName(nearest.output(), nearest.index())
                + " · " + nearest.descriptor().dataType() + " " + nearest.descriptor().shape();
    }

    void showLayerDetails(boolean show) {
        if (layerDetails == show) return;
        layerDetails = show;
        blocks.forEach(NodeButton::updateAccessibleDescription);
        repaint();
    }

    void scrollTo(NetworkLayout.Node node) {
        var target = buttonFor(candidate -> candidate == node);
        if (target == null) return;
        var bounds = new Rectangle(0, 0, target.getWidth(), target.getHeight());
        target.scrollRectToVisible(bounds);
    }

    Port sourceOf(NetworkLayout.Node node, int input) {
        var incoming = node.geometry().getPorts().get(input).getIncomingEdges();
        return incoming.isEmpty() ? null : byGeometry.get(incoming.getFirst().getSources().getFirst());
    }

    NetworkLayout.Node nodeFor(ModelStructure structure) {
        var button = buttonFor(node -> node.structure() == structure);
        return button == null ? null : button.node;
    }

    Map<String, Set<String>> layerEdges() {
        var edges = new LinkedHashMap<String, Set<String>>();
        for (var node : result.nodes()) {
            if (node.structure() != null && node.structure().useId().isPresent())
                edges.put(id(node), new java.util.LinkedHashSet<>());
        }
        for (var edge : result.graph().getContainedEdges()) {
            if (result.annotations().contains(edge)) continue;
            var from = byGeometry.get(edge.getSources().getFirst());
            var to = byGeometry.get(edge.getTargets().getFirst());
            if (from != null && to != null && edges.containsKey(id(from.node())) && edges.containsKey(id(to.node())))
                edges.get(id(from.node())).add(id(to.node()));
        }
        return edges;
    }

    void markLayers(Set<String> members, List<String> path) {
        marked = Set.copyOf(members);
        conflicts = Set.copyOf(path);
        repaint();
    }

    String layerName(String key) {
        var button = buttonFor(node -> id(node).equals(key));
        return button == null ? key : button.node.name();
    }

    void showGroups(Map<String, Set<String>> groups) {
        var titles = new LinkedHashMap<String, String>();
        groups.forEach((name, members) -> members.forEach(member ->
                titles.merge(member, name, (outer, inner) -> outer + " / " + inner)));
        groupTitles = titles;
        for (var button : blocks) {
            var title = titles.get(id(button.node));
            if (title != null) button.setToolTipText("Group " + title + " · " + button.node.name());
        }
    }

    void select(NetworkLayout.Node node) {
        selected = node != null && result.nodes().contains(node) ? node : null;
        repaint();
    }

    private NodeButton buttonFor(Predicate<NetworkLayout.Node> match) {
        for (var button : blocks) {
            if (match.test(button.node)) return button;
        }
        return null;
    }

    static String id(NetworkLayout.Node node) {
        var structure = node.structure();
        if (structure == null) return switch (node.title()) {
            case "Input" -> "input";
            case "Output" -> "output";
            default -> "graph/" + node.geometry().getIdentifier();
        };
        return structure.useId().map(id -> "use/" + id).orElseGet(() -> "layer/" + structure.layer().name());
    }

    static Point bounded(Point point) {
        int limit = WireRoutes.MAX_ROUTE_COORDINATE;
        return new Point(Math.clamp(point.x, MARGIN, limit), Math.clamp(point.y, MARGIN, limit));
    }

    private Point location(NetworkLayout.Node node) {
        var saved = positions.get(id(node));
        if (saved != null) return saved;
        var box = node.geometry();
        return new Point((int) Math.round(box.getX()), (int) Math.round(box.getY()));
    }

    Map<String, Point> placements() {
        var placed = new LinkedHashMap<String, Point>();
        for (var node : result.nodes()) {
            var point = location(node);
            placed.put(id(node), new Point(point.x + offsetX(), point.y));
        }
        return placed;
    }

    private void resizeCanvas() {
        var size = result.canvasSize(positions);
        if (!size.equals(getPreferredSize())) setPreferredSize(size);
    }

    @Override public void doLayout() {
        for (int i = 0; i < result.nodes().size(); i++) {
            var node = result.nodes().get(i);
            var box = node.geometry();
            var origin = location(node);
            blocks.get(i).setBounds(offsetX() + origin.x, origin.y,
                    (int) Math.ceil(box.getWidth()), (int) Math.ceil(box.getHeight()));
        }
        for (var button : ports) {
            var point = anchor(button.port);
            button.setBounds(point.x - PORT_RADIUS, point.y - PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS);
        }
    }

    // Authored pins use a fixed canvas origin. Unpinned boundaries and graph values
    // keep their computed positions and never need graph-local layout metadata.
    private int offsetX() {
        return result.authoredOutlets().isEmpty() && positions.isEmpty()
                ? Math.max(0, (getWidth() - getPreferredSize().width) / 2) : 0;
    }

    private Point anchor(Port port) {
        var point = location(port.node());
        var geometry = port.geometry();
        return new Point(offsetX() + point.x + (int) Math.round(geometry.getX() + geometry.getWidth() / 2),
                point.y + (int) Math.round(geometry.getY() + geometry.getHeight() / 2));
    }

    Port findCatalogInlet(Predicate<Port> matches) {
        for (var edge : result.graph().getContainedEdges()) {
            var port = inlet(edge);
            if (port != null && matches.test(port)) return port;
        }
        return null;
    }

    void previewCatalogInlet(Port inlet) {
        if (java.util.Objects.equals(catalogInlet, inlet)) return;
        catalogInlet = inlet;
        repaint();
    }

    Port catalogInletAt(Point point) {
        var occupied = result.graph().getContainedEdges().stream().map(this::inlet).filter(port -> port != null)
                .filter(port -> anchor(port).distance(point) <= PORT_RADIUS + 4)
                .min(Comparator.comparingDouble(port -> anchor(port).distance(point))).orElse(null);
        if (occupied != null) return occupied;
        var edge = edgeAt(point, 11);
        return edge == null ? null : inlet(edge);
    }

    private Port inlet(ElkEdge edge) { return byGeometry.get(edge.getTargets().getFirst()); }

    private ElkEdge edgeAt(Point point) {
        return edgeAt(point, 6);
    }

    private ElkEdge edgeAt(Point point, double tolerance) {
        var local = new Point(point.x - offsetX(), point.y);
        double best = tolerance * tolerance;
        ElkEdge nearest = null;
        boolean ambiguous = false;
        for (var edge : result.graph().getContainedEdges()) {
            if (inlet(edge) == null) continue;
            var path = routes.get(edge);
            double distance;
            if (path != null) distance = DiagramStyle.distanceSq(path, local);
            else {
                var offset = routeOffsets.get(edge);
                var hit = offset == null ? local : new Point(local.x - offset.x, local.y - offset.y);
                distance = edge.getSections().stream().mapToDouble(section -> DiagramStyle.distanceSq(DiagramStyle.edgePath(section), hit))
                        .min().orElse(Double.POSITIVE_INFINITY);
            }
            if (distance > best) continue;
            ambiguous = nearest != null && distance == best;
            if (!ambiguous) {
                best = distance;
                nearest = edge;
            }
        }
        return ambiguous ? null : nearest;
    }

    private boolean compatible(Port target) {
        return source != null && !target.output() && !upstream.contains(target.node())
                && editing.accepts().test(source, target);
    }

    private void arm(Port port) {
        source = port;
        selectedEdge = null;
        var pending = new java.util.ArrayDeque<NetworkLayout.Node>();
        var seen = java.util.Collections.newSetFromMap(new IdentityHashMap<NetworkLayout.Node, Boolean>());
        pending.add(port.node());
        while (!pending.isEmpty()) {
            var node = pending.remove();
            if (!seen.add(node)) continue;
            for (var edge : result.graph().getContainedEdges()) {
                var from = byGeometry.get(edge.getSources().getFirst());
                var into = inlet(edge);
                if (from != null && into != null && into.node() == node) pending.add(from.node());
            }
        }
        upstream = seen;
        repaint();
    }

    private void connect(Port target) {
        if (!compatible(target)) return;
        var from = source;
        clearWire();
        editing.connect().accept(from, target);
    }

    private boolean canDisconnect(Port port) {
        return !port.output() && !port.geometry().getIncomingEdges().isEmpty()
                && editing.disconnectable().test(port);
    }

    private void disconnect(Port port) {
        if (canDisconnect(port)) editing.disconnect().accept(port);
    }

    private void clearWire() {
        source = null;
        snapped = null;
        wireDrag = null;
        upstream = Set.of();
        repaint();
    }

    private void reroute(boolean improve) { reroute(improve, null); }

    private void reroute(boolean improve, NetworkLayout.Node moved) {
        if (positions.isEmpty()) return;
        boolean vertical = result.graph().getProperty(CoreOptions.DIRECTION) != Direction.RIGHT;
        var previews = new LinkedHashMap<ElkEdge, Path2D.Double>();
        var fixed = new LinkedHashMap<ElkEdge, Path2D.Double>();
        var retained = new LinkedHashMap<ElkEdge, Path2D.Double>();
        var offsets = new LinkedHashMap<ElkEdge, Point>();
        for (var edge : result.graph().getContainedEdges()) {
            var from = byGeometry.get(edge.getSources().getFirst());
            var into = inlet(edge);
            if (from == null || into == null) continue;
            var oldRoute = routes.get(edge);
            if (moved != null && from.node() != moved && into.node() != moved && oldRoute != null) {
                retained.put(edge, oldRoute);
                if (improve) fixed.put(edge, oldRoute);
                continue;
            }
            var offset = layoutOffset(from.node());
            if (offset.equals(layoutOffset(into.node())) && !edge.getSections().isEmpty()) {
                offsets.put(edge, offset);
                if (improve) {
                    var unchanged = new Path2D.Double();
                    for (var section : edge.getSections()) unchanged.append(DiagramStyle.edgePath(section), false);
                    unchanged.transform(java.awt.geom.AffineTransform.getTranslateInstance(offset.x, offset.y));
                    fixed.put(edge, unchanged);
                }
                continue;
            }
            var a = anchor(from);
            var b = anchor(into);
            int x = vertical ? (a.x + b.x) / 2
                    : b.x >= a.x + 24 ? (a.x + b.x) / 2 : Math.max(a.x, b.x) + 18;
            int y = vertical ? b.y >= a.y + 24 ? (a.y + b.y) / 2 : Math.max(a.y, b.y) + 18
                    : (a.y + b.y) / 2;
            int limit = WireRoutes.MAX_ROUTE_COORDINATE;
            var start = new WireRoutes.Bend(Math.min(a.x, limit), Math.min(a.y, limit));
            var end = new WireRoutes.Bend(Math.min(b.x, limit), Math.min(b.y, limit));
            previews.put(edge, WireRoutes.through(start,
                    List.of(new WireRoutes.Bend(Math.min(x, limit), Math.min(y, limit))), end, vertical));
        }
        if (improve) {
            var boxes = result.nodes().stream().map(node -> {
                var location = location(node);
                return new Rectangle(location.x, location.y, (int) Math.ceil(node.geometry().getWidth()),
                        (int) Math.ceil(node.geometry().getHeight()));
            }).toList();
            retained.putAll(WireRoutes.improve(previews, fixed, boxes, vertical));
        } else retained.putAll(previews);
        routes = retained;
        routeOffsets = offsets;
    }

    private Point layoutOffset(NetworkLayout.Node node) {
        var point = location(node);
        return new Point(point.x - (int) Math.round(node.geometry().getX()), point.y - (int) Math.round(node.geometry().getY()));
    }

    @Override protected void paintComponent(Graphics graphics) {
        super.paintComponent(graphics);
        var theme = WorkbenchTheme.current();
        var g = (Graphics2D) graphics.create();
        try {
            DiagramStyle.antialias(g);
            if (theme == WorkbenchTheme.TECHNICAL && isOpaque()) {
                var clip = g.getClipBounds(new Rectangle(0, 0, getWidth(), getHeight()));
                g.setColor(theme.rule);
                for (int y = clip.y / 18 * 18; y < clip.y + clip.height; y += 18)
                    for (int x = clip.x / 18 * 18; x < clip.x + clip.width; x += 18) g.fillOval(x, y, 2, 2);
            }
            g.setFont(DiagramStyle.EDGE_FONT);
            g.translate(offsetX(), 0);
            for (var edge : result.graph().getContainedEdges()) {
                boolean annotation = result.annotations().contains(edge);
                boolean catalogTarget = catalogInlet != null && catalogInlet.equals(inlet(edge));
                boolean active = edge == selectedEdge || catalogTarget;
                g.setColor(active ? theme.accent : theme.muted);
                g.setStroke(annotation ? new BasicStroke(1.1f, 0, 0, 1, new float[]{3, 4}, 0)
                        : new BasicStroke(catalogTarget ? 3.6f : active ? 2.4f : 1.35f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                var fixed = routes.get(edge);
                if (fixed != null) {
                    g.draw(fixed);
                    var points = WireRoutes.points(fixed);
                    if (points.size() >= 2) {
                        var before = points.get(points.size() - 2);
                        var end = points.getLast();
                        DiagramStyle.arrow(g, before.x(), before.y(), end.x(), end.y());
                        var middle = points.get(points.size() / 2);
                        var previous = points.get(points.size() / 2 - 1);
                        int x = (middle.x() + previous.x()) / 2 + 5;
                        int y = (middle.y() + previous.y()) / 2 - 14;
                        for (var label : edge.getLabels()) drawLabel(g, label.getText(), x, y, getBackground(), theme);
                    }
                    continue;
                }
                var offset = routeOffsets.get(edge);
                if (offset != null) g.translate(offset.x, offset.y);
                for (var section : edge.getSections()) DiagramStyle.edge(g, section, !annotation);
                var junctions = edge.getProperty(CoreOptions.JUNCTION_POINTS);
                if (junctions != null) for (var point : junctions)
                    g.fill(new Ellipse2D.Double(point.x - 2.5, point.y - 2.5, 5, 5));
                for (var label : edge.getLabels())
                    drawLabel(g, label.getText(), (int) label.getX(), (int) label.getY(), getBackground(), theme);
                if (offset != null) g.translate(-offset.x, -offset.y);
            }
            if (editing == null) {
                g.setColor(theme.muted);
                for (var node : result.nodes()) {
                    var box = node.geometry();
                    for (var port : box.getPorts()) g.fill(new Ellipse2D.Double(box.getX() + port.getX(), box.getY() + port.getY(), 5, 5));
                }
            }
            if (source != null && wireDrag != null && wireDrag.cursor() != null) {
                var from = anchor(source);
                var to = snapped == null ? wireDrag.cursor() : anchor(snapped);
                g.setColor(theme.accent);
                g.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 10, new float[]{5, 4}, 0));
                var path = new Path2D.Double();
                path.moveTo(from.x - offsetX(), from.y);
                if (result.graph().getProperty(CoreOptions.DIRECTION) == Direction.RIGHT) {
                    double middle = (from.x + to.x) / 2.0 - offsetX();
                    path.lineTo(middle, from.y);
                    path.lineTo(middle, to.y);
                } else {
                    double middle = (from.y + to.y) / 2.0;
                    path.lineTo(from.x - offsetX(), middle);
                    path.lineTo(to.x - offsetX(), middle);
                }
                path.lineTo(to.x - offsetX(), to.y);
                g.draw(path);
            }
        } finally { g.dispose(); }
    }

    @Override protected void paintChildren(Graphics graphics) {
        super.paintChildren(graphics);
        if (wireDrag != null && wireDrag.cursor() != null) {
            var labels = (Graphics2D) graphics.create();
            try {
                DiagramStyle.antialias(labels);
                boolean vertical = result.graph().getProperty(CoreOptions.DIRECTION) != Direction.RIGHT;
                var visible = getVisibleRect();
                for (var button : ports) {
                    if (!compatible(button.port)) continue;
                    var port = button.port;
                    var node = port.node();
                    var block = node.structure();
                    String fallback = node.inputs().size() == 1 ? "Input" : "Input " + (port.index() + 1);
                    String text = block == null ? fallback : block.attributes().getOrDefault("inputName/" + port.index(), fallback);
                    int center = location(node).x + offsetX() + (int) node.geometry().getWidth() / 2;
                    portLabel(labels, visible, anchor(port), text, center, PORT_RADIUS + 3, vertical, false, port.equals(snapped));
                }
            } finally { labels.dispose(); }
        }
    }

    private static void drawLabel(Graphics2D g, String text, int x, int y, Color background, WorkbenchTheme theme) {
        g.setColor(background);
        g.fillRect(x - 2, y, g.getFontMetrics().stringWidth(text) + 4, 14);
        g.setColor(theme.muted);
        g.drawString(text, x, y + 11);
    }

    private final class NodeButton extends JButton {
        private final NetworkLayout.Node node;
        private final Consumer<NetworkLayout.Node> inspect;

        NodeButton(NetworkLayout.Node node, Consumer<NetworkLayout.Node> inspect) {
            this.node = node;
            this.inspect = inspect;
            setContentAreaFilled(false);
            setBorderPainted(false);
            setRolloverEnabled(true);
            getAccessibleContext().setAccessibleName(node.name());
            if (node.structure() != null) {
                updateAccessibleDescription();
                setToolTipText(description() + " · " + node.name());
            } else if (!node.boundaryNames().isEmpty()) {
                getAccessibleContext().setAccessibleDescription(String.join(", ", node.boundaryNames()));
                ToolTipManager.sharedInstance().registerComponent(this);
            }
            addActionListener(event -> selectBlock());
        }

        @Override public String getToolTipText(MouseEvent event) {
            var label = node.boundaryNames().isEmpty() ? null : boundaryToolTip(
                    SwingUtilities.convertPoint(this, event.getPoint(), NetworkCanvas.this));
            return label == null ? super.getToolTipText(event) : label;
        }

        private void selectBlock() {
            selected = node;
            selectedEdge = null;
            clearWire();
            inspect.accept(node);
        }

        private void enableMove() {
            NetworkCanvas.this.moveBlock(this, List.of(this), event -> editing.movable().test(node), point -> {
                if (result.authoredOutlets().isEmpty() && positions.isEmpty()) positions.putAll(placements());
                if (selected != node) selectBlock();
                var location = bounded(point);
                positions.put(id(node), location);
                resizeCanvas();
                NetworkCanvas.this.doLayout();
                reroute(false, node);
                NetworkCanvas.this.repaint();
            }, () -> editing.place().accept(result.authoredOutlets().isEmpty() ? placements() : Map.copyOf(positions)));
        }

        private String description() {
            return node.displayParameters().isEmpty() ? node.displayTitle() : node.displayTitle() + " · " + node.displayParameters();
        }

        private void updateAccessibleDescription() {
            if (node.structure() != null)
                getAccessibleContext().setAccessibleDescription(layerDetails ? description() : node.displayTitle());
        }

        @Override protected void paintComponent(Graphics graphics) {
            var theme = WorkbenchTheme.current();
            var g = (Graphics2D) graphics.create();
            try {
                DiagramStyle.antialias(g);
                DiagramStyle.block(g, getWidth(), getHeight(), selected == node,
                        getModel().isRollover(), isFocusOwner());
                var key = id(node);
                if (conflicts.contains(key) || marked.contains(key)) {
                    g.setColor(conflicts.contains(key) ? theme.error : theme.accent);
                    g.drawRoundRect(2, 2, getWidth() - 5, getHeight() - 5, 9, 9);
                }
                var group = groupTitles.get(key);
                if (group != null) {
                    g.setColor(theme.accent);
                    g.setFont(DiagramStyle.EDGE_FONT);
                    var title = fit(g, group, getWidth() / 2);
                    g.drawString(title, getWidth() - g.getFontMetrics().stringWidth(title) - 9, 15);
                }
                if (node.style() != null) {
                    g.setColor(node.style().accent(theme));
                    g.fillRoundRect(7, 8, 3, getHeight() - 16, 3, 3);
                    g.setFont(DiagramStyle.EDGE_FONT.deriveFont(Font.BOLD));
                    g.drawString(node.style().label, 15, 15);
                }
                g.setColor(theme.text);
                g.setFont(NODE_TITLE);
                String details = layerDetails ? node.displayParameters() : "";
                String subtitle = layerDetails ? node.displaySubtitle() : "";
                int baseline = getHeight() / 2 + (node.style() == null ? 5 : 12)
                        - (details.isEmpty() ? 0 : 7) - (subtitle.isEmpty() ? 0 : 7);
                int textX = node.style() == null ? 12 : 15;
                g.drawString(fit(g, node.displayTitle(), getWidth() - textX - 10), textX, baseline);
                g.setFont(DiagramStyle.EDGE_FONT);
                if (!details.isEmpty()) {
                    baseline += 14;
                    g.drawString(fit(g, details, getWidth() - textX - 10), textX, baseline);
                }
                if (!subtitle.isEmpty()) {
                    g.setColor(theme.muted);
                    g.drawString(fit(g, subtitle, getWidth() - textX - 10), textX, baseline + 14);
                }
            } finally { g.dispose(); }
        }
    }

    private final class PortButton extends WirePort {
        private final Port port;

        PortButton(Port port) {
            super(port.output());
            this.port = port;
            setContentAreaFilled(false);
            setBorderPainted(false);
            setRolloverEnabled(true);
            var node = port.node();
            // The local title of every recurrent final-hidden card is "finalHidden".
            String owner = node.structure() != null && node.structure().attributes().containsKey("outputRole")
                    ? node.name() : node.title();
            String label = owner + " · " + node.portName(port.output(), port.index());
            setToolTipText(label + " · " + port.descriptor().dataType() + " " + port.descriptor().shape());
            getAccessibleContext().setAccessibleName(label);
            if (disconnected()) {
                setToolTipText(label + " is disconnected");
                getAccessibleContext().setAccessibleDescription("Disconnected");
            }
            addActionListener(event -> {
                if (port.output()) arm(port);
                else connect(port);
            });
        }

        @Override public JPopupMenu getComponentPopupMenu() {
            if (!canDisconnect(port)) return super.getComponentPopupMenu();
            var menu = new JPopupMenu();
            menu.add("Disconnect input").addActionListener(event -> disconnect(port));
            return menu;
        }

        @Override protected void startWire(Point point) {
            wireDrag = new WireDrag<>(this, point, null, null);
        }

        @Override protected void moveWire(Point point) {
            var drag = wireDrag;
            if (drag == null || drag.origin() != this) return;
            if (drag.cursor() == null) {
                if (!dragged(drag.pressed(), point)) return;
                arm(port);
            }
            var target = snapInput(point, ports, button -> !button.port.output(), button -> compatible(button.port),
                    button -> anchor(button.port));
            snapped = target == null ? null : target.port;
            wireDrag = new WireDrag<>(this, drag.pressed(), point, target);
            NetworkCanvas.this.repaint();
        }

        @Override protected void finishWire(Point point, boolean onPort) {
            if (wireDrag == null || wireDrag.origin() != this) return;
            moveWire(point);
            var drag = wireDrag;
            wireDrag = null;
            if (drag.target() != null) connect(drag.target().port);
            else if (drag.cursor() == null && onPort) arm(port);
            else clearWire();
        }

        @Override protected void paintComponent(Graphics graphics) {
            var theme = WorkbenchTheme.current();
            boolean highlighted = compatible(port) || port.equals(source) || isFocusOwner() || getModel().isRollover();
            int size = port.equals(snapped) ? 11 : highlighted ? 8 : 6;
            int inset = PORT_RADIUS - size / 2;
            graphics.setColor(highlighted ? theme.accent : disconnected() ? theme.error : theme.muted);
            if (port.output()) graphics.fillRect(inset, inset, size, size);
            else graphics.drawRect(inset, inset, size, size);
        }

        private boolean disconnected() {
            return !port.output() && editing.disconnected().test(port);
        }
    }

    private static String fit(Graphics2D graphics, String text, int width) {
        var metrics = graphics.getFontMetrics();
        if (metrics.stringWidth(text) <= width) return text;
        int end = text.length();
        while (end > 0 && metrics.stringWidth(text.substring(0, end) + "…") > width)
            end = text.offsetByCodePoints(end, -1);
        return text.substring(0, end) + "…";
    }
}
