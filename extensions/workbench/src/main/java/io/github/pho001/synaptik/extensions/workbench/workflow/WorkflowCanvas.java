package io.github.pho001.synaptik.extensions.workbench.workflow;

import com.formdev.flatlaf.FlatClientProperties;
import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.DiagramStyle;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.GraphCanvas;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Cursor;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Graphics;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Path2D;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.swing.BorderFactory;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.graph.ElkPort;

import static io.github.pho001.synaptik.extensions.workbench.ui.SwingControls.button;

@SuppressWarnings("serial")
final class WorkflowCanvas extends GraphCanvas {
    static final int MARGIN = 20;
    private static final int BEND_HANDLE_RADIUS = 5;
    private static final int PORT_RADIUS = 9;
    private static final int WIRE_PICK_DISTANCE = 6;

    record OutputSelection(String block, String port) {}
    private record BendDrag(Workflow.Wire wire, List<WireRoutes.Bend> points, int index, Point pressed) {}

    private final WorkflowEditor editor;
    private final Workflow workflow;
    private final Map<String, Tile> tiles = new LinkedHashMap<>();
    private final Map<ElkPort, ElkPort> fixedPortSlots = new LinkedHashMap<>();
    private Map<Workflow.Wire, Path2D.Double> fixedRoutes = Map.of();
    private WorkflowLayout.Layout layout;
    private Set<String> blockedTargets = Set.of();
    private WorkflowEditor.EditState moveStart;
    private WireDrag<Tile.PortButton> wireDrag;
    private BendDrag bendDrag;
    private List<WireRoutes.Bend> bendPreview;
    OutputSelection source;
    Workflow.Wire selectedWire;
    boolean routed;

    WorkflowCanvas(WorkflowEditor editor, Workflow workflow) {
        this.editor = editor;
        this.workflow = workflow;
        setFocusable(true);
        getAccessibleContext().setAccessibleName("Workflow canvas");
        setToolTipText("");
        int shortcut = SystemInfo.isMacOS ? InputEvent.META_DOWN_MASK : InputEvent.CTRL_DOWN_MASK;
        canvasKey("undoWorkflow", editor::undo, shortcut, KeyEvent.VK_Z);
        canvasKey("redoWorkflow", editor::redo, shortcut | InputEvent.SHIFT_DOWN_MASK, KeyEvent.VK_Z);
        deleteSelection(() -> {
            if (wireDrag != null) return;
            if (selectedWire != null) editor.disconnect(selectedWire);
            else editor.delete();
        });
        WorkbenchTheme.style(this, theme -> { setBackground(theme.chart); repaint(); });
        var mouse = new MouseAdapter() {
            @Override public void mousePressed(MouseEvent event) {
                if (!editor.canEdit() || !SwingUtilities.isLeftMouseButton(event)) return;
                var pointer = event.getPoint();
                var points = selectedWire == null ? List.<WireRoutes.Bend>of() : editablePoints();
                int index = bendAt(points, pointer);
                if (index >= 0) bendDrag = new BendDrag(selectedWire, points, index, pointer);
                else selectWireAt(pointer);
            }

            @Override public void mouseMoved(MouseEvent event) {
                boolean handle = editor.ready() && selectedWire != null && bendAt(editablePoints(), event.getPoint()) >= 0;
                setCursor(Cursor.getPredefinedCursor(handle ? Cursor.MOVE_CURSOR : Cursor.DEFAULT_CURSOR));
            }

            @Override public void mouseDragged(MouseEvent event) { previewBend(event.getPoint()); }

            @Override public void mouseReleased(MouseEvent event) {
                if (SwingUtilities.isLeftMouseButton(event) && bendDrag != null) finishBend(event.getPoint());
            }
        };
        addMouseListener(mouse);
        addMouseMotionListener(mouse);
    }

    @Override public String getToolTipText(MouseEvent event) {
        if (editor.cached.values().stream().noneMatch(node -> node.failedInput() >= 0)) return null;
        var wire = wireAt(event.getPoint(), false);
        return wire == null ? null : editor.wireError(wire);
    }

    boolean moving() { return moveStart != null || bendDrag != null; }

    boolean wiring() { return wireDrag != null; }

    void revealTile(String block) {
        var tile = tiles.get(block);
        if (tile != null) scrollRectToVisible(tile.getBounds());
    }

    void refreshSummary(String block) {
        var tile = tiles.get(block);
        if (tile != null) tile.refreshSummary(editor.dataTypes());
    }

    void refreshSummaries(Set<String> blocks) {
        var types = editor.dataTypes();
        for (var id : blocks) {
            var tile = tiles.get(id);
            if (tile != null) tile.refreshSummary(types);
        }
    }

    void repaintTile(String block) {
        var tile = tiles.get(block);
        if (tile != null) tile.repaint();
    }

    void rebuild() { rebuild(WorkflowLayout.compute(workflow.snapshot())); }

    void rebuild(WorkflowLayout.Layout layout) {
        wireDrag = null;
        cancelBendDrag();
        if (!layout.edges().containsKey(selectedWire)) selectedWire = null;
        blockedTargets = source == null ? Set.of() : workflow.upstream(source.block());
        removeAll();
        tiles.clear();
        this.layout = layout;
        var blocks = workflow.snapshot().blocks();
        var types = editor.dataTypes();
        for (var block : blocks) {
            var node = layout.nodes().get(block.id());
            var tile = new Tile(block, node, types);
            var geometry = node.geometry();
            tile.setBounds(block.x(), block.y(), (int) Math.round(geometry.getWidth()), (int) Math.round(geometry.getHeight()));
            tiles.put(block.id(), tile);
            add(tile);
        }
        for (var tile : tiles.values()) {
            for (var port : tile.ports) add(port, 0);
        }
        routed = layout.placed(blocks);
        rerouteFixedBlocks();
        selectTile();
        resizeCanvas();
    }

    void resizeCanvas() {
        int width = MARGIN, height = MARGIN;
        for (var tile : tiles.values()) {
            width = Math.max(width, tile.getX() + tile.getWidth() + MARGIN);
            height = Math.max(height, tile.getY() + tile.getHeight() + MARGIN);
        }
        if (routed) {
            width = Math.max(width, (int) Math.ceil(layout.graph().getWidth()));
            height = Math.max(height, (int) Math.ceil(layout.graph().getHeight()));
        }
        for (var route : workflow.snapshot().routes()) {
            for (var bend : route.bends()) {
                width = Math.max(width, bend.x() + MARGIN);
                height = Math.max(height, bend.y() + MARGIN);
            }
        }
        setPreferredSize(new Dimension(width, height));
        revalidate();
        repaint();
    }

    void selectTile() {
        tiles.values().forEach(Tile::repaint);
        repaint();
    }

    private void selectWireAt(Point pointer) {
        cancelWire();
        editor.select(null);
        selectedWire = wireAt(pointer, true);
        if (selectedWire == null) return;
        requestFocusInWindow();
        var target = workflow.block(selectedWire.to());
        var error = editor.wireError(selectedWire);
        editor.status.setText(error != null ? error : "Delete to disconnect " + target.kind().label + " · "
                + target.inputName(selectedWire.input()));
        editor.showInspector();
        repaint();
    }

    private List<WireRoutes.Bend> editablePoints() {
        var paths = wirePaths(selectedWire);
        if (paths.size() != 1) return List.of();
        var points = WireRoutes.points(paths.getFirst());
        if (points.size() == 2) {
            var start = points.getFirst();
            var end = points.getLast();
            if (Point.distance(start.x(), start.y(), end.x(), end.y()) >= 4 * BEND_HANDLE_RADIUS)
                points.add(1, new WireRoutes.Bend((start.x() + end.x()) / 2, (start.y() + end.y()) / 2));
        }
        return points;
    }

    private int bendAt(List<WireRoutes.Bend> points, Point pointer) {
        for (int i = 1; i < points.size() - 1; i++) {
            var bend = points.get(i);
            if (Math.abs(pointer.x - bend.x()) <= BEND_HANDLE_RADIUS + 2
                    && Math.abs(pointer.y - bend.y()) <= BEND_HANDLE_RADIUS + 2) return i;
        }
        return -1;
    }

    private void previewBend(Point pointer) {
        if (bendDrag == null) return;
        var pressed = bendDrag.pressed();
        var original = bendDrag.points().get(bendDrag.index());
        var next = new WireRoutes.Bend(Math.clamp(original.x() + pointer.x - pressed.x, 0, WireRoutes.MAX_ROUTE_COORDINATE),
                Math.clamp(original.y() + pointer.y - pressed.y, 0, WireRoutes.MAX_ROUTE_COORDINATE));
        bendPreview = next.equals(original) || !dragged(pressed, pointer)
                ? null : WireRoutes.moveBend(bendDrag.points(), bendDrag.index(), next);
        repaint();
    }

    private void finishBend(Point pointer) {
        previewBend(pointer);
        var wire = bendDrag.wire();
        var bends = bendPreview;
        cancelBendDrag();
        if (bends == null) return;
        editor.moveBend(wire, bends);
        resizeCanvas();
    }

    boolean cancelBendDrag() {
        if (bendDrag == null) return false;
        bendDrag = null;
        bendPreview = null;
        setCursor(Cursor.getDefaultCursor());
        repaint();
        return true;
    }

    private Workflow.Wire wireAt(Point pointer, boolean reportAmbiguous) {
        Workflow.Wire nearest = null;
        double best = WIRE_PICK_DISTANCE * WIRE_PICK_DISTANCE;
        boolean ambiguous = false;
        for (var wire : layout.edges().keySet()) {
            double distance = Double.POSITIVE_INFINITY;
            for (var path : wirePaths(wire)) distance = Math.min(distance, DiagramStyle.distanceSq(path, pointer));
            if (distance > best) continue;
            if (nearest != null && distance == best) {
                ambiguous = true;
            } else {
                nearest = wire;
                best = distance;
                ambiguous = false;
            }
        }
        if (!ambiguous) return nearest;
        if (reportAmbiguous) editor.status.setText("Click a branch closer to its input.");
        return null;
    }

    void armWire(String from, String port) {
        if (!editor.ready()) return;
        source = new OutputSelection(from, port);
        blockedTargets = workflow.upstream(from);
        editor.select(from);
        editor.status.setText("Select a " + workflow.outputType(from, port).label + " input.");
    }

    void startWire(Tile.PortButton origin, Point pointer) {
        if (editor.ready()) wireDrag = new WireDrag<>(origin, pointer, null, null);
    }

    void moveWire(Tile.PortButton origin, Point pointer) {
        var drag = wireDrag;
        if (!editor.ready() || drag == null || drag.origin() != origin) return;
        var from = origin.owner().id;
        if (drag.cursor() == null) {
            if (!dragged(drag.pressed(), pointer)) return;
            armWire(from, origin.outlet.id());
        }
        var target = snapTarget(pointer);
        if (drag.cursor() == null || drag.target() != target) {
            if (target == null) editor.status.setText("Drag to a " + origin.type.label + " input.");
            else {
                var existing = workflow.incoming(target.owner().id, target.input);
                boolean replace = existing != null && (!existing.from().equals(from) || !existing.output().equals(origin.outlet.id()));
                var label = target.owner().kind.label + " · " + target.inputName();
                editor.status.setText((replace ? "Release to replace " : "Release to connect to ") + label);
            }
        }
        wireDrag = new WireDrag<>(origin, drag.pressed(), pointer, target);
        repaint();
    }

    void finishWire(Tile.PortButton origin, Point pointer, boolean insideOrigin) {
        if (!editor.ready() || wireDrag == null || wireDrag.origin() != origin) return;
        moveWire(origin, pointer);
        var drag = wireDrag;
        wireDrag = null;
        if (drag.cursor() == null) {
            if (insideOrigin) armWire(origin.owner().id, origin.outlet.id());
        } else if (drag.target() == null) cancelWire();
        else editor.attach(drag.target().owner().id, drag.target().input);
    }

    void cancelWire() {
        if (source == null && wireDrag == null) return;
        source = null;
        wireDrag = null;
        blockedTargets = Set.of();
        editor.status.setText("Ready");
        repaint();
    }

    private boolean compatible(Tile.PortButton port) {
        return editor.ready() && source != null && port.input >= 0
                && port.type.accepts(workflow.outputType(source.block(), source.port())) && !blockedTargets.contains(port.owner().id);
    }

    private Tile.PortButton snapTarget(Point pointer) {
        var ports = tiles.values().stream().flatMap(tile -> tile.ports.stream()).toList();
        return snapInput(pointer, ports, port -> port.input >= 0, this::compatible, Tile.PortButton::anchor);
    }

    void refreshAudioActions() {
        var types = editor.dataTypes();
        tiles.values().forEach(tile -> tile.refreshAudioAction(types));
    }

    @Override protected void paintComponent(Graphics graphics) {
        super.paintComponent(graphics);
        var g = (Graphics2D) graphics.create();
        try {
            DiagramStyle.antialias(g);
            if (tiles.isEmpty()) {
                g.setColor(WorkbenchTheme.current().muted);
                g.drawString("Add a block from the palette.", MARGIN, 32);
                return;
            }
            var wires = layout.edges();
            for (var wire : wires.keySet()) if (!highlighted(wire) && editor.wireError(wire) == null) drawWire(g, wire, false);
            for (var wire : wires.keySet()) if (highlighted(wire) || editor.wireError(wire) != null) drawWire(g, wire, highlighted(wire));
            drawWirePreview(g);
            if (selectedWire != null && editor.ready()) drawBendHandles(g);
        } finally { g.dispose(); }
    }

    private void drawBendHandles(Graphics2D g) {
        var points = editablePoints();
        var theme = WorkbenchTheme.current();
        g.setStroke(new BasicStroke(1.5f));
        for (int i = 1; i < points.size() - 1; i++) {
            var bend = points.get(i);
            var handle = new Rectangle(bend.x() - BEND_HANDLE_RADIUS, bend.y() - BEND_HANDLE_RADIUS,
                    2 * BEND_HANDLE_RADIUS, 2 * BEND_HANDLE_RADIUS);
            g.setColor(theme.surface);
            g.fill(handle);
            g.setColor(theme.accent);
            g.draw(handle);
        }
    }

    @Override protected void paintChildren(Graphics graphics) {
        super.paintChildren(graphics);
        var drag = wireDrag;
        boolean dragging = drag != null && drag.cursor() != null;
        boolean showLabels = editor.portLabels.isSelected();
        if (!showLabels && !dragging) return;
        var g = (Graphics2D) graphics.create();
        try {
            DiagramStyle.antialias(g);
            var visible = getVisibleRect();
            for (var tile : tiles.values()) {
                for (var port : tile.ports) {
                    var block = workflow.block(tile.id);
                    boolean namedSubworkflowInput = tile.kind == WorkflowCatalog.SUBWORKFLOW && port.input >= 0
                            && !block.inputName(port.input).equals(tile.kind.inputs.get(port.input).name());
                    boolean namedOutput = port.outlet != null && tile.kind.outputs.size() > 1
                            && (tile.kind != WorkflowCatalog.SUBWORKFLOW || !port.outlet.name().equals(block.outputName(port.outlet)));
                    boolean persistentLabel = namedSubworkflowInput || namedOutput
                            || tile.kind.ui == WorkflowCatalog.Ui.LABELED_INPUTS && port.input >= 0;
                    if ((showLabels && persistentLabel) || (dragging && compatible(port)))
                        drawPortLabel(g, visible, port, dragging && drag.target() == port);
                }
            }
        } finally { g.dispose(); }
    }

    private void drawPortLabel(Graphics2D g, Rectangle visible, Tile.PortButton port, boolean snapped) {
        var tile = port.owner();
        boolean outlet = port.outlet != null;
        var text = outlet ? workflow.block(tile.id).outputName(port.outlet) : port.inputName();
        if (tile.mixedTypes && port.dtype != null) text += " · " + compactTypes(port.dtype);
        portLabel(g, visible, port.anchor(), text, tile.getX() + tile.getWidth() / 2, PORT_RADIUS + 3,
                workflow.vertical(), outlet, snapped);
    }

    private static String compactTypes(String text) { return text.replace("FLOAT", "F").replace("INT", "I"); }

    private boolean highlighted(Workflow.Wire wire) {
        return wire.equals(selectedWire) || wire.from().equals(editor.selected) || wire.to().equals(editor.selected);
    }

    private void drawWirePreview(Graphics2D g) {
        var drag = wireDrag;
        if (drag == null || drag.cursor() == null) return;
        var from = drag.origin().owner();
        var a = drag.origin().anchor();
        g.setColor(WorkbenchTheme.current().accent);
        var style = drag.origin().type.scalar() ? new float[]{4f, 4f} : null;
        g.setStroke(new BasicStroke(drag.target() == null ? 1.8f : 2.8f,
                BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 1f, style, 0));
        if (drag.target() != null) {
            g.draw(manualWirePath(a, from, drag.target().owner(), drag.target().input));
            return;
        }
        var b = drag.cursor();
        var path = new Path2D.Double();
        path.moveTo(a.x, a.y);
        if (workflow.vertical()) {
            double middle = (a.y + b.y) / 2.0;
            path.lineTo(a.x, middle);
            path.lineTo(b.x, middle);
        } else {
            double middle = (a.x + b.x) / 2.0;
            path.lineTo(middle, a.y);
            path.lineTo(middle, b.y);
        }
        path.lineTo(b.x, b.y);
        g.draw(path);
    }

    private void drawWire(Graphics2D g, Workflow.Wire wire, boolean highlighted) {
        var theme = WorkbenchTheme.current();
        boolean failed = editor.wireError(wire) != null;
        g.setColor(failed ? theme.error : highlighted ? theme.accent : theme.muted);
        boolean parameter = tiles.get(wire.from()).kind.outputPort(wire.output()).type().scalar();
        float width = wire.equals(selectedWire) ? 3.2f : failed || highlighted ? 2.2f : 1.35f;
        g.setStroke(new BasicStroke(width, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND,
                1f, failed || parameter ? new float[]{4f, 4f} : null, 0));
        var paths = wirePaths(wire);
        for (var path : paths) g.draw(path);
        if (failed && !paths.isEmpty()) drawWireError(g, paths.getFirst(), theme);
        if (routed && workflow.route(wire) == null && !(bendDrag != null && wire.equals(bendDrag.wire()))) {
            var edge = layout.edges().get(wire);
            var junctions = edge.getProperty(CoreOptions.JUNCTION_POINTS);
            if (junctions != null) for (var point : junctions) {
                g.fill(new Ellipse2D.Double(point.x - 2.5, point.y - 2.5, 5, 5));
            }
        }
    }

    private void drawWireError(Graphics2D g, Path2D.Double path, WorkbenchTheme theme) {
        var points = WireRoutes.points(path);
        if (points.size() < 2) return;
        var from = points.getFirst();
        var to = points.get(1);
        double longest = -1;
        for (int i = 1; i < points.size(); i++) {
            var a = points.get(i - 1);
            var b = points.get(i);
            double length = Math.hypot(a.x() - b.x(), a.y() - b.y());
            if (length <= longest) continue;
            longest = length;
            from = a;
            to = b;
        }
        int x = (from.x() + to.x()) / 2, y = (from.y() + to.y()) / 2;
        g.setColor(theme.error);
        g.fillOval(x - 8, y - 8, 16, 16);
        g.setFont(DiagramStyle.EDGE_FONT.deriveFont(Font.BOLD));
        g.setColor(theme.chart);
        g.drawString("!", x - g.getFontMetrics().stringWidth("!") / 2, y + 4);
        g.setColor(theme.error);
    }

    private List<Path2D.Double> wirePaths(Workflow.Wire wire) {
        var edge = layout.edges().get(wire);
        var manual = workflow.route(wire);
        var bends = bendDrag != null && wire.equals(bendDrag.wire()) && bendPreview != null
                ? bendPreview : manual == null ? null : manual.bends();
        if (bends != null) {
            var from = tiles.get(wire.from()).anchor((ElkPort) edge.getSources().getFirst());
            var target = tiles.get(wire.to());
            var to = target.anchor(target.node.inputs().get(wire.input()));
            return List.of(WireRoutes.through(new WireRoutes.Bend(from.x, from.y), bends,
                    new WireRoutes.Bend(to.x, to.y), workflow.vertical()));
        }
        if (routed) return edge.getSections().stream().map(DiagramStyle::edgePath).toList();
        var fixed = moveStart == null ? fixedRoutes.get(wire) : null;
        return List.of(fixed == null ? previewPath(wire) : fixed);
    }

    private void rerouteFixedBlocks() {
        fixedPortSlots.clear();
        if (!routed) {
            // shortcut: bound the sweeps because moving one end can change the order at the other.
            for (int pass = 0; pass < 2; pass++) {
                orderFixedOutlets();
                orderFixedInputs();
            }
        }
        tiles.values().forEach(Tile::placePorts);
        if (routed) {
            fixedRoutes = Map.of();
            return;
        }
        var previews = new LinkedHashMap<Workflow.Wire, Path2D.Double>();
        for (var wire : layout.edges().keySet()) previews.put(wire, previewPath(wire));
        fixedRoutes = WireRoutes.improve(previews, tiles.values().stream().map(Tile::getBounds).toList(),
                workflow.vertical());
    }

    private void orderFixedOutlets() {
        for (var node : layout.nodes().values()) {
            var outlets = node.outlets();
            if (outlets.size() < 2) continue;
            var destinations = new LinkedHashMap<ElkPort, Integer>();
            for (var outlet : outlets) {
                var wire = outlet.wire();
                if (wire == null) continue;
                var target = tiles.get(wire.to());
                destinations.put(outlet.port(), crossAxis(target.anchor(target.node.inputs().get(wire.input()))));
            }
            orderPortSlots(destinations);
        }
    }

    private void orderFixedInputs() {
        for (var tile : tiles.values()) {
            var inputs = tile.node.inputs();
            if (inputs.size() < 2) continue;
            var origins = new LinkedHashMap<ElkPort, Integer>();
            for (int i = 0; i < inputs.size(); i++) {
                var wire = workflow.incoming(tile.id, i);
                if (wire == null) continue;
                var outlet = (ElkPort) layout.edges().get(wire).getSources().getFirst();
                origins.put(inputs.get(i), crossAxis(tiles.get(wire.from()).anchor(outlet)));
            }
            orderPortSlots(origins);
        }
    }

    private void orderPortSlots(Map<ElkPort, Integer> oppositePositions) {
        if (oppositePositions.size() < 2) return;
        var slots = new ArrayList<>(oppositePositions.keySet());
        var ordered = new ArrayList<>(slots);
        ordered.sort(Comparator.comparingInt(oppositePositions::get));
        for (int i = 0; i < slots.size(); i++) fixedPortSlots.put(ordered.get(i), slots.get(i));
    }

    private int crossAxis(Point point) { return workflow.vertical() ? point.x : point.y; }

    private Path2D.Double previewPath(Workflow.Wire wire) {
        var edge = layout.edges().get(wire);
        var from = tiles.get(wire.from());
        return manualWirePath(from.anchor((ElkPort) edge.getSources().getFirst()),
                from, tiles.get(wire.to()), wire.input());
    }

    // Keep drag previews cheap; improve routes against the fixed blocks on release.
    private Path2D.Double manualWirePath(Point a, Tile source, Tile target, int input) {
        var b = target.anchor(target.node.inputs().get(input));
        var path = new Path2D.Double();
        path.moveTo(a.x, a.y);
        int stub = 7;
        if (workflow.vertical()) {
            if (b.y >= a.y + 2 * stub) {
                double fraction = (a.x - source.getX()) / (double) source.getWidth();
                double middle = a.y + stub + (b.y - a.y - 2 * stub) * fraction;
                path.lineTo(a.x, middle);
                path.lineTo(b.x, middle);
            } else {
                int outside = Math.max(source.getX() + source.getWidth(), target.getX() + target.getWidth()) + stub;
                int entry = Math.max(0, b.y - stub);
                path.lineTo(a.x, a.y + stub);
                path.lineTo(outside, a.y + stub);
                path.lineTo(outside, entry);
                path.lineTo(b.x, entry);
            }
        } else if (b.x >= a.x + 2 * stub) {
            double fraction = (a.y - source.getY()) / (double) source.getHeight();
            double middle = a.x + stub + (b.x - a.x - 2 * stub) * fraction;
            path.lineTo(middle, a.y);
            path.lineTo(middle, b.y);
        } else {
            int outside = Math.max(source.getY() + source.getHeight(), target.getY() + target.getHeight()) + stub;
            int entry = Math.max(0, b.x - stub);
            path.lineTo(a.x + stub, a.y);
            path.lineTo(a.x + stub, outside);
            path.lineTo(entry, outside);
            path.lineTo(entry, b.y);
        }
        path.lineTo(b.x, b.y);
        return path;
    }

    @SuppressWarnings("serial")
    private final class Tile extends JPanel {
        private final String id;
        private final WorkflowCatalog kind;
        private final WorkflowLayout.Node node;
        private final List<PortButton> ports = new ArrayList<>();
        private final JButton title;
        private final JLabel summary = new JLabel();
        private final JLabel dtype = new JLabel();
        private final List<Workflow.Port> dtypePorts;
        private boolean mixedTypes;
        private final JPanel audioActions;

        Tile(Workflow.Block block, WorkflowLayout.Node node, WorkflowDTypes types) {
            super(new BorderLayout());
            id = block.id();
            kind = block.kind();
            this.node = node;
            dtypePorts = WorkflowDTypes.displayedPorts(workflow, block);
            setOpaque(false);
            setBorder(kind.ui.exportOnTile() ? BorderFactory.createEmptyBorder(1, 9, 1, 9)
                    : BorderFactory.createEmptyBorder(5, 9, workflow.vertical() && !kind.outputs.isEmpty() ? 9 : 4, 9));
            title = button(kind.label, () -> editor.select(id));
            title.setHorizontalAlignment(JButton.LEADING);
            title.setContentAreaFilled(false);
            title.setBorderPainted(false);
            title.getAccessibleContext().setAccessibleName("Select " + kind.label);
            if (WorkflowEditor.isReference(kind)) title.setToolTipText("Double-click to open " + kind.label);
            title.setBorder(dtypePorts.isEmpty() ? BorderFactory.createEmptyBorder(4, 0, 3, 0) : BorderFactory.createEmptyBorder());
            WorkbenchTheme.heading(title, 13f);
            add(title, BorderLayout.NORTH);
            summary.setFont(DiagramStyle.EDGE_FONT);
            summary.putClientProperty("html.disable", true);
            summary.setVerticalAlignment(JLabel.TOP);
            WorkbenchTheme.style(summary, theme -> summary.setForeground(theme.muted));
            var details = new JPanel();
            details.setOpaque(false);
            details.setLayout(new BoxLayout(details, BoxLayout.Y_AXIS));
            details.add(summary);
            if (!dtypePorts.isEmpty()) {
                dtype.setFont(DiagramStyle.EDGE_FONT);
                WorkbenchTheme.style(dtype, theme -> dtype.setForeground(theme.text));
                details.add(dtype);
            }
            add(details, BorderLayout.CENTER);
            for (int input = 0; input < kind.inputs.size(); input++) {
                int index = input;
                ports.add(new PortButton(index, node.inputs().get(index), null, null, () -> editor.attach(id, index)));
            }
            for (var outlet : node.outlets()) {
                var definition = outlet.definition();
                ports.add(new PortButton(-1, outlet.port(), definition, outlet.wire(), () -> WorkflowCanvas.this.armWire(id, definition.id())));
            }
            audioActions = kind.ui.exportOnTile() ? new JPanel(new BorderLayout()) : null;
            if (audioActions != null) {
                audioActions.setOpaque(false);
                add(audioActions, BorderLayout.SOUTH);
            }
            refreshAudioAction(types);
            var handles = List.<JComponent>of(this, title, details, summary, dtype);
            WorkflowCanvas.this.moveBlock(this, handles, event -> {
                editor.select(id);
                if (!editor.ready()) return false;
                if (event.getComponent() != title) WorkflowCanvas.this.requestFocusInWindow();
                return true;
            }, point -> {
                if (!editor.ready()) return;
                int left = Math.clamp(point.x, 0, WireRoutes.MAX_ROUTE_COORDINATE);
                int top = Math.clamp(point.y, 0, WireRoutes.MAX_ROUTE_COORDINATE);
                if (left == getX() && top == getY()) return;
                if (moveStart == null) moveStart = editor.editState();
                setLocation(left, top);
                placePorts();
                WorkflowCanvas.this.routed = false;
                WorkflowCanvas.this.resizeCanvas();
                editor.moveBlock(id, left, top);
            }, () -> {
                if (moveStart == null) return;
                var before = moveStart;
                moveStart = null;
                WorkflowCanvas.this.routed = WorkflowCanvas.this.layout.placed(workflow.snapshot().blocks());
                WorkflowCanvas.this.rerouteFixedBlocks();
                WorkflowCanvas.this.resizeCanvas();
                editor.remember(before, "Move block");
            });
            if (WorkflowEditor.isReference(kind)) for (var handle : handles) handle.addMouseListener(new MouseAdapter() {
                @Override public void mouseClicked(MouseEvent event) {
                    if (event.getClickCount() == 2 && SwingUtilities.isLeftMouseButton(event)) editor.openReferencedDocument(id);
                }
            });
        }

        private String description() {
            var incoming = workflow.incoming(id, 0);
            if (incoming != null) {
                if (kind == WorkflowCatalog.SUBWORKFLOW
                        && workflow.outputType(incoming.from(), incoming.output()) == Workflow.Type.AUDIO_DATASET)
                    return "Prepare each WAV";
                if (kind.ui.exportOnTile() || kind.ui == WorkflowCatalog.Ui.PLAYBACK)
                    return "From " + workflow.block(incoming.from()).kind().label;
                if ((kind == WorkflowCatalog.WAVEFORM || kind == WorkflowCatalog.SPECTROGRAM)
                        && workflow.outputType(incoming.from(), incoming.output()) == Workflow.Type.MONO)
                    return kind == WorkflowCatalog.WAVEFORM ? "Mono" : "STFT · Mono";
            }
            return kind.summary.apply(workflow.block(id));
        }

        @Override protected void paintComponent(Graphics graphics) {
            var g = (Graphics2D) graphics.create();
            try {
                DiagramStyle.antialias(g);
                DiagramStyle.block(g, getWidth(), getHeight(), id.equals(editor.selected), title.getModel().isRollover(), title.isFocusOwner());
                if (id.equals(editor.activeBlock)) {
                    g.setColor(WorkbenchTheme.current().text);
                    g.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    int angle = (int) (System.nanoTime() % 1_000_000_000L * 360 / 1_000_000_000L);
                    g.drawArc(getWidth() - 24, 11, 12, 12, -angle, 245);
                }
            } finally { g.dispose(); }
        }

        Point anchor(ElkPort port) {
            var slot = WorkflowCanvas.this.fixedPortSlots.getOrDefault(port, port);
            return new Point(getX() + (int) Math.round(slot.getX()), getY() + (int) Math.round(slot.getY()));
        }

        void placePorts() {
            for (var port : ports) {
                var anchor = port.anchor();
                port.setBounds(anchor.x - PORT_RADIUS, anchor.y - PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS);
            }
        }

        void refreshSummary(WorkflowDTypes types) {
            String text;
            if (id.equals(editor.activeBlock)) text = "Running…";
            else if (kind == WorkflowCatalog.CAST) {
                var input = types.inputName(id, 0);
                var target = workflow.block(id).parameters().get("dtype");
                text = input + " → " + (target.equals(WorkflowCast.KEEP) ? input : target);
            } else text = description();
            summary.setText(kind == WorkflowCatalog.CAST ? fitTypes(summary, text) : text);
            summary.setToolTipText(text);
            if (!dtypePorts.isEmpty()) refreshTypes(types);
            repaint();
        }

        private String fitTypes(JLabel label, String text) {
            var insets = getInsets();
            return label.getFontMetrics(label.getFont()).stringWidth(text) <= node.geometry().getWidth() - insets.left - insets.right
                    ? text : compactTypes(text);
        }

        private void refreshTypes(WorkflowDTypes types) {
            var block = workflow.block(id);
            var distinct = new LinkedHashSet<String>();
            var portTypes = new ArrayList<String>();
            for (var port : dtypePorts) {
                boolean output = kind.outputs.contains(port);
                var name = output ? types.outputName(id, port.id()) : types.inputName(id, kind.inputs.indexOf(port));
                if (port.type() == Workflow.Type.VALUE && name.equals("?")) continue;
                distinct.add(name);
                var label = output ? "Output " + block.outputName(port) : "Input " + block.inputName(kind.inputs.indexOf(port));
                portTypes.add(label + " · " + name);
            }
            var typeLabel = String.join(" / ", distinct);
            boolean showInput = switch (kind) {
                case TENSOR_TRANSFORM, MEL_FEATURES, FEATURE_SCALING -> true;
                case KALMAN_FILTER, KALMAN_SMOOTHER -> "FLOAT32".equals(types.inputName(id, 0));
                default -> false;
            };
            if (showInput) {
                var input = types.inputName(id, 0);
                portTypes.addFirst("Input " + block.inputName(0) + " · " + input);
                if (!input.equals(typeLabel)) typeLabel = input + " → " + typeLabel;
            }
            dtype.setText(fitTypes(dtype, typeLabel));
            dtype.setToolTipText(String.join(" | ", portTypes));
            for (var port : ports) {
                var definition = port.outlet != null ? port.outlet : kind.inputs.get(port.input);
                if (!WorkflowDTypes.signalData(definition) && !dtypePorts.contains(definition) && kind != WorkflowCatalog.SUBWORKFLOW) continue;
                if (port.outlet == null && !definition.required() && workflow.incoming(id, port.input) == null) continue;
                port.dtype = port.outlet != null ? types.outputName(id, definition.id()) : types.inputName(id, port.input);
                if (definition.type() == Workflow.Type.VALUE && port.dtype.equals("?")) {
                    port.dtype = null;
                    continue;
                }
                distinct.add(port.dtype);
            }
            mixedTypes = distinct.size() > 1;
        }

        private void refreshAudioAction(WorkflowDTypes types) {
            refreshSummary(types);
            if (audioActions == null) return;
            audioActions.removeAll();
            var result = editor.ready() ? editor.cached.get(id) : null;
            var audio = result == null ? null : result.samples();
            var export = button(kind == WorkflowCatalog.EXPORT_WAV ? "Export WAV…" : "Export…", () -> editor.export(id, audio));
            export.setToolTipText("Export WAV");
            export.getAccessibleContext().setAccessibleName("Export WAV");
            export.setEnabled(audio != null);
            audioActions.add(actionRow(export));
            audioActions.revalidate();
            audioActions.repaint();
        }

        private JPanel actionRow(JButton button) {
            button.putClientProperty(FlatClientProperties.STYLE, "minimumWidth: 0");
            var panel = new JPanel(new FlowLayout(FlowLayout.LEADING, 2, 1));
            panel.setOpaque(false);
            panel.add(button);
            return panel;
        }

        @SuppressWarnings("serial")
        private final class PortButton extends GraphCanvas.WirePort {
            private final int input;
            private final Workflow.Type type;
            private final Workflow.Port outlet;
            private final ElkPort geometry;
            private final boolean connectedOutlet;
            private String dtype;

            PortButton(int input, ElkPort geometry, Workflow.Port outlet, Workflow.Wire branch, Runnable action) {
                WorkflowCanvas.this.super(outlet != null);
                this.input = input;
                this.geometry = geometry;
                this.outlet = outlet;
                type = outlet != null ? workflow.outputType(id, outlet.id()) : kind.inputs.get(input).type();
                connectedOutlet = branch != null;
                setOpaque(false);
                setContentAreaFilled(false);
                setBorderPainted(false);
                setRolloverEnabled(true);
                var role = outlet == null ? "Input " + inputName()
                        : kind.outputs.size() > 1 ? "Output " + workflow.block(id).outputName(outlet) : "Output";
                String destination = "";
                if (branch != null && node.outlets().size() > 1) {
                    var target = workflow.block(branch.to());
                    destination = " · " + target.kind().label + " · " + target.inputName(branch.input());
                }
                putClientProperty("html.disable", true);
                setToolTipText(role + " · " + type.label + destination + (input < 0 ? " · Drag or click to connect" : ""));
                getAccessibleContext().setAccessibleName(kind.label + " " + role + " " + type.label + destination);
                addActionListener(event -> action.run());
            }

            Tile owner() { return Tile.this; }

            @Override public String getToolTipText() {
                var text = super.getToolTipText();
                return dtype == null ? text : text + " · " + dtype;
            }

            Point anchor() { return Tile.this.anchor(geometry); }

            String inputName() { return workflow.block(id).inputName(input); }

            @Override protected void startWire(Point point) { WorkflowCanvas.this.startWire(this, point); }
            @Override protected void moveWire(Point point) { WorkflowCanvas.this.moveWire(this, point); }
            @Override protected void finishWire(Point point, boolean onPort) { WorkflowCanvas.this.finishWire(this, point, onPort); }

            @Override protected void paintComponent(Graphics graphics) {
                var g = (Graphics2D) graphics.create();
                try {
                    DiagramStyle.antialias(g);
                    var theme = WorkbenchTheme.current();
                    boolean compatible = WorkflowCanvas.this.compatible(this);
                    boolean snapped = WorkflowCanvas.this.wireDrag != null && WorkflowCanvas.this.wireDrag.target() == this;
                    boolean highlighted = id.equals(editor.selected) || compatible || getModel().isRollover() || isFocusOwner();
                    boolean connected = input < 0 ? connectedOutlet : workflow.incoming(id, input) != null;
                    boolean active = outlet != null && source != null && id.equals(source.block()) && outlet.id().equals(source.port())
                            && (WorkflowCanvas.this.wireDrag == null || WorkflowCanvas.this.wireDrag.origin() == this);
                    var shape = switch (type) {
                        case MONO -> new java.awt.Polygon(new int[]{9, 14, 9, 4}, new int[]{4, 9, 14, 9}, 4);
                        case SIGNAL, STEREO -> new Ellipse2D.Double(5, 5, 8, 8);
                        default -> new Rectangle(5, 5, 8, 8);
                    };
                    g.setColor(connected || active || snapped ? (highlighted ? theme.accent : theme.muted) : theme.chart);
                    g.fill(shape);
                    g.setColor(highlighted ? theme.accent : theme.muted);
                    g.setStroke(new BasicStroke(isFocusOwner() ? 2f : 1.2f));
                    g.draw(shape);
                    if (isFocusOwner() || compatible) {
                        g.setStroke(new BasicStroke(snapped || isFocusOwner() ? 2f : 1f));
                        if (!type.signal()) g.drawRect(1, 1, 15, 15);
                        else g.drawOval(1, 1, 15, 15);
                    }
                } finally { g.dispose(); }
            }
        }
    }
}
