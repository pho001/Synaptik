package io.github.pho001.synaptik.extensions.workbench.model;

import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.extensions.onnx.OnnxDiagram;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Point;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.function.Supplier;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.JToggleButton;
import javax.swing.SwingWorker;
import javax.swing.undo.AbstractUndoableEdit;
import org.eclipse.elk.core.options.Direction;

final class OnnxModel implements ModelEditor.Content {
    private final ModelEditor editor;
    private final JButton findBlock = SwingControls.button("Find in graph", this::findInGraph);
    private final JButton insertBlock = SwingControls.button("Insert before", this::insertBefore);
    private final NetworkDiagram graph;
    private final JToggleButton showInitializers = new JToggleButton("Show all initializers");
    private final Map<String, Map<String, Point>> placements = new LinkedHashMap<>();
    private OnnxDocument current;
    private OnnxDocument saved;
    private Path path;
    private String version;
    private OnnxDrawing drawing;
    private OnnxDiagram selection;
    private JButton applyButton;
    private SwingWorker<OnnxDocument, Void> pending;
    private SwingWorker<OnnxDocument.InitializerPreview, Void> preview;
    private boolean closed;

    private record InsertionPoint(int node, int port) {}

    OnnxModel(ModelEditor editor, ModelEditor.OnnxSource loaded) {
        this.editor = editor;
        current = saved = loaded.document();
        path = editor.source();
        version = loaded.version();
        graph = new NetworkDiagram(diagram(), this::inspect, this::configureCanvas, () -> Map.copyOf(placements));
        showInitializers.setToolTipText("Show all stored numeric tensors used in the graph, including small or single-use values.");
        showInitializers.addItemListener(event -> graph.refresh(diagram()));
        editor.connections.add(graph.connectionDetails());
        editor.status.setText("Select blocks and press " + (SystemInfo.isMacOS ? "⌘G" : "Ctrl+G") + " to group them.");
    }

    @Override public NetworkDiagram canvas() { return graph; }
    @Override public ModelEditor.InputSignature inputSignature() {
        // ONNX draft commands edit the network, not the public input declarations.
        return ModelEditor.InputSignature.of((current.isDraft() ? saved : current).model().program());
    }
    @Override public boolean editable() { return true; }
    @Override public boolean busy() { return pending != null; }
    @Override public Direction direction() { return graph.direction(); }

    @Override public void arrange(Direction direction) {
        if (busy()) return;
        placements.clear();
        graph.arrange(direction);
    }

    @Override public void showLayerDetails(boolean show) { graph.showLayerDetails(show); }

    @Override public boolean canAdd(ModelLayerCatalog block) {
        return !busy() && block != null && OnnxDocument.canInsertUnary(block.onnxOperator());
    }

    @Override public void catalogActions(JPanel toolbar, JPanel actions) {
        toolbar.add(showInitializers);
        actions.add(SwingControls.row(findBlock));
        actions.add(SwingControls.row(insertBlock));
    }

    private void findInGraph() {
        var block = editor.catalog.selected();
        if (block != null) findInGraph(block);
    }

    private void findInGraph(ModelLayerCatalog block) {
        if (pending != null) return;
        if (graph.reveal(item -> {
            var operation = drawing.source(item);
            return operation.attributes().containsKey("onnxNode") && block.onnxOperator().equals(operation.kind());
        }))
            editor.status.setText(block + " selected");
        else editor.status.setText("No " + block.onnxOperator() + " operation in this ONNX graph.");
    }

    private ModelStructure diagram() {
        // The renderer remembers the visual selection; its source indices expire with the drawing.
        if (selection != null) inspect(null);
        drawing = new OnnxDrawing(current.groupedDiagram(showInitializers.isSelected()));
        return drawing.root();
    }

    private void insertBefore() {
        insert(editor.catalog.selected(), firstConnectedInput());
    }

    private InsertionPoint firstConnectedInput() {
        if (selection != null)
            for (int port = 0; port < selection.inputs().size(); port++) {
                var target = operationInput(selection, port);
                if (target != null) return target;
            }
        return null;
    }

    private boolean insert(ModelLayerCatalog block, InsertionPoint target) {
        return insert(block, target, null, null, null);
    }

    private boolean insert(ModelLayerCatalog block, InsertionPoint target, OnnxDiagram scope, NetworkCanvas canvas, Point point) {
        if (pending != null || target == null || block == null || !OnnxDocument.canInsertUnary(block.onnxOperator()))
            return false;
        var before = current;
        validate(() -> scope == null ? before.insertUnaryBefore(target.node(), target.port(), block.onnxOperator())
                : before.insertUnaryBefore(target.node(), target.port(), block.onnxOperator(), scope.attributes().get("onnxGroup")),
                () -> {
                    var updated = diagram();
                    var operation = operationAt(drawing.source(updated), target.node());
                    if (canvas != null) placeAdded(canvas, scope, operation, canvas.insertionPosition(point));
                    graph.scope(updated, item -> drawing.source(item) == operation);
                });
        return true;
    }

    private void configureCanvas(ModelStructure renderedScope, NetworkCanvas canvas) {
        var drawn = drawing;
        var scope = drawn.source(renderedScope);
        String parent = scope.attributes().get("onnxGroup");
        canvas.enableEditing(new NetworkCanvas.Editing(
                (from, into) -> wire(canvas, scope, into, drawn, value(scope, drawn, from)),
                into -> wire(canvas, scope, into, drawn, null),
                node -> delete(canvas, scope, drawn.source(node.structure())),
                points -> rememberPlacement(scope, points), () -> pending == null && !closed,
                (from, into) -> canWire(scope, drawn, from, into)), graph::inspect, renderedScope,
                placements.getOrDefault(scopeKey(scope), Map.of()));
        canvas.configureGrouping(new NetworkCanvas.Grouping(parent, names -> OnnxDocument.groupingProblem(scope, names),
                names -> group(scope, canvas, names), name -> ungroup(canvas, name),
                (names, target) -> move(canvas, parent, names, target)), graph::inspect);
        canvas.putClientProperty(OnnxModel.class, scope);
    }

    private void rememberPlacement(OnnxDiagram scope, Map<String, Point> points) {
        String key = scopeKey(scope);
        var after = Map.copyOf(points);
        var before = placements.put(key, after);
        if (after.equals(before)) return;
        editor.history.addEdit(new AbstractUndoableEdit() {
            @Override public void undo() { super.undo(); showPlacement(key, before); }
            @Override public void redo() { super.redo(); showPlacement(key, after); }
        });
        editor.updateControls();
    }

    private void showPlacement(String key, Map<String, Point> points) {
        if (points == null) placements.remove(key);
        else placements.put(key, points);
        graph.refresh(diagram());
    }

    @Override public void addLayer(ModelLayerCatalog block) {
        if (graph.snapshotView() instanceof NetworkCanvas canvas
                && canvas.getClientProperty(OnnxModel.class) instanceof OnnxDiagram scope)
            add(block, canvas, scope, canvas.freePosition());
    }

    private void add(ModelLayerCatalog block, NetworkCanvas canvas, OnnxDiagram scope, Point point) {
        if (pending != null || !OnnxDocument.canInsertUnary(block.onnxOperator())) return;
        var before = current;
        validate(() -> before.addUnary(block.onnxOperator(), scope.attributes().get("onnxGroup")), () -> {
            var updated = diagram();
            var operation = operationAt(drawing.source(updated), -1);
            placeAdded(canvas, scope, operation, NetworkCanvas.bounded(point));
            graph.scope(updated, item -> drawing.source(item) == operation);
        });
    }

    private void placeAdded(NetworkCanvas canvas, OnnxDiagram scope, OnnxDiagram operation, Point point) {
        var points = canvas.placements();
        points.put("value/" + operation.attributes().get("outputName/0"), point);
        placements.put(scopeKey(scope), Map.copyOf(points));
    }

    private static String scopeKey(OnnxDiagram scope) { return scope.attributes().getOrDefault("onnxGroup", ""); }

    private static OnnxDiagram operationAt(OnnxDiagram scope, int wanted) {
        int last = -1;
        OnnxDiagram operation = null;
        var pending = new java.util.ArrayDeque<>(scope.children());
        while (!pending.isEmpty()) {
            var child = pending.remove();
            int index = Integer.parseInt(child.attributes().getOrDefault("onnxNode", "-1"));
            if (wanted >= 0 && index == wanted) return child;
            if (index > last) {
                last = index;
                operation = child;
            }
            pending.addAll(child.children());
        }
        return java.util.Objects.requireNonNull(operation);
    }

    private static String value(OnnxDiagram scope, OnnxDrawing drawn, NetworkCanvas.Port port) {
        var operation = drawn.source(port.node().structure());
        return operation == null ? scope.attributes().get("inputName/" + port.index())
                : operation.attributes().get("outputName/" + port.index());
    }

    private static boolean canWire(OnnxDiagram scope, OnnxDrawing drawn, NetworkCanvas.Port from, NetworkCanvas.Port into) {
        if (value(scope, drawn, from) == null) return false;
        if (editTarget(scope, drawn, into) == null && !publicOutput(scope, into)) return false;
        var a = from.descriptor();
        var b = into.descriptor();
        return !a.shape().isRanked() || !b.shape().isRanked() || NetworkCanvas.sameType(a, b);
    }

    private static boolean publicOutput(OnnxDiagram scope, NetworkCanvas.Port port) {
        return port.node().structure() == null && !scope.attributes().containsKey("onnxGroup");
    }

    private static InsertionPoint editTarget(OnnxDiagram scope, OnnxDrawing drawn, NetworkCanvas.Port port) {
        var operation = drawn.source(port.node().structure());
        if (operation == null) return boundaryTarget(scope, "onnxOutputTarget/", port.index());
        if (operation.attributes().containsKey("onnxGroup")) return boundaryTarget(operation, "onnxInputTarget/", port.index());
        var node = operation.attributes().get("onnxNode");
        var input = operation.attributes().get("onnxInput/" + port.index());
        return node != null && input != null ? new InsertionPoint(Integer.parseInt(node), Integer.parseInt(input)) : null;
    }

    private void wire(NetworkCanvas canvas, OnnxDiagram scope, NetworkCanvas.Port port, OnnxDrawing drawn, String value) {
        var before = current;
        var target = editTarget(scope, drawn, port);
        if (target != null) validate(() -> before.wireInput(target.node(), target.port(), value), () -> refreshAt(canvas, scope));
        else if (publicOutput(scope, port))
            validate(() -> before.wireOutput(port.index(), value), () -> graph.refresh(diagram()));
        else editor.status.setText("Select an operation input to change its connection.");
    }

    private void delete(NetworkCanvas canvas, OnnxDiagram scope, OnnxDiagram operation) {
        var index = operation.attributes().get("onnxNode");
        if (index == null) return;
        var before = current;
        validate(() -> before.deleteOperation(Integer.parseInt(index)), () -> refreshAt(canvas, scope));
    }

    private void refreshAt(NetworkCanvas canvas, OnnxDiagram scope) {
        placements.put(scopeKey(scope), Map.copyOf(canvas.placements()));
        graph.refresh(diagram());
    }

    @Override public CatalogDrag.Target dropTarget(ModelLayerCatalog block, MouseEvent event) {
        if (pending != null) return null;
        var canvas = CatalogDrag.canvasAt(graph, event, NetworkCanvas.class);
        if (canvas == null || !(canvas.getClientProperty(OnnxModel.class) instanceof OnnxDiagram scope)) return null;
        var point = CatalogDrag.point(canvas, event);
        var inlet = canvas.catalogInletAt(point);
        var target = dropTarget(scope, inlet);
        if (inlet == null) return new CatalogDrag.Target(false, () -> {}, () -> {}, () -> add(block, canvas, scope, point));
        return target == null ? null : new CatalogDrag.Target(true, () -> canvas.previewCatalogInlet(inlet),
                () -> canvas.previewCatalogInlet(null), () -> insert(block, target, scope, canvas, point));
    }

    private InsertionPoint dropTarget(OnnxDiagram scope, NetworkCanvas.Port inlet) {
        if (inlet == null) return null;
        var operation = drawing.source(inlet.node().structure());
        if (operation != null) {
            if (!operation.attributes().containsKey("onnxGroup")) return operationInput(operation, inlet.index());
            return boundaryTarget(operation, "onnxInputTarget/", inlet.index());
        }
        return boundaryTarget(scope, "onnxOutputTarget/", inlet.index());
    }

    private static InsertionPoint boundaryTarget(OnnxDiagram scope, String key, int index) {
        String target = scope.attributes().get(key + index);
        if (target == null) return null;
        int separator = target.indexOf(':');
        return new InsertionPoint(Integer.parseInt(target.substring(0, separator)),
                Integer.parseInt(target.substring(separator + 1)));
    }

    private static InsertionPoint operationInput(OnnxDiagram operation, int inlet) {
        if (operation == null) return null;
        var attrs = operation.attributes();
        String node = attrs.get("onnxNode");
        String port = attrs.get("onnxInput/" + inlet);
        if (node == null || port == null || !attrs.containsKey("input/" + inlet)
                || attrs.containsKey("onnxInitializerInput/" + inlet)) return null;
        return new InsertionPoint(Integer.parseInt(node), Integer.parseInt(port));
    }

    private void group(OnnxDiagram scope, NetworkCanvas canvas, Set<String> names) {
        if (pending != null) {
            canvas.showGroupMessage("Wait for ONNX validation to finish.");
            return;
        }
        var entered = JOptionPane.showInputDialog(editor.view(), "Group name", "Group selection", JOptionPane.PLAIN_MESSAGE);
        if (entered == null) return;
        try {
            var before = current;
            current = before.group(scope.attributes().get("onnxGroup"), names, entered);
            remember(before);
            graph.showGroup(diagram(), entered.strip());
            editor.status.setText("Grouped " + names.size() + " blocks");
            editor.modelChanged();
        } catch (IOException error) {
            canvas.showGroupMessage(error.getMessage());
        }
    }

    private void move(NetworkCanvas canvas, String parent, Set<String> names, String target) {
        if (pending != null) {
            canvas.showGroupMessage("Wait for ONNX validation to finish.");
            return;
        }
        try {
            var before = current;
            current = before.moveGroupMembers(parent, names, target);
            remember(before);
            var diagram = diagram();
            if (target == null) graph.scope(diagram, item -> names.contains(drawing.source(item).name()));
            else graph.showGroup(diagram, target);
            editor.status.setText(target == null ? "Moved out of " + parent : "Moved into " + target);
            editor.modelChanged();
        } catch (IOException error) {
            canvas.showGroupMessage(error.getMessage());
        }
    }

    private void ungroup(NetworkCanvas canvas, String name) {
        if (pending != null) {
            canvas.showGroupMessage("Wait for ONNX validation to finish.");
            return;
        }
        try {
            var before = current;
            current = before.ungroup(name);
            remember(before);
            graph.scope(diagram());
            editor.status.setText("Group dissolved");
            editor.modelChanged();
        } catch (IOException error) {
            canvas.showGroupMessage(error.getMessage());
        }
    }

    private void remember(OnnxDocument before) {
        remember(before, Map.copyOf(placements));
    }

    private void remember(OnnxDocument before, Map<String, Map<String, Point>> beforePlacement) {
        var after = current;
        if (before == after) return;
        var afterPlacement = Map.copyOf(placements);
        editor.history.addEdit(new AbstractUndoableEdit() {
            @Override public void undo() { super.undo(); restore(before, beforePlacement); }
            @Override public void redo() { super.redo(); restore(after, afterPlacement); }
        });
    }

    private void restore(OnnxDocument document, Map<String, Map<String, Point>> state) {
        current = document;
        placements.clear();
        placements.putAll(state);
        graph.refresh(diagram());
        editor.status.setText("ONNX edit history restored");
        editor.modelChanged();
    }

    @Override public void updateCatalogActions() {
        var block = editor.catalog.selected();
        boolean available = pending == null && block != null;
        boolean supported = block != null && OnnxDocument.canInsertUnary(block.onnxOperator());
        boolean connected = firstConnectedInput() != null;
        findBlock.setEnabled(available);
        insertBlock.setEnabled(available && supported && connected);
        insertBlock.setToolTipText(block != null && !supported ? "This operation needs an existing ONNX definition."
                : "Insert this operation on the first connected data input of the selected ONNX operation.");
    }

    private void inspect(ModelStructure hit) {
        var selected = drawing.source(hit);
        if (preview != null) preview.cancel(true);
        preview = null;
        selection = selected;
        if (applyButton != null) applyButton.setEnabled(false);
        applyButton = null;
        editor.parameters.removeAll();
        if (selected == null) editor.parameters.add(SwingControls.row(new JLabel("Select a block")));
        else if (selected.attributes().containsKey("onnxInitializer")) {
            var title = new JLabel("Initializer");
            WorkbenchTheme.heading(title, 15f);
            editor.parameters.add(SwingControls.row(title));
            var name = new JLabel(selected.attributes().get("onnxInitializer"));
            name.putClientProperty("html.disable", true);
            editor.parameters.add(SwingControls.row(name));
            var type = selected.outputs().getFirst();
            editor.parameters.add(SwingControls.row(new JLabel(NetworkLayout.initializerDetails(type))));
            inspectValues(name.getText());
        }
        else if (!selected.attributes().containsKey("onnxNode")) {
            editor.parameters.add(SwingControls.row(new JLabel("Use [+] or [−] on the group to show or hide its operations.")));
        }
        else {
            var title = new JLabel(selected.kind());
            WorkbenchTheme.heading(title, 15f);
            editor.parameters.add(SwingControls.row(title));
            var name = new JLabel(selected.name());
            name.putClientProperty("html.disable", true);
            editor.parameters.add(SwingControls.row(name));
            int node = Integer.parseInt(selected.attributes().get("onnxNode"));
            var fields = new LinkedHashMap<String, Supplier<String>>();
            for (var parameter : current.parameters(node)) {
                var label = new JLabel(parameter.label());
                label.putClientProperty("html.disable", true);
                if (parameter.value().length() > 42) {
                    var input = new JTextArea(parameter.value(), 4, 20);
                    input.setLineWrap(true);
                    input.setWrapStyleWord(true);
                    input.getAccessibleContext().setAccessibleName(parameter.label());
                    label.setLabelFor(input);
                    fields.put(parameter.key(), input::getText);
                    editor.parameters.add(SwingControls.row(label));
                    editor.parameters.add(SwingControls.row(new JScrollPane(input)));
                } else {
                    var input = new JTextField(parameter.value(), 14);
                    input.getAccessibleContext().setAccessibleName(parameter.label());
                    label.setLabelFor(input);
                    fields.put(parameter.key(), input::getText);
                    editor.parameters.add(SwingControls.row(label));
                    editor.parameters.add(SwingControls.row(input));
                }
            }
            if (fields.isEmpty()) editor.parameters.add(SwingControls.row(new JLabel("No editable numeric parameters")));
            else {
                applyButton = SwingControls.button("Apply parameters", () -> {
                    var values = new LinkedHashMap<String, String>();
                    fields.forEach((key, value) -> values.put(key, value.get()));
                    apply(node, values);
                });
                applyButton.setEnabled(pending == null);
                editor.parameters.add(SwingControls.row(applyButton));
            }
        }
        updateCatalogActions();
        editor.parameters.revalidate();
        editor.parameters.repaint();
    }

    private void inspectValues(String name) {
        var caption = new JLabel("Loading values…");
        var values = new JTextArea(8, 24);
        values.setEditable(false);
        values.setFont(new Font(Font.MONOSPACED, Font.PLAIN, values.getFont().getSize()));
        values.getAccessibleContext().setAccessibleName("Initializer values");
        caption.setLabelFor(values);
        editor.parameters.add(SwingControls.row(caption));
        var scroll = new JScrollPane(values);
        scroll.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        scroll.setMaximumSize(new Dimension(Integer.MAX_VALUE, scroll.getPreferredSize().height));
        editor.parameters.add(scroll);
        var document = current;
        preview = new SwingWorker<>() {
            @Override protected OnnxDocument.InitializerPreview doInBackground() throws IOException {
                return document.initializerPreview(name);
            }

            @Override protected void done() {
                if (closed || preview != this || isCancelled()) return;
                preview = null;
                try {
                    var result = get();
                    caption.setText(result.caption());
                    scroll.setVisible(!result.values().isEmpty());
                    values.setText(result.values());
                } catch (ExecutionException error) {
                    caption.setText("Could not read initializer values");
                    values.setLineWrap(true);
                    values.setWrapStyleWord(true);
                    values.setText(error.getCause().getMessage());
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                }
                values.setCaretPosition(0);
            }
        };
        preview.execute();
    }

    private void apply(int node, LinkedHashMap<String, String> values) {
        var before = current;
        validate(() -> before.edit(node, values), () -> graph.refresh(diagram()));
    }

    private void validate(Callable<OnnxDocument> edit, Runnable applied) {
        if (pending != null) return;
        var before = current;
        var beforePlacement = Map.copyOf(placements);
        editor.status.setText("Validating ONNX graph…");
        pending = new SwingWorker<>() {
            @Override protected OnnxDocument doInBackground() throws Exception { return edit.call(); }

            @Override protected void done() {
                if (closed) return;
                pending = null;
                try {
                    current = get();
                    editor.status.setText(current == before ? "No changes" : current.isDraft()
                            ? "ONNX draft · checked when saved" : "ONNX graph validated");
                    applied.run();
                    remember(before, beforePlacement);
                    editor.modelChanged();
                } catch (ExecutionException error) {
                    editor.status.setText(error.getCause().getMessage());
                    enableApply();
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                    enableApply();
                }
            }
        };
        if (applyButton != null) applyButton.setEnabled(false);
        updateCatalogActions();
        editor.modelChanged();
        pending.execute();
    }

    private void enableApply() {
        if (applyButton != null) applyButton.setEnabled(true);
        updateCatalogActions();
        editor.modelChanged();
    }

    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return pending != null || !current.sameSource(saved); }

    @Override public void save(Path target) throws IOException {
        if (pending != null) throw new IOException("Wait for ONNX validation to finish.");
        try {
            if (ModelFile.isOnnx(target)) {
                var validated = current.validateDraft();
                validated.save(target);
                current = validated;
                version = null;
            } else {
                var candidate = current.prepareSynaptik(target);
                version = ModelFile.publish(path, version, target, candidate.artifact());
                current = candidate.document();
            }
        } catch (IOException error) {
            editor.status.setText(error.getMessage());
            throw error;
        }
        path = target;
        saved = current;
        editor.status.setText(ModelFile.isOnnx(target) ? "ONNX model saved" : "Synaptik model saved");
        graph.refresh(diagram());
        editor.modelChanged();
    }

    @Override public void close() {
        graph.cancelLayout();
        closed = true;
        if (pending != null) pending.cancel(true);
        if (preview != null) preview.cancel(true);
    }
}
