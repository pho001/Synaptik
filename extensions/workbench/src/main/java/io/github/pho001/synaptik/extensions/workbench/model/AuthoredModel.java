package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.extensions.workbench.model.AuthoredRegion.Inlet;
import io.github.pho001.synaptik.extensions.workbench.model.ModelGraph.FeatureKind;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.awt.BorderLayout;
import java.awt.Font;
import java.awt.KeyboardFocusManager;
import java.awt.Point;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.function.DoubleFunction;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import javax.swing.BoxLayout;
import javax.swing.DefaultComboBoxModel;
import javax.swing.DefaultListCellRenderer;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.undo.AbstractUndoableEdit;
import org.eclipse.elk.core.options.Direction;

/** Authored graph commands plus document-only placement and incomplete connections. */
final class AuthoredModel implements ModelEditor.Content {
    private static final String INITIALIZER = "synaptik.init.";
    private static final String ROOT_INPUTS = "model-inputs";
    private static final int FOCUS_INLET_LIMIT = 16;
    private static final List<String> POOLING_AXES = List.of("Depth", "Height", "Width");

    private record Transfer(List<StateEntry> retained, List<StateEntry> initialized) {
        static Transfer from(ModelRevision.Built built, Transfer previous) {
            if (previous == null || previous.initialized.isEmpty()) return new Transfer(built.retained(), built.initialized());
            var originalInitializations = previous.initialized.stream().map(StateEntry::name).collect(Collectors.toSet());
            var retained = new ArrayList<StateEntry>();
            var initialized = new ArrayList<>(built.initialized());
            for (var entry : built.retained())
                (originalInitializations.contains(entry.name()) ? initialized : retained).add(entry);
            return new Transfer(List.copyOf(retained), List.copyOf(initialized));
        }

        String summary() { return "Model valid · " + retained.size() + " state entries retained · " + initialized.size() + " initialized"; }
    }
    private record Draft(ModelArtifact artifact, ModelRevision revision, ModelLayout layout, Set<Inlet> disconnected,
                         Transfer transfer) {}
    private record FocusView(String use, int operand) {}
    private record View(Draft draft, String selection, List<RegionStep> scope, FocusView focus, UUID enclosingBlock) {}

    private final ModelEditor editor;
    private final Map<Integer, ModelEditor.InputFeatures> inputSources;
    private final ModelEditor.Loaded opened;
    private final JPanel view = new JPanel(new BorderLayout());
    private final JScrollPane viewport = new JScrollPane();
    private final JComboBox<AuthoredRegion> scopes = new JComboBox<>();
    private final JComboBox<FocusedUse> focusUses = new JComboBox<>();
    private final JComboBox<String> focusOperands = new JComboBox<>();
    private final JComboBox<FocusedUse> enclosingBlocks = new JComboBox<>();
    private final JButton modelInputs = SwingControls.button("Model inputs", this::showModelInputs);
    private final JButton deleteEnclosingBlock = SwingControls.button("Delete block", () -> {
        if (enclosingBlocks.getSelectedItem() instanceof FocusedUse choice) delete(choice.use());
    });
    private final JPanel scopeRow = SwingControls.row(new JLabel("Scope"), scopes);
    private final JPanel focusRow = SwingControls.row(new JLabel("Focus large scope"), focusUses);
    private final JPanel operandRow = SwingControls.row(new JLabel("Focus input"), focusOperands);
    private final JPanel enclosingBlockRow = SwingControls.row(new JLabel("Enclosing block"), enclosingBlocks, deleteEnclosingBlock);
    private final JComboBox<CatalogOutput> catalogOutput = new JComboBox<>();
    private final JPanel catalogOutputRow = SwingControls.row(new JLabel("Output"), catalogOutput);
    private ModelRevision enclosingRevision;
    private ModelRevision outputRevision;
    private List<Integer> outputSlots = List.of();
    private List<CatalogOutput> catalogOutputs = List.of();
    private Draft saved;
    private Draft draft;
    private ModelFile.Origin origin;
    private ModelFile.Origin originalPublication;
    private RunCheckpoint checkpoint;
    private Path path;
    private String selection;
    private List<RegionStep> scope = List.of();
    private List<AuthoredRegion> regions = List.of();
    private ModelRevision projected;
    private AuthoredRegion region;
    private AuthoredRegion focusedRegion;
    private AuthoredRegion displayedRegion;
    private FocusView focusView;
    private int displayedOperand = -1;
    private List<SourceChoice> focusedSources;
    private AuthoredPorts ports;
    private boolean projecting;
    private boolean advancedShape;

    AuthoredModel(ModelEditor editor, ModelEditor.Loaded loaded, Map<Integer, ModelEditor.InputFeatures> inputSources) {
        this.editor = editor;
        this.inputSources = Map.copyOf(inputSources);
        opened = loaded;
        origin = originalPublication = loaded.origin();
        checkpoint = loaded.checkpoint();
        var artifact = loaded.artifact();
        path = hasTraining(artifact) ? null : editor.source();
        saved = draft = new Draft(artifact, loaded.revision(), layoutOf(artifact), Set.of(), null);
        viewport.getAccessibleContext().setAccessibleName("Model canvas");
        viewport.getVerticalScrollBar().setUnitIncrement(24);
        viewport.getHorizontalScrollBar().setUnitIncrement(24);
        scopes.getAccessibleContext().setAccessibleName("Authored region");
        scopes.addActionListener(event -> {
            if (projecting || !(scopes.getSelectedItem() instanceof AuthoredRegion next)) return;
            scope = next.path();
            selection = null;
            focusView = null;
            refresh();
            editor.updateControls();
        });
        focusRow.setVisible(false);
        modelInputs.getAccessibleContext().setAccessibleName("Model inputs");
        focusUses.getAccessibleContext().setAccessibleName("Authored use");
        focusUses.addActionListener(event -> {
            if (projecting || !(focusUses.getSelectedItem() instanceof FocusedUse choice)) return;
            selection = key(choice.use());
            refresh();
        });
        operandRow.setVisible(false);
        focusOperands.getAccessibleContext().setAccessibleName("Focused input");
        focusOperands.addActionListener(event -> {
            int operand = focusOperands.getSelectedIndex();
            if (!projecting && operand >= 0) {
                focusView = new FocusView(focusView.use(), operand);
                refresh();
            }
        });
        enclosingBlocks.getAccessibleContext().setAccessibleName("Enclosing block");
        enclosingBlocks.setRenderer(literalLabels());
        enclosingBlocks.addActionListener(event -> {
            if (!projecting) updateEnclosingBlockAction();
        });
        var header = new JPanel();
        header.setLayout(new BoxLayout(header, BoxLayout.Y_AXIS));
        header.add(scopeRow);
        header.add(focusRow);
        header.add(operandRow);
        header.add(enclosingBlockRow);
        view.add(header, BorderLayout.NORTH);
        view.add(viewport, BorderLayout.CENTER);
        refresh();
    }

    @Override public JComponent canvas() { return view; }
    @Override public boolean editable() { return true; }
    @Override public String catalogHint() { return "Choose a model output, or drag an activation onto its connection"; }

    private record CatalogOutput(int index, String name) {
        @Override public String toString() { return name; }
    }

    private static DefaultListCellRenderer literalLabels() {
        var renderer = new DefaultListCellRenderer();
        renderer.putClientProperty("html.disable", true);
        return renderer;
    }

    @Override public void catalogActions(JPanel toolbar, JPanel actions) {
        catalogOutput.setRenderer(literalLabels());
        catalogOutput.getAccessibleContext().setAccessibleName("Catalog output");
        catalogOutputRow.setVisible(false);
        actions.add(catalogOutputRow, 0);
    }

    @Override public void updateCatalogActions() {
        var block = editor.catalogSelection();
        var names = draft.artifact().program().outputNames();
        var next = block == null || !editableWiredRoot() ? List.<CatalogOutput>of() : editableOutputSlots().stream()
                .filter(slot -> eligiblePublication(block, slot)).map(slot -> new CatalogOutput(slot, names.get(slot))).toList();
        if (next.equals(catalogOutputs)) return;
        var previous = (CatalogOutput) catalogOutput.getSelectedItem();
        catalogOutputs = next;
        catalogOutput.setModel(new DefaultComboBoxModel<>(next.toArray(CatalogOutput[]::new)));
        if (previous != null && next.contains(previous)) catalogOutput.setSelectedItem(previous);
        catalogOutputRow.setVisible(next.size() > 1);
    }

    @Override public boolean canAdd(ModelLayerCatalog block) {
        if (block == null || !editableWiredRoot()) return false;
        for (int index : editableOutputSlots()) if (eligiblePublication(block, index)) return true;
        return false;
    }

    @Override public void addLayer(ModelLayerCatalog block) {
        if (catalogOutput.getSelectedItem() instanceof CatalogOutput target) insertActivation(block, target.index());
    }

    private List<Integer> editableOutputSlots() {
        var revision = draft.revision();
        if (outputRevision != revision) {
            outputSlots = revision.editablePublications();
            outputRevision = revision;
        }
        return outputSlots;
    }

    private boolean eligiblePublication(ModelLayerCatalog block, int index) {
        return block.canInsertOnPublication(draft.revision().definition().layer().outputs().get(index));
    }

    @Override public CatalogDrag.Target dropTarget(ModelLayerCatalog block, MouseEvent event) {
        if (!editableWiredRoot()) return null;
        var canvas = CatalogDrag.canvasAt(viewport, event, NetworkCanvas.class);
        if (canvas == null) return null;
        var inlet = canvas.catalogInletAt(CatalogDrag.point(canvas, event));
        if (inlet == null || !editablePublication(inlet) || !eligiblePublication(block, inlet.index())) return null;
        return new CatalogDrag.Target(true, () -> canvas.previewCatalogInlet(inlet),
                () -> canvas.previewCatalogInlet(null), () -> insertActivation(block, inlet.index()));
    }

    private void insertActivation(ModelLayerCatalog block, int index) {
        edit(() -> {
            var revision = draft.revision();
            var source = revision.authoredSource().orElseThrow();
            var container = source.structure();
            var names = container.children().stream().map(use -> use.layer().name()).collect(Collectors.toSet());
            var stem = block.name().toLowerCase(Locale.ROOT).replace('_', '-');
            int suffix = 1;
            String name;
            do { name = stem + "-" + suffix++; } while (names.contains(name));
            var layer = block.publicationLayer(name, container.layer().outputs().get(index), source.precision());
            return revision.withLayerAtPublication(index, layer);
        }, null, null, false);
    }

    @Override public Direction direction() { return draft.layout().direction(); }
    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return !draft.equals(saved); }

    @Override public void arrange(Direction direction) { place(new ModelLayout(direction, Map.of())); }

    @Override public void showLayerDetails(boolean show) {
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.showLayerDetails(show);
    }

    private static ModelLayout layoutOf(ModelArtifact artifact) {
        return ModelLayout.read(artifact.program().metadata().map(metadata -> metadata.properties()).orElseGet(Map::of));
    }

    private void updateRegion() {
        if (projected != draft.revision()) {
            projected = draft.revision();
            regions = AuthoredRegion.from(projected.authoredSource().orElseThrow(), projected.definition());
            // Graph-local IDs may have changed; follow the selected use's UUID into its new region.
            if (selection != null && selection.startsWith("use/")) {
                regions.stream().filter(candidate -> candidate.uses().stream()
                        .anyMatch(use -> selection.equals(key(use)))).findFirst().ifPresent(candidate -> scope = candidate.path());
            }
            projecting = true;
            try {
                scopes.setModel(new DefaultComboBoxModel<>(regions.toArray(AuthoredRegion[]::new)));
                scopeRow.setVisible(regions.size() > 1);
            } finally { projecting = false; }
        }
        var next = regions.stream().filter(candidate -> candidate.path().equals(scope)).findFirst().orElse(regions.getFirst());
        if (next != region) {
            region = next;
            ports = new AuthoredPorts(region.graph());
            focusedRegion = null;
            focusedSources = null;
            focusRow.remove(modelInputs);
            focusRow.setVisible(false);
            operandRow.setVisible(false);
        }
        scope = region.path();
        projecting = true;
        try { scopes.setSelectedItem(region); }
        finally { projecting = false; }
    }

    private void updateEnclosingBlocks() {
        var previous = selectedEnclosingBlock();
        // These aliases are intentionally absent from the wiring projection, even in Focus.
        var choices = draft.revision().definition().children().stream()
                .filter(use -> use.useId().isPresent() && use.layer().inputs().size() == 1 && use.layer().outputs().size() == 1
                        && use.anchor().filter(anchor -> anchor.region().isEmpty()).isPresent()
                        && (use.layer().kind().equals("Wired") || use.layer().kind().equals("Sequential"))
                        && AuthoredRegion.hiddenBoundary(use, ports))
                .map(FocusedUse::new).toArray(FocusedUse[]::new);
        enclosingRevision = draft.revision();
        projecting = true;
        try {
            enclosingBlocks.setModel(new DefaultComboBoxModel<>(choices));
            selectEnclosingBlock(previous);
        } finally { projecting = false; }
    }

    private UUID selectedEnclosingBlock() {
        return enclosingBlocks.getSelectedItem() instanceof FocusedUse choice ? choice.use().useId().orElseThrow() : null;
    }

    private void selectEnclosingBlock(UUID id) {
        if (id != null) {
            for (int i = 0; i < enclosingBlocks.getItemCount(); i++)
                if (enclosingBlocks.getItemAt(i).use().useId().filter(id::equals).isPresent()) {
                    enclosingBlocks.setSelectedIndex(i);
                    return;
                }
        }
        if (enclosingBlocks.getItemCount() > 0) enclosingBlocks.setSelectedIndex(0);
    }

    private void updateEnclosingBlockAction() {
        if (scope.isEmpty() && enclosingRevision != draft.revision()) updateEnclosingBlocks();
        enclosingBlockRow.setVisible(scope.isEmpty() && enclosingBlocks.getItemCount() > 0);
        if (enclosingBlockRow.isVisible() && enclosingBlocks.getSelectedItem() instanceof FocusedUse choice && canDelete(choice.use())) {
            deleteEnclosingBlock.setText("Delete " + choice.use().layer().name());
            deleteEnclosingBlock.setVisible(true);
        } else deleteEnclosingBlock.setVisible(false);
    }

    private void refresh() {
        message(!draft.disconnected().isEmpty() ? missingInput() : needsSave() && draft.transfer() != null
                ? draft.transfer().summary() : "Ready");
        updateRegion();
        updateEnclosingBlockAction();
        try {
            var result = layout();
            var selected = ROOT_INPUTS.equals(selection) ? null
                    : result.nodes().stream().filter(node -> NetworkCanvas.id(node).equals(selection)).findFirst()
                            .orElseGet(() -> result.nodes().stream().filter(node -> node.structure() != null).findFirst()
                                    .orElse(result.nodes().getFirst()));
            if (selected != null) selection = NetworkCanvas.id(selected);
            var position = viewport.getViewport().getViewPosition();
            var oldCanvas = viewport.getViewport().getView();
            var focus = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
            boolean retainFocus = oldCanvas != null && focus != null && SwingUtilities.isDescendingFrom(focus, oldCanvas);
            var placements = new LinkedHashMap<String, Point>();
            for (var node : result.nodes()) {
                var id = NetworkCanvas.id(node);
                var point = draft.layout().positions().get(id);
                if (point != null) placements.put(id, point);
            }
            var canvas = new NetworkCanvas(result, selected, node -> {
                selection = node == null ? null : NetworkCanvas.id(node);
                if (viewport.getViewport().getView() instanceof NetworkCanvas current) showInspector(current, node);
            }, placements, new NetworkCanvas.Editing((from, into) -> connect(result, from, into), this::disconnect,
                    node -> delete(node.structure()), this::place, () -> true,
                    (from, into) -> canConnect(result, from, into),
                    this::disconnected, node -> node.structure() != null, this::editableInlet));
            canvas.showLayerDetails(editor.layerDetails.isSelected());
            viewport.setViewportView(canvas);
            viewport.getViewport().setViewPosition(position);
            if (retainFocus) canvas.requestFocusInWindow();
            showInspector(canvas, selected);
        } catch (RuntimeException error) {
            viewport.setViewportView(null);
            message(error.getMessage());
            showInspector(null, null);
        }
    }

    private record FocusedUse(ModelStructure use) {
        @Override public String toString() { return use.layer().name(); }
    }

    private NetworkLayout.Result layout() {
        if (focusedRegion != region) {
            try {
                displayedRegion = region;
                displayedOperand = -1;
                var result = NetworkLayout.compute(region, direction(), draft.disconnected(), null, -1, ports);
                focusView = null;
                return result;
            } catch (NetworkLayout.ScopeLimit exceeded) {
                var choices = region.uses().stream().filter(use -> !AuthoredRegion.hiddenBoundary(use, ports))
                        .map(FocusedUse::new).toArray(FocusedUse[]::new);
                if (choices.length == 0) throw exceeded;
                projecting = true;
                try { focusUses.setModel(new DefaultComboBoxModel<>(choices)); }
                finally { projecting = false; }
                focusedRegion = region;
                if (region.path().isEmpty() && !region.inputs().isEmpty()) focusRow.add(modelInputs);
                focusRow.setVisible(true);
            }
        }
        var entries = focusUses.getModel();
        var focus = (FocusedUse) focusUses.getSelectedItem();
        String useKey = key(focus.use());
        String requested = selection != null && selection.startsWith("use/") ? selection
                : focusView == null ? null : focusView.use();
        if (requested != null && !requested.equals(useKey)) {
            var selectedId = UUID.fromString(requested.substring(4));
            for (int i = 0; i < entries.getSize(); i++) {
                var current = entries.getElementAt(i);
                if (selectedId.equals(current.use().useId().orElseThrow())) {
                    focus = current;
                    useKey = requested;
                    break;
                }
            }
        }
        projecting = true;
        try { focusUses.setSelectedItem(focus); }
        finally { projecting = false; }
        if (!"input".equals(selection) && !ROOT_INPUTS.equals(selection)) selection = useKey;
        displayedOperand = focusedOperand(useKey, focus.use().layer().inputs().size());
        focusView = new FocusView(useKey, displayedOperand);
        displayedRegion = region.focus(focus.use(), ports, displayedOperand);
        return NetworkLayout.compute(displayedRegion, direction(), draft.disconnected(), focus.use(), displayedOperand, ports);
    }

    private int focusedOperand(String use, int count) {
        operandRow.setVisible(count > FOCUS_INLET_LIMIT);
        if (!operandRow.isVisible()) return -1;
        int selected = focusView != null && use.equals(focusView.use()) ? Math.clamp(focusView.operand(), 0, count - 1) : 0;
        projecting = true;
        try {
            if (focusOperands.getItemCount() != count) {
                var names = new String[count];
                for (int i = 0; i < count; i++) names[i] = "Input " + (i + 1);
                focusOperands.setModel(new DefaultComboBoxModel<>(names));
            }
            focusOperands.setSelectedIndex(selected);
        } finally { projecting = false; }
        return selected;
    }

    private int operandIndex(int visible) {
        return displayedOperand < 0 ? visible : displayedOperand;
    }

    private void showModelInputs() {
        selection = ROOT_INPUTS;
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.select(null);
        showInspector(null, null);
        editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(0));
    }

    private void showInspector(NetworkCanvas canvas, NetworkLayout.Node node) {
        editor.parameters.removeAll();
        editor.connections.removeAll();
        if (ROOT_INPUTS.equals(selection)) {
            inspectorHeading("Model inputs");
            showInputs(null, null);
        } else if (node != null) showSelection(canvas, node);
        editor.parameters.revalidate();
        editor.parameters.repaint();
        editor.connections.revalidate();
        editor.connections.repaint();
    }

    private void showSelection(NetworkCanvas canvas, NetworkLayout.Node node) {
        var use = node.structure();
        boolean input = use == null && node.title().equals("Input");
        boolean output = use == null && node.title().equals("Output");
        inspectorHeading(input ? "Model inputs" : output ? "Model outputs"
                : use == null ? node.title() : use.layer().name() + " · " + node.kind());
        if (use != null) {
            parameters(use);
            if (canDelete(use)) button("Delete layer", () -> delete(use));
        }
        if (draft.transfer() != null && use != null) {
            showTransfer("Retained", draft.transfer().retained());
            showTransfer("Initialized", draft.transfer().initialized());
        }
        if (input) showInputs(canvas, node);
        for (int i = 0; i < node.inputs().size(); i++) {
            int operand = use == null ? i : operandIndex(i);
            String name = output ? displayedRegion.outputNames().get(i) : node.portName(false, i);
            if (use != null && positionUse(use)) {
                name = switch (AuthoredPorts.inputRole(use, operand)) {
                    case "data" -> "Data";
                    case "positions" -> "Positions";
                    case "mask" -> "Mask";
                    default -> name;
                };
            } else if (use != null && markerPortUse(use)) {
                var role = AuthoredPorts.inputRole(use, operand);
                if (!role.equals("input/" + operand)) name = role;
            } else if (use != null && operand < 2 && AuthoredPorts.inputRole(use, 1).equals("indices")) {
                name = operand == 0 ? "Data" : "Indices";
            }
            editor.connections.add(SwingControls.row(label(name + " · " + descriptor(node.inputs().get(i)))));
            var from = canvas.sourceOf(node, i);
            if (from != null) {
                boolean boundary = from.node().structure() == null && from.node().title().equals("Input");
                String source = boundary ? displayedRegion.inputNames().get(from.index()) : from.node().name();
                if (!boundary && from.node().outputs().size() > 1)
                    source += " · Output " + (from.index() + 1);
                var connection = label("← " + source);
                connection.setToolTipText(connection.getText());
                editor.connections.add(SwingControls.row(connection));
            } else if (use != null && draft.disconnected().contains(new Inlet(use.useId().orElseThrow(), operand))) {
                editor.connections.add(SwingControls.row(label("Disconnected")));
            }
            if (focusedRegion == region && use != null && editableInlet(use, operand)) sourceChooser(use, operand, name);
        }
        if (!input) for (int i = 0; i < node.outputs().size(); i++)
            editor.connections.add(SwingControls.row(label(node.portName(true, i) + " · " + descriptor(node.outputs().get(i)))));
    }

    private void inspectorHeading(String title) {
        var heading = label(title);
        WorkbenchTheme.heading(heading, 15f);
        editor.parameters.add(SwingControls.row(heading));
    }

    private void showInputs(NetworkCanvas canvas, NetworkLayout.Node node) {
        boolean editable = region.path().isEmpty() && (ROOT_INPUTS.equals(selection) || displayedRegion == region
                || displayedRegion.inputs().stream().anyMatch(region.inputs()::contains));
        // Focus may render only a subset. The edit always uses public root bindings in source order.
        var signature = editable ? region : displayedRegion;
        var inputs = signature.inputs();
        var graph = signature.graph();
        if (editable && inputs.stream().anyMatch(value -> InputShapes.hasFeatureAxis(graph.value(value).descriptor().shape()))) {
            var advanced = new JCheckBox("Advanced shape", advancedShape);
            advanced.addActionListener(event -> {
                advancedShape = advanced.isSelected();
                showInspector(canvas, node);
            });
            editor.parameters.add(SwingControls.row(advanced));
        }
        var edits = editable ? new ArrayList<Supplier<Shape>>(inputs.size()) : null;
        for (int i = 0; i < inputs.size(); i++) {
            var port = graph.value(inputs.get(i)).descriptor();
            editor.parameters.add(SwingControls.row(label(signature.inputNames().get(i) + " · " + descriptor(port))));
            if (!editable) continue;
            var source = inputSources.get(i);
            if (source != null) {
                editor.parameters.add(SwingControls.row(label("Source · " + source.source())));
                if (source.shape() != null)
                    editor.parameters.add(SwingControls.row(label("Workflow shape  " + InputShapes.describe(source.shape()))));
            }
            var shape = port.shape();
            edits.add(!advancedShape && InputShapes.hasFeatureAxis(shape)
                    ? featureShapeField(shape, source) : inputShapeField(shape, i));
        }
        if (editable) button("Apply input shapes", () -> edit(() ->
                draft.revision().withInputShapes(edits.stream().map(Supplier::get).toList()), null, null, false));
    }

    private Supplier<Shape> inputShapeField(Shape shape, int index) {
        var current = InputShapes.shapeText(shape);
        var field = field("Input " + (index + 1) + " shape", current, 14);
        field.setEnabled(InputShapes.canEdit(shape));
        field.setToolTipText("Enter extents using spaces or commas, e.g. batch 16. Use scalar for rank zero.");
        return () -> !field.isEnabled() || field.getText().strip().equals(current)
                ? shape : InputShapes.parseInputShape(field.getText());
    }

    private Supplier<Shape> featureShapeField(Shape shape, ModelEditor.InputFeatures source) {
        var batchAxis = shape.dimension(0);
        var currentBatch = batchAxis.staticSize();
        long currentWidth = shape.dimension(-1).staticSize().orElseThrow();
        var observed = InputShapes.workflowWidth(shape, source == null ? null : source.shape());

        var batchMode = new JComboBox<>(new String[]{"Dynamic", "Fixed"});
        batchMode.setSelectedIndex(currentBatch.isPresent() ? 1 : 0);
        var batchSize = new JTextField(Long.toString(currentBatch.orElse(1)), 5);
        var batchRow = inputRow("Fixed batch size", batchSize);
        editor.parameters.add(inputRow("Batch size", batchMode));
        editor.parameters.add(batchRow);

        var features = new JComboBox<>(source == null ? new FeatureKind[]{FeatureKind.FIXED}
                : new FeatureKind[]{FeatureKind.FIXED, FeatureKind.WORKFLOW});
        var width = new JTextField(Long.toString(currentWidth), 7);
        var widthRow = inputRow("Feature count", width);
        var derivedRow = SwingControls.row(label("Derived value"),
                label(observed.isPresent() ? Long.toString(observed.getAsLong()) : "—"));
        editor.parameters.add(inputRow("Features", features));
        editor.parameters.add(widthRow);
        editor.parameters.add(derivedRow);
        Runnable refreshControls = () -> {
            boolean workflow = features.getSelectedItem() == FeatureKind.WORKFLOW;
            batchRow.setVisible(batchMode.getSelectedIndex() == 1);
            widthRow.setVisible(!workflow);
            derivedRow.setVisible(workflow);
            editor.parameters.revalidate();
        };
        batchMode.addActionListener(event -> refreshControls.run());
        features.addActionListener(event -> refreshControls.run());
        refreshControls.run();

        return () -> {
            long newWidth = features.getSelectedItem() == FeatureKind.WORKFLOW
                    ? observed.orElseThrow(() -> new IllegalArgumentException("Run the workflow to derive the feature count from a matching shape."))
                    : InputShapes.extent(width.getText(), "Features");
            Dimension batch = batchAxis;
            if (batchMode.getSelectedIndex() == 1) {
                long size = InputShapes.extent(batchSize.getText(), "Batch size");
                if (currentBatch.orElse(-1) != size) batch = new StaticDimension(size);
            } else if (currentBatch.isPresent()) batch = new DynamicDimension("batch");
            if (batch == batchAxis && newWidth == currentWidth) return shape;
            var axes = shape.dimensions().toArray(Dimension[]::new);
            axes[0] = batch;
            if (newWidth != currentWidth) axes[axes.length - 1] = new StaticDimension(newWidth);
            return Shape.ofDimensions(axes);
        };
    }

    private static JPanel inputRow(String name, JComponent field) {
        var label = label(name);
        label.setLabelFor(field);
        field.getAccessibleContext().setAccessibleName(name);
        return SwingControls.row(label, field);
    }

    private record SourceChoice(ValueId value, String label) {
        @Override public String toString() { return label; }
    }

    private List<SourceChoice> focusedSources() {
        if (focusedSources != null) return focusedSources;
        var choices = new LinkedHashMap<ValueId, SourceChoice>();
        for (int i = 0; i < region.inputs().size(); i++) {
            var value = region.inputs().get(i);
            choices.put(value, new SourceChoice(value, region.inputNames().get(i)));
        }
        for (var use : region.uses()) if (!AuthoredRegion.hiddenBoundary(use, ports)) {
            var value = use.anchor().orElseThrow().result();
            choices.putIfAbsent(value, new SourceChoice(value, use.layer().name()));
        }
        for (var use : region.uses()) if (!AuthoredRegion.hiddenBoundary(use, ports))
            for (var value : ports.inputs(use)) addAnonymousSource(choices, value);
        for (var value : region.outputs()) addAnonymousSource(choices, value);
        return focusedSources = List.copyOf(choices.values());
    }

    private void addAnonymousSource(Map<ValueId, SourceChoice> choices, ValueId value) {
        choices.computeIfAbsent(value, id -> new SourceChoice(id, region.internalInputs().getOrDefault(id, "Graph value #" + id.value())));
    }

    private void sourceChooser(ModelStructure use, int operand, String name) {
        var previous = ports.inputs(use).get(operand);
        var target = use.anchor().orElseThrow().result();
        var current = region;
        var sources = focusedSources();
        var available = new ArrayList<SourceChoice>(sources.size() + 1);
        SourceChoice selected = null;
        for (var candidate : sources) {
            if (candidate.value().equals(target)) continue;
            available.add(candidate);
            if (candidate.value().equals(previous)) selected = candidate;
        }
        if (selected == null) {
            selected = new SourceChoice(previous, "Graph value #" + previous.value());
            available.add(selected);
        }
        var choices = new JComboBox<>(available.toArray(SourceChoice[]::new));
        choices.getAccessibleContext().setAccessibleName("Source for " + name);
        choices.setSelectedItem(selected);
        editor.connections.add(SwingControls.row(choices));
        var key = new Inlet(use.useId().orElseThrow(), operand);
        editor.connections.add(SwingControls.row(SwingControls.button("Connect " + name, () -> {
            if (region == current && choices.getSelectedItem() instanceof SourceChoice chosen)
                edit(() -> draft.revision().withOperand(key.use(), key.operand(), new Anchor(current.path(), chosen.value())),
                        use, key, false);
        })));
    }

    private void parameters(ModelStructure use) {
        var id = use.useId().orElseThrow();
        var uuid = field("Use ID", id.toString(), 36);
        uuid.setEditable(false);
        uuid.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 10));
        uuid.setToolTipText(id.toString());
        var name = field("Use name", use.layer().name(), 16);
        button("Rename use", () -> edit(() -> draft.revision().withUseName(id, name.getText().strip()), use, null, false));
        var kind = use.layer().kind();
        var axis = kind.equalsIgnoreCase("gather") || kind.equalsIgnoreCase("gatherElements") ? use.attributes().get("axis") : null;
        if (axis != null) {
            var signed = field("Axis", axis, 8);
            button("Apply axis", () -> edit(() -> draft.revision().withGatherAxis(id,
                    signedAxis(signed.getText(), use.layer().name())), use, null, false));
        }
        if (kind.equalsIgnoreCase("gatherNd") && use.attributes().containsKey("batchDimensions")) {
            var batches = field("Batch dimensions", use.attributes().get("batchDimensions"), 8);
            button("Apply batch dimensions", () -> edit(() -> draft.revision().withGatherBatchDimensions(id,
                    signedAxis(batches.getText(), use.layer().name())), use, null, false));
        }
        if (use.anchor().isPresent()) activationParameters(use, id);
        if (use.attributes().containsKey("reductionPrecision")) reductionParameters(use, id);
        if (positionUse(use)) {
            switch (kind) {
                case "RotaryPositions" ->
                        decimalParameter(use, "Base", "base", value -> draft.revision().withRotaryBase(id, value));
                case "LearnedPositions" -> {
                    var capacity = field("Position capacity", use.attributes().get("maxLength"), 8);
                    boolean editable = use.anchor().orElseThrow().region().isEmpty();
                    capacity.setEditable(editable);
                    if (editable) button("Apply position capacity", () -> edit(() -> {
                        long length;
                        try { length = Long.parseLong(capacity.getText().strip()); }
                        catch (NumberFormatException error) {
                            throw new IllegalArgumentException(use.layer().name() + ".maxLength: Enter a positive integer.");
                        }
                        return draft.revision().withPositionCapacity(id, length);
                    }, use, null, false));
                }
                default -> {}
            }
        }
        if (use.anchor().isPresent()) {
            if (use.attributes().containsKey("normalizationPrecision")) {
                decimalParameter(use, "Epsilon", "epsilon", value -> draft.revision().withNormalizationEpsilon(id, value));
                if (kind.equals("BatchNorm"))
                    decimalParameter(use, "Momentum", "momentum", value -> draft.revision().withBatchNormMomentum(id, value));
            }
            if (use.attributes().containsKey("poolingPrecision") && use.attributes().containsKey("strideWidth")) {
                var strides = POOLING_AXES.stream().filter(spatial -> use.attributes().containsKey("stride" + spatial))
                        .map(spatial -> StrideField.spatial(spatial, use.attributes().get("stride" + spatial))).toList();
                strideParameters(use, strides, values -> draft.revision().withPoolingStride(id, values));
            } else {
                var strides = convolutionStrides(use);
                if (!strides.isEmpty())
                    strideParameters(use, strides, values -> draft.revision().withConvolutionStride(id, values));
            }
        }
        if (use.layer().kind().equals("Projection") && use.children().size() == 1
                && use.children().getFirst().layer().kind().equals("Repeat")
                && "0".equals(use.children().getFirst().attributes().get("count"))) {
            var results = use.children().getFirst().children();
            var options = new JComboBox<RepeatOutput>();
            options.getAccessibleContext().setAccessibleName("Repeat output");
            var operand = ports.inputs(use).getFirst();
            for (int i = 0; i < results.size(); i++) {
                var port = results.get(i);
                options.addItem(new RepeatOutput(i, port.layer().name()));
                if (port.anchor().orElseThrow().result().equals(operand)) options.setSelectedIndex(i);
            }
            var output = label("Repeat output");
            output.setLabelFor(options);
            editor.parameters.add(SwingControls.row(output));
            editor.parameters.add(SwingControls.row(options));
            button("Select output", () -> {
                if (options.getSelectedItem() instanceof RepeatOutput selected)
                    edit(() -> draft.revision().withOutputSelection(id, selected.index()), use, null, false);
            });
        }
        // Canvas uses come from revision.definition(), which derives Dropout probability from the graph.
        var probability = use.attributes().get("probability");
        if (probability != null) {
            if (use.anchor().isPresent() && kind.equals("Dropout"))
                decimalParameter(use, "Probability", "probability", value -> draft.revision().withDropoutProbability(id, value));
            else field("Probability", probability, 8).setEditable(false);
        }
        use.attributes().entrySet().stream().filter(entry -> entry.getKey().startsWith(INITIALIZER))
                .sorted(Map.Entry.comparingByKey()).forEach(entry -> {
                    var recipe = entry.getKey().substring(INITIALIZER.length()).replace('_', ' ');
                    field("Saved " + recipe + " seed", entry.getValue(), 12).setEditable(false);
                });
        if (draft.revision().isTerminalLinear(id)) {
            var shape = use.layer().outputs().getFirst().shape();
            if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(-1).isStatic()) return;
            var width = field("New output features", Long.toString(shape.dimension(-1).staticSize().orElseThrow()), 8);
            var seed = field("Replacement seed", "0", 12);
            button("Replace Linear head", () -> edit(() -> draft.revision().withLinearHead(id,
                    Long.parseLong(width.getText().strip()), Long.parseLong(seed.getText().strip())), use, null, true));
        }
    }

    private void activationParameters(ModelStructure use, UUID id) {
        switch (use.layer().kind()) {
            case "leakyRelu", "elu" -> {
                boolean leaky = use.layer().kind().equals("leakyRelu");
                String option = leaky ? "negativeSlope" : "alpha";
                decimalParameter(use, leaky ? "Negative slope" : "Alpha", option,
                        value -> draft.revision().withActivationParameter(id, value));
            }
            case "softmax", "logSoftmax" -> {
                var axis = field("Axis", use.attributes().get("axis"), 8);
                button("Apply axis", () -> edit(() -> draft.revision().withActivationAxis(id,
                        signedAxis(axis.getText(), use.layer().name())), use, null, false));
            }
            case "gelu", "geluTanhApproximation" -> {
                var approximation = new JComboBox<>(new String[]{"Exact", "Tanh approximation"});
                approximation.setSelectedIndex(use.layer().kind().equals("gelu") ? 0 : 1);
                approximation.getAccessibleContext().setAccessibleName("GELU approximation");
                var label = label("GELU approximation");
                label.setLabelFor(approximation);
                editor.parameters.add(SwingControls.row(label));
                editor.parameters.add(SwingControls.row(approximation));
                button("Apply approximation", () -> edit(() ->
                        draft.revision().withGeluApproximation(id, approximation.getSelectedIndex() == 1),
                        use, null, false));
            }
            default -> {}
        }
    }

    private void reductionParameters(ModelStructure use, UUID id) {
        var axes = field("Axes", use.attributes().get("axes"), 16);
        var keepDimensions = new JCheckBox("Keep dimensions",
                Boolean.parseBoolean(use.attributes().get("keepDimensions")));
        editor.parameters.add(SwingControls.row(keepDimensions));
        button("Apply reduction", () -> edit(() -> draft.revision().withReductionAxes(id,
                reductionAxes(axes.getText(), use.layer().name()), keepDimensions.isSelected()), use, null, false));
    }

    private record StrideField(String axis, String key, String value) {
        static StrideField spatial(String axis, String value) {
            return new StrideField(axis.toLowerCase(Locale.ROOT), "stride" + axis, value);
        }

        static StrideField spatial(String axis, long value) {
            return spatial(axis, Long.toString(value));
        }
    }

    private List<StrideField> convolutionStrides(ModelStructure use) {
        if (use.stateUses().stream().noneMatch(role -> role.role().equals("weight"))) return List.of();
        var kind = use.layer().kind();
        var node = ports.producer(use.anchor().orElseThrow().result());
        if (kind.equals("Conv1d") && node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Squeeze) {
            // Conv1d lifts the input and filters through a unit height and squeezes it again.
            node = ports.producer(node.inputs().getFirst());
        }
        if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive)) return List.of();
        return switch (primitive.operation()) {
            case SpatialOperation.Conv2d conv when kind.equals("Conv1d") ->
                    List.of(new StrideField("width", "stride", Long.toString(conv.geometry().strideWidth())));
            case SpatialOperation.Conv2d conv when kind.equals("Conv2d") ->
                    List.of(StrideField.spatial("Height", conv.geometry().strideHeight()),
                            StrideField.spatial("Width", conv.geometry().strideWidth()));
            case SpatialOperation.Conv3d conv when kind.equals("Conv3d") ->
                    List.of(StrideField.spatial("Depth", conv.geometry().strideDepth()),
                            StrideField.spatial("Height", conv.geometry().strideHeight()),
                            StrideField.spatial("Width", conv.geometry().strideWidth()));
            case SpatialOperation.TransposedConvolution conv when kind.equals("ConvTranspose") -> {
                int rank = conv.axes().size();
                var strides = new ArrayList<StrideField>(rank);
                for (int i = 0; i < rank; i++) {
                    var axis = rank <= POOLING_AXES.size() ? POOLING_AXES.get(POOLING_AXES.size() - rank + i).toLowerCase(Locale.ROOT)
                            : "axis " + i;
                    strides.add(new StrideField(axis, "axis." + i + ".stride", Long.toString(conv.axes().get(i).stride())));
                }
                yield strides;
            }
            default -> List.of();
        };
    }

    private void strideParameters(ModelStructure use, List<StrideField> axes, Function<long[], ModelRevision> revise) {
        var fields = axes.stream().map(axis -> field("Stride " + axis.axis(), axis.value(), 8)).toList();
        button("Apply strides", () -> edit(() -> {
            var strides = new long[fields.size()];
            for (int i = 0; i < strides.length; i++) {
                try { strides[i] = Long.parseLong(fields.get(i).getText().strip()); }
                catch (NumberFormatException error) {
                    throw new IllegalArgumentException(use.layer().name() + "." + axes.get(i).key()
                            + ": Enter a positive integer.");
                }
            }
            return revise.apply(strides);
        }, use, null, false));
    }

    private static int[] reductionAxes(String text, String use) {
        text = text.strip();
        if (text.startsWith("[") && text.endsWith("]")) text = text.substring(1, text.length() - 1).strip();
        if (text.isEmpty()) return new int[0];
        var parts = text.split(",", -1);
        var axes = new int[parts.length];
        try {
            for (int i = 0; i < parts.length; i++) axes[i] = Integer.parseInt(parts[i].strip());
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException(use + ".axes: Enter comma-separated signed integers or an empty list.");
        }
        return axes;
    }

    private void decimalParameter(ModelStructure use, String title, String option, DoubleFunction<ModelRevision> revise) {
        var field = field(title, use.attributes().get(option), 16);
        button("Apply " + title.toLowerCase(Locale.ROOT), () -> edit(() -> {
            double value;
            try { value = Double.parseDouble(field.getText().strip()); }
            catch (NumberFormatException error) {
                throw new IllegalArgumentException(use.layer().name() + "." + option + ": Enter a number.");
            }
            return revise.apply(value);
        }, use, null, false));
    }

    private record RepeatOutput(int index, String name) {
        @Override public String toString() { return (index + 1) + " · " + name; }
    }

    private void showTransfer(String name, List<StateEntry> entries) {
        if (entries.isEmpty()) return;
        editor.parameters.add(SwingControls.row(label(name + " state")));
        for (var entry : entries) editor.parameters.add(SwingControls.row(label(entry.name())));
    }

    private JTextField field(String name, String content, int columns) {
        var field = new JTextField(content, columns);
        field.getAccessibleContext().setAccessibleName(name);
        var label = label(name);
        label.setLabelFor(field);
        editor.parameters.add(SwingControls.row(label));
        editor.parameters.add(SwingControls.row(field));
        return field;
    }

    private void button(String name, Runnable action) { editor.parameters.add(SwingControls.row(SwingControls.button(name, action))); }

    private static int signedAxis(String text, String use) {
        try { return Integer.parseInt(text.strip()); }
        catch (NumberFormatException error) { throw new IllegalArgumentException(use + ".axis: Enter a signed integer."); }
    }

    private static JLabel label(String content) {
        var label = new JLabel(content);
        label.putClientProperty("html.disable", true);
        return label;
    }

    private static String descriptor(TensorDescriptor port) {
        return port.dataType() + " " + port.shape();
    }

    private Inlet inlet(NetworkCanvas.Port port) {
        return port.output() || port.node().structure() == null ? null
                : new Inlet(port.node().structure().useId().orElseThrow(), operandIndex(port.index()));
    }

    private boolean disconnected(NetworkCanvas.Port port) {
        var key = inlet(port);
        return key != null && draft.disconnected().contains(key);
    }

    private boolean editableInlet(NetworkCanvas.Port port) {
        return inlet(port) != null && editableInlet(port.node().structure(), operandIndex(port.index()));
    }

    private static boolean positionUse(ModelStructure use) {
        return use.anchor().isPresent() && use.attributes().containsKey("positionPrecision");
    }

    private static boolean markerPortUse(ModelStructure use) {
        return use.anchor().isPresent() && AuthoredPorts.hasReconnectableMarkerPorts(use);
    }

    private boolean editableInlet(ModelStructure use, int operand) {
        if (markerPortUse(use)) return operand < ports.inputs(use).size();
        var producer = ports.producer(use.anchor().orElseThrow().result());
        if (producer == null || operand >= producer.inputs().size()) return false;
        return switch (producer.operation()) {
            case GraphOperation.Alias ignored -> use.layer().kind().equalsIgnoreCase("Identity")
                    || use.layer().kind().equals("RepeatPort");
            case GraphOperation.Primitive primitive -> switch (primitive.operation()) {
                case IndexOperation.Gather ignored -> use.layer().kind().equalsIgnoreCase("Gather");
                case IndexOperation.GatherElements ignored -> use.layer().kind().equalsIgnoreCase("GatherElements");
                case IndexOperation.GatherNd ignored -> use.layer().kind().equalsIgnoreCase("GatherNd");
                case IndexOperation.Concat ignored -> use.layer().kind().equalsIgnoreCase("Concat");
                default -> false;
            };
            default -> false;
        };
    }

    private boolean canConnect(NetworkLayout.Result layout, NetworkCanvas.Port from, NetworkCanvas.Port into) {
        var value = layout.authoredOutlets().get(from.geometry());
        return value != null && (editableInlet(into) || editablePublication(into)
                && (from.node().structure() != null || region.inputs().contains(value)));
    }

    private boolean editableWiredRoot() {
        return scope.isEmpty() && region != null && draft.revision().definition().layer().kind().equals("Wired");
    }

    private boolean editablePublication(NetworkCanvas.Port port) {
        return !port.output() && port.node().structure() == null && port.node().title().equals("Output")
                && displayedRegion == region && editableWiredRoot() && editableOutputSlots().contains(port.index());
    }

    private void connect(NetworkLayout.Result layout, NetworkCanvas.Port from, NetworkCanvas.Port into) {
        if (editablePublication(into)) {
            if (into.geometry().getIncomingEdges().stream().anyMatch(edge -> edge.getSources().contains(from.geometry()))) return;
            int index = into.index();
            var reference = new Anchor(scope, layout.authoredOutlets().get(from.geometry()));
            editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(1));
            edit(() -> draft.revision().withPublication(index, reference), null, null, false);
            return;
        }
        var key = inlet(into);
        var use = into.node().structure();
        var operands = markerPortUse(use) ? ports.inputs(use)
                : ports.producer(use.anchor().orElseThrow().result()).inputs();
        var reference = new Anchor(scope, layout.operand(from.geometry(), operands.get(key.operand())));
        editor.inspector.setSelectedComponent(editor.inspector.getComponentAt(1));
        edit(() -> draft.revision().withOperand(key.use(), key.operand(), reference), use, key, false);
    }

    private void disconnect(NetworkCanvas.Port port) {
        if (!editableInlet(port) || disconnected(port)) return;
        var missing = new LinkedHashSet<>(draft.disconnected());
        missing.add(inlet(port));
        change(new Draft(draft.artifact(), draft.revision(), draft.layout(), Set.copyOf(missing), draft.transfer()),
                key(port.node().structure()));
    }

    private boolean canDelete(ModelStructure use) {
        return !hasDisconnectedInput(use) && removable(use);
    }

    private boolean removable(ModelStructure use) {
        return scope.isEmpty() && use.useId().filter(draft.revision()::canRemoveUse).isPresent();
    }

    private boolean hasDisconnectedInput(ModelStructure use) {
        return draft.disconnected().stream().anyMatch(port -> find(use, port.use()) != null);
    }

    private void delete(ModelStructure use) {
        if (!removable(use)) return;
        if (hasDisconnectedInput(use)) {
            message("Reconnect disconnected inputs before deleting " + use.layer().name() + ".");
            return;
        }
        try {
            var revision = draft.revision().withoutUse(use.useId().orElseThrow());
            var layout = draft.layout();
            if (!layout.positions().isEmpty()) {
                var positions = new LinkedHashMap<>(layout.positions());
                removePlacement(use, positions);
                layout = new ModelLayout(layout.direction(), positions);
            }
            change(rebuild(revision, layout, draft.disconnected()), selection);
        } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
    }

    private static void removePlacement(ModelStructure use, Map<String, Point> positions) {
        use.useId().ifPresent(id -> positions.remove("use/" + id));
        if (use.attributes().containsKey("onnxNode") && use.attributes().containsKey("outputName/0"))
            positions.remove("value/" + use.attributes().get("outputName/0"));
        for (var child : use.children()) removePlacement(child, positions);
    }

    private String missingInput() {
        var missing = draft.disconnected().stream().map(port -> {
            var use = find(draft.revision().definition(), port.use());
            return use.layer().name() + "." + AuthoredPorts.inputRole(use, port.operand());
        }).sorted().collect(Collectors.joining(", "));
        return "Disconnected input: " + missing;
    }

    private static ModelStructure find(ModelStructure structure, UUID use) {
        if (structure.useId().filter(use::equals).isPresent()) return structure;
        for (var child : structure.children()) {
            var found = find(child, use);
            if (found != null) return found;
        }
        return null;
    }

    private static ModelStructure find(ModelStructure structure, Anchor anchor) {
        if (structure.anchor().filter(anchor::equals).isPresent()) return structure;
        for (var child : structure.children()) {
            var found = find(child, anchor);
            if (found != null) return found;
        }
        return null;
    }

    private void edit(Supplier<ModelRevision> command, ModelStructure use, Inlet connected, boolean replace) {
        try {
            var revision = command.get();
            var missing = draft.disconnected();
            if (connected != null && missing.contains(connected)) {
                var remaining = new LinkedHashSet<>(missing);
                remaining.remove(connected);
                missing = Set.copyOf(remaining);
            }
            if (revision == draft.revision() && missing == draft.disconnected()) return;
            var next = rebuild(revision, draft.layout(), missing);
            String focus = use == null ? selection : key(use);
            if (replace && revision != draft.revision()) {
                String prior = focus;
                focus = key(find(next.revision().definition(), use.anchor().orElseThrow()));
                var points = new LinkedHashMap<>(next.layout().positions());
                var position = points.remove(prior);
                if (position != null) points.put(focus, position);
                next = new Draft(next.artifact(), next.revision(), new ModelLayout(next.layout().direction(), points),
                        next.disconnected(), next.transfer());
            }
            change(next, focus);
        } catch (IllegalArgumentException | IllegalStateException error) { message(error.getMessage()); }
    }

    private Draft rebuild(ModelRevision revision, ModelLayout layout, Set<Inlet> missing) {
        if (revision == draft.revision()) return new Draft(draft.artifact(), revision, layout, missing, draft.transfer());
        var built = revision.build(true);
        var artifact = built.artifact();
        return new Draft(artifact, ModelRevision.open(artifact), layout, missing, Transfer.from(built, draft.transfer()));
    }

    private static String key(ModelStructure use) { return "use/" + use.useId().orElseThrow(); }

    private void place(Map<String, Point> points) {
        var placed = new LinkedHashMap<>(draft.layout().positions());
        placed.putAll(points);
        place(new ModelLayout(direction(), placed));
    }

    private void place(ModelLayout layout) {
        change(new Draft(draft.artifact(), draft.revision(), layout, draft.disconnected(), draft.transfer()), selection);
    }

    private void change(Draft next, String focus) {
        if (next.equals(draft)) return;
        var enclosing = selectedEnclosingBlock();
        var before = new View(draft, selection, scope, focusView, enclosing);
        var after = new View(next, focus, scope, focusView, enclosing);
        editor.history.addEdit(new AbstractUndoableEdit() {
            @Override public void undo() { super.undo(); restore(before); }
            @Override public void redo() { super.redo(); restore(after); }
        });
        restore(after);
    }

    private void restore(View restored) {
        draft = restored.draft();
        selection = restored.selection();
        scope = restored.scope();
        focusView = restored.focus();
        refresh();
        selectEnclosingBlock(restored.enclosingBlock());
        editor.modelChanged();
    }

    private void message(String text) { editor.status.setText(text); editor.status.setCaretPosition(0); }

    private static boolean hasTraining(ModelArtifact artifact) {
        var program = artifact.program();
        return artifact.runSection().isPresent() || program.training().isPresent()
                || program.statefulTraining().isPresent() || program.evaluation().isPresent();
    }

    @Override public void save(Path target) throws IOException {
        if (!draft.disconnected().isEmpty()) throw new IOException(missingInput());
        var destination = ModelFile.documentPath(target);
        var artifact = draft.artifact();
        protectState(origin.path(), saved.artifact(), destination, artifact);
        if (!opened.origin().equals(origin)) protectState(opened.origin().path(), opened.artifact(), destination, artifact);
        if (!draft.layout().equals(layoutOf(artifact))) artifact = ModelProperties.update(artifact, draft.layout()::write);
        var runSave = ModelFile.prepareSave(artifact, checkpoint, destination,
                artifact != opened.artifact() || !originalPublication.equals(opened.origin()));
        boolean replacesOriginal = ArtifactPaths.sameTarget(originalPublication.path(), destination);
        boolean writesOriginalEntry = replacesOriginal && ArtifactPaths.samePublicationPath(originalPublication.path(), destination);
        var expected = replacesOriginal ? originalPublication
                : ArtifactPaths.sameTarget(origin.path(), destination) ? origin : null;
        // Don't probe the alias again: an atomic competing publication can have split a hard link.
        var version = expected == null ? Artifacts.save(destination, runSave.artifact())
                : Artifacts.replace(destination, expected.version(), runSave.artifact());
        origin = new ModelFile.Origin(destination, version);
        if (writesOriginalEntry) originalPublication = origin;
        if (runSave.updatesBest()) checkpoint = ModelFile.withOpeningVersion(checkpoint, version);
        path = target;
        saved = draft;
        message("Ready");
        editor.modelChanged();
    }

    private static void protectState(Path source, ModelArtifact before, Path destination, ModelArtifact after) throws IOException {
        boolean dropsTraining = hasTraining(before) && !hasTraining(after);
        boolean replacesState = !before.program().source().orElseThrow().stateSlots()
                .equals(after.program().source().orElseThrow().stateSlots());
        if ((dropsTraining || replacesState) && ArtifactPaths.sameTarget(source, destination))
            throw new IOException("Save As a new .synmodel to keep the original model and its state: " + source);
    }
}
