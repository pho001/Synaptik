package io.github.pho001.synaptik.extensions.workbench.model;

import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.extensions.workbench.WorkbenchDocument;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.GridLayout;
import java.awt.Point;
import java.awt.event.ActionEvent;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import javax.swing.AbstractAction;
import javax.swing.Action;
import javax.swing.BorderFactory;
import javax.swing.BoxLayout;
import javax.swing.ButtonGroup;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTabbedPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.JToggleButton;
import javax.swing.KeyStroke;
import javax.swing.undo.UndoManager;
import org.eclipse.elk.core.options.Direction;

public final class ModelEditor implements WorkbenchDocument {
    public static final String EXTENSION = ".synmodel";
    public static final String ONNX_EXTENSION = ".onnx";

    public sealed interface Source permits Loaded, OnnxSource, StructuredSource {
        ModelArtifact artifact();
    }

    record Loaded(ModelArtifact artifact, ModelRevision revision, ModelStructure definition, String readOnly,
                  ModelFile.Origin origin, RunCheckpoint checkpoint) implements Source {}

    record StructuredSource(ModelArtifact artifact, ModelFile.Origin origin) implements Source {}

    record OnnxSource(OnnxDocument document, String version) implements Source {
        @Override public ModelArtifact artifact() { return document.model(); }
    }

    public record InputFeatures(String source, io.github.pho001.synaptik.tensor.shape.Shape shape) {}

    record InputSignature(List<TensorDescriptor> inputs, List<String> names, PrecisionPolicy precision) {
        static InputSignature of(ModelProgram program) {
            var inputs = program.inputTypes();
            if (inputs.isEmpty() || inputs.stream().anyMatch(type -> !(type instanceof ValueType.Tensor)))
                throw new IllegalArgumentException("The model must have one or more dense tensor inputs.");
            return of(program, inputs.stream().map(type -> ((ValueType.Tensor) type).descriptor()).toList());
        }

        static InputSignature of(ModelProgram program, List<TensorDescriptor> inputs) {
            return new InputSignature(inputs, program.inputNames(), program.source().map(source -> source.precision())
                    .orElseGet(() -> precisionFor(inputs.getFirst().dataType())));
        }
    }

    interface DocumentContent {
        JComponent canvas();
        boolean editable();
        Path path();
        boolean needsSave();
        void save(Path path) throws IOException;
        default void close() {}
    }

    interface Content extends DocumentContent {
        Direction direction();
        void arrange(Direction direction);
        void showLayerDetails(boolean show);
        default boolean busy() { return false; }
        default boolean canAdd(ModelLayerCatalog block) { return editable() && !busy() && block != null; }
        default boolean canDrag(ModelLayerCatalog block) { return canAdd(block); }
        InputSignature inputSignature();
        default String catalogHint() { return "Add a block to the canvas or drag it onto a connection to insert it"; }
        void addLayer(ModelLayerCatalog block);
        CatalogDrag.Target dropTarget(ModelLayerCatalog block, MouseEvent event);
        default void catalogActions(JPanel toolbar, JPanel actions) {}
        default void updateCatalogActions() {}
    }

    private final Path source;
    private final List<Path> protectedSources;
    private final String extension;
    private final Runnable changed;
    private final JPanel root = new JPanel(new BorderLayout());
    private final JPanel toolbar = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 4));
    private final JLabel sourceName = new JLabel();
    private final JButton chooseSource = new JButton();
    private final JButton replaceNetwork = new JButton("Replace network…");
    final JTabbedPane inspector = new JTabbedPane();
    final JPanel parameters = panel();
    final JPanel connections = panel();
    final JTextArea status = new JTextArea();
    final UndoManager history = new UndoManager();
    final JToggleButton layerDetails = new JToggleButton("Layer details", true);
    final ModelCatalogPanel catalog = new ModelCatalogPanel(this::addSelected);
    private final JButton add = SwingControls.button("Add block", () -> addSelected(catalog.selected()));
    private final JButton undo = SwingControls.button("Undo", () -> editHistory(false));
    private final JButton redo = SwingControls.button("Redo", () -> editHistory(true));
    private final JToggleButton horizontal = new JToggleButton("Arrange →");
    private final JToggleButton vertical = new JToggleButton("Arrange ↓");
    private final DocumentContent content;
    private final CatalogDrag<ModelLayerCatalog> catalogDrag;

    public static boolean accepts(Path source) {
        var name = source.getFileName().toString().toLowerCase(Locale.ROOT);
        return name.endsWith(EXTENSION) || name.endsWith(ONNX_EXTENSION);
    }

    public static Source readSource(Path source, boolean repairOnnxBatch) throws IOException {
        if (ModelFile.isOnnx(source)) return new OnnxSource(OnnxDocument.open(source, repairOnnxBatch), null);
        var document = ModelFile.documentPath(source);
        var opened = Artifacts.open(document);
        var artifact = opened.artifact();
        var version = opened.version();
        if (artifact.program().source().isEmpty() && artifact.runSection().isEmpty()) {
            var embedded = OnnxDocument.openEmbedded(source, artifact);
            if (embedded.isPresent()) return new OnnxSource(embedded.orElseThrow(), version);
        }
        var origin = new ModelFile.Origin(document, version);
        if (artifact.program().structuredInference().isPresent()) return new StructuredSource(artifact, origin);
        var checkpoint = artifact.program().source().isPresent() && artifact.runSection().isPresent()
                ? RunFiles.decode(opened, document).orElseThrow() : null;
        return nativeSource(artifact, origin, checkpoint);
    }

    private static Loaded nativeSource(ModelArtifact artifact, ModelFile.Origin origin, RunCheckpoint checkpoint) {
        var revision = ModelRevision.open(artifact);
        var definition = revision.definition();
        if (artifact.program().source().isPresent()) return new Loaded(artifact, revision, definition, "", origin, checkpoint);
        if (artifact.runSection().isPresent())
            return new Loaded(artifact, revision, definition, "Saved run architecture · read only", origin, null);
        if (!revision.importDiagnostic().isEmpty())
            return new Loaded(artifact, revision, definition, revision.importDiagnostic(), origin, null);
        try {
            var wired = ModelGraph.wired(definition);
            var verified = revision.withDefinition(wired).build(true);
            if (!verified.initialized().isEmpty()) throw new IllegalArgumentException("The graph could not keep the original layer state.");
            return new Loaded(artifact, revision, wired, "", origin, null);
        } catch (IllegalArgumentException error) {
            return new Loaded(artifact, revision, definition, error.getMessage(), origin, null);
        }
    }

    public static ModelEditor promptNewModel(Component owner, Runnable changed) {
        var type = new JComboBox<>(DataType.values());
        type.setSelectedItem(DataType.FLOAT32);
        var shape = new JTextField("batch 16", 18);
        var fields = new JPanel(new GridLayout(0, 1, 0, 4));
        var typeLabel = new JLabel("Input type");
        typeLabel.setLabelFor(type);
        var shapeLabel = new JLabel("Input shape (e.g. batch 16 or scalar)");
        shapeLabel.setLabelFor(shape);
        fields.add(typeLabel);
        fields.add(type);
        fields.add(shapeLabel);
        fields.add(shape);
        while (JOptionPane.showConfirmDialog(owner, fields, "New Model", JOptionPane.OK_CANCEL_OPTION,
                JOptionPane.PLAIN_MESSAGE) == JOptionPane.OK_OPTION) {
            try {
                return newDraft(new TensorDescriptor((DataType) type.getSelectedItem(),
                        InputShapes.parseInputShape(shape.getText())), changed);
            } catch (IllegalArgumentException | IllegalStateException error) {
                JOptionPane.showMessageDialog(owner, error.getMessage(), "Could not create model", JOptionPane.ERROR_MESSAGE);
            }
        }
        return null;
    }

    static ModelEditor newDraft(TensorDescriptor input, Runnable changed) {
        return draft(ModelRevision.createNative(List.of(input), precisionFor(input.dataType())), List.of(), changed);
    }

    public ModelEditor replacementDraft(Runnable changed) {
        if (content instanceof StructuredModel)
            throw new IllegalStateException("The structured model has no editable tensor network to replace.");
        if (!(content instanceof Content graph) || graph.busy()) throw new IllegalStateException("No model is ready to replace.");
        var signature = graph.inputSignature();
        var paths = new LinkedHashSet<>(protectedSources);
        if (source != null) paths.add(source);
        if (path() != null) paths.add(path());
        return draft(ModelRevision.createNative(signature.inputs(), signature.names(), signature.precision()),
                List.copyOf(paths), changed);
    }

    private static ModelEditor draft(ModelRevision revision, List<Path> protectedSources, Runnable changed) {
        var artifact = revision.build(false).artifact();
        return new ModelEditor(null, new Loaded(artifact, ModelRevision.open(artifact), revision.definition(), "", null, null),
                changed, Map.of(), protectedSources);
    }

    private static PrecisionPolicy precisionFor(DataType type) {
        return switch (type) {
            case FLOAT64 -> PrecisionPolicy.FLOAT64;
            case FLOAT16 -> PrecisionPolicy.FLOAT16;
            case BFLOAT16 -> PrecisionPolicy.BFLOAT16;
            default -> PrecisionPolicy.FLOAT32;
        };
    }

    ModelEditor(Path source, Source loaded, Runnable changed) { this(source, loaded, changed, Map.of()); }

    public ModelEditor(Runnable changed) { this(null, null, changed); }

    public ModelEditor(Path source, Source loaded, Runnable changed, Map<Integer, ModelEditor.InputFeatures> inputSources) {
        this(source, loaded, changed, inputSources, List.of());
    }

    private ModelEditor(Path source, Source loaded, Runnable changed, Map<Integer, InputFeatures> inputSources,
                        List<Path> protectedSources) {
        this.source = source;
        this.protectedSources = protectedSources;
        this.changed = changed;
        extension = source != null && ModelFile.isOnnx(source) ? ONNX_EXTENSION : EXTENSION;
        content = switch (loaded) {
            case Loaded synaptik -> synaptik.artifact().program().source().isPresent()
                    ? new AuthoredModel(this, synaptik, inputSources) : new SynaptikModel(this, synaptik, inputSources);
            case OnnxSource onnx -> new OnnxModel(this, onnx);
            case StructuredSource structured -> new StructuredModel(this, structured);
            case null -> null;
        };
        root.add(toolbar(), BorderLayout.NORTH);
        if (content == null) {
            root.add(new JLabel("Choose a .synmodel or .onnx file.", JLabel.CENTER), BorderLayout.CENTER);
            catalogDrag = null;
            return;
        }
        root.add(statusBar(), BorderLayout.SOUTH);
        if (!(content instanceof Content graph)) {
            root.add(content.canvas(), BorderLayout.CENTER);
            catalogDrag = null;
            updateControls();
            return;
        }
        showContent(graph);
        var actions = new JPanel();
        actions.setLayout(new BoxLayout(actions, BoxLayout.Y_AXIS));
        add.setToolTipText(graph.catalogHint());
        actions.add(SwingControls.row(add));
        graph.catalogActions(toolbar, actions);
        catalog.add(actions, BorderLayout.SOUTH);

        catalog.describeDrag(block -> graph.canDrag(block) ? graph.catalogHint() : null);
        catalogDrag = new CatalogDrag<>(root, catalog.tree(), point -> {
            var block = catalog.blockAt(point);
            return graph.canDrag(block) ? block : null;
        }, ModelLayerCatalog::toString, block -> ModelLayerCatalog.styleFor(block.section()), graph::dropTarget);
        catalog.tree().addTreeSelectionListener(event -> updateControls());
        int shortcut = SystemInfo.isMacOS ? InputEvent.META_DOWN_MASK : InputEvent.CTRL_DOWN_MASK;
        key(KeyEvent.VK_Z, shortcut, "undoModel", () -> editHistory(false));
        key(KeyEvent.VK_Z, shortcut | InputEvent.SHIFT_DOWN_MASK, "redoModel", () -> editHistory(true));
        updateControls();
    }

    private void showContent(Content graph) {
        inspector.addTab("Parameters", new JScrollPane(parameters));
        inspector.addTab("Connections", new JScrollPane(connections));
        inspector.setMinimumSize(new Dimension(275, 120));
        var center = SwingControls.split(graph.canvas(), inspector, .70, 635);
        root.add(SwingControls.split(catalog, center, .0, 225), BorderLayout.CENTER);
    }

    private void addSelected(ModelLayerCatalog block) {
        if (content instanceof Content graph && graph.canAdd(block)) graph.addLayer(block);
    }

    ModelLayerCatalog catalogSelection() { return catalog.selected(); }

    private JPanel toolbar() {
        var tools = toolbar;
        chooseSource.setText(hasModel() ? "Change source…" : "Choose model…");
        chooseSource.setToolTipText("Open a Synaptik or ONNX model in this editor");
        chooseSource.setEnabled(false);
        tools.add(chooseSource);
        if (content == null) return tools;
        if (content instanceof Content graph) {
            tools.add(undo);
            tools.add(redo);
            var directions = new ButtonGroup();
            directions.add(horizontal);
            directions.add(vertical);
            horizontal.setToolTipText("Arrange left to right");
            vertical.setToolTipText("Arrange top to bottom");
            horizontal.addActionListener(event -> arrange(graph, Direction.RIGHT));
            vertical.addActionListener(event -> arrange(graph, Direction.DOWN));
            tools.add(horizontal);
            tools.add(vertical);
            layerDetails.setToolTipText("Show layer parameters and names on blocks");
            layerDetails.addItemListener(event -> graph.showLayerDetails(layerDetails.isSelected()));
            tools.add(layerDetails);
        }
        sourceName.putClientProperty("html.disable", true);
        WorkbenchTheme.heading(sourceName, 15f);
        tools.add(sourceName);
        return tools;
    }

    public void chooseSourceWith(Runnable action) {
        chooseSource.addActionListener(event -> action.run());
        chooseSource.setEnabled(true);
    }

    public void loadingSource(boolean loading) {
        chooseSource.setEnabled(!loading);
        chooseSource.setText(loading ? "Opening model…" : hasModel() ? "Change source…" : "Choose model…");
    }

    public void replaceNetworkWith(Runnable action) {
        if (!(content instanceof Content graph)) return;
        replaceNetwork.setToolTipText("Start a separate model with the same inputs and no existing layers or weights");
        replaceNetwork.addActionListener(event -> action.run());
        replaceNetwork.setEnabled(!graph.busy());
        toolbar.add(replaceNetwork, 1);
    }

    private void arrange(Content graph, Direction direction) {
        graph.arrange(direction);
        updateControls();
    }

    private JScrollPane statusBar() {
        status.setEditable(false);
        status.setLineWrap(true);
        status.setWrapStyleWord(true);
        status.setRows(2);
        status.setBorder(BorderFactory.createEmptyBorder(5, 10, 4, 10));
        status.getAccessibleContext().setAccessibleName("Model validation");
        WorkbenchTheme.style(status, theme -> { status.setForeground(theme.text); status.setBackground(theme.workspace); });
        return new JScrollPane(status, JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED, JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
    }

    private static JPanel panel() {
        var panel = new JPanel();
        panel.setLayout(new BoxLayout(panel, BoxLayout.Y_AXIS));
        panel.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        return panel;
    }

    private void key(int key, int modifiers, String id, Runnable action) {
        root.getInputMap(JComponent.WHEN_ANCESTOR_OF_FOCUSED_COMPONENT).put(KeyStroke.getKeyStroke(key, modifiers), id);
        root.getActionMap().put(id, new AbstractAction() {
            @Override public void actionPerformed(ActionEvent event) { action.run(); }
        });
    }

    private void editHistory(boolean forward) {
        if (!(content instanceof Content graph) || graph.busy()) return;
        if (forward && history.canRedo()) history.redo();
        if (!forward && history.canUndo()) history.undo();
        updateControls();
    }

    void updateControls() {
        if (content instanceof Content graph) {
            boolean ready = !graph.busy();
            undo.setEnabled(ready && history.canUndo());
            redo.setEnabled(ready && history.canRedo());
            add.setEnabled(graph.canAdd(catalog.selected()));
            replaceNetwork.setEnabled(ready);
            (graph.direction() == Direction.RIGHT ? horizontal : vertical).setSelected(true);
            graph.updateCatalogActions();
        }
        var current = path() == null ? source : path();
        sourceName.setText(current == null ? "Untitled model" : current.getFileName().toString());
    }

    void modelChanged() {
        updateControls();
        changed.run();
    }

    boolean placeLayer(NetworkCanvas canvas, ModelLayerCatalog layer, Point drop) {
        return content instanceof SynaptikModel model && model.placeLayer(canvas, layer, drop);
    }

    public boolean editable() { return content != null && content.editable(); }
    public boolean hasModel() { return content != null; }
    public boolean hasSource() { return source != null; }
    public Path source() { return source; }
    public String extension() { return path() == null ? extension : ModelFile.isOnnx(path()) ? ONNX_EXTENSION : EXTENSION; }
    public boolean canSaveOnnx() { return content instanceof OnnxModel; }

    @Override public JPanel view() { return root; }
    @Override public void installSaveAction(Action action) { toolbar.add(new JButton(action), 0); }
    @Override public Path path() { return content == null ? null : content.path(); }
    @Override public boolean needsSave() { return content != null && content.needsSave(); }
    @Override public void save(Path target) throws IOException {
        if (content == null) throw new IOException("Choose a model to save.");
        if (!protectedSources.isEmpty()) {
            var destination = ModelFile.documentPath(target);
            for (var original : protectedSources) {
                if (ArtifactPaths.sameTarget(original, destination))
                    throw new IOException("Save the new network to a different file to keep the original model: " + original);
            }
        }
        content.save(target);
    }
    @Override public void close() {
        if (catalogDrag != null) catalogDrag.cancel();
        if (content != null) content.close();
    }
}
