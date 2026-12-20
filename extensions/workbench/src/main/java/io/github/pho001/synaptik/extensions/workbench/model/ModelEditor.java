package io.github.pho001.synaptik.extensions.workbench.model;

import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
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
import java.awt.event.ActionEvent;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.io.IOException;
import java.nio.file.Path;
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

    public sealed interface Source permits Loaded, StructuredSource {
        ModelFile file();
        default ModelArtifact artifact() { return file().model(); }
        default ModelFile.Origin origin() { return file().origin(); }
    }

    record Loaded(ModelFile file, ModelRevision revision) implements Source {
        ModelStructure definition() { return revision.definition(); }
        RunCheckpoint checkpoint() { return file.checkpoint(); }
    }

    record StructuredSource(ModelFile file) implements Source {}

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
        ModelArtifact exportSnapshot() throws IOException;
        JComponent canvas();
        Path path();
        boolean needsSave();
        void save(Path path) throws IOException;
    }

    interface GraphContent extends DocumentContent {
        Direction direction();
        void arrange(Direction direction);
        void showLayerDetails(boolean show);
        InputSignature inputSignature();
    }

    private final Path source;
    private final boolean repairedBatch;
    private final Runnable changed;
    private final JPanel root = new JPanel(new BorderLayout());
    private final JPanel toolbar = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 4));
    private final JLabel sourceName = new JLabel();
    private final JButton chooseSource = new JButton();
    private final JButton replaceNetwork = new JButton("Replace network…");
    final JTabbedPane inspector = new JTabbedPane();
    private final ValueInspector values = new ValueInspector();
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
        return name.endsWith(EXTENSION) || ModelFile.isOnnx(source);
    }

    public static Source readSource(Path source, boolean repairOnnxBatch) throws IOException {
        var file = ModelFile.read(source, repairOnnxBatch);
        var artifact = file.model();
        if (artifact.program().structuredInference().isPresent()) return new StructuredSource(file);
        return new Loaded(file, ModelRevision.open(artifact));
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
        return draft(ModelRevision.createNative(List.of(input), precisionFor(input.dataType())), changed);
    }

    public ModelEditor replacementDraft(Runnable changed) {
        if (content instanceof StructuredModel)
            throw new IllegalStateException("The structured model has no editable tensor network to replace.");
        if (!(content instanceof GraphContent graph)) throw new IllegalStateException("No model is ready to replace.");
        var signature = graph.inputSignature();
        return draft(ModelRevision.createNative(signature.inputs(), signature.names(), signature.precision()), changed);
    }

    private static ModelEditor draft(ModelRevision revision, Runnable changed) {
        var artifact = revision.build(false).artifact();
        return new ModelEditor(null, new Loaded(new ModelFile(artifact, null, null), ModelRevision.open(artifact)),
                changed, Map.of());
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
        this.source = source;
        repairedBatch = loaded != null && loaded.file().repaired();
        this.changed = changed;
        content = switch (loaded) {
            case Loaded synaptik -> synaptik.artifact().program().source().isPresent()
                    ? new AuthoredModel(this, synaptik, inputSources) : new CapturedModel(this, synaptik, inputSources);
            case StructuredSource structured -> new StructuredModel(this, structured);
            case null -> null;
        };
        var header = new JPanel(new BorderLayout());
        header.add(toolbar(), BorderLayout.NORTH);
        root.add(header, BorderLayout.NORTH);
        if (content == null) {
            root.add(new JLabel("Choose a .synmodel or .onnx file.", JLabel.CENTER), BorderLayout.CENTER);
            catalogDrag = null;
            return;
        }
        root.add(statusBar(), BorderLayout.SOUTH);
        if (!loaded.file().batchShapeConflicts().isEmpty()) {
            var conflicts = loaded.file().batchShapeConflicts();
            var title = loaded.file().repaired() ? "Repaired ONNX batch annotations" : "Fixed ONNX batch annotations";
            var report = new JButton(title + " (" + conflicts.size() + ")");
            report.addActionListener(event -> {
                var text = new javax.swing.JTextArea(12, 50);
                text.setEditable(false);
                for (var c : conflicts) text.append(c.value() + " · axis " + c.axis() + " · declared "
                        + c.declared() + " · inferred " + c.symbol() + "\n");
                text.setCaretPosition(0);
                JOptionPane.showMessageDialog(root, new JScrollPane(text), title, JOptionPane.INFORMATION_MESSAGE);
            });
            var row = new JPanel(new FlowLayout(FlowLayout.LEADING, 4, 0));
            row.add(report);
            header.add(row, BorderLayout.SOUTH);
        }
        values.show(loaded.artifact(), content instanceof AuthoredModel authored ? authored : null);
        if (content instanceof GraphContent graph) showContent(graph);
        else root.add(SwingControls.split(content.canvas(), values.view, .70, 635), BorderLayout.CENTER);
        if (!(content instanceof AuthoredModel graph)) {
            catalogDrag = null;
            updateControls();
            return;
        }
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

    private void showContent(GraphContent graph) {
        inspector.addTab("Parameters", new JScrollPane(parameters));
        inspector.addTab("Connections", new JScrollPane(connections));
        inspector.addTab("Values", values.view);
        inspector.setMinimumSize(new Dimension(275, 120));
        var center = SwingControls.split(graph.canvas(), inspector, .70, 635);
        root.add(graph instanceof AuthoredModel ? SwingControls.split(catalog, center, .0, 225) : center, BorderLayout.CENTER);
    }

    private void addSelected(ModelLayerCatalog block) {
        if (content instanceof AuthoredModel graph && graph.canAdd(block)) graph.addLayer(block);
    }

    ModelLayerCatalog catalogSelection() { return catalog.selected(); }

    private JPanel toolbar() {
        var tools = toolbar;
        chooseSource.setText(hasModel() ? "Change source…" : "Choose model…");
        chooseSource.setToolTipText("Open a Synaptik or ONNX model in this editor");
        chooseSource.setEnabled(false);
        tools.add(chooseSource);
        if (content == null) return tools;
        if (content instanceof GraphContent graph) {
            if (graph instanceof AuthoredModel) {
                tools.add(undo);
                tools.add(redo);
            }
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
        if (!(content instanceof GraphContent)) return;
        replaceNetwork.setToolTipText("Start a separate model with the same inputs and no existing layers or weights");
        replaceNetwork.addActionListener(event -> action.run());
        toolbar.add(replaceNetwork, 1);
    }

    private void arrange(GraphContent graph, Direction direction) {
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
        if (!(content instanceof AuthoredModel)) return;
        if (forward && history.canRedo()) history.redo();
        if (!forward && history.canUndo()) history.undo();
        updateControls();
    }

    void updateControls() {
        if (content instanceof GraphContent graph) {
            (graph.direction() == Direction.RIGHT ? horizontal : vertical).setSelected(true);
            if (graph instanceof AuthoredModel editing) {
                undo.setEnabled(history.canUndo());
                redo.setEnabled(history.canRedo());
                add.setEnabled(editing.canAdd(catalog.selected()));
                editing.updateCatalogActions();
            }
        }
        var current = path() == null ? source : path();
        sourceName.setText(current == null ? "Untitled model" : current.getFileName().toString());
    }

    void modelChanged() {
        if (content instanceof AuthoredModel graph) values.show(graph.artifact(), graph);
        updateControls();
        changed.run();
    }

    public boolean editable() { return content instanceof AuthoredModel; }
    public boolean hasModel() { return content != null; }
    public Path source() { return source; }
    public boolean repairsOnnxBatch() { return repairedBatch && path() == null; }

    @Override public JPanel view() { return root; }
    @Override public void installSaveAction(Action action) { toolbar.add(new JButton(action), 0); }
    @Override public Path path() { return content == null ? null : content.path(); }
    @Override public boolean needsSave() { return content != null && content.needsSave(); }
    /** Capture the current validated model on the event thread before exporting in the background. */
    public ModelArtifact exportSnapshot() throws IOException {
        if (content == null) throw new IOException("Choose a model to export.");
        return content.exportSnapshot();
    }

    /** Resolve directory aliases once so the writer and the workflow cache address the same file. */
    public static Path exportTarget(Path file) throws IOException {
        var path = file.toAbsolutePath().normalize();
        if (!ModelFile.isOnnx(path)) path = path.resolveSibling(path.getFileName() + ".onnx");
        return ModelFile.documentPath(path);
    }

    public static Onnx.ExportResult exportOnnx(Path path, ModelArtifact snapshot, Onnx.ExportOptions options,
                                                boolean replace) throws IOException {
        return replace ? Onnx.write(path, snapshot, Onnx.WeightStorage.AUTO, options)
                : Onnx.writeNew(path, snapshot, Onnx.WeightStorage.AUTO, options);
    }

    @Override public void save(Path target) throws IOException {
        if (content == null) throw new IOException("Choose a model to save.");
        if (!target.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(EXTENSION))
            throw new IOException("Choose a .synmodel destination for a native model.");
        content.save(target);
    }
    @Override public void close() {
        if (catalogDrag != null) catalogDrag.cancel();
    }
}
