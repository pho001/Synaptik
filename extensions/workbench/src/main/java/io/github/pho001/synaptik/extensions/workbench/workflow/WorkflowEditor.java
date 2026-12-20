package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.WorkbenchDocument;
import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FrequencyInput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.WavInput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.ui.Figures;
import io.github.pho001.synaptik.extensions.workbench.ui.WavPicker;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.GridLayout;
import java.awt.Rectangle;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.ParseException;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.BoxLayout;
import javax.swing.ButtonGroup;
import javax.swing.DefaultListModel;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JSpinner;
import javax.swing.JTabbedPane;
import javax.swing.JTextField;
import javax.swing.JToggleButton;
import javax.swing.JTree;
import javax.swing.KeyStroke;
import javax.swing.Scrollable;
import javax.swing.SpinnerNumberModel;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.tree.DefaultMutableTreeNode;
import javax.swing.tree.DefaultTreeModel;
import javax.swing.undo.AbstractUndoableEdit;
import javax.swing.undo.UndoManager;

import static io.github.pho001.synaptik.extensions.workbench.ui.SwingControls.button;
import static io.github.pho001.synaptik.extensions.workbench.ui.SwingControls.row;
import static io.github.pho001.synaptik.extensions.workbench.ui.SwingControls.split;

/** A Workbench document for connecting typed signal blocks. All GUI state lives on the EDT. */
public final class WorkflowEditor implements WorkbenchDocument {
    private final Workflow workflow;
    private final ExecutorService worker;
    private final Runnable changed;
    private final BiConsumer<WorkflowEditor, Workflow.Block> openReference;
    private final CardLayout pages = new CardLayout();
    private final JPanel page = new JPanel(pages);
    private final JPanel root = new JPanel(new BorderLayout());
    private final JPanel parameters = new InspectorPanel();
    private final JPanel spectrum = new InspectorPanel();
    private final JScrollPane spectrumTab = new JScrollPane(spectrum);
    private final JPanel output = new InspectorPanel();
    private final JTabbedPane inspector = new JTabbedPane();
    private final JLabel selection = new JLabel("Select a block");
    final JLabel status = new JLabel("Ready");
    private final WorkflowCanvas canvas;
    private final JTextField search = new JTextField();
    private CatalogDrag<WorkflowCatalog.Preset> catalogDrag;
    private final JTree catalog = new JTree();
    private final DefaultListModel<LogEntry> messages = new DefaultListModel<>();
    private final JToggleButton logToggle = new JToggleButton("Run log");
    private final JToggleButton horizontal = new JToggleButton("Arrange →");
    private final JToggleButton vertical = new JToggleButton("Arrange ↓");
    final JToggleButton portLabels = new JToggleButton("Port labels", true);
    private final JPanel toolbar = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 4));
    private final JButton run = button("Run workflow", this::run);
    private final JButton stopTraining = button("Stop after epoch", this::requestTrainingStop);
    private final AtomicReference<String> trainingToStop = new AtomicReference<>();
    final Map<String, WorkflowRun.Node> cached = new LinkedHashMap<>();
    private final Map<String, WorkflowRun.TrainResult> lastTraining = new LinkedHashMap<>();
    private record PreviewKey(Path path, boolean repair) {}
    private final Map<PreviewKey, CompletableFuture<ModelPreview>> modelPreviews = new LinkedHashMap<>();
    private final Set<Path> pendingSourceSaves = new HashSet<>();
    private final UndoManager history = new UndoManager();
    private final Timer activity = new Timer(100, event -> refreshActivity());
    private final JLabel liveEpochs = new JLabel();
    String activeBlock;
    private WorkflowLearning.LiveLoss liveLoss;
    private Figures.LiveLines liveChart;
    private long plottedEpoch;
    String selected;
    private Path path;
    private Workflow.Snapshot saved;
    private boolean running;
    private boolean showCompilerSettings;
    private volatile boolean closed;
    private java.util.concurrent.Future<?> pendingWork;
    private volatile Runnable activeTrainingStop;
    private WorkbenchDocument inlineDocument;
    private boolean runAfterInline;
    private WorkflowEditor caller;
    private Workflow.Block openedBlock;
    private final JLabel breadcrumbTitle = new JLabel();
    private String inlineTitle;
    private JPanel inlinePage;

    WorkflowEditor(Workflow workflow, Path path, ExecutorService worker, Runnable changed) {
        this(workflow, path, worker, changed, null);
    }

    public WorkflowEditor(Workflow workflow, Path path, ExecutorService worker, Runnable changed,
                   BiConsumer<WorkflowEditor, Workflow.Block> openReference) {
        this.workflow = workflow;
        canvas = new WorkflowCanvas(this, workflow);
        this.path = path;
        this.worker = worker;
        this.changed = changed;
        this.openReference = openReference;
        saved = workflow.snapshot().absoluteFiles(base());
        page.getInputMap(JComponent.WHEN_ANCESTOR_OF_FOCUSED_COMPONENT)
                .put(KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0), "cancelConnection");
        page.getActionMap().put("cancelConnection", new AbstractAction() {
            @Override public void actionPerformed(ActionEvent event) {
                if (inlineDocument != null) return;
                if (canvas.cancelBendDrag()) return;
                canvas.cancelWire();
                if (canvas.selectedWire != null) select(null);
            }
        });
        root.add(toolbar(), BorderLayout.NORTH);
        root.add(logPanel(), BorderLayout.SOUTH);
        inspector.addTab("Parameters", new JScrollPane(parameters));
        inspector.addTab("Output", new JScrollPane(output));
        inspector.setMinimumSize(new Dimension(200, 140));
        var diagram = new JScrollPane(canvas);
        diagram.getVerticalScrollBar().setUnitIncrement(24);
        diagram.getHorizontalScrollBar().setUnitIncrement(24);
        var middle = split(diagram, inspector, .70, 650);
        var columns = split(palette(), middle, .0, 205);
        root.add(columns, BorderLayout.CENTER);
        page.add(root, "workflow");
        canvas.rebuild();
        run.setEnabled(canRun());
        if (hasWorkflowInputs()) status.setText("Run from the calling workflow");
        showInspector();
    }

    private JPanel toolbar() {
        var tools = toolbar;
        WorkbenchTheme.heading(selection, 15f);
        tools.add(run);
        stopTraining.setToolTipText("Finish the current epoch and keep its training state in this tab");
        stopTraining.setVisible(false);
        tools.add(stopTraining);
        var directions = new ButtonGroup();
        directions.add(horizontal);
        directions.add(vertical);
        directions.setSelected((workflow.vertical() ? vertical : horizontal).getModel(), true);
        horizontal.setToolTipText("Arrange left to right");
        vertical.setToolTipText("Arrange top to bottom");
        horizontal.addActionListener(event -> arrange(false));
        vertical.addActionListener(event -> arrange(true));
        tools.add(horizontal);
        tools.add(vertical);
        portLabels.setToolTipText("Show names next to inputs and outputs on the canvas");
        portLabels.addActionListener(event -> canvas.repaint());
        tools.add(portLabels);
        var deleteBlock = button("Delete block", this::delete);
        deleteBlock.setToolTipText("Delete the selected block (Delete or Backspace on the canvas)");
        tools.add(deleteBlock);
        tools.add(selection);
        tools.add(status);
        return tools;
    }

    private JPanel palette() {
        var panel = new JPanel(new BorderLayout(4, 6));
        panel.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        panel.setMinimumSize(new Dimension(125, 140));
        var title = new JLabel("Blocks");
        WorkbenchTheme.heading(title, 14f);
        var header = new JPanel(new BorderLayout(4, 6));
        header.add(title, BorderLayout.NORTH);
        search.putClientProperty("JTextField.placeholderText", "Find a block");
        search.getAccessibleContext().setAccessibleName("Find a workflow block");
        search.getDocument().addDocumentListener(new DocumentListener() {
            @Override public void insertUpdate(DocumentEvent event) { refreshCatalog(); }
            @Override public void removeUpdate(DocumentEvent event) { refreshCatalog(); }
            @Override public void changedUpdate(DocumentEvent event) { refreshCatalog(); }
        });
        header.add(search, BorderLayout.CENTER);
        panel.add(header, BorderLayout.NORTH);
        catalog.setRootVisible(false);
        catalog.getAccessibleContext().setAccessibleName("Block categories");
        catalog.addMouseListener(new MouseAdapter() {
            @Override public void mouseClicked(MouseEvent event) {
                if (event.getClickCount() == 2 && SwingUtilities.isLeftMouseButton(event)) addSelected();
            }
        });
        catalogDrag = new CatalogDrag<>(root, catalog, point -> {
            int row = catalog.getClosestRowForLocation(point.x, point.y);
            var bounds = catalog.getRowBounds(row);
            return ready() && bounds != null && point.y >= bounds.y && point.y < bounds.y + bounds.height
                    ? catalogPreset(catalog.getPathForRow(row).getLastPathComponent()) : null;
        }, WorkflowCatalog.Preset::label, ignored -> null, (preset, event) -> {
            if (!ready() || CatalogDrag.canvasAt(root, event, WorkflowCanvas.class) != canvas) return null;
            var point = CatalogDrag.point(canvas, event);
            return new CatalogDrag.Target(false, () -> {}, () -> {},
                    () -> add(preset, Math.clamp(point.x, 0, WireRoutes.MAX_ROUTE_COORDINATE),
                            Math.clamp(point.y, 0, WireRoutes.MAX_ROUTE_COORDINATE)));
        });
        refreshCatalog();
        panel.add(new JScrollPane(catalog), BorderLayout.CENTER);
        panel.add(button("Add block", this::addSelected), BorderLayout.SOUTH);
        return panel;
    }

    private void refreshCatalog() {
        var categories = new LinkedHashMap<String, DefaultMutableTreeNode>();
        var tree = new DefaultMutableTreeNode();
        var terms = List.of(search.getText().strip().toLowerCase(Locale.ROOT).split("\\s+"));
        for (var kind : WorkflowCatalog.values()) {
            if (kind.category == null) continue;
            for (var preset : kind.presets()) {
                var keywords = (preset.label() + " " + kind.label + " " + kind.category).toLowerCase(Locale.ROOT);
                if (!terms.stream().allMatch(keywords::contains)) continue;
                var category = tree;
                String path = "";
                for (var name : kind.category.split("/")) {
                    path += "/" + name;
                    var parent = category;
                    category = categories.computeIfAbsent(path, key -> {
                        var item = new DefaultMutableTreeNode(name);
                        parent.add(item);
                        return item;
                    });
                }
                category.add(new DefaultMutableTreeNode(preset));
            }
        }
        catalog.setModel(new DefaultTreeModel(tree));
        for (int i = 0; i < catalog.getRowCount(); i++) catalog.expandRow(i);
    }

    private WorkflowCatalog.Preset catalogSelection() { return catalogPreset(catalog.getLastSelectedPathComponent()); }

    private static WorkflowCatalog.Preset catalogPreset(Object item) {
        return item instanceof DefaultMutableTreeNode node
                && node.getUserObject() instanceof WorkflowCatalog.Preset preset ? preset : null;
    }

    private void addSelected() {
        var preset = catalogSelection();
        if (preset == null) return;
        int offset = 26 * (workflow.snapshot().blocks().size() % 10);
        var visible = canvas.getVisibleRect();
        add(preset, Math.max(WorkflowCanvas.MARGIN, visible.x + WorkflowCanvas.MARGIN + offset), Math.max(WorkflowCanvas.MARGIN, visible.y + WorkflowCanvas.MARGIN + offset));
    }

    private void add(WorkflowCatalog.Preset preset, int x, int y) {
        if (!canEdit()) return;
        var before = editState();
        try {
            var block = workflow.add(preset.kind(), x, y, preset.parameters());
            selected = block.id();
            editGraph();
            remember(before, "Add block");
        } catch (IllegalArgumentException error) {
            notice(null, error.getMessage());
        }
    }

    private JPanel logPanel() {
        var panel = new JPanel(new BorderLayout());
        var log = new JList<>(messages);
        log.getAccessibleContext().setAccessibleName("Workflow run log");
        log.addListSelectionListener(event -> {
            var item = log.getSelectedValue();
            if (!event.getValueIsAdjusting() && item != null && item.block() != null) {
                select(item.block());
                canvas.revealTile(item.block());
            }
        });
        var scroll = new JScrollPane(log);
        scroll.setPreferredSize(new Dimension(300, 120));
        scroll.setVisible(false);
        logToggle.addActionListener(event -> {
            scroll.setVisible(logToggle.isSelected());
            root.revalidate();
        });
        var bar = new JPanel(new BorderLayout());
        bar.add(logToggle, BorderLayout.WEST);
        var portTypes = new JLabel("● Sampled signal    ◆ Mono    ■ Typed value    ");
        WorkbenchTheme.style(portTypes, theme -> portTypes.setForeground(theme.muted));
        bar.add(portTypes, BorderLayout.EAST);
        panel.add(bar, BorderLayout.NORTH);
        panel.add(scroll, BorderLayout.CENTER);
        return panel;
    }

    private void notice(String block, String message) {
        messages.addElement(new LogEntry(block, message));
        if (!logToggle.isSelected()) logToggle.doClick(0);
        status.setText(message);
    }

    void select(String id) {
        if (canvas.selectedWire != null) {
            canvas.selectedWire = null;
            status.setText("Ready");
        }
        if (id != null && id.equals(activeBlock) && !id.equals(selected) && workflow.block(id).kind() == WorkflowCatalog.TRAIN)
            inspector.setSelectedIndex(inspector.indexOfTab("Output"));
        selected = id;
        canvas.selectTile();
        showInspector();
    }

    void delete() {
        if (!canEdit() || selected == null) return;
        var before = editState();
        invalidate(selected);
        workflow.remove(selected);
        if (canvas.source != null && selected.equals(canvas.source.block())) canvas.cancelWire();
        selected = null;
        status.setText("Block deleted");
        editConnections();
        remember(before, "Delete block");
    }

    private void editGraph() {
        layoutChanged(WorkflowLayout.compute(workflow.snapshot()));
    }

    private void editConnections() {
        if (canvas.routed) arrangeBlocks(workflow.vertical());
        else editGraph();
    }

    private void layoutChanged(WorkflowLayout.Layout layout) {
        (workflow.vertical() ? vertical : horizontal).setSelected(true);
        canvas.rebuild(layout);
        run.setEnabled(canRun());
        showInspector();
    }

    private void invalidate(String id) { invalidate(id, false); }

    private void invalidate(String id, boolean keepTraining) {
        for (String affected : workflow.affected(id)) {
            cached.remove(affected);
            if (!keepTraining || !affected.equals(id)) lastTraining.remove(affected);
        }
        canvas.repaint();
    }

    private boolean keepsTraining(Workflow.Block before, Workflow.Block after) {
        var last = lastTraining.get(after.id());
        if (last == null || before == null || before.kind() != after.kind() || !before.file().equals(after.file())) return false;
        return before.parameters().entrySet().stream().allMatch(option -> option.getKey().equals(last.targetParameter())
                || WorkflowCompiler.isSetting(option.getKey()) || option.getValue().equals(after.parameters().get(option.getKey())));
    }

    void disconnect(Workflow.Wire wire) {
        if (!canEdit() || !wire.equals(workflow.incoming(wire.to(), wire.input()))) return;
        var before = editState();
        canvas.selectedWire = null;
        workflow.disconnect(wire.to(), wire.input());
        invalidate(wire.to());
        status.setText("Disconnected");
        editConnections();
        remember(before, "Delete connection");
    }

    private void update(Workflow.Block block) {
        if (!canEdit()) return;
        var before = editState();
        var current = workflow.block(block.id());
        boolean fileChanged = !block.file().equals(current.file());
        workflow.update(block);
        invalidate(block.id(), keepsTraining(current, block));
        if (block.kind() == WorkflowCatalog.WORKFLOW_INPUT) canvas.refreshAudioActions();
        else canvas.refreshSummaries(workflow.affected(block.id()));
        remember(before, "Edit block");
        if (fileChanged) modelPreviews.clear();
        // Save and Change Source can both rebind the same block before the user returns.
        if (inlineDocument instanceof ModelEditor) runAfterInline = true;
        else evaluateAfterEdit();
    }

    private void evaluateAfterEdit() {
        if (hasWorkflowInputs()) {
            status.setText("Run from the calling workflow");
            showInspector();
        } else if (workflow.snapshot().blocks().stream()
                .anyMatch(candidate -> candidate.kind() == WorkflowCatalog.TRAIN
                        && (!cached.containsKey(candidate.id()) || cached.get(candidate.id()).trainingStopped()))) {
            status.setText("Ready · Run workflow to train");
            showInspector();
        } else runCached();
    }

    void attach(String to, int port) {
        if (!canEdit()) return;
        select(to);
        if (canvas.source == null) {
            status.setText("Select an output port first.");
            return;
        }
        try {
            var before = editState();
            workflow.connect(canvas.source.block(), canvas.source.port(), to, port);
            canvas.cancelWire();
            invalidate(to);
            status.setText("Connected");
            editConnections();
            remember(before, "Connect blocks");
        } catch (IllegalArgumentException error) {
            notice(to, error.getMessage());
        }
    }

    void showInspector() {
        parameters.removeAll();
        spectrum.removeAll();
        var block = workflow.block(selected);
        boolean hasSpectrum = block != null && block.kind().ui == WorkflowCatalog.Ui.NOTCH;
        if (hasSpectrum && inspector.indexOfComponent(spectrumTab) < 0)
            inspector.insertTab("Spectrum", null, spectrumTab, null, 1);
        else if (!hasSpectrum) inspector.remove(spectrumTab);
        selection.setText(block != null ? block.kind().label
                : canvas.selectedWire != null ? "Connection" : "Select a block");
        if (block != null) {
            var result = cached.get(block.id());
            if (block.kind() == WorkflowCatalog.CAST)
                parameters.add(row(new JLabel("Input data type"), new JLabel(dataTypes().inputName(block.id(), 0))));
            if (block.kind().ui == WorkflowCatalog.Ui.WAV_INPUT) {
                var path = block.file().isBlank() ? null : base().resolve(block.file());
                var choice = new AtomicReference<>(path);
                parameters.add(new WavPicker(new WavInput(choice), this::ready,
                        channels -> useWav(block.id(), choice.get(), channels), true));
                parameters.add(row(button("Record WAV…", () -> recordWav(block.id()))));
            }
            if (block.kind().ui == WorkflowCatalog.Ui.FILE_INPUT
                    && (block.kind() != WorkflowCatalog.GENERATE_TEXT || workflow.incoming(block.id(), 1) == null)) {
                var name = new JLabel(block.file().isBlank() ? "" : Path.of(block.file()).getFileName().toString());
                name.putClientProperty("html.disable", true);
                name.setToolTipText(block.file());
                var action = switch (block.kind()) {
                    case LOAD_MODEL -> "Choose model file…";
                    case BATCH_FILE -> "Choose batch file…";
                    case AUDIO_DATASET -> "Choose class folders…";
                    case SUBWORKFLOW -> "Choose workflow…";
                    case TEXT_CORPUS -> "Choose corpus…";
                    case GENERATE_TEXT -> "Choose vocabulary…";
                    default -> "Choose input…";
                };
                parameters.add(row(button(action, () -> {
                    if (block.kind() == WorkflowCatalog.LOAD_MODEL && block.file().isBlank() && openReference != null)
                        openReferencedDocument(block.id());
                    else chooseInput(block);
                }), name));
                if (isReference(block.kind()) && openReference != null && !block.file().isBlank()) {
                    var label = block.kind() == WorkflowCatalog.SUBWORKFLOW ? "Open subworkflow" : "Open architecture…";
                    parameters.add(row(button(label, () -> openReferencedDocument(block.id()))));
                }
            }
            if (block.kind() == WorkflowCatalog.MODEL_BUILDER)
                parameters.add(row(button("Edit layers…", () -> editLayers(block))));
            if (block.kind() == WorkflowCatalog.TRAIN) {
                showTrainingForm(block);
            } else if (block.kind() == WorkflowCatalog.LOAD_MODEL) {
                showOnnxImport(block, result);
            } else if (!block.kind().parameters.isEmpty()) {
                var controls = showParameterForm(block, block.kind().parameters);
                if (hasSpectrum) {
                    var frequency = (JSpinner) controls.get("frequency");
                    showFilterSpectrum(block, result, (SpinnerNumberModel) frequency.getModel());
                }
            }
            for (int port = 0; port < block.kind().inputs.size(); port++) {
                var wire = workflow.incoming(block.id(), port);
                if (wire == null) continue;
                if (block.kind() == WorkflowCatalog.TRAIN && !block.file().isBlank() && port == 0) continue;
                var from = workflow.block(wire.from());
                parameters.add(row(new JLabel(block.inputName(port) + " ← " + from.outputLabel(wire.output())),
                        button("Disconnect", () -> disconnect(wire))));
                var error = wireError(wire);
                if (error != null) parameters.add(row(wireErrorLabel(error)));
            }
        } else if (canvas.selectedWire != null) {
            var error = wireError(canvas.selectedWire);
            if (error != null) parameters.add(row(wireErrorLabel(error)));
        }
        parameters.revalidate();
        parameters.repaint();
        spectrum.revalidate();
        spectrum.repaint();
        showOutput(block);
    }

    String wireError(Workflow.Wire wire) {
        var target = cached.get(wire.to());
        return target != null && target.failedInput() == wire.input() ? target.error() : null;
    }

    private static JLabel wireErrorLabel(String error) {
        var label = new JLabel(error);
        label.putClientProperty("html.disable", true);
        WorkbenchTheme.style(label, theme -> label.setForeground(theme.error));
        return label;
    }

    private void showOutput(Workflow.Block block) {
        output.removeAll();
        if (block != null) {
            if (block.id().equals(activeBlock)) {
                if (liveLoss == null) output.add(new JLabel("Running…"));
                else {
                    refreshActivity();
                    output.add(row(liveEpochs));
                    appendFigure(liveChart.view());
                }
            } else {
                var result = cached.get(block.id());
                if (result == null && lastTraining.containsKey(block.id())) result = lastTraining.get(block.id()).node();
                if (result != null) {
                    if (result.trainingStopped()) {
                        var checkpoint = WorkflowModels.checkpoint(result.output("checkpoint"));
                        var resume = button("Continue training", this::run);
                        resume.setEnabled(canRun());
                        output.add(row(new JLabel("Stopped after epoch " + WorkflowLearning.completedEpochs(checkpoint)), resume));
                    }
                    showResult(block, result);
                } else output.add(new JLabel("Run the workflow to see the output."));
            }
        }
        output.revalidate();
        output.repaint();
    }

    private record ModelPreview(Figure.ValuesTable settings, Long completedEpochs,
                                Figure.ValuesTable onnxBatchReport, String error) {}

    private void showTrainingForm(Workflow.Block block) {
        boolean direct = !block.file().isBlank();
        var last = lastTraining.get(block.id());
        var binding = block.parameters().get(WorkflowModels.BOUND_INPUT);
        if (!binding.isBlank()) {
            var label = new JLabel("Bound input dimensions · " + binding);
            label.putClientProperty("html.disable", true);
            parameters.add(row(label));
        }
        if (last != null) {
            var progress = new JLabel("Completed epochs in this session · " + WorkflowLearning.completedEpochs(last.checkpoint()));
            WorkbenchTheme.heading(progress, 13f);
            parameters.add(row(progress));
            showParameterForm(block, block.kind().parameters.stream()
                    .filter(field -> field.id().equals(last.targetParameter()) || WorkflowCompiler.isSetting(field.id())).toList());
            parameters.add(row(button(binding.isBlank() ? "Reset training state…" : "Reset training and input binding…",
                    () -> resetTraining(block.id()))));
            showParameterTable(WorkflowLearning.savedSettings(new WorkflowValue.Checkpoint(last.checkpoint())));
            return;
        }

        var wire = workflow.incoming(block.id(), 0);
        if (!direct && wire == null) {
            parameters.add(row(new JLabel("Connect a Model or Model Builder.")));
            return;
        }

        var source = direct ? block : workflow.block(wire.from());
        var result = direct ? null : cached.get(source.id());
        var value = result == null ? null : result.output(wire.output());
        var type = direct ? Workflow.Type.CHECKPOINT : workflow.outputType(source.id(), wire.output());
        var run = WorkflowModels.checkpoint(value);
        boolean checkpoint = run != null || type == Workflow.Type.CHECKPOINT;
        boolean loadedModel = value instanceof WorkflowValue.Model;
        boolean saved = type == Workflow.Type.MODEL && source.kind() == WorkflowCatalog.TRAIN;
        var settings = WorkflowLearning.savedSettings(value);
        Long completed = run == null ? null : WorkflowLearning.completedEpochs(run);
        boolean fileSource = direct || source.kind() == WorkflowCatalog.LOAD_MODEL;
        if (value == null && fileSource) {
            if (source.file().isBlank()) {
                parameters.add(row(new JLabel("Choose a file in the connected source.")));
                return;
            }
            var path = base().resolve(source.file()).normalize();
            var preview = previewModel(path, source.repairsOnnxBatch()).getNow(null);
            if (preview == null) {
                parameters.add(row(new JLabel("Reading training settings…")));
                return;
            } else if (preview.error() != null) {
                var error = new JLabel("Training settings unavailable");
                error.getAccessibleContext().setAccessibleDescription(preview.error());
                error.setToolTipText("Could not read the selected source file.");
                parameters.add(row(error));
                return;
            } else {
                settings = preview.settings();
                completed = preview.completedEpochs();
                checkpoint |= completed != null;
                loadedModel = true;
            }
        }
        saved |= settings != null;
        boolean hideResume = loadedModel && !checkpoint;
        var selectedMode = block.parameters().get(WorkflowLearning.RUN_MODE);
        if (selectedMode.equals(WorkflowLearning.RESUME_RUN) && !checkpoint) {
            parameters.add(row(new JLabel("Resume requires a model saved with run continuation.")));
            showParameterForm(block, block.kind().parameters.stream()
                    .filter(field -> field.id().equals(WorkflowLearning.RUN_MODE)).toList(), hideResume);
            return;
        }
        boolean resuming = checkpoint && (direct || !selectedMode.equals(WorkflowLearning.NEW_RUN));
        var mode = resuming ? "Resume saved run" : saved ? "New run from saved model" : "Configure training";
        var heading = new JLabel(mode);
        WorkbenchTheme.heading(heading, 14f);
        parameters.add(row(heading));
        if (resuming && completed != null) {
            var progress = new JLabel("Completed epochs in saved run · " + completed);
            WorkbenchTheme.heading(progress, 13f);
            parameters.add(row(progress));
        }

        boolean frozen = saved;
        var trainingData = workflow.incoming(block.id(), 1);
        boolean character = trainingData != null
                && workflow.outputType(trainingData.from(), trainingData.output()) == Workflow.Type.CHARACTER_BATCHES;
        if (character && !frozen && !resuming) parameters.add(row(new JLabel("Objective · Masked cross entropy")));
        var fields = block.kind().parameters.stream()
                .filter(p -> !p.id().equals(WorkflowModels.BOUND_INPUT))
                .filter(p -> p.id().equals(WorkflowLearning.RUN_MODE) ? !direct
                        : WorkflowCompiler.isSetting(p.id()) || (resuming ? p.id().equals("epoch")
                        : !p.id().equals("epoch") && (!frozen || p.id().equals("epochs") || p.id().equals("lastBatch"))))
                .filter(p -> !character || (!p.id().equals("loss") && !p.id().equals("lastBatch")))
                .toList();
        showParameterForm(block, fields, hideResume);
        if (!binding.isBlank()) parameters.add(row(button("Reset input binding…", () -> resetTraining(block.id()))));
        showParameterTable(settings);
    }

    private void showParameterTable(Figure.ValuesTable settings) {
        if (settings == null) return;
        var view = Figures.render(settings, this::ready, () -> {});
        view.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        parameters.add(view);
    }

    private void resetTraining(String id) {
        var block = workflow.block(id);
        boolean hasBinding = !block.parameters().get(WorkflowModels.BOUND_INPUT).isBlank();
        if (!canEdit() || !hasBinding && !lastTraining.containsKey(id)) return;
        var confirmation = hasBinding ? "Reset training and bind the model input from the next run's first batch?"
                : "Reset the training state for this block?";
        if (JOptionPane.showConfirmDialog(root, confirmation,
                "Reset Training", JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
        if (hasBinding) {
            var options = new LinkedHashMap<>(block.parameters());
            options.put(WorkflowModels.BOUND_INPUT, "");
            update(block.withParameters(options));
        } else invalidate(id);
        status.setText("Ready · Run workflow to train");
        showInspector();
    }

    private void showOnnxImport(Workflow.Block block, WorkflowRun.Node result) {
        if (block.file().isBlank()) return;
        var path = referencePath(block);
        if (!ModelFile.isOnnx(path)) return;
        showParameterForm(block, block.kind().parameters);
        if (result != null && result.error() == null) {
            for (var figure : result.figures())
                if (figure instanceof Figure.ValuesTable table && WorkflowModels.isOnnxBatchReport(table))
                    showParameterTable(table);
            return;
        }
        var preview = previewModel(path, block.repairsOnnxBatch()).getNow(null);
        if (preview == null) parameters.add(row(new JLabel("Checking ONNX batch shape…")));
        else if (preview.error() != null) {
            var error = new JLabel("ONNX shape preview unavailable");
            error.putClientProperty("html.disable", true);
            error.setToolTipText(preview.error());
            parameters.add(row(error));
        } else showParameterTable(preview.onnxBatchReport());
    }

    CompletableFuture<ModelPreview> previewModel(Path path, boolean repair) {
        return modelPreviews.computeIfAbsent(new PreviewKey(path, repair), this::loadPreview);
    }

    private CompletableFuture<ModelPreview> loadPreview(PreviewKey key) {
        var path = key.path();
        var future = CompletableFuture.supplyAsync(() -> {
            checkCancelled();
            try {
                var file = ModelFile.read(path, key.repair());
                if (ModelFile.isOnnx(path)) return new ModelPreview(null, null, WorkflowModels.onnxBatchReport(file), null);
                var value = WorkflowModels.model(file);
                var run = value.checkpoint();
                Long completed = run == null ? null : WorkflowLearning.completedEpochs(run);
                return new ModelPreview(WorkflowLearning.savedSettings(value), completed, null, null);
            } catch (IOException | RuntimeException error) {
                return new ModelPreview(null, null, null, error.toString());
            }
        }, worker);
        future.thenRun(() -> SwingUtilities.invokeLater(() -> {
            var block = workflow.block(selected);
            if (ready() && block != null && modelPreviews.get(key) == future
                    && (block.kind() == WorkflowCatalog.TRAIN || block.kind() == WorkflowCatalog.LOAD_MODEL
                    && !block.file().isBlank() && referencePath(block).equals(path)))
                showInspector();
        }));
        return future;
    }

    private Map<String, JComponent> showParameterForm(Workflow.Block block, List<WorkflowCatalog.Parameter> fields) {
        return showParameterForm(block, fields, false);
    }

    private Map<String, JComponent> showParameterForm(Workflow.Block block, List<WorkflowCatalog.Parameter> fields,
                                                      boolean hideResume) {
        var controls = new LinkedHashMap<String, JComponent>();
        var advanced = new JPanel();
        advanced.setLayout(new BoxLayout(advanced, BoxLayout.Y_AXIS));
        advanced.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        for (var field : fields) {
            var current = block.parameters().get(field.id());
            JComponent control;
            if (field.text()) {
                control = new JTextField(current, 13);
            } else if (!field.choices().isEmpty()) {
                boolean filterResume = hideResume && field.id().equals(WorkflowLearning.RUN_MODE);
                var offered = filterResume ? field.choices().stream()
                        .filter(choice -> !choice.id().equals(WorkflowLearning.RESUME_RUN)).toList() : field.choices();
                String selected = filterResume && current.equals(WorkflowLearning.RESUME_RUN) ? field.defaultValue() : current;
                var choices = new JComboBox<>(offered.toArray(WorkflowCatalog.Choice[]::new));
                choices.setSelectedItem(offered.stream().filter(choice -> choice.id().equals(selected)).findFirst().orElseThrow());
                control = choices;
            } else {
                var model = field.integer()
                        ? new SpinnerNumberModel(Integer.parseInt(current), (int) field.min(), (int) field.max(), (int) field.step())
                        : new SpinnerNumberModel(Double.parseDouble(current), field.min(), field.max(), field.step());
                control = number(model);
            }
            controls.put(field.id(), control);
            var text = field.id().equals("epochs") && lastTraining.containsKey(block.id()) ? "Target epoch" : field.label();
            var label = new JLabel(text);
            label.setLabelFor(control);
            control.getAccessibleContext().setAccessibleName(text);
            (WorkflowCompiler.isSetting(field.id()) ? advanced : parameters).add(row(label, control));
        }
        if (advanced.getComponentCount() != 0) {
            var toggle = new JToggleButton("Compiler settings", showCompilerSettings);
            advanced.setVisible(showCompilerSettings);
            toggle.addActionListener(event -> {
                showCompilerSettings = toggle.isSelected();
                advanced.setVisible(showCompilerSettings);
                parameters.revalidate();
                parameters.repaint();
            });
            parameters.add(row(toggle));
            parameters.add(advanced);
        }
        Runnable refreshControls = () -> {
            var values = parameterValues(controls);
            for (var field : fields) controls.get(field.id()).setEnabled(field.enabled().test(values));
        };
        for (var control : controls.values()) {
            if (control instanceof JComboBox<?> choices) choices.addActionListener(event -> refreshControls.run());
        }
        refreshControls.run();
        parameters.add(row(button("Apply parameters", () -> {
            if (!canEdit()) return;
            try {
                for (var control : controls.values()) {
                    if (control.isEnabled() && control instanceof JSpinner spinner) spinner.commitEdit();
                }
                var current = workflow.block(block.id());
                var values = new LinkedHashMap<>(current.parameters());
                values.putAll(parameterValues(controls));
                update(current.withParameters(values));
            } catch (ParseException error) {
                notice(block.id(), "Enter valid numbers in Parameters.");
            } catch (IllegalArgumentException error) {
                notice(block.id(), error.getMessage());
            }
        })));
        return controls;
    }

    private static Map<String, String> parameterValues(Map<String, JComponent> controls) {
        var values = new LinkedHashMap<String, String>();
        controls.forEach((id, control) -> values.put(id, switch (control) {
            case JTextField text -> text.getText();
            case JSpinner spinner -> spinner.getValue().toString();
            default -> ((WorkflowCatalog.Choice) ((JComboBox<?>) control).getSelectedItem()).id();
        }));
        return values;
    }

    private void showFilterSpectrum(Workflow.Block block, WorkflowRun.Node result, SpinnerNumberModel frequency) {
        if (result == null || result.inputSpectrum() == null) {
            spectrum.add(new JLabel("Run the workflow to see the filter input spectrum."));
            return;
        }
        var plot = result.inputSpectrum();
        var selectedHz = new AtomicReference<>(block.frequency());
        var picker = Figures.frequencyPicker(new FrequencyInput(plot, plot.x()[plot.x().length - 1], selectedHz),
                frequency, this::ready, () -> {
                    var current = workflow.block(block.id());
                    update(current.withNotch(selectedHz.get(), current.quality()));
                });
        picker.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        spectrum.add(picker);
    }

    private void showResult(Workflow.Block block, WorkflowRun.Node result) {
        if (result.error() != null) {
            var error = new javax.swing.JTextArea(result.error());
            error.setEditable(false);
            error.setOpaque(false);
            error.setLineWrap(true);
            error.setWrapStyleWord(true);
            output.add(error);
            return;
        }
        if (result.generation() != null) {
            var replay = button("Regenerate", () -> regenerate(block, result.generation()));
            replay.setEnabled(canEdit());
            var seed = new JTextField(Integer.toString(result.generation().seed()), 10);
            seed.setEditable(false);
            var label = new JLabel("Seed");
            label.setLabelFor(seed);
            output.add(row(replay, label, seed));
        }
        boolean waveformCharts = block.kind().ui.waveformCharts();
        if (result.lag() != null) {
            var lag = result.lag();
            output.add(row(new JLabel(String.format(Locale.ROOT, "Estimated: %+d samples (%+.3f ms)", lag.samples(), lag.milliseconds()))));
            if (block.kind() == WorkflowCatalog.CORRELATION) {
                int reference = Integer.parseInt(block.parameters().get("referenceLag"));
                output.add(row(new JLabel("Reference: %+d samples · Delta: %+d samples".formatted(reference, lag.samples() - reference))));
            }
        }
        if (result.value() instanceof WorkflowValue.TimeFrequency frames) {
            long count = frames.coefficients().descriptor().shape().dimension(1).staticSize().orElseThrow();
            output.add(row(new JLabel("%d channels · %,d frames · %d bins".formatted(frames.channels(), count,
                    frames.windowSize() / 2 + 1))));
            output.add(row(new JLabel("%d-point Hann · hop %d samples".formatted(frames.windowSize(), frames.hop()))));
        }
        if (result.value() instanceof WorkflowValue.TensorValue tensor) {
            var descriptor = tensor.tensor().descriptor();
            output.add(row(new JLabel(descriptor.dataType() + " · " + descriptor.shape())));
        }
        if (result.value() instanceof WorkflowValue.ComplexSpectrum spectrum) {
            long bins = spectrum.coefficients().descriptor().shape().dimension(0).staticSize().orElseThrow();
            output.add(row(new JLabel("%d channels · %,d complex bins".formatted(spectrum.channels(), bins))));
        }
        if (result.value() instanceof WorkflowValue.RealCoefficients transform)
            output.add(row(new JLabel(transform.family() + " · " + transform.coefficients().descriptor().shape())));
        for (var figure : result.figures()) {
            appendFigure(waveformCharts && figure instanceof PlotLines plot ? Figures.waveform(plot) : Figures.render(figure, this::ready, () -> {}));
        }
        if (result.samples() != null) {
            var stereo = result.samples();
            var signal = stereo.signal();
            var channels = signal.channels() == 1 ? "mono" : "stereo";
            output.add(new JLabel("%.0f Hz · %,d %s frames".formatted(signal.sampleRate(), signal.frames(), channels)));
            if (block.kind().ui == WorkflowCatalog.Ui.PLAYBACK)
                output.add(row(button("Export WAV…", () -> export(block.id(), stereo))));
        }
    }

    private void appendFigure(JComponent figure) {
        figure.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        output.add(figure);
    }

    private void editLayers(Workflow.Block block) {
        if (!ready()) return;
        var listModel = new DefaultListModel<String>();
        for (var layer : block.parameters().get("layers").split("\\|")) listModel.addElement(layer.strip());
        var layers = new JList<>(listModel);
        layers.setSelectionMode(javax.swing.ListSelectionModel.SINGLE_SELECTION);
        layers.setVisibleRowCount(7);
        layers.getAccessibleContext().setAccessibleName("Ordered model layers");
        var palette = new JComboBox<>(WorkflowModels.LAYERS.toArray(String[]::new));
        palette.getAccessibleContext().setAccessibleName("Layer type");
        var editor = new JTextField(22);
        editor.getAccessibleContext().setAccessibleName("Layer and arguments");
        layers.addListSelectionListener(event -> {
            if (layers.getSelectedValue() != null) editor.setText(layers.getSelectedValue());
        });
        var add = button("Add", () -> {
            if (listModel.size() >= 64) return;
            listModel.addElement((String) palette.getSelectedItem());
            layers.setSelectedIndex(listModel.size() - 1);
        });
        var change = button("Update layer", () -> {
            if (layers.getSelectedIndex() >= 0 && !editor.getText().isBlank() && !editor.getText().contains("|"))
                listModel.set(layers.getSelectedIndex(), editor.getText().strip());
        });
        var remove = button("Remove", () -> {
            int index = layers.getSelectedIndex();
            if (index >= 0) listModel.remove(index);
            if (!listModel.isEmpty()) layers.setSelectedIndex(Math.min(index, listModel.size() - 1));
        });
        var panel = new JPanel(new BorderLayout());
        panel.add(row(palette, add), BorderLayout.NORTH);
        panel.add(new JScrollPane(layers), BorderLayout.CENTER);
        var actions = new JPanel();
        actions.setLayout(new BoxLayout(actions, BoxLayout.Y_AXIS));
        actions.add(row(editor, change));
        actions.add(row(button("Move up", () -> moveLayer(layers, listModel, -1)),
                button("Move down", () -> moveLayer(layers, listModel, 1)), remove));
        panel.add(actions, BorderLayout.SOUTH);
        if (!listModel.isEmpty()) layers.setSelectedIndex(0);
        if (JOptionPane.showConfirmDialog(parameters, panel, "Model layers", JOptionPane.OK_CANCEL_OPTION,
                JOptionPane.PLAIN_MESSAGE) == JOptionPane.OK_OPTION && !listModel.isEmpty()) {
            var options = new LinkedHashMap<>(block.parameters());
            options.put("layers", String.join(" | ", java.util.Collections.list(listModel.elements())));
            update(block.withParameters(options));
        }
    }

    private static void moveLayer(JList<String> selection, DefaultListModel<String> model, int direction) {
        int from = selection.getSelectedIndex(), to = from + direction;
        if (from < 0 || to < 0 || to >= model.size()) return;
        var layer = model.remove(from);
        model.add(to, layer);
        selection.setSelectedIndex(to);
    }

    private void chooseInput(Workflow.Block block) {
        if (!canEdit()) return;
        var picker = new JFileChooser(base().toFile());
        if (block.kind() == WorkflowCatalog.AUDIO_DATASET) picker.setFileSelectionMode(JFileChooser.DIRECTORIES_ONLY);
        if (block.kind() == WorkflowCatalog.DATASET_INPUT) picker.setFileSelectionMode(JFileChooser.FILES_AND_DIRECTORIES);
        if (block.kind() == WorkflowCatalog.LOAD_MODEL)
            picker.setFileFilter(new FileNameExtensionFilter("Model (*.synmodel, *.onnx)", "synmodel", "onnx"));
        if (block.kind() == WorkflowCatalog.BATCH_FILE)
            picker.setFileFilter(new FileNameExtensionFilter("Synaptik batches (*.synbatches)", "synbatches"));
        if (block.kind() == WorkflowCatalog.SUBWORKFLOW)
            picker.setFileFilter(new FileNameExtensionFilter("Workbench workflow (*.workflow.json)", "json"));
        if (block.kind() == WorkflowCatalog.GENERATE_TEXT)
            picker.setFileFilter(new FileNameExtensionFilter("Character vocabulary (*.txt)", "txt"));
        if (block.kind() == WorkflowCatalog.TEXT_CORPUS)
            picker.setFileFilter(new FileNameExtensionFilter("Text corpus (*.txt)", "txt"));
        if (picker.showOpenDialog(root) == JFileChooser.APPROVE_OPTION) {
            modelPreviews.clear();
            update(workflow.block(block.id()).withFile(picker.getSelectedFile().toPath().toAbsolutePath().normalize().toString()));
        }
    }

    private void useWav(String block, Path path, int channels) {
        var current = workflow.block(block);
        var options = new LinkedHashMap<>(current.parameters());
        if (!options.get("channels").equals("Auto")) options.put("channels", channels == 1 ? "Mono" : "Stereo");
        update(current.withParameters(options).withFile(path.toString()));
    }

    private void recordWav(String block) {
        if (!canEdit()) return;
        var rate = new JComboBox<>(new Integer[]{44100, 48000, 16000});
        var channels = new JComboBox<>(new String[]{"Mono", "Stereo"});
        var seconds = new JSpinner(new SpinnerNumberModel(3, 1, 20, 1));
        var form = new JPanel(new GridLayout(0, 2, 6, 6));
        form.add(new JLabel("Sample rate (Hz)"));
        form.add(rate);
        form.add(new JLabel("Channels"));
        form.add(channels);
        form.add(new JLabel("Duration (s)"));
        form.add(seconds);
        if (JOptionPane.showConfirmDialog(root, form, "Record microphone", JOptionPane.OK_CANCEL_OPTION) != JOptionPane.OK_OPTION) return;
        var target = chooseWavTarget("recording.wav");
        if (target == null) return;
        boolean replace = Files.exists(target);
        if (replace && JOptionPane.showConfirmDialog(root, "Replace " + target.getFileName() + "?",
                "Record WAV", JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
        int sampleRate = (Integer) rate.getSelectedItem();
        int channelCount = channels.getSelectedIndex() + 1;
        int duration = (Integer) seconds.getValue();
        running = true;
        run.setEnabled(false);
        status.setText("Recording…");
        pendingWork = worker.submit(() -> {
            if (closed) return;
            try {
                var samples = WorkflowSignal.record(sampleRate, channelCount, duration);
                WorkflowSignal.export(target, WorkflowSignal.encode(samples), replace);
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    completeRun();
                    useWav(block, target, channelCount);
                });
            } catch (Exception error) {
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    completeRun();
                    notice(block, "Microphone: " + error.getMessage());
                });
            }
        });
    }

    private Path chooseWavTarget(String name) {
        var chooser = new JFileChooser(base().toFile());
        chooser.setFileFilter(new FileNameExtensionFilter("WAV audio (*.wav)", "wav"));
        chooser.setSelectedFile(base().resolve(name).toFile());
        if (chooser.showSaveDialog(root) != JFileChooser.APPROVE_OPTION) return null;
        var path = chooser.getSelectedFile().toPath().toAbsolutePath().normalize();
        return path.toString().toLowerCase(Locale.ROOT).endsWith(".wav") ? path
                : path.resolveSibling(path.getFileName() + ".wav");
    }

    void export(String block, WorkflowRun.SignalOutput audio) {
        if (!ready()) return;
        var target = chooseWavTarget("filtered.wav");
        if (target == null) return;
        try {
            boolean exists = Files.exists(target);
            if (exists) for (var sourceFile : audio.signal().sources()) {
                if (Files.isSameFile(sourceFile, target))
                    throw new IOException("Choose a different file for the output WAV.");
            }
            if (exists && JOptionPane.showConfirmDialog(root, "Replace " + target.getFileName() + "?",
                    "Export WAV", JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
            WorkflowSignal.export(target, audio.wav(), exists);
            status.setText("Saved " + target.getFileName());
        } catch (IOException error) {
            notice(block, error.getMessage());
        }
    }

    private boolean hasWorkflowInputs() {
        return workflow.snapshot().blocks().stream().anyMatch(block -> block.kind() == WorkflowCatalog.WORKFLOW_INPUT);
    }

    public boolean canRun() { return canEdit() && !workflow.snapshot().blocks().isEmpty() && !hasWorkflowInputs(); }

    public void run() {
        if (!canRun()) return;
        cached.clear();
        modelPreviews.clear();
        runCached();
    }

    private void requestTrainingStop() {
        if (activeBlock == null || !stopTraining.isEnabled()) return;
        trainingToStop.set(activeBlock);
        stopTraining.setEnabled(false);
        status.setText("Stopping at an epoch boundary…");
        if (liveLoss != null) liveLoss.stopAfterEpoch().run();
    }

    private void beginRun() {
        canvas.cancelWire();
        trainingToStop.set(null);
        running = true;
        canvas.refreshAudioActions();
        run.setEnabled(false);
        horizontal.setEnabled(false);
        vertical.setEnabled(false);
        status.setText("Running…");
        messages.clear();
        changed.run();
    }

    private void displayProgress(String message) {
        checkCancelled();
        SwingUtilities.invokeLater(() -> {
            if (!closed && running && trainingToStop.get() == null) status.setText(message);
        });
    }

    private void regenerate(Workflow.Block block, WorkflowText.Generation previous) {
        var current = cached.get(block.id());
        if (!canEdit() || current == null || current.generation() != previous) return;
        beginRun();
        setActiveBlock(block.id());
        showOutput(block);
        pendingWork = worker.submit(() -> {
            if (closed) return;
            try {
                var result = WorkflowText.regenerate(block, previous, this::displayProgress);
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    invalidate(block.id());
                    cached.put(block.id(), result);
                    completeRun();
                });
            } catch (RuntimeException | LinkageError error) {
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    completeRun();
                    notice(block.id(), error.toString());
                });
            }
        });
    }

    void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {
        activeTrainingStop = loss.stop();
        if (closed) { loss.stop().run(); return; }
        if (block.id().equals(trainingToStop.get())) loss.stopAfterEpoch().run();
        SwingUtilities.invokeLater(() -> {
            if (closed) return;
            liveLoss = loss;
            if (block.id().equals(trainingToStop.get())) loss.stopAfterEpoch().run();
            if (block.id().equals(selected)) showOutput(block);
        });
    }

    private void runCached() {
        if (!canRun()) return;
        var graph = workflow.snapshot();
        var previous = Map.copyOf(cached);
        var previousTraining = Map.copyOf(lastTraining);
        var directory = base();
        beginRun();
        pendingWork = worker.submit(() -> {
            if (closed) return;
            try {
                var values = WorkflowRun.evaluate(graph, directory, previous, this::displayProgress, previousTraining, new WorkflowRun.Observer() {
                            @Override public void checkCancelled() { WorkflowEditor.this.checkCancelled(); }

                            @Override public void blockStarted(Workflow.Block block) {
                                SwingUtilities.invokeLater(() -> {
                                    if (closed) return;
                                    setActiveBlock(block.id());
                                    status.setText(block.kind().label + " · Running…");
                                    if (block.id().equals(selected)) {
                                        if (block.kind() == WorkflowCatalog.TRAIN) inspector.setSelectedIndex(inspector.indexOfTab("Output"));
                                        showOutput(block);
                                    }
                                });
                            }

                            @Override public void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {
                                WorkflowEditor.this.trainingStarted(block, loss);
                            }

                            @Override public void blockFinished(Workflow.Block block, WorkflowRun.Node result) {
                                activeTrainingStop = null;
                                SwingUtilities.invokeLater(() -> {
                                    if (closed) return;
                                    cached.put(block.id(), result);
                                    if (block.id().equals(activeBlock)) setActiveBlock(null);
                                    if (block.id().equals(trainingToStop.get())) trainingToStop.set(null);
                                    if (block.id().equals(selected)) showOutput(block);
                                });
                            }
                        });
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    cached.clear();
                    cached.putAll(values);
                    WorkflowRun.TrainResult stopped = null;
                    for (var block : graph.blocks()) {
                        var result = values.get(block.id());
                        if (block.kind() == WorkflowCatalog.TRAIN && result != null && result.error() == null) {
                            rememberTraining(block, result, values);
                            if (result.trainingStopped()) stopped = lastTraining.get(block.id());
                        }
                    }
                    completeRun();
                    if (stopped != null) status.setText("Train · Stopped after epoch " + WorkflowLearning.completedEpochs(stopped.checkpoint()));
                    for (var block : graph.blocks()) {
                        var result = values.get(block.id());
                        if (result != null && result.error() != null) notice(block.id(), block.kind().label + " · " + result.error());
                    }
                });
            } catch (RuntimeException | LinkageError error) {
                SwingUtilities.invokeLater(() -> {
                    if (closed) return;
                    completeRun();
                    notice(null, error.toString());
                });
            }
        });
    }

    private void rememberTraining(Workflow.Block block, WorkflowRun.Node result, Map<String, WorkflowRun.Node> values) {
        var input = workflow.incoming(block.id(), 0);
        var source = input == null ? null : values.get(input.from());
        var model = result.output("model");
        if (block.file().isBlank() && source != null
                && source.output(input.output()) instanceof WorkflowModels.Template && model instanceof WorkflowValue.Model trained) {
            var binding = ModelFile.inputBinding(trained.model());
            if (!binding.isBlank() && !binding.equals(block.parameters().get(WorkflowModels.BOUND_INPUT))) {
                var options = new LinkedHashMap<>(block.parameters());
                options.put(WorkflowModels.BOUND_INPUT, binding);
                workflow.update(block.withParameters(options));
            }
        }
        var previous = lastTraining.get(block.id());
        if (previous != null) {
            lastTraining.put(block.id(), new WorkflowRun.TrainResult(result, previous.targetParameter()));
            return;
        }
        boolean fromCheckpoint = !block.file().isBlank() || (source != null
                && !block.parameters().get(WorkflowLearning.RUN_MODE).equals(WorkflowLearning.NEW_RUN)
                && WorkflowModels.checkpoint(source.output(input.output())) != null);
        lastTraining.put(block.id(), new WorkflowRun.TrainResult(result, fromCheckpoint ? "epoch" : "epochs"));
    }

    private void setActiveBlock(String block) {
        var previous = activeBlock;
        activeBlock = block;
        liveLoss = null;
        liveChart = null;
        boolean training = block != null && workflow.block(block).kind() == WorkflowCatalog.TRAIN;
        stopTraining.setVisible(training);
        stopTraining.setEnabled(training);
        canvas.refreshSummary(previous);
        if (block == null) activity.stop();
        else {
            canvas.refreshSummary(block);
            activity.start();
        }
    }

    private void refreshActivity() {
        canvas.repaintTile(activeBlock);
        if (liveLoss == null || !activeBlock.equals(selected)) return;
        var history = liveLoss.history().get();
        long epoch = history.isEmpty() ? liveLoss.resumedAfter() : history.getLast().epoch() + 1;
        if (liveChart != null && plottedEpoch == epoch) return;
        plottedEpoch = epoch;
        liveEpochs.setText("Completed epochs · %d / %d".formatted(epoch, liveLoss.target()));
        var figure = liveLoss.plot(history);
        if (liveChart == null) liveChart = Figures.liveLines(figure);
        else liveChart.update(figure);
    }

    private void completeRun() {
        setActiveBlock(null);
        trainingToStop.set(null);
        running = false;
        boolean sourcesChanged = refreshSources();
        canvas.refreshAudioActions();
        canvas.repaint();
        run.setEnabled(canRun());
        horizontal.setEnabled(true);
        vertical.setEnabled(true);
        status.setText(sourcesChanged ? "Input files updated · Run workflow" : "Ready");
        showInspector();
        changed.run();
    }

    boolean ready() { return !running && !closed; }

    public void sourceSaved(Path path) {
        pendingSourceSaves.add(path);
        if (!ready()) return;
        boolean invalidated = refreshSources();
        if (invalidated) status.setText(hasWorkflowInputs() ? "Run from the calling workflow" : "Input files updated · Run workflow");
        if (invalidated || caller != null) {
            canvas.refreshAudioActions();
            showInspector();
        }
    }

    private boolean refreshSources() {
        if (pendingSourceSaves.isEmpty()) return false;
        boolean invalidated = false;
        for (var block : workflow.snapshot().blocks()) {
            if (isReference(block.kind()) && !block.file().isBlank()
                    && WorkflowComposition.references(block, base(), pendingSourceSaves)) {
                invalidate(block.id());
                modelPreviews.clear();
                invalidated = true;
            }
        }
        pendingSourceSaves.clear();
        return invalidated;
    }

    boolean canEdit() { return ready() && !canvas.moving(); }

    void moveBlock(String block, int left, int top) {
        workflow.update(workflow.block(block).moveTo(left, top));
        changed.run();
    }

    void moveBend(Workflow.Wire wire, List<WireRoutes.Bend> bends) {
        var before = editState();
        workflow.setRoute(new Workflow.ManualRoute(wire, bends));
        remember(before, "Move connection bend");
    }

    private void arrange(boolean vertical) {
        if (!canEdit()) return;
        var before = editState();
        workflow.clearRoutes();
        arrangeBlocks(vertical);
        remember(before, "Arrange blocks");
    }

    private void arrangeBlocks(boolean vertical) {
        var snapshot = workflow.snapshot();
        var layout = WorkflowLayout.compute(snapshot, vertical);
        for (var block : snapshot.blocks()) {
            var point = layout.location(block.id());
            workflow.update(block.moveTo(point.x, point.y));
        }
        workflow.setVertical(vertical);
        layoutChanged(layout);
    }

    static boolean isReference(WorkflowCatalog kind) {
        return kind == WorkflowCatalog.LOAD_MODEL || kind == WorkflowCatalog.SUBWORKFLOW;
    }

    void openReferencedDocument(String id) {
        var block = workflow.block(id);
        if (openReference == null || !canEdit() || inlineDocument != null
                || block.file().isBlank() && block.kind() != WorkflowCatalog.LOAD_MODEL) return;
        openedBlock = block;
        openReference.accept(this, block);
    }

    public Path referencePath(Workflow.Block block) { return base().resolve(block.file()).normalize(); }

    public java.util.function.Function<List<String>, Map<Integer, ModelEditor.InputFeatures>> modelInputSources(String block) {
        var snapshot = new ModelInputSources(workflow.snapshot(), Map.copyOf(cached));
        return names -> snapshot.find(block, names);
    }

    public boolean canShowReference(Workflow.Block block) {
        return canEdit() && inlineDocument == null && block == openedBlock && block.equals(workflow.block(block.id()));
    }

    public String selectedBlockTypeId() {
        var block = workflow.block(selected);
        return block == null ? null : block.kind().id;
    }

    public WorkbenchDocument inlineDocument() { return inlineDocument; }
    public String inlineTitle() { return inlineTitle; }

    public Workflow.Block modelReference(ModelEditor model) {
        if (inlineDocument != model || openedBlock == null || !canEdit()) return null;
        return workflow.block(openedBlock.id());
    }

    public void showInline(WorkbenchDocument document, String workflowName, String name, Runnable back) {
        inlineDocument = document;
        if (document instanceof WorkflowEditor child && openedBlock != null) {
            child.caller = this;
            child.canvas.refreshAudioActions();
            child.showInspector();
        }
        inlineTitle = name;
        var breadcrumb = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 4));
        breadcrumb.add(button("← " + workflowName, back));
        refreshInlineTitle();
        breadcrumbTitle.putClientProperty("html.disable", true);
        breadcrumb.add(breadcrumbTitle);
        inlinePage = new JPanel(new BorderLayout());
        inlinePage.add(breadcrumb, BorderLayout.NORTH);
        inlinePage.add(document.view(), BorderLayout.CENTER);
        page.add(inlinePage, "inline");
        pages.show(page, "inline");
        changed.run();
    }

    public void backFromInline() {
        inlineDocument.close();
        inlineDocument = null;
        inlineTitle = null;
        openedBlock = null;
        pages.show(page, "workflow");
        page.remove(inlinePage);
        inlinePage = null;
        canvas.requestFocusInWindow();
        if (runAfterInline) {
            runAfterInline = false;
            evaluateAfterEdit();
        }
        changed.run();
    }

    public void useSavedModel(ModelEditor model, Path target) {
        if (inlineDocument != model) return;
        if (model.editable() || ModelFile.isOnnx(referencePath(openedBlock))) bindModelSource(target, false);
    }

    public boolean replaceInlineModel(ModelEditor previous, ModelEditor next, Path target) {
        if (modelReference(previous) == null) return false;
        inlinePage.remove(previous.view());
        inlineDocument = next;
        inlinePage.add(next.view(), BorderLayout.CENTER);
        updateInlineTitle(next, target.getFileName().toString());
        previous.close();
        bindModelSource(target, next.repairsOnnxBatch());
        inlinePage.revalidate();
        inlinePage.repaint();
        changed.run();
        return true;
    }

    private void bindModelSource(Path target, boolean repair) {
        var next = target.equals(referencePath(openedBlock)) ? openedBlock : openedBlock.withFile(target.toString());
        if (repair != next.repairsOnnxBatch()) {
            var parameters = new java.util.HashMap<>(next.parameters());
            if (repair) parameters.put(WorkflowModels.ONNX_BATCH_SHAPE, WorkflowModels.REPAIR_ONNX_BATCH);
            else parameters.remove(WorkflowModels.ONNX_BATCH_SHAPE);
            next = next.withParameters(parameters);
        }
        if (!next.equals(openedBlock)) update(next);
        openedBlock = workflow.block(openedBlock.id());
    }

    public void updateInlineTitle(WorkbenchDocument document, String name) {
        if (inlineDocument == document) {
            inlineTitle = name;
            refreshInlineTitle();
        }
    }

    public void refreshInlineTitle() {
        if (inlineDocument != null) breadcrumbTitle.setText("›  " + inlineTitle + (inlineDocument.needsSave() ? " *" : ""));
    }

    @Override public void installSaveAction(javax.swing.Action action) { toolbar.add(new JButton(action), 0); }

    @Override public JPanel view() { return page; }
    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return !workflow.snapshot().absoluteFiles(base()).equals(saved); }
    private void checkCancelled() {
        if (closed) throw new java.util.concurrent.CancellationException("Workflow closed.");
    }

    @Override public void close() {
        catalogDrag.cancel();
        closed = true;
        if (pendingWork != null) pendingWork.cancel(false);
        var stop = activeTrainingStop;
        if (stop != null) stop.run();
        if (inlineDocument != null) inlineDocument.close();
        setActiveBlock(null);
    }

    private Path base() { return path == null ? Path.of("").toAbsolutePath() : path.toAbsolutePath().getParent(); }

    WorkflowDTypes dataTypes() {
        return caller == null ? new WorkflowDTypes(workflow, cached, base())
                : caller.dataTypes().forCall(caller.openedBlock, workflow, cached, path.toAbsolutePath());
    }

    public boolean computationChanged() {
        var current = workflow.snapshot().absoluteFiles(base());
        return !current.wires().equals(saved.wires())
                || !current.blocks().stream().map(block -> block.moveTo(0, 0)).toList()
                .equals(saved.blocks().stream().map(block -> block.moveTo(0, 0)).toList());
    }

    @Override public void save(Path target) throws IOException {
        var previous = base();
        var next = target.toAbsolutePath().getParent();
        var snapshot = workflow.snapshot();
        var written = previous.equals(next) ? snapshot : snapshot.absoluteFiles(previous);
        Workflow.write(target, written);
        workflow.restore(written);
        path = target;
        saved = written.absoluteFiles(next);
        changed.run();
    }

    public boolean canUndo() { return canEdit() && !canvas.wiring() && history.canUndo(); }

    public boolean canRedo() { return canEdit() && !canvas.wiring() && history.canRedo(); }

    public void undo() {
        if (!canUndo()) return;
        var label = history.getUndoPresentationName();
        history.undo();
        status.setText(label);
        changed.run();
        canvas.requestFocusInWindow();
    }

    public void redo() {
        if (!canRedo()) return;
        var label = history.getRedoPresentationName();
        history.redo();
        status.setText(label);
        changed.run();
        canvas.requestFocusInWindow();
    }

    EditState editState() { return new EditState(workflow.snapshot(), base(), selected, canvas.selectedWire); }

    void remember(EditState before, String name) {
        var after = editState();
        if (!before.graph().absoluteFiles(before.directory()).equals(after.graph().absoluteFiles(after.directory()))) {
            history.addEdit(new AbstractUndoableEdit() {
                @Override public String getPresentationName() { return name; }
                @Override public void undo() { super.undo(); restore(before); }
                @Override public void redo() { super.redo(); restore(after); }
            });
            canvas.requestFocusInWindow();
        }
        changed.run();
    }

    private void restore(EditState state) {
        var previous = workflow.snapshot();
        var restored = state.directory().equals(base()) ? state.graph() : state.graph().absoluteFiles(state.directory());
        var stale = new HashSet<String>();
        var keepTraining = new HashSet<String>();
        for (var block : restored.blocks()) {
            var existing = workflow.block(block.id());
            if (existing == null || !block.moveTo(existing.x(), existing.y()).equals(existing)) {
                stale.add(block.id());
                if (keepsTraining(existing, block)) keepTraining.add(block.id());
            }
        }
        var oldWires = Set.copyOf(previous.wires());
        var newWires = Set.copyOf(restored.wires());
        for (var wire : oldWires) if (!newWires.contains(wire)) {
            stale.add(wire.to());
            keepTraining.remove(wire.to());
        }
        for (var wire : newWires) if (!oldWires.contains(wire)) {
            stale.add(wire.to());
            keepTraining.remove(wire.to());
        }
        workflow.restore(restored);
        cached.keySet().removeIf(id -> workflow.block(id) == null);
        lastTraining.keySet().removeIf(id -> workflow.block(id) == null);
        stale.forEach(id -> invalidate(id, keepTraining.contains(id)));
        canvas.cancelWire();
        selected = state.block();
        canvas.selectedWire = state.wire();
        editGraph();
    }

    private static JSpinner number(SpinnerNumberModel model) {
        var spinner = new JSpinner(model);
        var editor = (JSpinner.NumberEditor) spinner.getEditor();
        editor.getTextField().setColumns(8);
        if (model.getNumber() instanceof Double value) {
            var format = editor.getFormat();
            int valueDigits = BigDecimal.valueOf(value).stripTrailingZeros().scale();
            int stepDigits = BigDecimal.valueOf(model.getStepSize().doubleValue()).stripTrailingZeros().scale();
            format.setMaximumFractionDigits(Math.max(format.getMaximumFractionDigits(), Math.max(valueDigits, stepDigits)));
            editor.getTextField().setValue(value);
        }
        return spinner;
    }

    private record LogEntry(String block, String text) {
        @Override public String toString() { return text; }
    }

    record EditState(Workflow.Snapshot graph, Path directory, String block, Workflow.Wire wire) {}




    @SuppressWarnings("serial")
    private static final class InspectorPanel extends JPanel implements Scrollable {
        InspectorPanel() {
            setLayout(new BoxLayout(this, BoxLayout.Y_AXIS));
            setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        }

        @Override public Dimension getPreferredScrollableViewportSize() { return getPreferredSize(); }
        @Override public int getScrollableUnitIncrement(Rectangle visible, int orientation, int direction) { return 24; }
        @Override public int getScrollableBlockIncrement(Rectangle visible, int orientation, int direction) {
            return Math.max(24, visible.height - 24);
        }
        @Override public boolean getScrollableTracksViewportWidth() { return true; }
        @Override public boolean getScrollableTracksViewportHeight() { return false; }
    }
}
