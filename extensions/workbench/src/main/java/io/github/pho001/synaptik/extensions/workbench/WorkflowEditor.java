package io.github.pho001.synaptik.extensions.workbench;

import com.formdev.flatlaf.FlatClientProperties;
import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.FrequencyInput;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.WavInput;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Cursor;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.GridLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.event.ActionEvent;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Path2D;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.ParseException;
import java.util.ArrayList;
import java.util.Comparator;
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
import java.util.function.Consumer;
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
import javax.swing.JSplitPane;
import javax.swing.JTabbedPane;
import javax.swing.JTextField;
import javax.swing.JToggleButton;
import javax.swing.JTree;
import javax.swing.KeyStroke;
import javax.swing.SpinnerNumberModel;
import javax.swing.Scrollable;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.tree.DefaultMutableTreeNode;
import javax.swing.tree.DefaultTreeModel;
import javax.swing.undo.AbstractUndoableEdit;
import javax.swing.undo.UndoManager;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.graph.ElkPort;

/** A Workbench document for connecting typed signal blocks. All GUI state lives on the EDT. */
final class WorkflowEditor implements WorkbenchDocument {
    private static final int MARGIN = 20;
    private static final int PORT_RADIUS = 9;
    private static final int WIRE_PICK_DISTANCE = 6;
    private static final int BEND_HANDLE_RADIUS = 5;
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
    private final JLabel status = new JLabel("Ready");
    private final Canvas canvas = new Canvas();
    private final JTextField search = new JTextField();
    private CatalogDrag<WorkflowCatalog.Preset> catalogDrag;
    private final JTree catalog = new JTree();
    private final DefaultListModel<LogEntry> messages = new DefaultListModel<>();
    private final JToggleButton logToggle = new JToggleButton("Run log");
    private final JToggleButton horizontal = new JToggleButton("Arrange →");
    private final JToggleButton vertical = new JToggleButton("Arrange ↓");
    private final JToggleButton portLabels = new JToggleButton("Port labels", true);
    private final JPanel toolbar = new JPanel(new FlowLayout(FlowLayout.LEADING, 8, 4));
    private final JButton run = button("Run workflow", this::run);
    private final JButton stopTraining = button("Stop after epoch", this::requestTrainingStop);
    private final AtomicReference<String> trainingToStop = new AtomicReference<>();
    private final Map<String, WorkflowRun.Node> cached = new LinkedHashMap<>();
    private final Map<String, WorkflowRun.TrainResult> lastTraining = new LinkedHashMap<>();
    private final Map<Path, CompletableFuture<ModelPreview>> modelPreviews = new LinkedHashMap<>();
    private final Set<Path> pendingSourceSaves = new HashSet<>();
    private final UndoManager history = new UndoManager();
    private final Timer activity = new Timer(100, event -> refreshActivity());
    private final JLabel liveEpochs = new JLabel();
    private String activeBlock;
    private WorkflowLearning.LiveLoss liveLoss;
    private Figures.LiveLines liveChart;
    private long plottedEpoch;
    private String selected;
    private OutputSelection source;
    private Path path;
    private Workflow.Snapshot saved;
    private EditState moveStart;
    private boolean running;
    private boolean showCompilerSettings;
    private volatile boolean closed;
    private java.util.concurrent.Future<?> pendingWork;
    private volatile Runnable activeTrainingStop;
    private WorkbenchDocument inlineDocument;
    private Workflow.Block openedBlock;
    private final JLabel breadcrumbTitle = new JLabel();
    private String inlineTitle;
    private JPanel inlinePage;

    WorkflowEditor(Workflow workflow, Path path, ExecutorService worker, Runnable changed) {
        this(workflow, path, worker, changed, null);
    }

    WorkflowEditor(Workflow workflow, Path path, ExecutorService worker, Runnable changed,
                   BiConsumer<WorkflowEditor, Workflow.Block> openReference) {
        this.workflow = workflow;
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
            if (!ready() || CatalogDrag.canvasAt(root, event, Canvas.class) != canvas) return null;
            var point = CatalogDrag.point(canvas, event);
            return new CatalogDrag.Target(false, () -> {}, () -> {},
                    () -> add(preset, Math.clamp(point.x, 0, Workflow.MAX_ROUTE_COORDINATE),
                            Math.clamp(point.y, 0, Workflow.MAX_ROUTE_COORDINATE)));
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
        add(preset, Math.max(MARGIN, visible.x + MARGIN + offset), Math.max(MARGIN, visible.y + MARGIN + offset));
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
                var tile = canvas.tiles.get(item.block());
                if (tile != null) canvas.scrollRectToVisible(tile.getBounds());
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

    private void select(String id) {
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

    private void delete() {
        if (!canEdit() || selected == null) return;
        var before = editState();
        invalidate(selected);
        workflow.remove(selected);
        if (source != null && selected.equals(source.block())) canvas.cancelWire();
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

    private void disconnect(Workflow.Wire wire) {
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
        remember(before, "Edit block");
        if (fileChanged) modelPreviews.clear();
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

    private void attach(String to, int port) {
        if (!canEdit()) return;
        select(to);
        if (source == null) {
            status.setText("Select an output port first.");
            return;
        }
        try {
            var before = editState();
            workflow.connect(source.block(), source.port(), to, port);
            canvas.cancelWire();
            invalidate(to);
            status.setText("Connected");
            editConnections();
            remember(before, "Connect blocks");
        } catch (IllegalArgumentException error) {
            notice(to, error.getMessage());
        }
    }

    private void showInspector() {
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
                    var label = block.kind() == WorkflowCatalog.SUBWORKFLOW ? "Open subworkflow"
                            : block.file().toLowerCase(Locale.ROOT).endsWith(".synrun") ? "View architecture…" : "Edit architecture…";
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
                var output = from.kind().outputs.size() > 1 ? " · " + outputName(from, from.kind().outputPort(wire.output())) : "";
                parameters.add(row(new JLabel(inputName(block, port) + " ← " + from.kind().label + output),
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
                        var checkpoint = WorkflowModels.checkpoint(result.atOutput("checkpoint").value());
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

    private record ModelPreview(NotebookDisplay.ValuesTable settings, Long completedEpochs,
                                NotebookDisplay.ValuesTable onnxBatchReport, String error) {}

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
        var value = result == null ? null : result.atOutput(wire.output()).value();
        var type = direct ? Workflow.Type.CHECKPOINT : workflow.outputType(source.id(), wire.output());
        var run = WorkflowModels.checkpoint(value);
        boolean checkpoint = run != null || type == Workflow.Type.CHECKPOINT;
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
            var preview = modelPreviews.computeIfAbsent(path, this::previewModel).getNow(null);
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
            }
        }
        saved |= settings != null;
        var mode = checkpoint ? "Resume checkpoint" : saved ? "Continue saved model" : "Configure training";
        var heading = new JLabel(mode);
        WorkbenchTheme.heading(heading, 14f);
        parameters.add(row(heading));
        if (completed != null) {
            var progress = new JLabel("Completed epochs in checkpoint · " + completed);
            WorkbenchTheme.heading(progress, 13f);
            parameters.add(row(progress));
        }

        boolean frozen = saved, resuming = checkpoint;
        var trainingData = workflow.incoming(block.id(), 1);
        boolean character = trainingData != null
                && workflow.outputType(trainingData.from(), trainingData.output()) == Workflow.Type.CHARACTER_BATCHES;
        if (character && !frozen && !resuming) parameters.add(row(new JLabel("Objective · Masked cross entropy")));
        var fields = block.kind().parameters.stream()
                .filter(p -> !p.id().equals(WorkflowModels.BOUND_INPUT))
                .filter(p -> WorkflowCompiler.isSetting(p.id()) || (resuming ? p.id().equals("epoch")
                        : !p.id().equals("epoch") && (!frozen || p.id().equals("epochs") || p.id().equals("lastBatch"))))
                .filter(p -> !character || (!p.id().equals("loss") && !p.id().equals("lastBatch")))
                .toList();
        showParameterForm(block, fields);
        if (!binding.isBlank()) parameters.add(row(button("Reset input binding…", () -> resetTraining(block.id()))));
        showParameterTable(settings);
    }

    private void showParameterTable(NotebookDisplay.ValuesTable settings) {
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
        if (!WorkflowModels.isOnnx(path)) return;
        showParameterForm(block, block.kind().parameters);
        if (result != null && result.error() == null) {
            for (var figure : result.figures())
                if (figure instanceof NotebookDisplay.ValuesTable table && WorkflowModels.isOnnxBatchReport(table))
                    showParameterTable(table);
            return;
        }
        var preview = modelPreviews.computeIfAbsent(path, this::previewModel).getNow(null);
        if (preview == null) parameters.add(row(new JLabel("Checking ONNX batch shape…")));
        else if (preview.error() != null) {
            var error = new JLabel("ONNX shape preview unavailable");
            error.putClientProperty("html.disable", true);
            error.setToolTipText(preview.error());
            parameters.add(row(error));
        } else showParameterTable(preview.onnxBatchReport());
    }

    private CompletableFuture<ModelPreview> previewModel(Path path) {
        var future = CompletableFuture.supplyAsync(() -> {
            try {
                if (WorkflowModels.isOnnx(path)) {
                    var imported = Onnx.readWithBatchDiagnostics(path, false);
                    return new ModelPreview(null, null, WorkflowModels.onnxBatchReport(imported, false), null);
                }
                var value = WorkflowModels.read(path);
                var run = value.checkpoint();
                Long completed = run == null ? null : WorkflowLearning.completedEpochs(run);
                return new ModelPreview(WorkflowLearning.savedSettings(value), completed, null, null);
            } catch (IOException | RuntimeException error) {
                return new ModelPreview(null, null, null, error.toString());
            }
        }, worker);
        future.thenRun(() -> SwingUtilities.invokeLater(() -> {
            var block = workflow.block(selected);
            if (ready() && block != null && modelPreviews.get(path) == future
                    && (block.kind() == WorkflowCatalog.TRAIN || block.kind() == WorkflowCatalog.LOAD_MODEL
                    && !block.file().isBlank() && referencePath(block).equals(path)))
                showInspector();
        }));
        return future;
    }

    private Map<String, JComponent> showParameterForm(Workflow.Block block, List<WorkflowCatalog.Parameter> fields) {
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
                var choices = new JComboBox<>(field.choices().toArray(WorkflowCatalog.Choice[]::new));
                choices.setSelectedItem(field.choices().stream().filter(choice -> choice.id().equals(current)).findFirst().orElseThrow());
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
            int reference = Integer.parseInt(block.parameters().get("referenceLag"));
            output.add(row(new JLabel(String.format(Locale.ROOT, "Estimated: %+d samples (%+.3f ms)", lag.samples(), lag.milliseconds()))));
            output.add(row(new JLabel("Reference: %+d samples · Delta: %+d samples".formatted(reference, lag.samples() - reference))));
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

    private static String inputName(Workflow.Block block, int input) {
        String key = switch (block.kind()) {
            case SUBWORKFLOW -> input == 0 ? "inputName" : "inputName" + (input + 1);
            case INFERENCE -> input == 0 ? "" : "input" + input;
            default -> "";
        };
        return portName(block, key, block.kind().inputs.get(input).name());
    }

    private static String outputName(Workflow.Block block, Workflow.Port output) {
        int position = block.kind().outputs.indexOf(output) + 1;
        String key = switch (block.kind()) {
            case SUBWORKFLOW -> position == 1 ? "outputName" : "outputName" + position;
            case INFERENCE -> "output" + position;
            default -> "";
        };
        return portName(block, key, output.name());
    }

    private static String portName(Workflow.Block block, String key, String fallback) {
        var name = block.parameters().getOrDefault(key, "").strip();
        return name.isEmpty() ? fallback : name;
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
            picker.setFileFilter(new FileNameExtensionFilter("Model or checkpoint (*.synmodel, *.synrun, *.onnx)", "synmodel", "synrun", "onnx"));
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

    private void export(String block, WorkflowRun.SignalOutput audio) {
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

    boolean canRun() { return canEdit() && !workflow.snapshot().blocks().isEmpty() && !hasWorkflowInputs(); }

    void run() {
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
        var model = result.atOutput("model").value();
        if (block.file().isBlank() && source != null
                && source.atOutput(input.output()).value() instanceof WorkflowModels.Template && model instanceof WorkflowValue.Model trained) {
            var binding = WorkflowModels.inputBinding(trained.model());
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
                && WorkflowModels.checkpoint(source.atOutput(input.output()).value()) != null);
        lastTraining.put(block.id(), new WorkflowRun.TrainResult(result, fromCheckpoint ? "epoch" : "epochs"));
    }

    private void setActiveBlock(String block) {
        var old = canvas.tiles.get(activeBlock);
        activeBlock = block;
        liveLoss = null;
        liveChart = null;
        boolean training = block != null && workflow.block(block).kind() == WorkflowCatalog.TRAIN;
        stopTraining.setVisible(training);
        stopTraining.setEnabled(training);
        if (old != null) old.refreshSummary();
        if (block == null) activity.stop();
        else {
            canvas.tiles.get(block).refreshSummary();
            activity.start();
        }
    }

    private void refreshActivity() {
        var tile = canvas.tiles.get(activeBlock);
        if (tile != null) tile.repaint();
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

    private boolean ready() { return !running && !closed; }

    void sourceSaved(Path path) {
        pendingSourceSaves.add(path);
        if (ready() && refreshSources()) {
            status.setText(hasWorkflowInputs() ? "Run from the calling workflow" : "Input files updated · Run workflow");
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

    private boolean canEdit() { return ready() && moveStart == null && canvas.bendDrag == null; }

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

    private static boolean isReference(WorkflowCatalog kind) {
        return kind == WorkflowCatalog.LOAD_MODEL || kind == WorkflowCatalog.SUBWORKFLOW;
    }

    private void openReferencedDocument(String id) {
        var block = workflow.block(id);
        if (openReference == null || !canEdit() || inlineDocument != null
                || block.file().isBlank() && block.kind() != WorkflowCatalog.LOAD_MODEL) return;
        openedBlock = block;
        openReference.accept(this, block);
    }

    Path referencePath(Workflow.Block block) { return base().resolve(block.file()).normalize(); }

    ModelInputSources modelInputSources() { return new ModelInputSources(workflow.snapshot(), Map.copyOf(cached)); }

    boolean canShowReference(Workflow.Block block) {
        return canEdit() && inlineDocument == null && block == openedBlock && block.equals(workflow.block(block.id()));
    }

    WorkbenchDocument inlineDocument() { return inlineDocument; }
    String inlineTitle() { return inlineTitle; }

    Workflow.Block modelReference(ModelEditor model) {
        if (inlineDocument != model || openedBlock == null || !canEdit()) return null;
        return workflow.block(openedBlock.id());
    }

    void showInline(WorkbenchDocument document, String workflowName, String name, Runnable back) {
        inlineDocument = document;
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

    void backFromInline() {
        inlineDocument.close();
        inlineDocument = null;
        inlineTitle = null;
        openedBlock = null;
        pages.show(page, "workflow");
        page.remove(inlinePage);
        inlinePage = null;
        canvas.requestFocusInWindow();
        changed.run();
    }

    void useSavedModel(WorkbenchDocument model, Path target) {
        if (inlineDocument != model || model instanceof ModelEditor editor && !editor.editable()) return;
        bindModelSource(target);
    }

    boolean replaceInlineModel(ModelEditor previous, ModelEditor next, Path target) {
        if (modelReference(previous) == null) return false;
        inlinePage.remove(previous.view());
        inlineDocument = next;
        inlinePage.add(next.view(), BorderLayout.CENTER);
        updateInlineTitle(next, target.getFileName().toString());
        previous.close();
        bindModelSource(target);
        inlinePage.revalidate();
        inlinePage.repaint();
        changed.run();
        return true;
    }

    private void bindModelSource(Path target) {
        if (!target.equals(referencePath(openedBlock))) update(openedBlock.withFile(target.toString()));
        openedBlock = workflow.block(openedBlock.id());
    }

    void updateInlineTitle(WorkbenchDocument document, String name) {
        if (inlineDocument == document) {
            inlineTitle = name;
            refreshInlineTitle();
        }
    }

    void refreshInlineTitle() {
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

    boolean computationChanged() {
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

    boolean canUndo() { return canEdit() && canvas.wireDrag == null && history.canUndo(); }

    boolean canRedo() { return canEdit() && canvas.wireDrag == null && history.canRedo(); }

    void undo() {
        if (!canUndo()) return;
        var label = history.getUndoPresentationName();
        history.undo();
        status.setText(label);
        changed.run();
        canvas.requestFocusInWindow();
    }

    void redo() {
        if (!canRedo()) return;
        var label = history.getRedoPresentationName();
        history.redo();
        status.setText(label);
        changed.run();
        canvas.requestFocusInWindow();
    }

    private EditState editState() { return new EditState(workflow.snapshot(), base(), selected, canvas.selectedWire); }

    private void remember(EditState before, String name) {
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

    static JPanel row(JComponent... controls) {
        var row = new JPanel(new FlowLayout(FlowLayout.LEADING, 5, 3));
        row.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        for (var control : controls) row.add(control);
        row.setMaximumSize(new Dimension(Integer.MAX_VALUE, row.getPreferredSize().height));
        return row;
    }

    static JSplitPane split(JComponent left, JComponent right, double weight, int divider) {
        var split = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, left, right);
        split.setResizeWeight(weight);
        split.setDividerLocation(divider);
        split.setOneTouchExpandable(true);
        split.setContinuousLayout(true);
        return split;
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

    private static JButton button(String title, Runnable action) {
        var button = new JButton(title);
        button.addActionListener(event -> action.run());
        return button;
    }

    private record LogEntry(String block, String text) {
        @Override public String toString() { return text; }
    }

    private record EditState(Workflow.Snapshot graph, Path directory, String block, Workflow.Wire wire) {}


    private record BendDrag(Workflow.Wire wire, List<Workflow.Bend> points, int index, Point pressed) {}

    private record OutputSelection(String block, String port) {}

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

    @SuppressWarnings("serial")
    private final class Canvas extends GraphCanvas {
        private final Map<String, Tile> tiles = new LinkedHashMap<>();
        private final Map<ElkPort, ElkPort> fixedPortSlots = new LinkedHashMap<>();
        private Map<Workflow.Wire, Path2D.Double> fixedRoutes = Map.of();
        private WorkflowLayout.Layout layout;
        private Set<String> blockedTargets = Set.of();
        private WireDrag<Tile.PortButton> wireDrag;
        private BendDrag bendDrag;
        private List<Workflow.Bend> bendPreview;
        private Workflow.Wire selectedWire;
        private boolean routed;

        Canvas() {
            setFocusable(true);
            getAccessibleContext().setAccessibleName("Workflow canvas");
            setToolTipText("");
            int shortcut = SystemInfo.isMacOS ? InputEvent.META_DOWN_MASK : InputEvent.CTRL_DOWN_MASK;
            canvasKey("undoWorkflow", WorkflowEditor.this::undo, shortcut, KeyEvent.VK_Z);
            canvasKey("redoWorkflow", WorkflowEditor.this::redo, shortcut | InputEvent.SHIFT_DOWN_MASK, KeyEvent.VK_Z);
            deleteSelection(() -> {
                if (wireDrag != null) return;
                if (selectedWire != null) disconnect(selectedWire);
                else delete();
            });
            WorkbenchTheme.style(this, theme -> { setBackground(theme.chart); repaint(); });
            var mouse = new MouseAdapter() {
                @Override public void mousePressed(MouseEvent event) {
                    if (!canEdit() || !SwingUtilities.isLeftMouseButton(event)) return;
                    var pointer = event.getPoint();
                    var points = selectedWire == null ? List.<Workflow.Bend>of() : editablePoints();
                    int index = bendAt(points, pointer);
                    if (index >= 0) bendDrag = new BendDrag(selectedWire, points, index, pointer);
                    else selectWireAt(pointer);
                }

                @Override public void mouseMoved(MouseEvent event) {
                    boolean handle = ready() && selectedWire != null && bendAt(editablePoints(), event.getPoint()) >= 0;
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
            if (cached.values().stream().noneMatch(node -> node.failedInput() >= 0)) return null;
            var wire = wireAt(event.getPoint(), false);
            return wire == null ? null : wireError(wire);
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
            for (var block : blocks) {
                var node = layout.nodes().get(block.id());
                var tile = new Tile(block, node);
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
            select(null);
            selectedWire = wireAt(pointer, true);
            if (selectedWire == null) return;
            requestFocusInWindow();
            var target = workflow.block(selectedWire.to());
            var error = wireError(selectedWire);
            status.setText(error != null ? error : "Delete to disconnect " + target.kind().label + " · "
                    + inputName(target, selectedWire.input()));
            showInspector();
            repaint();
        }

        private List<Workflow.Bend> editablePoints() {
            var paths = wirePaths(selectedWire);
            if (paths.size() != 1) return List.of();
            var points = WorkflowRoutes.points(paths.getFirst());
            if (points.size() == 2) {
                var start = points.getFirst();
                var end = points.getLast();
                if (Point.distance(start.x(), start.y(), end.x(), end.y()) >= 4 * BEND_HANDLE_RADIUS)
                    points.add(1, new Workflow.Bend((start.x() + end.x()) / 2, (start.y() + end.y()) / 2));
            }
            return points;
        }

        private int bendAt(List<Workflow.Bend> points, Point pointer) {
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
            var next = new Workflow.Bend(Math.clamp(original.x() + pointer.x - pressed.x, 0, Workflow.MAX_ROUTE_COORDINATE),
                    Math.clamp(original.y() + pointer.y - pressed.y, 0, Workflow.MAX_ROUTE_COORDINATE));
            bendPreview = next.equals(original) || !dragged(pressed, pointer)
                    ? null : WorkflowRoutes.moveBend(bendDrag.points(), bendDrag.index(), next);
            repaint();
        }

        private void finishBend(Point pointer) {
            previewBend(pointer);
            var wire = bendDrag.wire();
            var bends = bendPreview;
            cancelBendDrag();
            if (bends == null) return;
            var before = editState();
            workflow.setRoute(new Workflow.ManualRoute(wire, bends));
            resizeCanvas();
            remember(before, "Move connection bend");
        }

        private boolean cancelBendDrag() {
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
            if (reportAmbiguous) status.setText("Click a branch closer to its input.");
            return null;
        }

        void armWire(String from, String port) {
            if (!ready()) return;
            source = new OutputSelection(from, port);
            blockedTargets = workflow.upstream(from);
            select(from);
            status.setText("Select a " + workflow.outputType(from, port).label + " input.");
        }

        void startWire(Tile.PortButton origin, Point pointer) {
            if (ready()) wireDrag = new WireDrag<>(origin, pointer, null, null);
        }

        void moveWire(Tile.PortButton origin, Point pointer) {
            var drag = wireDrag;
            if (!ready() || drag == null || drag.origin() != origin) return;
            var from = origin.owner().id;
            if (drag.cursor() == null) {
                if (!dragged(drag.pressed(), pointer)) return;
                armWire(from, origin.outlet.id());
            }
            var target = snapTarget(pointer);
            if (drag.cursor() == null || drag.target() != target) {
                if (target == null) status.setText("Drag to a " + origin.type.label + " input.");
                else {
                    var existing = workflow.incoming(target.owner().id, target.input);
                    boolean replace = existing != null && (!existing.from().equals(from) || !existing.output().equals(origin.outlet.id()));
                    var label = target.owner().kind.label + " · " + target.inputName();
                    status.setText((replace ? "Release to replace " : "Release to connect to ") + label);
                }
            }
            wireDrag = new WireDrag<>(origin, drag.pressed(), pointer, target);
            repaint();
        }

        void finishWire(Tile.PortButton origin, Point pointer, boolean insideOrigin) {
            if (!ready() || wireDrag == null || wireDrag.origin() != origin) return;
            moveWire(origin, pointer);
            var drag = wireDrag;
            wireDrag = null;
            if (drag.cursor() == null) {
                if (insideOrigin) armWire(origin.owner().id, origin.outlet.id());
            } else if (drag.target() == null) cancelWire();
            else attach(drag.target().owner().id, drag.target().input);
        }

        void cancelWire() {
            if (source == null && wireDrag == null) return;
            source = null;
            wireDrag = null;
            blockedTargets = Set.of();
            status.setText("Ready");
            repaint();
        }

        private boolean compatible(Tile.PortButton port) {
            return ready() && source != null && port.input >= 0
                    && port.type.accepts(workflow.outputType(source.block(), source.port())) && !blockedTargets.contains(port.owner().id);
        }

        private Tile.PortButton snapTarget(Point pointer) {
            var ports = tiles.values().stream().flatMap(tile -> tile.ports.stream()).toList();
            return snapInput(pointer, ports, port -> port.input >= 0, this::compatible, Tile.PortButton::anchor);
        }

        void refreshAudioActions() { tiles.values().forEach(Tile::refreshAudioAction); }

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
                for (var wire : wires.keySet()) if (!highlighted(wire) && wireError(wire) == null) drawWire(g, wire, false);
                for (var wire : wires.keySet()) if (highlighted(wire) || wireError(wire) != null) drawWire(g, wire, highlighted(wire));
                drawWirePreview(g);
                if (selectedWire != null && ready()) drawBendHandles(g);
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
            boolean showLabels = portLabels.isSelected();
            if (!showLabels && !dragging) return;
            var g = (Graphics2D) graphics.create();
            try {
                DiagramStyle.antialias(g);
                var visible = getVisibleRect();
                for (var tile : tiles.values()) {
                    for (var port : tile.ports) {
                        var block = workflow.block(tile.id);
                        boolean namedSubworkflowInput = tile.kind == WorkflowCatalog.SUBWORKFLOW && port.input >= 0
                                && !inputName(block, port.input).equals(tile.kind.inputs.get(port.input).name());
                        boolean namedOutput = port.outlet != null && tile.kind.outputs.size() > 1
                                && (tile.kind != WorkflowCatalog.SUBWORKFLOW || !port.outlet.name().equals(outputName(block, port.outlet)));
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
            var text = outlet ? outputName(workflow.block(tile.id), port.outlet) : port.inputName();
            portLabel(g, visible, port.anchor(), text, tile.getX() + tile.getWidth() / 2, PORT_RADIUS + 3,
                    workflow.vertical(), outlet, snapped);
        }

        private boolean highlighted(Workflow.Wire wire) {
            return wire.equals(selectedWire) || wire.from().equals(selected) || wire.to().equals(selected);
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
            boolean failed = wireError(wire) != null;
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
            var points = WorkflowRoutes.points(path);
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
            g.setFont(NetworkLayout.EDGE_FONT.deriveFont(Font.BOLD));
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
                return List.of(WorkflowRoutes.through(new Workflow.Bend(from.x, from.y), bends,
                        new Workflow.Bend(to.x, to.y), workflow.vertical()));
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
            fixedRoutes = WorkflowRoutes.improve(previews, tiles.values().stream().map(Tile::getBounds).toList(),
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
    }

    @SuppressWarnings("serial")
    private final class Tile extends JPanel {
        private final String id;
        private final WorkflowCatalog kind;
        private final WorkflowLayout.Node node;
        private final List<PortButton> ports = new ArrayList<>();
        private final JButton title;
        private final JLabel summary = new JLabel();
        private final JPanel audioActions;

        Tile(Workflow.Block block, WorkflowLayout.Node node) {
            super(new BorderLayout());
            id = block.id();
            kind = block.kind();
            this.node = node;
            setOpaque(false);
            setBorder(BorderFactory.createEmptyBorder(5, 9, workflow.vertical() && !kind.outputs.isEmpty() ? 9 : 4, 9));
            title = button(kind.label, () -> select(id));
            title.setHorizontalAlignment(JButton.LEADING);
            title.setContentAreaFilled(false);
            title.setBorderPainted(false);
            title.getAccessibleContext().setAccessibleName("Select " + kind.label);
            if (isReference(kind)) title.setToolTipText("Double-click to open " + kind.label);
            title.setBorder(BorderFactory.createEmptyBorder(4, 0, 3, 0));
            WorkbenchTheme.heading(title, 13f);
            add(title, BorderLayout.NORTH);
            summary.setFont(NetworkLayout.EDGE_FONT);
            summary.putClientProperty("html.disable", true);
            summary.setVerticalAlignment(JLabel.TOP);
            WorkbenchTheme.style(summary, theme -> summary.setForeground(theme.muted));
            add(summary, BorderLayout.CENTER);
            for (int input = 0; input < kind.inputs.size(); input++) {
                int index = input;
                ports.add(new PortButton(index, node.inputs().get(index), null, null, () -> attach(id, index)));
            }
            for (var outlet : node.outlets()) {
                var definition = outlet.definition();
                ports.add(new PortButton(-1, outlet.port(), definition, outlet.wire(), () -> canvas.armWire(id, definition.id())));
            }
            audioActions = kind.ui.exportOnTile() ? new JPanel(new BorderLayout()) : null;
            if (audioActions != null) {
                audioActions.setOpaque(false);
                add(audioActions, BorderLayout.SOUTH);
            }
            refreshAudioAction();
            var handles = List.of(this, title, summary);
            canvas.moveBlock(this, handles, event -> {
                select(id);
                if (!ready()) return false;
                if (event.getComponent() != title) canvas.requestFocusInWindow();
                return true;
            }, point -> {
                if (!ready()) return;
                int left = Math.clamp(point.x, 0, Workflow.MAX_ROUTE_COORDINATE);
                int top = Math.clamp(point.y, 0, Workflow.MAX_ROUTE_COORDINATE);
                if (left == getX() && top == getY()) return;
                if (moveStart == null) moveStart = editState();
                workflow.update(workflow.block(id).moveTo(left, top));
                setLocation(left, top);
                placePorts();
                canvas.routed = false;
                canvas.resizeCanvas();
                changed.run();
            }, () -> {
                if (moveStart == null) return;
                var before = moveStart;
                moveStart = null;
                canvas.routed = canvas.layout.placed(workflow.snapshot().blocks());
                canvas.rerouteFixedBlocks();
                canvas.resizeCanvas();
                remember(before, "Move block");
            });
            if (isReference(kind)) for (var handle : handles) handle.addMouseListener(new MouseAdapter() {
                @Override public void mouseClicked(MouseEvent event) {
                    if (event.getClickCount() == 2 && SwingUtilities.isLeftMouseButton(event)) openReferencedDocument(id);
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
                DiagramStyle.block(g, getWidth(), getHeight(), id.equals(selected), title.getModel().isRollover(), title.isFocusOwner());
                if (id.equals(activeBlock)) {
                    g.setColor(WorkbenchTheme.current().text);
                    g.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    int angle = (int) (System.nanoTime() % 1_000_000_000L * 360 / 1_000_000_000L);
                    g.drawArc(getWidth() - 24, 11, 12, 12, -angle, 245);
                }
            } finally { g.dispose(); }
        }

        Point anchor(ElkPort port) {
            var slot = canvas.fixedPortSlots.getOrDefault(port, port);
            return new Point(getX() + (int) Math.round(slot.getX()), getY() + (int) Math.round(slot.getY()));
        }

        void placePorts() {
            for (var port : ports) {
                var anchor = port.anchor();
                port.setBounds(anchor.x - PORT_RADIUS, anchor.y - PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS);
            }
        }

        private void refreshSummary() {
            var text = id.equals(activeBlock) ? "Running…" : description();
            summary.setText(text);
            summary.setToolTipText(text);
            repaint();
        }

        private void refreshAudioAction() {
            refreshSummary();
            if (audioActions == null) return;
            audioActions.removeAll();
            var result = ready() ? cached.get(id) : null;
            var audio = result == null ? null : result.samples();
            var export = button(kind == WorkflowCatalog.EXPORT_WAV ? "Export WAV…" : "Export…", () -> export(id, audio));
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

            PortButton(int input, ElkPort geometry, Workflow.Port outlet, Workflow.Wire branch, Runnable action) {
                canvas.super(outlet != null);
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
                        : kind.outputs.size() > 1 ? "Output " + outputName(workflow.block(id), outlet) : "Output";
                String destination = "";
                if (branch != null && node.outlets().size() > 1) {
                    var target = workflow.block(branch.to());
                    destination = " · " + target.kind().label + " · " + WorkflowEditor.inputName(target, branch.input());
                }
                putClientProperty("html.disable", true);
                setToolTipText(role + " · " + type.label + destination + (input < 0 ? " · Drag or click to connect" : ""));
                getAccessibleContext().setAccessibleName(kind.label + " " + role + " " + type.label + destination);
                addActionListener(event -> action.run());
            }

            Tile owner() { return Tile.this; }

            Point anchor() { return Tile.this.anchor(geometry); }

            String inputName() { return WorkflowEditor.inputName(workflow.block(id), input); }

            @Override void startWire(Point point) { canvas.startWire(this, point); }
            @Override void moveWire(Point point) { canvas.moveWire(this, point); }
            @Override void finishWire(Point point, boolean onPort) { canvas.finishWire(this, point, onPort); }

            @Override protected void paintComponent(Graphics graphics) {
                var g = (Graphics2D) graphics.create();
                try {
                    DiagramStyle.antialias(g);
                    var theme = WorkbenchTheme.current();
                    boolean compatible = canvas.compatible(this);
                    boolean snapped = canvas.wireDrag != null && canvas.wireDrag.target() == this;
                    boolean highlighted = id.equals(selected) || compatible || getModel().isRollover() || isFocusOwner();
                    boolean connected = input < 0 ? connectedOutlet : workflow.incoming(id, input) != null;
                    boolean active = outlet != null && source != null && id.equals(source.block()) && outlet.id().equals(source.port())
                            && (canvas.wireDrag == null || canvas.wireDrag.origin() == this);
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
