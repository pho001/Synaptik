package io.github.pho001.synaptik.extensions.workbench;

import com.formdev.flatlaf.FlatClientProperties;
import com.formdev.flatlaf.icons.FlatAbstractIcon;
import com.formdev.flatlaf.util.SystemInfo;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.help.WorkbenchHelp;
import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.notebook.NotebookEditor;
import io.github.pho001.synaptik.extensions.workbench.notebook.NotebookFile;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowEditor;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowHelp;
import java.awt.Component;
import java.awt.Dialog;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Graphics2D;
import java.awt.Toolkit;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import javax.swing.AbstractAction;
import javax.swing.Action;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JDialog;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JMenu;
import javax.swing.JMenuBar;
import javax.swing.JMenuItem;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JTabbedPane;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.filechooser.FileNameExtensionFilter;

/** One window with notebook, workflow and model documents. */
final class WorkbenchWindow {
    private static final System.Logger LOG = System.getLogger(WorkbenchWindow.class.getName());
    private static final FlatAbstractIcon WORKFLOW_ICON = new FlatAbstractIcon(16, 16, null) {
        @Override protected void paintIcon(Component component, Graphics2D g) {
            g.setColor(WorkbenchTheme.current().text);
            g.drawRect(1, 5, 4, 5);
            g.drawRect(10, 1, 4, 5);
            g.drawRect(10, 9, 4, 5);
            g.drawLine(5, 7, 8, 7);
            g.drawLine(8, 3, 8, 11);
            g.drawLine(8, 3, 10, 3);
            g.drawLine(8, 11, 10, 11);
        }
    };
    private static final FlatAbstractIcon MODEL_ICON = new FlatAbstractIcon(16, 16, null) {
        @Override protected void paintIcon(Component component, Graphics2D g) {
            g.setColor(WorkbenchTheme.current().text);
            g.drawRect(2, 1, 11, 3);
            g.drawRect(2, 6, 11, 3);
            g.drawRect(2, 11, 11, 3);
        }
    };
    private final JFrame frame = new JFrame("Synaptik Workbench");
    private final JTabbedPane tabs = new JTabbedPane(JTabbedPane.TOP, JTabbedPane.SCROLL_TAB_LAYOUT);
    private final ArrayList<Tab> documents = new ArrayList<>();
    private final JFileChooser files = new JFileChooser();
    private final Path sessionFile = WorkbenchSession.userFile();
    // JShell evaluation captures process stdout, so all tabs evaluate on the same thread.
    private final ExecutorService worker = Executors.newSingleThreadExecutor(
            Thread.ofPlatform().daemon().name("workbench-java").factory());
    private final int shortcut = Toolkit.getDefaultToolkit().getMenuShortcutKeyMaskEx();
    private final Action saveAction = new AbstractAction("Save") {
        @Override public void actionPerformed(ActionEvent event) { saveActive(false); }
    };
    private final JMenuItem saveAs = menuItem("Save As…", KeyEvent.VK_S, shortcut | KeyEvent.SHIFT_DOWN_MASK,
            () -> saveActive(true));
    private final JMenuItem export = new JMenuItem("Export ONNX…");
    private boolean exporting;
    private final JMenuItem close = menuItem("Close Tab", KeyEvent.VK_W, shortcut, this::closeTab);
    private final JMenuItem runCell = menuItem("Run Cell", KeyEvent.VK_ENTER, KeyEvent.SHIFT_DOWN_MASK,
            () -> withActive(NotebookEditor::runActiveCell));
    private final JMenuItem newCell = menuItem("New Code Cell", NotebookEditor.ADD_CELL_KEY, NotebookEditor.NOTEBOOK_SHORTCUT_MODIFIERS,
            () -> withActive(NotebookEditor::addCodeCell));
    private final JMenuItem deleteCell = menuItem("Delete Cell…", NotebookEditor.DELETE_CELL_KEY, NotebookEditor.NOTEBOOK_SHORTCUT_MODIFIERS,
            () -> withActive(NotebookEditor::deleteActiveCell));
    private final JMenu notebookMenu = new JMenu("Notebook");
    private final JMenu workflowMenu = new JMenu("Workflow");
    private final JMenuItem runWorkflow = new JMenuItem("Run Workflow");
    private final JMenuItem undoWorkflow = new JMenuItem("Undo");
    private final JMenuItem redoWorkflow = new JMenuItem("Redo");
    private final JMenuItem restart = menuItem(NotebookEditor.RESTART_LABEL, NotebookEditor.RESTART_KEY,
            NotebookEditor.NOTEBOOK_SHORTCUT_MODIFIERS, () -> withActive(workbench -> workbench.runAll(true)));
    private WorkbenchHelp help;
    private JDialog helpDialog;
    private int untitled;
    private boolean restoringSession;

    WorkbenchWindow() {
        tabs.getAccessibleContext().setAccessibleName("Workbench tabs");
        saveAction.putValue(Action.ACCELERATOR_KEY, KeyStroke.getKeyStroke(KeyEvent.VK_S, shortcut));
        saveAction.putValue(Action.SHORT_DESCRIPTION, "Save the current document (" + (SystemInfo.isMacOS ? "⌘S" : "Ctrl+S") + ")");
        runWorkflow.addActionListener(event -> {
            if (editingDocument() instanceof WorkflowEditor workflow) workflow.run();
        });
        undoWorkflow.addActionListener(event -> {
            if (editingDocument() instanceof WorkflowEditor workflow) workflow.undo();
        });
        redoWorkflow.addActionListener(event -> {
            if (editingDocument() instanceof WorkflowEditor workflow) workflow.redo();
        });
        tabs.putClientProperty(FlatClientProperties.TABBED_PANE_TAB_CLOSABLE, true);
        tabs.putClientProperty(FlatClientProperties.TABBED_PANE_TAB_CLOSE_TOOLTIPTEXT, "Close tab");
        tabs.putClientProperty(FlatClientProperties.TABBED_PANE_TAB_CLOSE_CALLBACK, (IntConsumer) this::closeTab);
        tabs.putClientProperty(FlatClientProperties.TABBED_PANE_TRAILING_COMPONENT, stylePicker());
        tabs.addChangeListener(event -> updateTitles());
        frame.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);
        frame.addWindowListener(new WindowAdapter() {
            @Override public void windowClosing(WindowEvent event) { closeWindow(); }
        });
        frame.setJMenuBar(menuBar());
        frame.setContentPane(tabs);
        frame.setMinimumSize(new Dimension(900, 620));
        frame.setSize(1180, 790);
        frame.setLocationByPlatform(true);
    }

    void show() {
        frame.setVisible(true);
        try {
            var session = WorkbenchSession.read(sessionFile);
            if (!session.tabs().isEmpty()) {
                restore(session);
                return;
            }
        } catch (IOException error) {
            LOG.log(System.Logger.Level.WARNING, "Could not read the previous Workbench session", error);
        }
        newNotebook();
    }

    private void restore(WorkbenchSession session) {
        restoringSession = true;
        new SwingWorker<List<PendingTab>, Void>() {
            @Override protected List<PendingTab> doInBackground() {
                var pending = new ArrayList<PendingTab>();
                for (var tab : session.tabs().stream().distinct().toList()) {
                    var file = tab.path();
                    try {
                        if (Files.isRegularFile(file))
                            pending.add(new PendingTab(file, readTab(file.toRealPath(), tab.repair())));
                    } catch (NoSuchFileException missing) {
                        // The file disappeared during restoration.
                    } catch (IOException | RuntimeException error) {
                        LOG.log(System.Logger.Level.WARNING, "Could not restore tab " + file, error);
                    }
                }
                return pending;
            }

            @Override protected void done() {
                restoringSession = false;
                if (!frame.isDisplayable()) return;
                var selectedByUser = active();
                WorkbenchDocument savedSelection = null;
                try {
                    for (var pending : get()) {
                        try {
                            var existing = opened(pending.file());
                            if (existing == null) {
                                pending.open().run();
                                existing = active();
                            }
                            if (pending.file().equals(session.selected())) savedSelection = existing;
                        } catch (IOException | RuntimeException error) {
                            LOG.log(System.Logger.Level.WARNING, "Could not restore tab " + pending.file(), error);
                        }
                    }
                } catch (ExecutionException error) {
                    LOG.log(System.Logger.Level.WARNING, "Could not restore the Workbench session", error.getCause());
                } catch (InterruptedException stopped) {
                    Thread.currentThread().interrupt();
                }
                var selection = selectedByUser != null ? selectedByUser : savedSelection;
                if (documents.isEmpty()) newNotebook();
                else if (selection != null) tabs.setSelectedComponent(tabFor(selection).document().view());
                else tabs.setSelectedIndex(0);
            }
        }.execute();
    }

    private JMenuBar menuBar() {
        var bar = new JMenuBar();
        var file = new JMenu("File");
        file.setMnemonic(KeyEvent.VK_F);
        file.add(menuItem("New Notebook", KeyEvent.VK_N, shortcut, this::newNotebook));
        file.add(menuItem("New Workflow", KeyEvent.VK_N, shortcut | KeyEvent.SHIFT_DOWN_MASK, this::newWorkflow));
        var newModel = new JMenuItem("New Model…");
        newModel.addActionListener(event -> newModel());
        file.add(newModel);
        file.add(menuItem("Open…", KeyEvent.VK_O, shortcut, this::open));
        file.addSeparator();
        file.add(new JMenuItem(saveAction));
        file.add(saveAs);
        export.addActionListener(event -> exportOnnx());
        file.add(export);
        file.addSeparator();
        file.add(close);
        if (!SystemInfo.isMacOS) {
            file.addSeparator();
            file.add(menuItem("Exit", KeyEvent.VK_Q, shortcut, this::closeWindow));
        }
        bar.add(file);

        notebookMenu.setMnemonic(KeyEvent.VK_N);
        notebookMenu.add(runCell);
        notebookMenu.add(newCell);
        notebookMenu.add(deleteCell);
        notebookMenu.addSeparator();
        notebookMenu.add(restart);
        bar.add(notebookMenu);
        workflowMenu.add(runWorkflow);
        workflowMenu.addSeparator();
        workflowMenu.add(undoWorkflow);
        workflowMenu.add(redoWorkflow);
        bar.add(workflowMenu);

        var helpMenu = new JMenu("Help");
        var contents = new JMenuItem("Workbench Help");
        contents.addActionListener(event -> showHelp(WorkbenchHelp.CONTENTS));
        helpMenu.add(contents);
        helpMenu.add(menuItem("Help for Current Context", KeyEvent.VK_F1, 0,
                () -> showHelp(helpTopic(editingDocument()))));
        bar.add(helpMenu);
        return bar;
    }

    static String helpTopic(WorkbenchDocument document) {
        if (document instanceof WorkflowEditor workflow) {
            var selected = workflow.selectedBlockTypeId();
            return selected == null ? WorkbenchHelp.WORKFLOW : selected;
        }
        if (document instanceof NotebookEditor) return WorkbenchHelp.NOTEBOOK;
        if (document instanceof ModelEditor) return WorkbenchHelp.MODEL;
        return WorkbenchHelp.CONTENTS;
    }

    private void showHelp(String topic) {
        if (helpDialog == null) {
            help = new WorkbenchHelp(WorkflowHelp.topics());
            helpDialog = new JDialog(frame, "Workbench Help", false);
            helpDialog.setContentPane(help);
            helpDialog.setSize(760, 600);
            helpDialog.setLocationRelativeTo(frame);
        }
        help.open(topic);
        helpDialog.setVisible(true);
        helpDialog.toFront();
    }

    private JPanel stylePicker() {
        var picker = new JPanel(new FlowLayout(FlowLayout.TRAILING, 8, 2));
        picker.setOpaque(false);
        var styles = new JComboBox<>(WorkbenchTheme.values());
        styles.setSelectedItem(WorkbenchTheme.current());
        var label = new JLabel("Style");
        label.setLabelFor(styles);
        styles.addActionListener(event -> {
            if (styles.getSelectedItem() instanceof WorkbenchTheme theme) {
                theme.applyTo(frame.getRootPane());
                SwingUtilities.updateComponentTreeUI(files);
                if (helpDialog != null) {
                    SwingUtilities.updateComponentTreeUI(helpDialog);
                    help.refreshAppearance();
                }
            }
        });
        picker.add(label);
        picker.add(styles);
        return picker;
    }

    private void newNotebook() {
        add(NotebookFile.create(""), null, "Untitled " + ++untitled);
    }

    private void newWorkflow() {
        add(workflowEditor(new Workflow(), null), "Untitled " + ++untitled);
    }

    private void newModel() {
        var editor = ModelEditor.promptNewModel(frame, this::updateTitles);
        if (editor != null) add(configureModelEditor(editor), "Untitled model " + ++untitled);
    }

    private void replaceNetwork(ModelEditor original) {
        try {
            var draft = original.replacementDraft(this::updateTitles);
            var path = original.path() == null ? original.source() : original.path();
            add(configureModelEditor(draft), path == null ? "Untitled model " + ++untitled : stem(name(path)) + "-new");
        } catch (IllegalArgumentException | IllegalStateException error) {
            showError("Could not replace network", new IOException(error.getMessage(), error));
        }
    }

    private void add(NotebookFile document, Path path, String name) {
        add(new NotebookEditor(document, path, worker, this::updateTitles), name);
    }

    private void add(WorkbenchDocument document, String name) {
        document.installSaveAction(saveAction);
        documents.add(new Tab(document, name));
        tabs.addTab("", document instanceof WorkflowEditor ? WORKFLOW_ICON : document instanceof ModelEditor ? MODEL_ICON : null,
                document.view());
        tabs.setSelectedComponent(document.view());
        updateTitles();
    }

    private void open() {
        files.setDialogTitle("Open Workbench Document");
        files.setFileFilter(new FileNameExtensionFilter("Notebooks, workflows and models", "ipynb", "json", "synmodel", "synrun", "onnx"));
        var repair = new JCheckBox("Keep ONNX batch dynamic");
        files.setAccessory(repair);
        try {
            if (files.showOpenDialog(frame) != JFileChooser.APPROVE_OPTION) return;
            openDocument(files.getSelectedFile().toPath(), repair.isSelected());
        } catch (IOException error) {
            showError("Could not open document", error);
        } finally {
            files.setAccessory(null);
        }
    }

    void openDocument(Path file) throws IOException { openDocument(file, false); }

    private void openDocument(Path file, boolean repair) throws IOException {
        var path = file.toRealPath();
        var existing = opened(path, ModelFile.isOnnx(path));
        if (existing != null && sameImport(existing, path, repair)) {
            tabs.setSelectedComponent(tabFor(existing).document().view());
            return;
        }
        if (ModelEditor.accepts(path)) openModel(null, null, path, null, repair);
        else readTab(path, false).run();
    }

    static boolean sameImport(WorkbenchDocument document, Path path, boolean repair) {
        return !ModelFile.isOnnx(path) || document instanceof ModelEditor editor && editor.repairsOnnxBatch() == repair;
    }

    private Runnable readTab(Path path, boolean repair) throws IOException {
        var title = name(path);
        if (title.toLowerCase(Locale.ROOT).endsWith(Workflow.EXTENSION)) {
            var workflow = Workflow.read(path);
            return () -> add(workflowEditor(workflow, path), title);
        }
        if (ModelEditor.accepts(path)) {
            var model = ModelEditor.readSource(path, repair);
            return () -> add(modelEditor(path, model, Map.of()), title);
        }
        var notebook = NotebookFile.read(path);
        return () -> add(notebook, path, title);
    }

    private WorkflowEditor workflowEditor(Workflow graph, Path path) {
        return new WorkflowEditor(graph, path, worker, this::updateTitles, this::openReference);
    }

    private void openReference(WorkflowEditor parent, Workflow.Block block) {
        if (block.loadsModel()) {
            if (block.file().isBlank()) showInline(parent, modelEditor(null, null, Map.of()), null);
            else openModel(parent, block, parent.referencePath(block), null, block.repairsOnnxBatch());
            return;
        }
        try {
            var path = parent.referencePath(block).toRealPath();
            if (opened(path) != null) throw new IOException("This workflow is already open.");
            showInline(parent, workflowEditor(Workflow.read(path), path), path);
        } catch (IOException error) {
            showError("Could not open subworkflow", error);
        }
    }

    private void showInline(WorkflowEditor parent, WorkbenchDocument document, Path source) {
        document.installSaveAction(saveAction);
        var parentName = new Tab(parent, tabFor(parent).name()).documentName();
        var title = source == null ? "Model" : new Tab(document, name(source)).documentName();
        parent.showInline(document, parentName, title, () -> {
            var active = parent.inlineDocument();
            if (active != null && confirmClose(new Tab(active, parent.inlineTitle()))) parent.backFromInline();
        });
    }

    private ModelEditor modelEditor(Path path, ModelEditor.Source loaded, Map<Integer, ModelEditor.InputFeatures> features) {
        return configureModelEditor(loaded == null ? new ModelEditor(this::updateTitles)
                : new ModelEditor(path, loaded, this::updateTitles, features));
    }

    private ModelEditor configureModelEditor(ModelEditor editor) {
        editor.chooseSourceWith(() -> chooseModelSource(editor));
        editor.replaceNetworkWith(() -> replaceNetwork(editor));
        return editor;
    }

    private void chooseModelSource(ModelEditor editor) {
        var tab = tabFor(editor);
        var open = tab.openDocuments();
        int index = open.indexOf(editor);
        var parent = index > 0 ? (WorkflowEditor) open.get(index - 1) : null;
        var block = parent == null ? null : parent.modelReference(editor);
        if (parent != null && block == null) return;
        var current = editor.path() == null ? editor.source() : editor.path();
        var directory = current == null && parent != null ? parent.path() : current;
        var picker = directory == null ? new JFileChooser(files.getCurrentDirectory())
                : new JFileChooser(directory.toAbsolutePath().getParent().toFile());
        picker.setDialogTitle(current == null ? "Choose Model" : "Change Model Source");
        picker.setAcceptAllFileFilterUsed(false);
        picker.setFileFilter(new FileNameExtensionFilter("Models (*.synmodel, *.onnx)", "synmodel", "onnx"));
        var repair = new JCheckBox("Keep ONNX batch dynamic",
                block == null ? editor.repairsOnnxBatch() : block.repairsOnnxBatch());
        picker.setAccessory(repair);
        if (picker.showOpenDialog(frame) != JFileChooser.APPROVE_OPTION) return;
        var file = picker.getSelectedFile().toPath();
        try {
            var selected = file.toRealPath();
            if (!ModelEditor.accepts(selected)) throw new IOException("Choose a .synmodel or .onnx file.");
            if (current != null && Files.exists(current) && Files.isSameFile(current, selected)
                    && sameImport(editor, selected, repair.isSelected())) return;
            editor.loadingSource(true);
            openModel(parent, block, selected, editor, repair.isSelected());
        } catch (IOException error) {
            showError("Could not open model", error);
        }
    }

    private void openModel(WorkflowEditor parent, Workflow.Block block, Path file, ModelEditor replacing, boolean repair) {
        var inputs = parent == null ? null : parent.modelInputSources(block.id());
        new javax.swing.SwingWorker<ModelEditor.Source, Void>() {
            private Path path;
            private Map<Integer, ModelEditor.InputFeatures> features = Map.of();

            @Override protected ModelEditor.Source doInBackground() throws IOException {
                path = file.toRealPath();
                var loaded = ModelEditor.readSource(path, repair);
                if (inputs != null)
                    features = inputs.apply(loaded.artifact().program().inputNames());
                return loaded;
            }

            @Override protected void done() {
                try {
                    if (!frame.isDisplayable()) return;
                    if (replacing != null) {
                        if (findTab(replacing) == null || parent != null && parent.modelReference(replacing) == null) return;
                        replaceModel(parent, replacing, path, get(), features);
                        return;
                    }
                    if (parent != null && !parent.canShowReference(block)) return;
                    var loaded = get();
                    if (parent != null) {
                        showInline(parent, modelEditor(path, loaded, features), path);
                        return;
                    }
                    var existing = opened(path, ModelFile.isOnnx(path));
                    if (existing == null) add(modelEditor(path, loaded, features), name(path));
                    else {
                        tabs.setSelectedComponent(tabFor(existing).document().view());
                        if (existing instanceof ModelEditor model && !sameImport(model, path, repair))
                            replaceModel(null, model, path, loaded, features);
                    }
                } catch (ExecutionException error) {
                    var cause = error.getCause();
                    showError("Could not open model", new IOException(cause.getMessage(), cause));
                } catch (IOException error) {
                    showError("Could not open model", error);
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                } finally {
                    if (replacing != null) replacing.loadingSource(false);
                }
            }

        }.execute();
    }

    private void replaceModel(WorkflowEditor parent, ModelEditor previous, Path path, ModelEditor.Source loaded,
                              Map<Integer, ModelEditor.InputFeatures> features) {
        var tab = tabFor(previous);
        var current = previous.path() == null ? previous.source() : previous.path();
        var name = current == null ? "Model" : name(current);
        if (!confirmSave(previous, name)) return;
        var replacement = modelEditor(path, loaded, features);
        replacement.installSaveAction(saveAction);
        if (parent != null) {
            if (!parent.replaceInlineModel(previous, replacement, path)) replacement.close();
        } else {
            int index = documents.indexOf(tab);
            if (index < 0) {
                replacement.close();
                return;
            }
            documents.set(index, new Tab(replacement, name(path)));
            tabs.setComponentAt(index, replacement.view());
            previous.close();
            updateTitles();
        }
    }

    private void exportOnnx() {
        if (!(editingDocument() instanceof ModelEditor editor) || exporting) return;
        ModelArtifact snapshot;
        try {
            snapshot = editor.exportSnapshot();
        } catch (IOException error) {
            showError("Could not export ONNX", error);
            return;
        }
        var picker = new JFileChooser(files.getCurrentDirectory());
        picker.setDialogTitle("Export ONNX");
        picker.setFileFilter(new FileNameExtensionFilter("ONNX model (*.onnx)", "onnx"));
        var source = editor.path() != null ? editor.path() : editor.source();
        if (source != null) picker.setSelectedFile(source.resolveSibling(stem(name(source)) + ".onnx").toFile());
        var domain = new JCheckBox("Allow Synaptik operators");
        var inference = new JCheckBox("Inference only");
        var options = new JPanel(new java.awt.GridLayout(0, 1));
        options.add(domain);
        options.add(inference);
        picker.setAccessory(options);
        if (picker.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) return;
        Path target;
        try {
            target = ModelEditor.exportTarget(picker.getSelectedFile().toPath());
        } catch (IOException error) {
            showError("Could not export ONNX", error);
            return;
        }
        boolean replace = Files.exists(target);
        if (replace && JOptionPane.showConfirmDialog(frame, "Replace " + name(target) + "?",
                "Export ONNX", JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
        var profile = new Onnx.ExportOptions(domain.isSelected(), inference.isSelected());
        exporting = true;
        export.setEnabled(false);
        new SwingWorker<Onnx.ExportResult, Void>() {
            @Override protected Onnx.ExportResult doInBackground() throws IOException {
                return ModelEditor.exportOnnx(target, snapshot, profile, replace);
            }

            @Override protected void done() {
                exporting = false;
                updateTitles();
                if (!frame.isDisplayable()) return;
                try {
                    var omitted = get().omittedPhases();
                    for (var tab : documents) for (var document : tab.openDocuments())
                        if (document instanceof WorkflowEditor workflow) workflow.sourceSaved(target);
                    var message = "Exported " + name(target);
                    if (!omitted.isEmpty()) message += "\nOmitted phases: " + String.join(", ", omitted);
                    JOptionPane.showMessageDialog(frame, message, "Export ONNX", JOptionPane.INFORMATION_MESSAGE);
                } catch (ExecutionException error) {
                    var cause = error.getCause();
                    showError("Could not export ONNX", new IOException(cause.getMessage(), cause));
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                }
            }
        }.execute();
    }

    private void saveActive(boolean choosePath) {
        var active = editingDocument();
        if (active != null) save(active, choosePath);
    }

    private boolean save(WorkbenchDocument workbench, boolean choosePath) {
        Path target = workbench.path();
        boolean workflow = workbench instanceof WorkflowEditor;
        var source = modelSource(workbench);
        var model = workbench instanceof ModelEditor editor ? editor : null;
        if (model != null && !model.hasModel()) return false;
        if (!choosePath && target != null && (workflow || model != null) && !workbench.needsSave()) return true;
        String suffix = model != null ? ModelEditor.EXTENSION : workflow ? Workflow.EXTENSION : ".ipynb";
        try {
            if (target == null || choosePath) {
                files.setDialogTitle(model != null ? "Save Model" : workflow ? "Save Workflow" : "Save Java Notebook");
                files.resetChoosableFileFilters();
                files.setFileFilter(model != null ? new FileNameExtensionFilter("Synaptik model (*.synmodel)", "synmodel")
                        : workflow ? new FileNameExtensionFilter("Workflow (*.workflow.json)", "json")
                        : new FileNameExtensionFilter("Jupyter notebook (*.ipynb)", "ipynb"));
                files.setSelectedFile(target == null
                        ? source == null ? new File(files.getCurrentDirectory(), documents.get(tabs.getSelectedIndex()).name() + suffix)
                                : source.resolveSibling(stem(name(source)) + "-edited" + suffix).toFile()
                        : target.toFile());
                if (files.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) return false;
                target = files.getSelectedFile().toPath().toAbsolutePath().normalize();
                var filename = name(target).toLowerCase(Locale.ROOT);
                if (!filename.endsWith(suffix))
                    target = target.resolveSibling(target.getFileName() + suffix);
                if (Files.exists(target)) {
                    if (Files.isDirectory(target)) throw new IOException("Choose a document file.");
                    target = target.toRealPath();
                }
                var existing = opened(target);
                if (existing != null && existing != workbench)
                    throw new IOException("This document is already open in another tab.");
                if (Files.exists(target) && !target.equals(workbench.path()) && JOptionPane.showConfirmDialog(frame,
                        "Replace " + name(target) + "?", "Save Document", JOptionPane.YES_NO_OPTION)
                        != JOptionPane.YES_OPTION) return false;
            }
            boolean sourceChanged = model != null || workbench instanceof WorkflowEditor editor
                    && (editor.computationChanged() || !target.equals(workbench.path()));
            workbench.save(target);
            var title = new Tab(workbench, name(target)).documentName();
            for (var tab : documents) for (var document : tab.openDocuments()) {
                if (document instanceof WorkflowEditor editor) {
                    if (model != null) editor.useSavedModel(model, target);
                    editor.updateInlineTitle(workbench, title);
                    if (sourceChanged) editor.sourceSaved(target);
                }
            }
            return true;
        } catch (IOException error) {
            showError("Could not save document", error);
            return false;
        }
    }

    private WorkbenchDocument opened(Path path) throws IOException { return opened(path, false); }

    private WorkbenchDocument opened(Path path, boolean standalone) throws IOException {
        for (var tab : documents) for (var workbench : tab.openDocuments()) {
            if (standalone && workbench != tab.document()) continue;
            Path existing = workbench.path();
            if (existing == null) existing = modelSource(workbench);
            if (existing != null && (path.equals(existing)
                    || Files.exists(path) && Files.exists(existing) && Files.isSameFile(path, existing)))
                return workbench;
        }
        return null;
    }

    private Tab tabFor(WorkbenchDocument document) {
        return java.util.Objects.requireNonNull(findTab(document));
    }

    private Tab findTab(WorkbenchDocument document) {
        return documents.stream().filter(tab -> tab.openDocuments().contains(document)).findFirst().orElse(null);
    }

    private void closeTab() {
        closeTab(tabs.getSelectedIndex());
    }

    private void closeTab(int index) {
        if (index < 0) return;
        var selected = tabs.getSelectedComponent();
        var tab = documents.get(index);
        if (!confirmClose(tab)) {
            tabs.setSelectedComponent(selected);
            return;
        }
        tab.document().close();
        documents.remove(index);
        tabs.removeTabAt(index);
        updateTitles();
    }

    private void closeWindow() {
        if (exporting) {
            JOptionPane.showMessageDialog(frame, "Wait for the ONNX export to finish before closing Workbench.");
            return;
        }
        for (var window : frame.getOwnedWindows())
            if (window instanceof Dialog dialog && dialog.isModal() && dialog.isShowing()) return;
        var selected = active();
        for (var tab : documents) {
            if (!confirmClose(tab)) return;
        }
        if (!restoringSession) saveSession(selected);
        for (var tab : documents) tab.document().close();
        worker.shutdown();
        frame.dispose();
    }

    private void saveSession(WorkbenchDocument selected) {
        var paths = new ArrayList<WorkbenchSession.Tab>();
        for (var tab : documents) {
            var path = documentFile(tab.document());
            if (path != null) paths.add(new WorkbenchSession.Tab(path,
                    tab.document() instanceof ModelEditor model && model.repairsOnnxBatch()));
        }
        try {
            new WorkbenchSession(paths, selected == null ? null : documentFile(selected)).write(sessionFile);
        } catch (IOException error) {
            LOG.log(System.Logger.Level.WARNING, "Could not save the Workbench session", error);
        }
    }

    private boolean confirmClose(Tab tab) {
        for (var document : tab.openDocuments().reversed()) {
            if (!document.needsSave()) continue;
            tabs.setSelectedComponent(tabFor(document).document().view());
            var source = modelSource(document);
            String title = document == tab.document() ? tab.title() : new Tab(document, source == null ? "" : name(source)).title();
            if (!confirmSave(document, title)) return false;
        }
        return true;
    }

    private boolean confirmSave(WorkbenchDocument document, String title) {
        if (!document.needsSave()) return true;
        int choice = JOptionPane.showOptionDialog(frame, "Save changes to " + title + "?",
                "Unsaved Document", JOptionPane.DEFAULT_OPTION, JOptionPane.QUESTION_MESSAGE, null,
                new String[]{"Save", "Discard", "Cancel"}, "Save");
        return choice == 1 || choice == 0 && save(document, false);
    }

    private WorkbenchDocument active() {
        int index = tabs.getSelectedIndex();
        return index < 0 || index >= documents.size() ? null : documents.get(index).document();
    }

    private WorkbenchDocument editingDocument() {
        int index = tabs.getSelectedIndex();
        return index < 0 || index >= documents.size() ? null : documents.get(index).openDocuments().getLast();
    }

    private void withActive(Consumer<NotebookEditor> action) {
        if (active() instanceof NotebookEditor workbench) action.accept(workbench);
    }

    private void updateTitles() {
        for (int i = 0; i < tabs.getTabCount() && i < documents.size(); i++) {
            var tab = documents.get(i);
            var open = tab.openDocuments();
            for (var document : open) if (document instanceof WorkflowEditor editor) editor.refreshInlineTitle();
            boolean dirty = open.stream().anyMatch(WorkbenchDocument::needsSave);
            tabs.setTitleAt(i, (tab.title() + (dirty ? " *" : "")).replace('<', '‹'));
            var path = tab.document().path();
            if (path == null) path = modelSource(tab.document());
            tabs.setToolTipTextAt(i, path == null ? null : path.toString());
        }
        var active = editingDocument();
        boolean selected = active != null;
        boolean documentAvailable = selected && (!(active instanceof ModelEditor editor) || editor.hasModel());
        saveAction.setEnabled(documentAvailable);
        saveAs.setEnabled(documentAvailable);
        export.setEnabled(!exporting && documentAvailable && active instanceof ModelEditor);
        close.setEnabled(selected);
        var notebook = active instanceof NotebookEditor workbench ? workbench : null;
        var workflow = active instanceof WorkflowEditor editor ? editor : null;
        notebookMenu.setVisible(notebook != null);
        workflowMenu.setVisible(workflow != null);
        newCell.setEnabled(notebook != null);
        runCell.setEnabled(notebook != null && notebook.canRunCell());
        deleteCell.setEnabled(notebook != null && notebook.canDeleteCell());
        restart.setEnabled(notebook != null && notebook.canRestartAndRunAll());
        runWorkflow.setEnabled(workflow != null && workflow.canRun());
        undoWorkflow.setEnabled(workflow != null && workflow.canUndo());
        redoWorkflow.setEnabled(workflow != null && workflow.canRedo());
    }

    private void showError(String title, IOException error) {
        var message = new javax.swing.JTextArea(error.getMessage());
        message.setEditable(false);
        message.setOpaque(false);
        JOptionPane.showMessageDialog(frame, message, title, JOptionPane.ERROR_MESSAGE);
    }

    private static JMenuItem menuItem(String label, int key, int modifiers, Runnable action) {
        var item = new JMenuItem(label);
        item.setAccelerator(KeyStroke.getKeyStroke(key, modifiers));
        item.addActionListener(event -> action.run());
        return item;
    }

    private static String name(Path path) { return path.getFileName().toString(); }

    private static Path modelSource(WorkbenchDocument document) {
        return document instanceof ModelEditor model ? model.source() : null;
    }

    private static Path documentFile(WorkbenchDocument document) {
        var path = document.path() == null ? modelSource(document) : document.path();
        return path == null ? null : path.toAbsolutePath().normalize();
    }

    private static String stem(String name) {
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }

    private record PendingTab(Path file, Runnable open) {}

    private record Tab(WorkbenchDocument document, String name) {
        List<WorkbenchDocument> openDocuments() {
            var open = new ArrayList<WorkbenchDocument>();
            for (var current = document; current != null;) {
                open.add(current);
                current = current instanceof WorkflowEditor editor ? editor.inlineDocument() : null;
            }
            return open;
        }

        String documentName() {
            var title = document.path() == null ? name : WorkbenchWindow.name(document.path());
            return document instanceof WorkflowEditor && title.toLowerCase(Locale.ROOT).endsWith(Workflow.EXTENSION)
                    ? title.substring(0, title.length() - Workflow.EXTENSION.length()) : title;
        }

        String title() {
            var title = documentName();
            if (document instanceof WorkflowEditor) return title + " · Workflow";
            if (modelSource(document) != null) return stem(title) + " · Model";
            return title;
        }
    }
}
