package io.github.pho001.synaptik.extensions.workbench;

import com.formdev.flatlaf.FlatClientProperties;
import com.formdev.flatlaf.util.SystemInfo;
import java.awt.Dialog;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Toolkit;
import java.awt.event.KeyEvent;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import javax.swing.JComboBox;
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
import javax.swing.filechooser.FileNameExtensionFilter;

/** One window with independent notebook documents and JShell sessions. */
final class NotebookWindow {
    private final JFrame frame = new JFrame("Synaptik Workbench");
    private final JTabbedPane tabs = new JTabbedPane(JTabbedPane.TOP, JTabbedPane.SCROLL_TAB_LAYOUT);
    private final ArrayList<Tab> documents = new ArrayList<>();
    private final JFileChooser files = new JFileChooser();
    // JShell evaluation captures process stdout, so all tabs evaluate on the same thread.
    private final ExecutorService worker = Executors.newSingleThreadExecutor(
            Thread.ofPlatform().daemon().name("workbench-java").factory());
    private final int shortcut = Toolkit.getDefaultToolkit().getMenuShortcutKeyMaskEx();
    private final JMenuItem save = menuItem("Save", KeyEvent.VK_S, shortcut, () -> saveActive(false));
    private final JMenuItem saveAs = menuItem("Save As…", KeyEvent.VK_S, shortcut | KeyEvent.SHIFT_DOWN_MASK,
            () -> saveActive(true));
    private final JMenuItem close = menuItem("Close Tab", KeyEvent.VK_W, shortcut, this::closeTab);
    private final JMenuItem runCell = menuItem("Run Cell", KeyEvent.VK_ENTER, KeyEvent.SHIFT_DOWN_MASK,
            () -> withActive(Workbench::runActiveCell));
    private final JMenuItem newCell = menuItem("New Code Cell", Workbench.ADD_CELL_KEY, Workbench.NOTEBOOK_SHORTCUT_MODIFIERS,
            () -> withActive(Workbench::addCodeCell));
    private final JMenuItem deleteCell = menuItem("Delete Cell…", Workbench.DELETE_CELL_KEY, Workbench.NOTEBOOK_SHORTCUT_MODIFIERS,
            () -> withActive(Workbench::deleteActiveCell));
    private final JMenuItem restart = menuItem(Workbench.RESTART_LABEL, Workbench.RESTART_KEY,
            Workbench.NOTEBOOK_SHORTCUT_MODIFIERS, () -> withActive(workbench -> workbench.runAll(true)));
    private int untitled;

    NotebookWindow() {
        files.setFileFilter(new FileNameExtensionFilter("Jupyter notebooks (*.ipynb)", "ipynb"));
        tabs.getAccessibleContext().setAccessibleName("Notebook tabs");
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
        var demo = add(NotebookFile.create(Workbench.PLOT_DEMO, Workbench.MODEL_DEMO), null, "Examples");
        frame.setVisible(true);
        demo.runAll(false);
    }

    private JMenuBar menuBar() {
        var bar = new JMenuBar();
        var file = new JMenu("File");
        file.setMnemonic(KeyEvent.VK_F);
        file.add(menuItem("New Notebook", KeyEvent.VK_N, shortcut, this::newNotebook));
        file.add(menuItem("Open…", KeyEvent.VK_O, shortcut, this::open));
        file.addSeparator();
        file.add(save);
        file.add(saveAs);
        file.addSeparator();
        file.add(close);
        if (!SystemInfo.isMacOS) {
            file.addSeparator();
            file.add(menuItem("Exit", KeyEvent.VK_Q, shortcut, this::closeWindow));
        }
        bar.add(file);

        var notebook = new JMenu("Notebook");
        notebook.setMnemonic(KeyEvent.VK_N);
        notebook.add(runCell);
        notebook.add(newCell);
        notebook.add(deleteCell);
        notebook.addSeparator();
        notebook.add(restart);
        bar.add(notebook);

        return bar;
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
            }
        });
        picker.add(label);
        picker.add(styles);
        return picker;
    }

    private void newNotebook() {
        add(NotebookFile.create(""), null, "Untitled " + ++untitled);
    }

    private Workbench add(NotebookFile document, Path path, String name) {
        var workbench = new Workbench(document, path, worker, this::updateTitles);
        documents.add(new Tab(workbench, name));
        tabs.addTab("", workbench.view());
        tabs.setSelectedComponent(workbench.view());
        updateTitles();
        return workbench;
    }

    private void open() {
        files.setDialogTitle("Open Java Notebook");
        if (files.showOpenDialog(frame) != JFileChooser.APPROVE_OPTION) return;
        try {
            Path path = files.getSelectedFile().toPath().toRealPath();
            var existing = opened(path);
            if (existing == null) add(NotebookFile.read(path), path, name(path));
            else tabs.setSelectedComponent(existing.view());
        } catch (IOException error) {
            showError("Could not open notebook", error);
        }
    }

    private void saveActive(boolean choosePath) {
        var active = active();
        if (active != null) save(active, choosePath);
    }

    private boolean save(Workbench workbench, boolean choosePath) {
        Path target = workbench.path();
        try {
            if (target == null || choosePath) {
                files.setDialogTitle("Save Java Notebook");
                files.setSelectedFile(target == null
                        ? new File(files.getCurrentDirectory(), documents.get(tabs.getSelectedIndex()).name() + ".ipynb")
                        : target.toFile());
                if (files.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) return false;
                target = files.getSelectedFile().toPath().toAbsolutePath().normalize();
                if (!target.toString().toLowerCase(Locale.ROOT).endsWith(".ipynb"))
                    target = target.resolveSibling(target.getFileName() + ".ipynb");
                if (Files.exists(target)) {
                    if (Files.isDirectory(target)) throw new IOException("Choose a notebook file.");
                    target = target.toRealPath();
                }
                var existing = opened(target);
                if (existing != null && existing != workbench)
                    throw new IOException("This notebook is already open in another tab.");
                if (Files.exists(target) && !target.equals(workbench.path()) && JOptionPane.showConfirmDialog(frame,
                        "Replace " + name(target) + "?", "Save Notebook", JOptionPane.YES_NO_OPTION)
                        != JOptionPane.YES_OPTION) return false;
            }
            workbench.save(target);
            return true;
        } catch (IOException error) {
            showError("Could not save notebook", error);
            return false;
        }
    }

    private Workbench opened(Path path) throws IOException {
        for (var document : documents) {
            var workbench = document.workbench();
            Path existing = workbench.path();
            if (existing != null && (path.equals(existing)
                    || Files.exists(path) && Files.exists(existing) && Files.isSameFile(path, existing)))
                return workbench;
        }
        return null;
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
        tab.workbench().close();
        documents.remove(index);
        tabs.removeTabAt(index);
        updateTitles();
    }

    private void closeWindow() {
        for (var window : frame.getOwnedWindows())
            if (window instanceof Dialog dialog && dialog.isModal() && dialog.isShowing()) return;
        for (var tab : documents) {
            if (!confirmClose(tab)) return;
        }
        for (var tab : documents) tab.workbench().close();
        worker.shutdown();
        frame.dispose();
    }

    private boolean confirmClose(Tab tab) {
        var workbench = tab.workbench();
        if (!workbench.needsSave()) return true;
        tabs.setSelectedComponent(workbench.view());
        int choice = JOptionPane.showOptionDialog(frame, "Save changes to " + tab.title() + "?",
                "Unsaved Notebook", JOptionPane.DEFAULT_OPTION, JOptionPane.QUESTION_MESSAGE, null,
                new String[]{"Save", "Discard", "Cancel"}, "Save");
        return choice == 1 || choice == 0 && save(workbench, false);
    }

    private Workbench active() {
        int index = tabs.getSelectedIndex();
        return index < 0 || index >= documents.size() ? null : documents.get(index).workbench();
    }

    private void withActive(Consumer<Workbench> action) {
        var workbench = active();
        if (workbench != null) action.accept(workbench);
    }

    private void updateTitles() {
        for (int i = 0; i < tabs.getTabCount() && i < documents.size(); i++) {
            var tab = documents.get(i);
            tabs.setTitleAt(i, (tab.title() + (tab.workbench().needsSave() ? " *" : "")).replace('<', '‹'));
            if (tab.workbench().path() != null) tabs.setToolTipTextAt(i, tab.workbench().path().toString());
        }
        var workbench = active();
        boolean selected = workbench != null;
        save.setEnabled(selected);
        saveAs.setEnabled(selected);
        close.setEnabled(selected);
        newCell.setEnabled(selected);
        runCell.setEnabled(selected && workbench.canRunCell());
        deleteCell.setEnabled(selected && workbench.canDeleteCell());
        restart.setEnabled(selected && workbench.canRestartAndRunAll());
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

    private record Tab(Workbench workbench, String name) {
        String title() { return workbench.path() == null ? name : NotebookWindow.name(workbench.path()); }
    }
}
