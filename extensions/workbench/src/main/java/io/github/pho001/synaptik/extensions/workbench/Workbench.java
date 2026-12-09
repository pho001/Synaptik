package io.github.pho001.synaptik.extensions.workbench;

import com.formdev.flatlaf.FlatClientProperties;
import com.formdev.flatlaf.icons.FlatAbstractIcon;
import com.formdev.flatlaf.util.SystemInfo;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Audio;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.FrequencyInput;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Network;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Heatmap;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Plot;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.PoleZero;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Spectrogram;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.WavInput;
import io.github.pho001.synaptik.extensions.workbench.NotebookSession.ParameterHint;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Desktop;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Image;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.RenderingHints;
import java.awt.desktop.QuitStrategy;
import java.awt.event.ActionEvent;
import java.awt.event.FocusAdapter;
import java.awt.event.FocusEvent;
import java.awt.event.HierarchyBoundsAdapter;
import java.awt.event.HierarchyEvent;
import java.awt.event.KeyAdapter;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.ImageIcon;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTabbedPane;
import javax.swing.JTextArea;
import javax.swing.JViewport;
import javax.swing.KeyStroke;
import javax.swing.Popup;
import javax.swing.PopupFactory;
import javax.swing.Scrollable;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.text.BadLocationException;
import javax.swing.text.JTextComponent;

final class Workbench implements WorkbenchDocument {
    static final int ADD_CELL_KEY = KeyEvent.VK_ENTER;
    static final int DELETE_CELL_KEY = KeyEvent.VK_D;
    static final int RESTART_KEY = KeyEvent.VK_R;
    static final int NOTEBOOK_SHORTCUT_MODIFIERS = KeyEvent.SHIFT_DOWN_MASK
            | (SystemInfo.isMacOS ? KeyEvent.META_DOWN_MASK : KeyEvent.CTRL_DOWN_MASK);
    static final String RESTART_LABEL = "Restart & Run All";

    static final String PLOT_DEMO = """
            // ReLU response
            var x = IntStream.rangeClosed(-24, 24)
                    .mapToDouble(i -> i / 8.0).toArray();
            var y = Arrays.stream(x).map(v -> Math.max(0, v)).toArray();
            plot("ReLU response", x, y);
            """;
    static final String MODEL_DEMO = """
            // Residual network
            var hidden = Model.builder().input(DataType.FLOAT32, 1, 6)
                    .named("projection").linear(6).named("activation").relu().build();
            var residual = Model.builder().input(DataType.FLOAT32, 1, 6)
                    .residual("hidden", hidden).build();
            var model = residual.withInspection(residual.layers(),
                    residual.structure().children().getFirst());
            show(model);
            """;

    private static final FlatAbstractIcon TRASH_ICON = new FlatAbstractIcon(16, 16, null) {
        @Override protected void paintIcon(Component component, Graphics2D graphics) {
            styleActionIcon(component, graphics);
            graphics.drawRect(6, 2, 4, 2);
            graphics.drawLine(2, 4, 14, 4);
            graphics.drawRoundRect(4, 4, 8, 10, 2, 2);
            graphics.drawLine(7, 7, 7, 11);
            graphics.drawLine(9, 7, 9, 11);
        }
    };
    private static final FlatAbstractIcon RESTART_ICON = new FlatAbstractIcon(16, 16, null) {
        @Override protected void paintIcon(Component component, Graphics2D graphics) {
            styleActionIcon(component, graphics);
            graphics.drawArc(2, 2, 12, 12, 35, 285);
            graphics.drawPolyline(new int[]{13, 13, 10}, new int[]{1, 5, 5}, 3);
            graphics.fillPolygon(new int[]{7, 7, 10}, new int[]{5, 11, 8}, 3);
        }
    };
    private static final FlatAbstractIcon HOURGLASS_ICON = new FlatAbstractIcon(18, 18, null) {
        @Override protected void paintIcon(Component component, Graphics2D graphics) {
            styleActionIcon(component, graphics);
            graphics.setColor(WorkbenchTheme.current().text);
            long phase = Math.floorMod(System.nanoTime() / 1_000_000, 1_000);
            graphics.rotate(Math.PI * Math.clamp((phase - 750) / 250.0, 0, 1), 9, 9);
            graphics.drawLine(4, 3, 14, 3);
            graphics.drawLine(4, 15, 14, 15);
            graphics.drawPolyline(new int[]{5, 5, 13, 13}, new int[]{3, 5, 13, 15}, 4);
            graphics.drawPolyline(new int[]{13, 13, 5, 5}, new int[]{3, 5, 13, 15}, 4);
            graphics.fillPolygon(new int[]{6, 12, 9}, new int[]{14, 14, 11}, 3);
        }
    };
    private static final Font CODE_FONT = new Font(Font.MONOSPACED, Font.PLAIN, 13);
    private static final Font EXECUTION_FONT = new Font(Font.MONOSPACED, Font.PLAIN, 12);
    private static final javax.swing.border.Border CELL_PADDING = BorderFactory.createEmptyBorder(9, 11, 11, 11);
    private static final String ICON_HOVER_STYLE = "toolbar.hoverBackground: $ToggleButton.selectedBackground";

    private final JPanel root = new JPanel(new BorderLayout());
    private final JPanel notebook = new NotebookPane();
    private final JPanel consoleDock = new JPanel(new BorderLayout());
    private final JTabbedPane consoleFigures = new JTabbedPane();
    private final NotebookOutput transcript = new NotebookOutput(true);
    private final Consumer<String> consoleStream = streamTo(this::appendConsole);
    private final JavaEditor command = new JavaEditor("", 1, 0);
    private final JLabel status = new JLabel("Ready");
    private final JButton restart = iconButton("", RESTART_LABEL, shortcutTooltip(RESTART_LABEL, RESTART_KEY),
            () -> runAll(true));
    private final ArrayList<Cell> cells = new ArrayList<>();
    private final NotebookFile document;
    private final ExecutorService worker;
    private final Runnable changed;
    private Path path;
    private NotebookSession session;
    private boolean running;
    private boolean consoleAtLineStart = true;
    private Cell activeCell;
    private Cell runningCell;
    private final Timer hourglass = new Timer(40, event -> {
        if (runningCell != null) runningCell.execution.repaint();
    });
    private boolean dirty;
    private volatile boolean closed;
    private int executionCount;
    private long previewPixels = 16_000_000;

    public static void main(String[] args) {
        if (SystemInfo.isMacOS) {
            System.setProperty("apple.laf.useScreenMenuBar", "true");
            System.setProperty("apple.awt.application.name", "Synaptik Workbench");
        }
        SwingUtilities.invokeLater(() -> {
            if (Desktop.isDesktopSupported()) {
                var desktop = Desktop.getDesktop();
                if (desktop.isSupported(Desktop.Action.APP_QUIT_STRATEGY))
                    desktop.setQuitStrategy(QuitStrategy.CLOSE_ALL_WINDOWS);
            }
            WorkbenchTheme.CLEAN.install();
            new NotebookWindow().show();
        });
    }

    Workbench(NotebookFile document, Path path, ExecutorService worker, Runnable changed) {
        this.document = document;
        this.path = path;
        this.worker = worker;
        this.changed = changed;
        WorkbenchTheme.style(status, theme -> status.setForeground(theme.muted));
        var toolbar = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        toolbar.setOpaque(false);
        toolbar.add(status);
        restart.setIcon(RESTART_ICON);
        toolbar.add(restart);
        var header = new JPanel(new BorderLayout());
        WorkbenchTheme.style(header, theme -> header.setBorder(
                BorderFactory.createCompoundBorder(BorderFactory.createMatteBorder(0, 0, 1, 0, theme.rule),
                        BorderFactory.createEmptyBorder(5, 14, 5, 14))));
        header.add(toolbar, BorderLayout.EAST);
        root.add(header, BorderLayout.NORTH);

        notebook.setLayout(new BoxLayout(notebook, BoxLayout.Y_AXIS));
        WorkbenchTheme.style(notebook, theme -> notebook.setBackground(theme.workspace));
        notebook.setBorder(BorderFactory.createEmptyBorder(15, 15, 4, 15));
        var footer = new JPanel(new BorderLayout()) {
            @Override protected void paintComponent(Graphics graphics) {
                paintCellSurface(this, graphics, false);
            }

            @Override public Dimension getMaximumSize() {
                return new Dimension(Integer.MAX_VALUE, getPreferredSize().height);
            }
        };
        footer.setOpaque(false);
        footer.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        footer.setBorder(CELL_PADDING);
        var add = iconButton("[+]", "Add code cell", shortcutTooltip("Add code cell below", ADD_CELL_KEY), this::addCodeCell);
        add.setFont(EXECUTION_FONT);
        add.setHorizontalAlignment(SwingConstants.LEADING);
        add.putClientProperty(FlatClientProperties.STYLE,
                ICON_HOVER_STYLE + "; toolbar.spacingInsets: 1,0,1,0; toolbar.margin: 3,0,3,5");
        footer.add(add, BorderLayout.WEST);
        notebook.add(footer);
        document.cells().forEach(this::addCell);
        executionCount = cells.stream().mapToInt(Cell::executionCount).max().orElse(0);
        if (!cells.isEmpty()) activeCell = cells.getFirst();
        var editors = new JScrollPane(notebook);
        editors.setBorder(BorderFactory.createEmptyBorder());
        consoleDock.add(console(), BorderLayout.CENTER);
        consoleFigures.setPreferredSize(new Dimension(300, 310));
        editors.setMinimumSize(new Dimension(420, 0));
        consoleDock.setMinimumSize(new Dimension(300, 0));
        root.add(new NotebookSplitPane(editors, consoleDock), BorderLayout.CENTER);
    }

    private JPanel console() {
        var panel = new JPanel(new BorderLayout(0, 9));
        panel.setBorder(BorderFactory.createEmptyBorder(13, 14, 14, 14));
        var heading = new JPanel(new BorderLayout());
        heading.setOpaque(false);
        var title = new JLabel("Java Shell");
        WorkbenchTheme.heading(title, 15f);
        heading.add(title, BorderLayout.WEST);
        var keys = new JLabel("Enter runs · Tab completes");
        keys.setFont(keys.getFont().deriveFont(11f));
        WorkbenchTheme.style(keys, theme -> keys.setForeground(theme.muted));
        heading.add(keys, BorderLayout.EAST);
        panel.add(heading, BorderLayout.NORTH);
        transcript.setFocusable(false);
        transcript.setBorder(BorderFactory.createEmptyBorder(7, 9, 7, 9));
        panel.add(codeScroll(transcript), BorderLayout.CENTER);
        styleCode(command, true);
        command.getDocument().putProperty("filterNewlines", Boolean.TRUE);
        command.setToolTipText("Java expression");
        command.getAccessibleContext().setAccessibleName("Java shell command");
        bind(command, "ENTER", () -> {
            if (running || command.getText().isBlank()) return;
            String source = command.getText();
            command.setText("");
            finishConsoleLine();
            appendConsole("› " + source + "\n");
            submit(() -> renderConsole(evaluate(source, consoleStream)));
        });
        bind(command, "shift ENTER", this::runActiveCell);
        new EditorCompletion(command);
        var input = codeScroll(command);
        input.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
        input.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_NEVER);
        panel.add(input, BorderLayout.SOUTH);
        return panel;
    }

    private Cell addCell(JsonObject data) {
        String source = NotebookFile.source(data);
        boolean code = NotebookFile.isCode(data);
        int rows = Math.clamp((int) source.lines().count(), 6, 12);
        var editor = code ? new JavaEditor(source, rows, 48) : new JTextArea(source, rows, 48);
        styleCode(editor, false);
        editor.setTabSize(4);
        var cell = new Cell(editor, data);
        if (code) new EditorCompletion(editor);
        editor.getDocument().addDocumentListener(new DocumentListener() {
            @Override public void insertUpdate(DocumentEvent event) { edited(); }
            @Override public void removeUpdate(DocumentEvent event) { edited(); }
            @Override public void changedUpdate(DocumentEvent event) { edited(); }

            private void edited() {
                if (code) cell.updateTitle();
                markDirty();
            }
        });
        var output = cell.output;
        output.setLayout(new BoxLayout(output, BoxLayout.Y_AXIS));
        output.setOpaque(false);
        output.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        var results = cell.results;
        results.setLayout(new BoxLayout(results, BoxLayout.Y_AXIS));
        results.setOpaque(false);
        results.add(output);
        WorkbenchTheme.style(results, theme -> results.setBorder(
                BorderFactory.createMatteBorder(1, 0, 0, 0, theme.rule)));
        output.setVisible(false);
        results.setVisible(false);
        cells.add(cell);
        cell.number(cells.size());
        var heading = new JPanel(new BorderLayout(8, 0));
        heading.setOpaque(false);
        cell.title.setFont(cell.title.getFont().deriveFont(Font.BOLD, 13f));
        heading.add(cell.title, BorderLayout.CENTER);
        var actions = new JPanel(new BorderLayout(6, 0));
        actions.setOpaque(false);
        actions.add(cell.delete, BorderLayout.EAST);
        heading.add(actions, BorderLayout.EAST);
        var focus = new FocusAdapter() {
            @Override public void focusGained(FocusEvent event) { activate(cell); }
        };
        editor.addFocusListener(focus);
        var select = new MouseAdapter() {
            @Override public void mousePressed(MouseEvent event) { focus(cell); }
        };
        heading.addMouseListener(select);
        cell.title.addMouseListener(select);
        cell.addMouseListener(select);
        if (code) {
            cell.execution.setFont(EXECUTION_FONT);
            WorkbenchTheme.style(cell.execution, theme -> cell.execution.setForeground(theme.muted));
            cell.updateExecution();
            heading.add(cell.execution, BorderLayout.WEST);
            cell.execution.addMouseListener(select);
            cell.run.addFocusListener(focus);
            actions.add(cell.run, BorderLayout.CENTER);
            bind(editor, "shift ENTER", this::runActiveCell);
            showSavedOutputs(cell);
        }
        cell.add(heading, BorderLayout.NORTH);
        cell.add(codeScroll(editor), BorderLayout.CENTER);
        cell.add(results, BorderLayout.SOUTH);
        int footerIndex = notebook.getComponentCount() - 1;
        notebook.add(cell, footerIndex);
        notebook.add(cell.spacer, footerIndex + 1);
        notebook.revalidate();
        return cell;
    }

    void addCodeCell() {
        var cell = addCell(document.addCode(""));
        markDirty();
        focus(cell);
    }

    boolean canRunCell() {
        return canDeleteCell() && NotebookFile.isCode(activeCell.data);
    }

    boolean canDeleteCell() {
        return activeCell != null && !running;
    }

    boolean canRestartAndRunAll() {
        return !running;
    }

    void runActiveCell() {
        if (canRunCell()) runCell(activeCell);
    }

    void deleteActiveCell() {
        deleteCell(activeCell);
    }

    private void deleteCell(Cell cell) {
        if (cell == null || running) return;
        int index = cells.indexOf(cell);
        if (index < 0) return;
        if (cell.hasContent()) {
            var choices = new String[]{"Delete", "Cancel"};
            int choice = JOptionPane.showOptionDialog(root,
                    "Delete " + cell.title.getText() + " (cell " + (index + 1) + ") and its outputs?", "Delete Cell",
                    JOptionPane.DEFAULT_OPTION, JOptionPane.WARNING_MESSAGE, null, choices, choices[1]);
            if (choice != 0) return;
        }

        document.removeCell(index);
        cells.remove(index);
        notebook.remove(cell);
        notebook.remove(cell.spacer);
        for (int i = index; i < cells.size(); i++) cells.get(i).number(i + 1);
        markDirty();
        if (cells.isEmpty()) activate(null);
        else focus(activeCell == cell ? cells.get(Math.min(index, cells.size() - 1)) : activeCell);
        notebook.revalidate();
        notebook.repaint();
    }

    private void activate(Cell cell) {
        if (cell == activeCell) return;
        var previous = activeCell;
        activeCell = cell;
        if (previous != null) previous.repaint();
        if (cell != null) cell.repaint();
        changed.run();
    }

    private void focus(Cell cell) {
        activate(cell);
        SwingUtilities.invokeLater(() -> {
            notebook.scrollRectToVisible(cell.getBounds());
            cell.editor.requestFocusInWindow();
        });
    }

    private void runCell(Cell cell) {
        if (running) return;
        String source = cell.editor.getText();
        showExecuting(cell);
        submit(() -> renderCell(evaluateCell(source, cell, true), cell, true, true));
    }

    void runAll(boolean track) {
        runBatch(cells, track, true);
    }

    private void runAfter(Cell cell) {
        int index = cells.indexOf(cell);
        if (index >= 0) runBatch(cells.subList(index + 1, cells.size()), true, false);
    }

    private void runBatch(List<Cell> requested, boolean track, boolean resetSession) {
        if (running) return;
        var pending = requested.stream().filter(cell -> NotebookFile.isCode(cell.data))
                .map(cell -> new Pending(cell.editor.getText(), cell)).toList();
        for (var item : pending) {
            var cell = item.cell();
            NotebookFile.clear(cell.data);
            cell.updateExecution();
            cell.evaluation = null;
            cell.output.removeAll();
            cell.output.setVisible(false);
            cell.results.setVisible(false);
        }
        if (track) markDirty();
        if (resetSession) {
            executionCount = 0;
            consoleFigures.removeAll();
            consoleDock.remove(consoleFigures);
            consoleDock.revalidate();
            consoleDock.repaint();
            transcript.setText("");
            consoleAtLineStart = true;
        }
        submit(() -> {
            if (resetSession) {
                if (session != null) session.close();
                session = null;
            }
            for (var cell : pending) {
                if (closed) break;
                SwingUtilities.invokeLater(() -> {
                    if (!closed) showExecuting(cell.cell());
                });
                var evaluation = evaluateCell(cell.source(), cell.cell(), false);
                renderCell(evaluation, cell.cell(), track, !evaluation.ok());
                if (!evaluation.ok()) break;
            }
        });
    }

    private NotebookSession.Evaluation evaluateCell(String source, Cell cell, boolean revealOutput) {
        return evaluate(source, streamTo(text -> appendLiveOutput(cell, text, revealOutput)));
    }

    private NotebookSession.Evaluation evaluate(String source, Consumer<String> output) {
        try {
            if (session == null) session = new NotebookSession();
            return session.evaluate(source, output);
        } catch (RuntimeException | LinkageError error) {
            output.accept(error + "\n");
            return new NotebookSession.Evaluation(false, error.toString(), List.of());
        }
    }

    private void submit(Runnable action) {
        if (running) return;
        setRunning(true);
        worker.execute(() -> {
            try {
                if (!closed) action.run();
            } catch (RuntimeException error) {
                consoleStream.accept(error + "\n");
            } finally {
                SwingUtilities.invokeLater(() -> setRunning(false));
            }
        });
    }

    private void setRunning(boolean running) {
        this.running = running;
        if (!running) showExecuting(null);
        restart.setEnabled(!running);
        cells.forEach(cell -> {
            cell.run.setEnabled(!running);
            cell.delete.setEnabled(!running);
        });
        status.setText(running ? "Running Java…" : "Ready");
        if (!closed) changed.run();
    }

    private void showExecuting(Cell cell) {
        if (runningCell == cell) return;
        if (runningCell != null) runningCell.updateExecution();
        runningCell = cell;
        if (cell == null) {
            hourglass.stop();
        } else {
            cell.execution.setText(null);
            cell.execution.setIcon(HOURGLASS_ICON);
            cell.execution.getAccessibleContext().setAccessibleName("Cell running");
            hourglass.start();
        }
    }

    private void renderCell(NotebookSession.Evaluation evaluation, Cell cell, boolean track, boolean revealOutput) {
        SwingUtilities.invokeLater(() -> {
            if (closed) return;
            cell.evaluation = evaluation;
            cell.data.addProperty("execution_count", ++executionCount);
            if (runningCell == cell) showExecuting(null);
            else cell.updateExecution();
            if (cell.liveOutput != null) {
                cell.results.remove(cell.liveOutput);
                cell.liveOutput = null;
            }
            setCellOutput(cell.output, evaluation, () -> !closed && !running && cells.contains(cell), () -> runAfter(cell));
            if (evaluation.ok() && !cell.output.isVisible()) {
                addOutputText(cell.output, "Done");
                cell.output.setVisible(true);
            }
            cell.results.setVisible(cell.output.isVisible());
            if (track || path != null) markDirty();
            notebook.revalidate();
            notebook.repaint();
            if (revealOutput) reveal(cell.results);
        });
    }

    private void appendLiveOutput(Cell cell, String text, boolean revealOutput) {
        boolean first = cell.liveOutput == null;
        if (first) {
            cell.liveOutput = outputText();
            cell.output.setVisible(false);
            cell.results.add(cell.liveOutput);
            cell.results.setVisible(true);
        }
        cell.liveOutput.append(text);
        if (first && revealOutput && activeCell == cell) reveal(cell.results);
    }

    private static void reveal(JComponent output) {
        SwingUtilities.invokeLater(() -> {
            if (output.isShowing()) output.scrollRectToVisible(new Rectangle(0, 0, 1, Math.min(64, output.getHeight())));
        });
    }

    static void setCellOutput(JPanel output, NotebookSession.Evaluation evaluation) {
        setCellOutput(output, evaluation, () -> true, () -> {});
    }

    private static void setCellOutput(JPanel output, NotebookSession.Evaluation evaluation,
                                      BooleanSupplier ready, Runnable apply) {
        output.removeAll();
        addOutputText(output, evaluation.text());
        for (var figure : evaluation.figures()) {
            var component = Figures.render(figure, ready, apply);
            component.setAlignmentX(JComponent.LEFT_ALIGNMENT);
            output.add(component);
        }
        output.setVisible(output.getComponentCount() > 0);
    }

    private static void addOutputText(JPanel output, String value) {
        if (value.isBlank()) return;
        var text = outputText();
        text.append(value.stripTrailing());
        output.add(text);
    }

    private static NotebookOutput outputText() {
        var text = new NotebookOutput(false);
        text.setBorder(BorderFactory.createEmptyBorder(6, 4, 2, 4));
        text.setAlignmentX(JComponent.LEFT_ALIGNMENT);
        return text;
    }

    private void showSavedOutputs(Cell cell) {
        for (var stored : NotebookFile.outputs(cell.data)) {
            try {
                var output = stored.getAsJsonObject();
                var audio = NotebookFile.audioPreview(output);
                if (audio != null) {
                    var player = Figures.render(audio);
                    player.setAlignmentX(JComponent.LEFT_ALIGNMENT);
                    cell.output.add(player);
                    continue;
                }
                var image = NotebookFile.preview(output, previewPixels);
                boolean displayed = image != null;
                if (displayed) {
                    previewPixels -= (long) image.getWidth() * image.getHeight();
                    Image preview = image.getWidth() > 660
                            ? image.getScaledInstance(660, -1, Image.SCALE_SMOOTH) : image;
                    var label = new JLabel(new ImageIcon(preview));
                    label.getAccessibleContext().setAccessibleName("Saved figure");
                    label.setAlignmentX(JComponent.LEFT_ALIGNMENT);
                    cell.output.add(label);
                }
                String text = NotebookFile.outputText(output);
                if (!displayed)
                    addOutputText(cell.output, text.isBlank() ? "Saved output. Run this cell to display it." : text);
            } catch (IOException | RuntimeException error) {
                addOutputText(cell.output, "Saved output could not be previewed. Run this cell to display it.");
            }
        }
        cell.output.setVisible(cell.output.getComponentCount() != 0);
        cell.results.setVisible(cell.output.isVisible());
    }

    @Override public JPanel view() { return root; }

    @Override public Path path() { return path; }

    @Override public boolean needsSave() {
        return path != null ? dirty : cells.stream().anyMatch(Cell::hasContent);
    }

    private void markDirty() {
        if (closed || dirty && path != null) return;
        dirty = true;
        changed.run();
    }

    @Override public void save(Path target) throws IOException {
        for (var cell : cells) {
            cell.data.addProperty("source", cell.editor.getText());
            if (cell.evaluation == null) continue;
            var outputs = new JsonArray();
            NotebookFile.addText(outputs, cell.evaluation.text(), cell.evaluation.ok());
            for (var figure : cell.output.getComponents()) {
                if (figure instanceof NotebookOutput) continue;
                if (figure instanceof AudioPlayer player) {
                    NotebookFile.addAudio(outputs, player.audio());
                    continue;
                }
                if (figure instanceof WavPicker picker) {
                    NotebookFile.addText(outputs, picker.savedText(), true);
                    continue;
                }
                var component = switch (figure) {
                    case NetworkDiagram diagram -> diagram.snapshotView();
                    case FrequencyPicker picker -> picker.snapshotView();
                    default -> figure;
                };
                if (component == null || component.getWidth() < 1 || component.getHeight() < 1) {
                    NotebookFile.addText(outputs, "Run this cell to regenerate its figure.", true);
                } else {
                    NotebookFile.addImage(outputs, capture(component));
                }
            }
            cell.data.add("outputs", outputs);
        }
        document.write(target);
        path = target;
        dirty = false;
        changed.run();
    }

    private static BufferedImage capture(java.awt.Component component) {
        int width = component.getWidth();
        int height = component.getHeight();
        double scale = Math.min(1, Math.min(1500.0 / width, 1100.0 / height));
        var image = new BufferedImage(Math.max(1, (int) (width * scale)), Math.max(1, (int) (height * scale)),
                BufferedImage.TYPE_INT_RGB);
        var graphics = image.createGraphics();
        try {
            graphics.scale(scale, scale);
            component.printAll(graphics);
            return image;
        } finally {
            graphics.dispose();
        }
    }

    @Override public void close() {
        closed = true;
        showExecuting(null);
        worker.execute(() -> {
            if (session != null) session.close();
            session = null;
        });
    }

    private Consumer<String> streamTo(Consumer<String> appendOnEdt) {
        var pending = new StringBuilder();
        return chunk -> {
            if (closed || chunk.isEmpty()) return;
            synchronized (pending) {
                if (pending.isEmpty()) SwingUtilities.invokeLater(() -> {
                    String text;
                    synchronized (pending) {
                        text = pending.toString();
                        pending.setLength(0);
                    }
                    if (!closed) appendOnEdt.accept(text);
                });
                pending.append(chunk);
            }
        };
    }

    private void appendConsole(String text) {
        if (closed || text.isEmpty()) return;
        transcript.append(text);
        consoleAtLineStart = text.endsWith("\n");
        transcript.setCaretPosition(transcript.getDocument().getLength());
    }

    private void finishConsoleLine() {
        if (!consoleAtLineStart) appendConsole("\n");
    }

    private void renderConsole(NotebookSession.Evaluation evaluation) {
        SwingUtilities.invokeLater(() -> {
            if (closed) return;
            finishConsoleLine();
            if (evaluation.text().isBlank()) appendConsole("Done\n");
            if (evaluation.figures().isEmpty()) return;
            for (var figure : evaluation.figures()) {
                String title = switch (figure) {
                    case Plot ignored -> "Plot";
                    case PlotLines ignored -> "Plot";
                    case NotebookDisplay.SpectrumComparison ignored -> "Spectrum comparison";
                    case NotebookDisplay.SignalMetrics ignored -> "Signal metrics";
                    case NotebookDisplay.ValuesTable table -> table.title();
                    case NotebookDisplay.ImagePreview preview -> preview.title();
                    case NotebookDisplay.FileOutput output -> output.title();
                    case PoleZero ignored -> "Pole–zero";
                    case Network ignored -> "Network";
                    case Spectrogram ignored -> "Spectrogram";
                    case Heatmap ignored -> "Heatmap";
                    case Audio audio -> audio.title();
                    case WavInput ignored -> "Stereo WAV";
                    case FrequencyInput input -> input.plot().title();
                };
                var scroll = new JScrollPane(Figures.render(figure));
                scroll.setBorder(BorderFactory.createEmptyBorder());
                scroll.getVerticalScrollBar().setUnitIncrement(20);
                int index = consoleFigures.indexOfTab(title);
                if (index < 0) consoleFigures.addTab(title, scroll);
                else consoleFigures.setComponentAt(index, scroll);
                consoleFigures.setSelectedComponent(scroll);
            }
            if (consoleFigures.getParent() == null) consoleDock.add(consoleFigures, BorderLayout.SOUTH);
            consoleDock.revalidate();
        });
    }

    private final class EditorCompletion {
        private final JTextComponent editor;
        private final JList<String> suggestions = new JList<>();
        private final JScrollPane menu = new JScrollPane(suggestions);
        private final JTextArea documentation = new JTextArea();
        private final JScrollPane documentationScroll = new JScrollPane(documentation);
        private final JPanel completionPopup = new JPanel(new BorderLayout());
        private final JList<String> parameters = new JList<>();
        private final JScrollPane parameterMenu = new JScrollPane(parameters);
        private final Timer timer = new Timer(180, event -> request(false));
        private final Timer documentationTimer = new Timer(140, event -> requestDocumentation());
        private WorkbenchTheme popupTheme = WorkbenchTheme.current();
        private Popup popup;
        private boolean selectingCompletion;
        private int requestId;
        private int anchor;
        private String completionInput;
        private int completionCursor;

        EditorCompletion(JTextComponent editor) {
            this.editor = editor;
            timer.setRepeats(false);
            documentationTimer.setRepeats(false);
            suggestions.setFocusable(false);
            menu.setFocusable(false);
            parameters.setFocusable(false);
            parameterMenu.setFocusable(false);
            suggestions.getAccessibleContext().setAccessibleName("Java completions");
            parameters.getAccessibleContext().setAccessibleName("Java parameter hints");
            documentation.setEditable(false);
            documentation.setFocusable(false);
            documentation.setLineWrap(true);
            documentation.setWrapStyleWord(true);
            documentation.setBorder(BorderFactory.createEmptyBorder(7, 9, 7, 9));
            documentation.getAccessibleContext().setAccessibleName("Java method Javadoc");
            documentationScroll.setFocusable(false);
            documentationScroll.setPreferredSize(new Dimension(440, 116));
            documentationScroll.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
            completionPopup.add(menu, BorderLayout.CENTER);
            completionPopup.add(documentationScroll, BorderLayout.SOUTH);
            suggestions.addListSelectionListener(event -> {
                if (!event.getValueIsAdjusting()) selectDocumentation();
            });
            var chooseSuggestion = new MouseAdapter() {
                @Override public void mouseClicked(MouseEvent event) { accept(); }
                @Override public void mouseMoved(MouseEvent event) {
                    int index = suggestions.locationToIndex(event.getPoint());
                    if (index >= 0 && suggestions.getCellBounds(index, index).contains(event.getPoint()))
                        suggestions.setSelectedIndex(index);
                }
            };
            suggestions.addMouseListener(chooseSuggestion);
            suggestions.addMouseMotionListener(chooseSuggestion);
            editor.setFocusTraversalKeysEnabled(false);
            bind(editor, "ctrl TAB", editor::transferFocus);
            bind(editor, "shift TAB", editor::transferFocusBackward);
            bind(editor, "TAB", () -> {
                if (!selectingCompletion) request(true);
                else accept();
            });
            bind(editor, "ctrl SPACE", () -> request(true));
            editor.getDocument().addDocumentListener(new DocumentListener() {
                @Override public void insertUpdate(DocumentEvent event) { edited(); }
                @Override public void removeUpdate(DocumentEvent event) { edited(); }
                @Override public void changedUpdate(DocumentEvent event) { edited(); }
            });
            editor.addCaretListener(event -> edited());
            editor.addFocusListener(new FocusAdapter() {
                @Override public void focusLost(FocusEvent event) {
                    timer.stop();
                    dismiss();
                }
            });
            editor.addHierarchyBoundsListener(new HierarchyBoundsAdapter() {
                @Override public void ancestorMoved(HierarchyEvent event) { dismiss(); }
                @Override public void ancestorResized(HierarchyEvent event) { dismiss(); }
            });
            editor.addKeyListener(new KeyAdapter() {
                @Override public void keyPressed(KeyEvent event) { handleMenuKey(event); }
            });
        }

        private void edited() {
            dismiss();
            timer.restart();
        }

        private void request(boolean manual) {
            timer.stop();
            if (running || !editor.isFocusOwner()) return;
            String text = editor.getText();
            int cursor = editor.getCaretPosition();
            int start = cursor;
            while (start > 0 && Character.isJavaIdentifierPart(text.charAt(start - 1))) start--;
            boolean complete = manual || (start > 0 && text.charAt(start - 1) == '.');
            boolean hasCall = cursor > 0 && text.lastIndexOf('(', cursor - 1) >= 0;
            if (!complete && !hasCall) return;
            int id = ++requestId;
            worker.execute(() -> {
                try {
                    if (closed) return;
                    if (session == null) session = new NotebookSession();
                    var completion = complete ? session.complete(text, cursor) : null;
                    boolean hasSuggestions = completion != null && !completion.suggestions().isEmpty();
                    var hints = hasCall && !hasSuggestions ? session.parameterHints(text, cursor) : List.<ParameterHint>of();
                    SwingUtilities.invokeLater(() -> {
                        if (id != requestId || running || !editor.isFocusOwner()) return;
                        if (!hasSuggestions && hints.isEmpty()) {
                            dismiss();
                            if (manual) status.setText("No Java suggestions");
                        } else {
                            status.setText("Ready");
                            if (hasSuggestions) showCompletion(text, cursor, completion);
                            else showParameters(cursor, hints);
                        }
                    });
                } catch (RuntimeException error) {
                    SwingUtilities.invokeLater(() -> {
                        if (id == requestId && !running) status.setText("Java completion failed");
                    });
                }
            });
        }

        private void showCompletion(String input, int cursor, NotebookSession.Completion completion) {
            anchor = completion.anchor();
            completionInput = input;
            completionCursor = cursor;
            suggestions.setListData(completion.suggestions().toArray(String[]::new));
            suggestions.setSelectedIndex(0);
            suggestions.setVisibleRowCount(Math.min(8, completion.suggestions().size()));
            documentationScroll.setVisible(completion.suggestions().stream().anyMatch(value -> value.contains("(")));
            show(cursor, completionPopup);
            selectDocumentation();
        }

        private void selectDocumentation() {
            if (!selectingCompletion || !documentationScroll.isVisible()) return;
            var value = suggestions.getSelectedValue();
            boolean method = value != null && value.contains("(");
            documentation.setText(method ? "Loading Javadoc…" : "");
            if (method) documentationTimer.restart();
            else documentationTimer.stop();
        }

        private void requestDocumentation() {
            if (!selectingCompletion || running || closed) return;
            var value = suggestions.getSelectedValue();
            if (value == null || !value.contains("(")) return;
            int id = requestId;
            String input = completionInput;
            int cursor = completionCursor;
            worker.execute(() -> {
                if (closed) return;
                String description;
                try {
                    var docs = session.methodDocumentation(input, cursor, value);
                    description = String.join("\n\n", docs.stream()
                            .map(doc -> doc.summary().isBlank() ? doc.signature() : doc.signature() + "\n" + doc.summary())
                            .toList());
                } catch (RuntimeException error) {
                    description = "";
                }
                String result = description.isBlank() ? "Javadoc unavailable." : description;
                SwingUtilities.invokeLater(() -> {
                    if (id == requestId && selectingCompletion && !running && value.equals(suggestions.getSelectedValue())) {
                        documentation.setText(result);
                        documentation.setCaretPosition(0);
                    }
                });
            });
        }

        private void showParameters(int cursor, List<ParameterHint> hints) {
            parameters.setListData(hints.stream().map(Workbench::formatParameterHint).toArray(String[]::new));
            parameters.setVisibleRowCount(Math.min(8, hints.size()));
            show(cursor, parameterMenu);
        }

        private void show(int cursor, JComponent content) {
            dismiss();
            if (popupTheme != WorkbenchTheme.current()) {
                SwingUtilities.updateComponentTreeUI(completionPopup);
                SwingUtilities.updateComponentTreeUI(parameterMenu);
                popupTheme = WorkbenchTheme.current();
            }
            try {
                var location = editor.modelToView2D(cursor);
                var point = new Point((int) location.getX(), (int) location.getMaxY());
                SwingUtilities.convertPointToScreen(point, editor);
                var size = content.getPreferredSize();
                var screen = editor.getGraphicsConfiguration().getBounds();
                int x = Math.max(screen.x, Math.min(point.x, screen.x + screen.width - size.width));
                int y = point.y + size.height <= screen.y + screen.height
                        ? point.y : point.y - size.height - (int) location.getHeight();
                popup = PopupFactory.getSharedInstance().getPopup(editor, content, x, y);
                selectingCompletion = content == completionPopup;
                popup.show();
            } catch (BadLocationException error) {
                throw new IllegalStateException(error);
            }
        }

        private void handleMenuKey(KeyEvent event) {
            if (event.getKeyCode() == KeyEvent.VK_ESCAPE) {
                if (popup != null) event.consume();
                timer.stop();
                dismiss();
                return;
            }
            if (!selectingCompletion) return;
            switch (event.getKeyCode()) {
                case KeyEvent.VK_ENTER -> {
                    if (event.isShiftDown()) {
                        dismiss();
                        return;
                    }
                    accept();
                }
                case KeyEvent.VK_UP, KeyEvent.VK_DOWN -> {
                    int offset = event.getKeyCode() == KeyEvent.VK_UP ? -1 : 1;
                    int next = Math.clamp(suggestions.getSelectedIndex() + offset, 0,
                            suggestions.getModel().getSize() - 1);
                    suggestions.setSelectedIndex(next);
                    suggestions.ensureIndexIsVisible(next);
                }
                default -> { return; }
            }
            event.consume();
        }

        private void accept() {
            String value = suggestions.getSelectedValue();
            if (!selectingCompletion || value == null) return;
            dismiss();
            String text = editor.getText();
            int end = editor.getCaretPosition();
            while (end < text.length() && Character.isJavaIdentifierPart(text.charAt(end))) end++;
            int parenthesis = value.indexOf('(');
            boolean existingCall = parenthesis >= 0 && end < text.length() && text.charAt(end) == '(';
            if (existingCall)
                value = value.substring(0, parenthesis);
            editor.select(anchor, end);
            editor.replaceSelection(value);
            if (existingCall) editor.setCaretPosition(editor.getCaretPosition() + 1);
            else if (!value.endsWith("(")) timer.stop();
        }

        private void dismiss() {
            requestId++;
            selectingCompletion = false;
            documentationTimer.stop();
            if (popup != null) {
                popup.hide();
                popup = null;
            }
        }
    }

    static String formatParameterHint(ParameterHint hint) {
        String signature = hint.signature();
        int start = signature.indexOf('(') + 1;
        int end = signature.indexOf(')', start);
        if (start == 0 || end <= start) return signature;
        int argument = 0;
        int typeDepth = 0;
        for (int i = start; i < end; i++) {
            char character = signature.charAt(i);
            if (character == '<') typeDepth++;
            else if (character == '>') typeDepth--;
            else if (character == ',' && typeDepth == 0) {
                if (argument == hint.activeParameter()) {
                    end = i;
                    break;
                }
                argument++;
                start = i + 1;
            }
        }
        if (argument != hint.activeParameter() && !signature.substring(start, end).contains("...")) return signature;
        while (start < end && Character.isWhitespace(signature.charAt(start))) start++;
        return "<html>" + escapeHtml(signature.substring(0, start)) + "<b>"
                + escapeHtml(signature.substring(start, end)) + "</b>" + escapeHtml(signature.substring(end)) + "</html>";
    }

    private static String escapeHtml(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

    private static JScrollPane codeScroll(JTextComponent editor) {
        var scroll = new JScrollPane(editor);
        WorkbenchTheme.style(scroll, theme -> scroll.setBorder(BorderFactory.createLineBorder(theme.rule)));
        return scroll;
    }

    private static void styleCode(JTextComponent editor, boolean console) {
        editor.setFont(CODE_FONT);
        WorkbenchTheme.style(editor, theme -> {
            editor.setForeground(theme.text);
            editor.setBackground(console ? theme.console : theme.code);
            editor.setCaretColor(theme.accent);
            editor.setSelectionColor(theme.selection);
            editor.setSelectedTextColor(theme.text);
            if (editor instanceof JavaEditor java) java.applySyntaxColors(theme);
        });
        editor.setBorder(BorderFactory.createEmptyBorder(7, 9, 7, 9));
    }

    private static void paintCellSurface(JPanel panel, Graphics graphics, boolean active) {
        var theme = WorkbenchTheme.current();
        var g = (Graphics2D) graphics.create();
        try {
            int width = panel.getWidth() - 1;
            int height = panel.getHeight() - 1;
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g.setColor(theme.surface);
            g.fillRoundRect(0, 0, width, height, theme.radius, theme.radius);
            if (active) {
                g.setColor(theme.accent);
                g.drawRoundRect(0, 0, width, height, theme.radius, theme.radius);
            }
            g.setColor(theme.rule);
            g.drawRoundRect(0, 0, width, height, theme.radius, theme.radius);
        } finally {
            g.dispose();
        }
    }

    @SuppressWarnings("serial")
    private static final class NotebookPane extends JPanel implements Scrollable {
        @Override public Dimension getPreferredScrollableViewportSize() {
            return getPreferredSize();
        }

        @Override public int getScrollableUnitIncrement(Rectangle visible, int orientation, int direction) {
            return 20;
        }

        @Override public int getScrollableBlockIncrement(Rectangle visible, int orientation, int direction) {
            int page = orientation == SwingConstants.VERTICAL ? visible.height : visible.width;
            return Math.max(20, page - 20);
        }

        @Override public boolean getScrollableTracksViewportWidth() {
            return true;
        }

        @Override public boolean getScrollableTracksViewportHeight() {
            return getParent() instanceof JViewport viewport && getPreferredSize().height < viewport.getHeight();
        }
    }

    @SuppressWarnings("serial")
    private final class Cell extends JPanel {
        private final JTextArea editor;
        private final JPanel output = new JPanel();
        private final JPanel results = new JPanel();
        private final JLabel title = new JLabel();
        private final JLabel execution = new JLabel();
        private final JButton run = iconButton("▶", "Run cell", "Run this cell · Shift+Enter", () -> {
            activate(this);
            runCell(this);
        });
        private final JButton delete = iconButton("", "Delete cell", shortcutTooltip("Delete cell", DELETE_CELL_KEY),
                () -> deleteCell(this));
        private final Component spacer = Box.createVerticalStrut(12);
        private final JsonObject data;
        private NotebookSession.Evaluation evaluation;
        private NotebookOutput liveOutput;

        Cell(JTextArea editor, JsonObject data) {
            super(new BorderLayout(0, 9));
            this.editor = editor;
            this.data = data;
            run.setEnabled(!running);
            delete.setIcon(TRASH_ICON);
            delete.setEnabled(!running);
            title.putClientProperty("html.disable", true);
            updateTitle();
            setAlignmentX(JComponent.LEFT_ALIGNMENT);
            setOpaque(false);
            setBorder(CELL_PADDING);
        }

        boolean hasContent() {
            return !editor.getText().isBlank() || results.isVisible();
        }

        void number(int position) {
            String kind = NotebookFile.isCode(data) ? "Java" : NotebookFile.value(data, "cell_type");
            String label = kind + " cell " + position;
            editor.getAccessibleContext().setAccessibleName(label);
            results.getAccessibleContext().setAccessibleName(label + " output");
            delete.getAccessibleContext().setAccessibleName("Delete " + label);
        }

        void updateTitle() {
            String caption = switch (NotebookFile.value(data, "cell_type")) {
                case "code" -> editor.getText().lines().map(String::strip).filter(line -> !line.isEmpty())
                        .findFirst().filter(line -> line.startsWith("//"))
                        .map(line -> line.substring(2).strip()).filter(line -> !line.isEmpty()).orElse("Code");
                case "markdown" -> "Markdown";
                default -> "Cell";
            };
            if (caption.codePointCount(0, caption.length()) > 72)
                caption = caption.substring(0, caption.offsetByCodePoints(0, 72)) + "…";
            title.setText(caption);
        }

        int executionCount() {
            var count = data.get("execution_count");
            return count instanceof JsonPrimitive number && number.isNumber() ? count.getAsInt() : 0;
        }

        void updateExecution() {
            int count = executionCount();
            boolean ran = count > 0;
            String sequence = ran ? Integer.toString(count) : " ";
            execution.setIcon(null);
            execution.setText("[" + sequence + "]");
            execution.getAccessibleContext().setAccessibleName(ran ? "Execution " + sequence : "Cell not run");
        }

        @Override protected void paintComponent(Graphics graphics) {
            paintCellSurface(this, graphics, activeCell == this);
        }
    }

    static JButton button(String label, Runnable action) {
        var button = new JButton(label);
        button.addActionListener(event -> action.run());
        return button;
    }

    private static JButton iconButton(String symbol, String name, String tooltip, Runnable action) {
        var button = button(symbol, action);
        button.getAccessibleContext().setAccessibleName(name);
        button.setToolTipText(tooltip);
        button.putClientProperty(FlatClientProperties.BUTTON_TYPE, FlatClientProperties.BUTTON_TYPE_TOOLBAR_BUTTON);
        button.putClientProperty(FlatClientProperties.SQUARE_SIZE, true);
        button.putClientProperty(FlatClientProperties.STYLE, ICON_HOVER_STYLE);
        WorkbenchTheme.style(button, theme -> button.setForeground(theme.muted));
        return button;
    }

    private static void styleActionIcon(Component component, Graphics2D graphics) {
        var theme = WorkbenchTheme.current();
        graphics.setColor(component != null && !component.isEnabled() ? theme.rule : theme.muted);
        graphics.setStroke(new BasicStroke(1.25f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
    }

    private static String shortcutTooltip(String action, int key) {
        String modifiers = SystemInfo.isMacOS ? "⌘⇧" : KeyEvent.getModifiersExText(NOTEBOOK_SHORTCUT_MODIFIERS) + "+";
        return action + " · " + modifiers + KeyEvent.getKeyText(key);
    }

    private static void bind(JComponent component, String keys, Runnable action) {
        component.getInputMap().put(KeyStroke.getKeyStroke(keys), keys);
        component.getActionMap().put(keys, new AbstractAction() {
            @Override public void actionPerformed(ActionEvent event) {
                action.run();
            }
        });
    }

    private record Pending(String source, Cell cell) {}
}
