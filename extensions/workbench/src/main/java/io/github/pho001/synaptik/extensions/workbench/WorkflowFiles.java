package io.github.pho001.synaptik.extensions.workbench;

import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.SwingWorker;

final class WorkflowFiles {
    private WorkflowFiles() {}

    static Path source(Workflow.Block block, WorkflowRun.Context context) {
        if (block.file().isBlank()) throw new IllegalArgumentException("Choose an input file.");
        return context.base().resolve(block.file()).normalize();
    }

    static void publish(Path path, NotebookDisplay.FileWriter write) throws IOException {
        path = path.toAbsolutePath().normalize();
        var temp = Files.createTempFile(path.getParent(), ".workbench-", "-" + path.getFileName());
        try {
            write.write(temp);
            Files.move(temp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temp);
        }
    }

    static JComponent preview(NotebookDisplay.ImagePreview preview) {
        var picture = new JPanel() {
            @Override protected void paintComponent(Graphics graphics) {
                super.paintComponent(graphics);
                var image = preview.image();
                double scale = Math.min(getWidth() / (double) image.getWidth(), getHeight() / (double) image.getHeight());
                int width = (int) Math.round(image.getWidth() * scale), height = (int) Math.round(image.getHeight() * scale);
                var g = (Graphics2D) graphics.create();
                try {
                    g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                    g.drawImage(image, (getWidth() - width) / 2, (getHeight() - height) / 2, width, height, null);
                } finally { g.dispose(); }
            }
        };
        picture.setPreferredSize(new Dimension(320, 220));
        picture.getAccessibleContext().setAccessibleName(preview.title());
        var title = new JLabel(preview.title());
        title.putClientProperty("html.disable", true);
        WorkbenchTheme.heading(title, 17f);
        var panel = new JPanel(new BorderLayout(0, 5));
        panel.setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        panel.add(title, BorderLayout.NORTH);
        panel.add(picture);
        return panel;
    }

    static JComponent exportButton(NotebookDisplay.FileOutput file, BooleanSupplier ready) {
        var button = new JButton(file.title());
        button.addActionListener(event -> {
            if (!ready.getAsBoolean()) return;
            var chooser = new JFileChooser();
            chooser.setSelectedFile(new java.io.File(file.fileName()));
            if (chooser.showSaveDialog(button) != JFileChooser.APPROVE_OPTION) return;
            var selected = chooser.getSelectedFile().toPath();
            String extension = file.fileName().substring(file.fileName().lastIndexOf('.'));
            var target = selected.toString().toLowerCase(Locale.ROOT).endsWith(extension) ? selected
                    : selected.resolveSibling(selected.getFileName() + extension);
            if (Files.exists(target) && JOptionPane.showConfirmDialog(button, "Replace " + target.getFileName() + "?",
                    file.title(), JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
            button.setEnabled(false);
            new SwingWorker<Void, Void>() {
                @Override protected Void doInBackground() throws IOException { file.writer().write(target); return null; }
                @Override protected void done() {
                    button.setEnabled(true);
                    try {
                        get();
                        button.setText("Saved " + target.getFileName());
                    } catch (Exception error) {
                        var cause = error.getCause() == null ? error : error.getCause();
                        JOptionPane.showMessageDialog(button, cause.getMessage(), file.title(), JOptionPane.ERROR_MESSAGE);
                    }
                }
            }.execute();
        });
        return button;
    }
}
