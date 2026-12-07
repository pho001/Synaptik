package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Audio;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.WavInput;
import java.awt.FlowLayout;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.BooleanSupplier;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.UnsupportedAudioFileException;
import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.filechooser.FileNameExtensionFilter;

@SuppressWarnings("serial")
final class WavPicker extends JPanel {
    private final WavInput input;
    private final BooleanSupplier ready;
    private final Runnable apply;
    private final JLabel file = new JLabel();
    private final JLabel status = new JLabel();

    WavPicker(WavInput input, BooleanSupplier ready, Runnable apply) {
        super(new FlowLayout(FlowLayout.LEADING, 8, 2));
        this.input = input;
        this.ready = ready;
        this.apply = apply;
        setOpaque(false);
        setBorder(BorderFactory.createEmptyBorder(4, 6, 4, 6));
        var choose = new JButton("Choose stereo WAV…");
        choose.addActionListener(event -> choose());
        file.putClientProperty("html.disable", true);
        add(choose);
        add(file);
        add(status);
        showFile();
    }

    private void choose() {
        if (!ready.getAsBoolean()) return;
        var chooser = new JFileChooser(input.selected().get().toAbsolutePath().getParent().toFile());
        chooser.setDialogTitle("Choose Stereo WAV");
        chooser.setAcceptAllFileFilterUsed(false);
        chooser.setFileFilter(new FileNameExtensionFilter("WAV audio (*.wav)", "wav"));
        if (chooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) select(chooser.getSelectedFile().toPath());
    }

    void select(Path selected) {
        if (!ready.getAsBoolean()) return;
        try {
            var path = selected.toRealPath();
            if (!Files.isRegularFile(path) || Files.size(path) > Audio.MAX_BYTES)
                throw new IOException("Choose a WAV file up to 4 MiB.");
            var format = AudioSystem.getAudioFileFormat(path.toFile());
            if (!format.getType().equals(AudioFileFormat.Type.WAVE) || format.getFormat().getChannels() != 2)
                throw new IOException("Choose a WAV file with two channels.");
            input.selected().set(path);
            showFile();
        } catch (IOException | UnsupportedAudioFileException error) {
            status.setText(error instanceof UnsupportedAudioFileException ? "Choose a readable stereo WAV file." : error.getMessage());
            return;
        }
        status.setText("");
        apply.run();
    }

    String savedText() {
        return "Stereo WAV · " + input.selected().get() + "\nRun this cell to choose a file.";
    }

    private void showFile() {
        var path = input.selected().get();
        file.setText(path.getFileName().toString());
        file.setToolTipText(path.toString());
    }
}
