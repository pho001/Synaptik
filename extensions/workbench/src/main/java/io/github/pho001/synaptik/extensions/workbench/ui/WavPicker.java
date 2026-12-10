package io.github.pho001.synaptik.extensions.workbench.ui;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Audio;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.WavInput;
import java.awt.FlowLayout;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.BooleanSupplier;
import java.util.function.IntConsumer;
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
public final class WavPicker extends JPanel {
    private final WavInput input;
    private final BooleanSupplier ready;
    private final IntConsumer apply;
    private final boolean monoAllowed;
    private final JLabel file = new JLabel();
    private final JLabel status = new JLabel();

    WavPicker(WavInput input, BooleanSupplier ready, Runnable apply) {
        this(input, ready, channels -> apply.run(), false);
    }

    public WavPicker(WavInput input, BooleanSupplier ready, IntConsumer apply, boolean monoAllowed) {
        super(new FlowLayout(FlowLayout.LEADING, 8, 2));
        this.monoAllowed = monoAllowed;
        this.input = input;
        this.ready = ready;
        this.apply = apply;
        setOpaque(false);
        setBorder(BorderFactory.createEmptyBorder(4, 6, 4, 6));
        var choose = new JButton(monoAllowed ? "Choose WAV…" : "Choose stereo WAV…");
        choose.addActionListener(event -> choose());
        file.putClientProperty("html.disable", true);
        add(choose);
        add(file);
        add(status);
        showFile();
    }

    private void choose() {
        if (!ready.getAsBoolean()) return;
        var selected = input.selected().get();
        var chooser = selected == null ? new JFileChooser() : new JFileChooser(selected.toAbsolutePath().getParent().toFile());
        chooser.setDialogTitle(monoAllowed ? "Choose WAV" : "Choose Stereo WAV");
        chooser.setAcceptAllFileFilterUsed(false);
        chooser.setFileFilter(new FileNameExtensionFilter("WAV audio (*.wav)", "wav"));
        if (chooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) select(chooser.getSelectedFile().toPath());
    }

    public void select(Path selected) {
        if (!ready.getAsBoolean()) return;
        int channels;
        try {
            var path = selected.toRealPath();
            if (!Files.isRegularFile(path) || Files.size(path) > Audio.MAX_BYTES)
                throw new IOException("Choose a WAV file up to 4 MiB.");
            var format = AudioSystem.getAudioFileFormat(path.toFile());
            channels = format.getFormat().getChannels();
            if (!format.getType().equals(AudioFileFormat.Type.WAVE) || (channels != 2 && !(monoAllowed && channels == 1)))
                throw new IOException(monoAllowed ? "Choose a mono or stereo WAV file." : "Choose a WAV file with two channels.");
            input.selected().set(path);
            showFile();
        } catch (IOException | UnsupportedAudioFileException error) {
            status.setText(error instanceof UnsupportedAudioFileException ? "Choose a readable WAV file." : error.getMessage());
            return;
        }
        status.setText("");
        apply.accept(channels);
    }

    public String savedText() {
        return "Stereo WAV · " + input.selected().get() + "\nRun this cell to choose a file.";
    }

    private void showFile() {
        var path = input.selected().get();
        file.setText(path == null ? "" : path.getFileName().toString());
        file.setToolTipText(path == null ? null : path.toString());
    }
}
