package io.github.pho001.synaptik.extensions.workbench.ui;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Audio;
import java.awt.FlowLayout;
import java.io.ByteArrayInputStream;
import java.util.concurrent.ExecutionException;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.Clip;
import javax.sound.sampled.LineEvent;
import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;

/** Plays saved WAV outputs on demand and releases the audio device when the output is removed. */
@SuppressWarnings("serial")
public final class AudioPlayer extends JPanel {
    private final Audio audio;
    private final JButton play = new JButton();
    private final JLabel status = new JLabel();
    private SwingWorker<Clip, Void> pending;
    private Clip clip;

    AudioPlayer(Audio audio) {
        super(new FlowLayout(FlowLayout.LEADING, 8, 2));
        this.audio = audio;
        setOpaque(false);
        setBorder(BorderFactory.createEmptyBorder(4, 6, 4, 6));
        var title = new JLabel();
        title.putClientProperty("html.disable", true);
        title.setText(audio.title());
        WorkbenchTheme.heading(title, 14f);
        add(title);
        add(play);
        add(status);
        setAction("Play", true);
        play.addActionListener(event -> {
            if (clip == null) start();
            else stop();
        });
    }

    public Audio audio() { return audio; }

    private void start() {
        status.setText("");
        status.setToolTipText(null);
        setAction("Loading…", false);
        pending = new SwingWorker<>() {
            @Override protected Clip doInBackground() throws Exception {
                try (var input = AudioSystem.getAudioInputStream(new ByteArrayInputStream(audio.wav()))) {
                    var line = AudioSystem.getClip();
                    boolean ready = false;
                    try {
                        line.open(input);
                        ready = true;
                        return line;
                    } finally {
                        if (!ready) line.close();
                    }
                }
            }

            @Override protected void done() {
                boolean current = pending == this;
                if (current) pending = null;
                try {
                    var line = get();
                    if (!current) {
                        line.close();
                        return;
                    }
                    clip = line;
                    line.addLineListener(event -> {
                        if (event.getType() == LineEvent.Type.STOP) SwingUtilities.invokeLater(() -> {
                            if (clip == line) stop();
                        });
                    });
                    line.start();
                    setAction("Stop", true);
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                    if (current) playbackError();
                } catch (ExecutionException | RuntimeException error) {
                    if (current) playbackError();
                }
            }
        };
        pending.execute();
    }

    private void playbackError() {
        stop();
        var message = "Audio could not be played.";
        status.setText(message);
        status.setToolTipText(message);
    }

    private void stop() {
        var line = clip;
        clip = null;
        if (line != null) line.close();
        setAction("Play", true);
    }

    private void setAction(String text, boolean enabled) {
        play.setText(text);
        play.setEnabled(enabled);
        play.getAccessibleContext().setAccessibleName(text + " " + audio.title());
    }

    @Override public void removeNotify() {
        pending = null;
        stop();
        super.removeNotify();
    }
}
