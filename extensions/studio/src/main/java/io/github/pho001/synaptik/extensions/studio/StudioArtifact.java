package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;

/** File types recognized by Studio. */
enum StudioArtifact {
    MODEL_FILE(".synmodel", "Model file", "model", TuiTheme.Role.MODEL_FILE,
            "Model structure and weights. Use it for prediction or start a new run if training is configured."),
    TRAINING_SNAPSHOT(".synrun", "Training snapshot", "snapshot", TuiTheme.Role.TRAINING_SNAPSHOT,
            "Model weights, optimizer state and training progress. Open it to resume the run."),
    ONNX_MODEL(".onnx", "ONNX model", "onnx", TuiTheme.Role.MODEL_FILE,
            "Import this inference model as a new .synmodel.");

    private final String extension, label, badge, description;
    private final TuiTheme.Role role;

    StudioArtifact(String extension, String label, String badge, TuiTheme.Role role, String description) {
        this.extension = extension;
        this.label = label;
        this.badge = badge;
        this.role = role;
        this.description = description;
    }

    String extension() { return extension; }
    String label() { return label; }
    String badge() { return "[" + badge + "]"; }
    String description() { return description; }
    String openLabel() { return "Open " + label.toLowerCase(Locale.ROOT) + "..."; }
    TuiTheme.Role role() { return role; }

    static StudioArtifact named(Path path) {
        if (path.getFileName() == null) return null;
        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        for (var kind : values()) if (name.endsWith(kind.extension)) return kind;
        return null;
    }

    static StudioArtifact of(ArtifactInspection document) {
        return document.run() == null ? MODEL_FILE : TRAINING_SNAPSHOT;
    }

    void requireName(Path path) {
        if (path != null && named(path) != this)
            throw new IllegalArgumentException(filenameError(path));
    }

    static ModelArtifact loadModel(Path path) throws IOException {
        MODEL_FILE.checkInputName(path);
        return Artifacts.loadCurrent(path);
    }

    static RunCheckpoint loadSnapshot(Path path) throws IOException {
        TRAINING_SNAPSHOT.checkInputName(path);
        return RunCheckpoints.loadCurrent(path);
    }

    private void checkInputName(Path path) throws IOException {
        if (named(path) != this) throw new IOException(filenameError(path));
    }

    private String filenameError(Path path) {
        return label + " requires a " + extension + " filename: " + path;
    }
}
