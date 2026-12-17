package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Optional;

/** File types recognized by Studio. */
enum StudioArtifact {
    MODEL_FILE(".synmodel", "Model file", "model", TuiTheme.Role.MODEL_FILE,
            "Model structure and weights. Resume is available when the file contains a saved run."),
    TRAINING_SNAPSHOT(".synmodel", "Training snapshot", "snapshot", TuiTheme.Role.TRAINING_SNAPSHOT,
            "A model file with saved training progress, optimizer state and samplers."),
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
        if (name.endsWith(MODEL_FILE.extension)) return MODEL_FILE;
        return name.endsWith(ONNX_MODEL.extension) ? ONNX_MODEL : null;
    }

    static StudioArtifact of(ArtifactInspection document) {
        return document.run() == null ? MODEL_FILE : TRAINING_SNAPSHOT;
    }

    void requireName(Path path) {
        if (path != null && named(path) != (this == TRAINING_SNAPSHOT ? MODEL_FILE : this))
            throw new IllegalArgumentException(filenameError(path));
    }

    static Path modelPath(Path path) throws IOException {
        Path document = Experiment.open(path);
        var kind = named(document);
        if (kind == ONNX_MODEL) throw new IOException("Use Import ONNX to open this model: " + document);
        if (kind != MODEL_FILE) throw new IOException("Choose a .synmodel model file. Migrate older native files before opening them: " + document);
        return document;
    }

    static ModelArtifact loadModel(Path path) throws IOException {
        return Artifacts.load(modelPath(path));
    }

    static boolean canResume(Path path) {
        try {
            return named(path) == MODEL_FILE && RunFiles.decode(loadModel(path)).isPresent();
        } catch (IOException | IllegalArgumentException invalid) {
            return false;
        }
    }

    static Optional<ModelStructure> hierarchy(ModelArtifact model) {
        return model.program().source().map(Model.Source::structure)
                .or(model.program()::structure);
    }

    private String filenameError(Path path) {
        return label + " requires a " + extension + " filename: " + path;
    }
}
