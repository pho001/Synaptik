package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;

/** Permission to replace the verified on-disk version of one saved NN definition. */
final class EditableModelFile {
    private final Path path;
    private final String version;

    private EditableModelFile(Path path, String version) {
        this.path = path;
        this.version = version;
    }

    static EditableModelFile verify(Path path, ArtifactInspection document, ModelRevision revision) {
        path = path.toAbsolutePath().normalize();
        var base = document.model();
        if (document.version() == null
                || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
                || base.program().statefulTraining().isPresent()
                || revision.authoredSource().isEmpty()) return null;
        try {
            if (!editableLocation(path)) return null;
            return new EditableModelFile(path, document.version());
        } catch (IOException | IllegalArgumentException | IllegalStateException unsupported) {
            return null;
        }
    }

    ArtifactInspection.Opened save(ModelArtifact next) throws IOException {
        if (!editableLocation(path)) throw new IOException("Experiment changed; use Shift-W to save a new version: " + path);
        next = ArtifactInspection.prepareRevision(next, path, version, path, true);
        var token = Artifacts.replace(path, version, next);
        return ArtifactInspection.inspectPublication(path, next, token);
    }

    private static boolean editableLocation(Path path) throws IOException {
        path = path.toRealPath();
        var experiment = Experiment.find(path);
        if (experiment == null) return true;
        if (!path.equals(experiment.baseline()) || !path.equals(experiment.active())) return false;
        Path snapshots = experiment.root().resolve("snapshots");
        if (Files.notExists(snapshots, LinkOption.NOFOLLOW_LINKS)) return true;
        try (var files = Files.walk(snapshots)) {
            return files.noneMatch(file -> Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS) && StudioArtifact.canResume(file));
        }
    }
}
