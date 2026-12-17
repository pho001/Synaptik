package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;

/** Permission to replace the verified initial version of one saved NN definition. */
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
        if (document.version() == null || document.run() != null
                || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
                || base.program().statefulTraining().isPresent()
                || revision.definition().layer().kind().equals("Captured")) return null;
        try {
            if (!editableLocation(path)) return null;
            if (base.program().training().isPresent()) {
                var optimizer = base.program().training().orElseThrow().optimizer();
                long step = base.state().data(LearningRateState.stepState(optimizer)).get(ValueLayout.JAVA_LONG_UNALIGNED, 0);
                if (step != 0) return null;
            }
            var initial = revision.build(false).artifact().state();
            if (!sameState(initial, base.state().project(initial.schema()))) return null;
            if (base.program().training().isPresent() && !sameState(base.state(), base.resetTrainingState().state())) return null;
            return new EditableModelFile(path, document.version());
        } catch (IOException | IllegalArgumentException | IllegalStateException unsupported) {
            return null;
        }
    }

    ArtifactInspection.Opened save(ModelArtifact next) throws IOException {
        if (!editableLocation(path)) throw new IOException("Experiment changed; use Shift-W to save a new version: " + path);
        var revision = next.withoutRunSection();
        return ArtifactInspection.publishedModel(path, revision, Artifacts.replace(path, version, revision));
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

    private static boolean sameState(StateSnapshot first, StateSnapshot second) {
        return first.schema().equals(second.schema()) && first.schema().entries().stream()
                .allMatch(entry -> first.data(entry.name()).mismatch(second.data(entry.name())) == -1);
    }
}
