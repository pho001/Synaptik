package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.Objects;

/** Permission to replace the verified initial version of one saved NN definition. */
final class EditableModelFile {
    private final Path path;
    private final ModelArtifact original;

    private EditableModelFile(Path path, ModelArtifact original) {
        this.path = path;
        this.original = original;
    }

    static EditableModelFile verify(Path path, ModelArtifact base, ModelRevision revision) {
        path = path.toAbsolutePath().normalize();
        if (!Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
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
            return new EditableModelFile(path, base);
        } catch (IOException | IllegalArgumentException | IllegalStateException unsupported) {
            return null;
        }
    }

    Path save(ModelArtifact next) throws IOException {
        Path staging = Files.createTempFile(path.getParent(), ".model-edit-", ".tmp");
        try {
            Artifacts.save(staging, next);
            var before = attributes();
            try (var file = FileChannel.open(path, StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS);
                 var lock = file.tryLock()) {
                if (lock == null) throw new IOException("Another Studio session is saving this model.");
                if (!sameFile(before, attributes()) || !editableLocation(path)) throw changed();
                var current = StudioArtifact.loadModel(path);
                if (!original.program().equals(current.program()) || !sameState(original.state(), current.state())
                        || !sameFile(before, attributes())) throw changed();
                Files.move(staging, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (OverlappingFileLockException busy) {
                throw new IOException("Another Studio session is saving this model.", busy);
            }
            return path;
        } finally {
            Files.deleteIfExists(staging);
        }
    }

    private BasicFileAttributes attributes() throws IOException {
        var attributes = Files.readAttributes(path, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
        if (!attributes.isRegularFile()) throw changed();
        return attributes;
    }

    private IOException changed() {
        return new IOException("Model changed since it was opened. Reopen it or use Shift-W to save a new version: " + path);
    }

    private static boolean editableLocation(Path path) throws IOException {
        path = path.toRealPath();
        var experiment = Experiment.find(path);
        if (experiment == null) return true;
        if (!path.equals(experiment.baseline()) || !path.equals(experiment.active())) return false;
        Path snapshots = experiment.root().resolve("snapshots");
        if (Files.notExists(snapshots, LinkOption.NOFOLLOW_LINKS)) return true;
        try (var files = Files.walk(snapshots)) {
            return files.noneMatch(file -> Files.isRegularFile(file) && file.getFileName().toString().endsWith(".synrun"));
        }
    }

    private static boolean sameFile(BasicFileAttributes first, BasicFileAttributes second) {
        return Objects.equals(first.fileKey(), second.fileKey()) && first.size() == second.size()
                && first.lastModifiedTime().equals(second.lastModifiedTime());
    }

    private static boolean sameState(StateSnapshot first, StateSnapshot second) {
        return first.schema().equals(second.schema()) && first.schema().entries().stream()
                .allMatch(entry -> first.data(entry.name()).mismatch(second.data(entry.name())) == -1);
    }
}
