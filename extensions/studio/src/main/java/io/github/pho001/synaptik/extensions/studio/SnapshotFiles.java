package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;

/** Append-only snapshot names and publication; an existing snapshot is never replaced. */
final class SnapshotFiles {
    private static final DateTimeFormatter TIME = DateTimeFormatter.ofPattern("uuuu-MM-dd_HH-mm-ss.SSS'Z'").withZone(ZoneOffset.UTC);
    private SnapshotFiles() {}
    static long epochs(RunCheckpoint checkpoint) { return checkpoint.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(checkpoint.source().epoch()); }
    static Path suggest(Path directory, long epochs) { return suggest(directory, epochs, Instant.now()); }
    static Path suggest(Path directory, long epochs, Instant instant) {
        String stem = TIME.format(instant) + "_training-snapshot_epoch-" + String.format(java.util.Locale.ROOT, "%04d", epochs);
        Path candidate = directory.resolve(stem + ".synrun");
        for (int suffix = 2; Files.exists(candidate); suffix++) candidate = directory.resolve(stem + "_" + suffix + ".synrun");
        return candidate;
    }
    static Path saveNew(Path destination, RunCheckpoint checkpoint) throws IOException {
        StudioArtifact.TRAINING_SNAPSHOT.requireName(destination);
        return publish(destination, "Snapshot", ".snapshot-", staging -> RunCheckpoints.save(staging, checkpoint));
    }
    static Path saveNewModel(Path destination, ModelArtifact model) throws IOException {
        StudioArtifact.MODEL_FILE.requireName(destination);
        return publish(destination, "Model version", ".model-version-", staging -> Artifacts.save(staging, model));
    }
    static Onnx.ExportResult saveNewOnnx(Path destination, ModelArtifact model, Onnx.ExportOptions options) throws IOException {
        StudioArtifact.ONNX_MODEL.requireName(destination);
        destination = destination.toAbsolutePath().normalize();
        if (Files.exists(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS))
            throw new IOException("ONNX export already exists: " + destination);
        Files.createDirectories(destination.getParent());
        try {
            return Onnx.writeNew(destination, model, Onnx.WeightStorage.AUTO, options);
        } catch (FileAlreadyExistsException collision) {
            throw new IOException("ONNX export already exists: " + destination, collision);
        }
    }
    static void requireReplaceable(Path destination) throws IOException {
        if (!Files.isRegularFile(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS))
            throw new IOException("The destination is no longer a regular file: " + destination);
        if (Experiment.find(destination) != null || Experiment.find(destination.toRealPath()) != null)
            throw new IllegalArgumentException("Experiment files are immutable; choose a new file: " + destination);
    }

    @FunctionalInterface private interface Writer { void save(Path staging) throws IOException; }
    private static Path publish(Path destination, String kind, String prefix, Writer writer) throws IOException {
        destination = destination.toAbsolutePath().normalize();
        if (Files.exists(destination)) throw new IOException(kind + " already exists: " + destination);
        Files.createDirectories(destination.getParent());
        Path staging = Files.createTempFile(destination.getParent(), prefix, ".tmp");
        try {
            writer.save(staging);
            // A hard link publishes the complete file and fails atomically if the name is occupied.
            Files.createLink(destination, staging);
            return destination;
        } catch (FileAlreadyExistsException collision) {
            throw new IOException(kind + " already exists: " + destination, collision);
        } catch (UnsupportedOperationException unsupported) {
            throw new IOException("Atomic publication requires hard-link support for " + destination, unsupported);
        }
        finally { Files.deleteIfExists(staging); }
    }
}
