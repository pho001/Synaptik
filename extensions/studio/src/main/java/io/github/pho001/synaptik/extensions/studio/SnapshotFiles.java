package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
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
        Path candidate = directory.resolve(stem + ".synmodel");
        for (int suffix = 2; Files.exists(candidate); suffix++) candidate = directory.resolve(stem + "_" + suffix + ".synmodel");
        return candidate;
    }
    static Path saveNew(Path destination, RunCheckpoint checkpoint) throws IOException {
        destination = newNativeDestination(destination);
        Artifacts.replace(destination, null, RunFiles.encode(checkpoint));
        return destination;
    }
    static String saveNewModel(Path destination, ModelArtifact model) throws IOException {
        return Artifacts.replace(newNativeDestination(destination), null, model);
    }
    private static Path newNativeDestination(Path destination) throws IOException {
        StudioArtifact.MODEL_FILE.requireName(destination);
        destination = destination.toAbsolutePath().normalize();
        Files.createDirectories(destination.getParent());
        return destination;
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

}
