package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;

/** Keep generated experiment snapshots distinct from explicit user saves. */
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
        destination = nativeDestination(destination);
        Artifacts.replace(destination, null, RunFiles.encode(checkpoint));
        return destination;
    }
    static String saveNewModel(Path destination, ModelArtifact model) throws IOException {
        return Artifacts.replace(nativeDestination(destination), null, model);
    }
    private static Path nativeDestination(Path destination) throws IOException {
        StudioArtifact.MODEL_FILE.requireName(destination);
        destination = destination.toAbsolutePath().normalize();
        Files.createDirectories(destination.getParent());
        return destination;
    }
    static String saveModel(Path destination, ModelArtifact model, String expectedVersion) throws IOException {
        destination = nativeDestination(destination);
        if (Files.exists(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS)) requireReplaceable(destination);
        return Artifacts.replace(destination, expectedVersion, model);
    }

    static void requireReplaceable(Path destination) throws IOException {
        if (!Files.isRegularFile(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS))
            throw new IOException("The destination is no longer a regular file: " + destination);
        if (Experiment.find(destination) != null || Experiment.find(destination.toRealPath()) != null)
            throw new IllegalArgumentException("Experiment files are immutable; choose a new file: " + destination);
    }

}
