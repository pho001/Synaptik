package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

public record ModelFile(ModelArtifact model, RunCheckpoint checkpoint, Origin origin,
                        List<Onnx.BatchShapeConflict> batchShapeConflicts, boolean repaired) {
    public ModelFile {
        batchShapeConflicts = List.copyOf(batchShapeConflicts);
    }

    ModelFile(ModelArtifact model, RunCheckpoint checkpoint, Origin origin) {
        this(model, checkpoint, origin, List.of(), false);
    }

    public record Origin(Path path, String version, ModelArtifact artifact) {}

    private static final String INPUT_BINDING = "workbench.inputBinding";
    public static boolean isOnnx(Path path) {
        return path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx");
    }

    public static ModelFile read(Path path, boolean repair) throws IOException {
        if (isOnnx(path)) {
            var imported = Onnx.readWithBatchDiagnostics(path, repair);
            return new ModelFile(imported.model(), null, null, imported.batchShapeConflicts(), repair);
        }
        var source = documentPath(path);
        var opened = Artifacts.open(source);
        var model = opened.artifact();
        return new ModelFile(model, RunFiles.decode(opened, source).orElse(null), new Origin(source, opened.version(), model));
    }

    static Path documentPath(Path path) throws IOException {
        var absolute = path.toAbsolutePath();
        var parent = absolute.getParent();
        if (parent == null) throw new IOException("Artifact path must name a file: " + path);
        return parent.toRealPath().resolve(absolute.getFileName());
    }

    public static String publish(Path current, String version, Path target, ModelArtifact artifact) throws IOException {
        if (version != null && (current.toAbsolutePath().normalize().equals(target.toAbsolutePath().normalize())
                || (Files.exists(current) && Files.exists(target) && Files.isSameFile(current, target))
                || (Files.isDirectory(current.toAbsolutePath().getParent()) && documentPath(current).equals(documentPath(target)))))
            return Artifacts.replace(target, version, artifact);
        return Artifacts.save(target, artifact);
    }

    static Origin saveCopy(ModelArtifact model, Origin origin, Path target) throws IOException {
        var destination = documentPath(target);
        var copy = forSaveAs(model, origin, destination);
        var version = origin == null ? Artifacts.save(destination, copy)
                : publish(origin.path(), origin.version(), destination, copy);
        return new Origin(destination, version, copy);
    }

    public static ModelArtifact forSaveAs(ModelArtifact model, Origin origin, Path target) throws IOException {
        if (model.runSection().flatMap(section -> section.directory()).isEmpty()) return model;
        var checkpoint = origin == null ? RunFiles.decode(model)
                : RunFiles.decode(new Artifacts.Opened(model, origin.version()), origin.path());
        return forSaveAs(model, checkpoint.orElseThrow(), origin, target);
    }

    public static ModelArtifact forSaveAs(ModelArtifact model, RunCheckpoint checkpoint, Origin origin, Path target) throws IOException {
        if (checkpoint == null) return forSaveAs(model, origin, target);
        boolean edited = origin != null ? model != origin.artifact() : model.program() != checkpoint.model().program();
        return prepareSave(model, checkpoint, target, edited).artifact();
    }

    record RunSave(ModelArtifact artifact, boolean updatesBest) {}

    static RunSave prepareSave(ModelArtifact model, RunCheckpoint checkpoint, Path target, boolean edited) throws IOException {
        // Only the path writer can distinguish newly authored bytes from a stream with an unknown base.
        if (model.runSection().isEmpty() || checkpoint == null || checkpoint.directory().isEmpty())
            return new RunSave(model, false);
        var directory = checkpoint.directory().orElseThrow();
        var targetPath = documentPath(target);
        boolean sameDirectory = targetPath.getParent().equals(directory);
        var opening = checkpoint.opening().orElse(null);
        var source = opening == null ? directory.resolve(targetPath.getFileName()) : opening.path();
        var best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        boolean updatesBest = best != null && ArtifactPaths.followsPublication(best, targetPath);
        if (updatesBest && opening != null && (checkpoint.bestDestinationVersion().isPresent()
                || checkpoint.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isPresent()
                || !ArtifactPaths.samePublicationPath(source, targetPath)))
            throw new IOException("This document cannot replace the monitored file. Save As a different file: " + best);
        // A byte-identical published best may use its own token. An ordinary alias
        // does not retain its opening role after a copy, even with no other edits.
        if (sameDirectory && checkpoint.publishedBest() && !edited) return new RunSave(model, updatesBest);
        var rebased = RunFiles.rebase(checkpoint, source, targetPath);
        // An ordinary file copy can carry an implicit version. Persist it before editing changes the copy's bytes.
        if (rebased == checkpoint && (!edited || checkpoint.bestDestinationVersion().isEmpty()
                && checkpoint.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isEmpty()))
            return new RunSave(model, updatesBest);
        // Keep the edited presentation; only the continuation's paths or receipt changed.
        var section = RunFiles.encode(rebased).runSection().orElseThrow();
        return new RunSave(model.withRunSection(section), updatesBest);
    }

    public static String inputBinding(ModelArtifact artifact) {
        return artifact.program().metadata().map(metadata -> metadata.applicationProperties().getOrDefault(INPUT_BINDING, "")).orElse("");
    }

    public static ModelArtifact withInputBinding(ModelArtifact artifact, String binding) {
        return ModelProperties.update(artifact, properties -> {
            if (binding.isBlank()) properties.remove(INPUT_BINDING); else properties.put(INPUT_BINDING, binding);
        });
    }

}
