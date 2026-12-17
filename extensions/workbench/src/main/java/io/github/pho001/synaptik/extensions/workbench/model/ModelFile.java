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
import java.util.Locale;
import java.util.Optional;

public record ModelFile(ModelArtifact model, RunCheckpoint checkpoint, Origin origin) {
    public record Origin(Path path, String version) {}

    private static final String INPUT_BINDING = "workbench.inputBinding";
    public static boolean isOnnx(Path path) {
        return path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx");
    }

    public static ModelFile read(Path path, boolean repair) throws IOException {
        if (isOnnx(path))
            return new ModelFile(repair ? Onnx.readWithBatchDiagnostics(path, true).model() : Onnx.read(path), null, null);
        var source = documentPath(path);
        var opened = Artifacts.open(source);
        var model = opened.artifact();
        return new ModelFile(model, RunFiles.decode(opened, source).orElse(null), new Origin(source, opened.version()));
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

    public static ModelArtifact forSaveAs(ModelArtifact model, Origin origin, Path target) throws IOException {
        if (model.runSection().flatMap(section -> section.directory()).isEmpty()) return model;
        var checkpoint = origin == null ? RunFiles.decode(model)
                : RunFiles.decode(new Artifacts.Opened(model, origin.version()), origin.path());
        return forSaveAs(model, checkpoint.orElseThrow(), origin, target);
    }

    public static ModelArtifact forSaveAs(ModelArtifact model, RunCheckpoint checkpoint, Origin origin, Path target) throws IOException {
        if (checkpoint == null) return forSaveAs(model, origin, target);
        return prepareSave(model, checkpoint, target, false).artifact();
    }

    record RunSave(ModelArtifact artifact, boolean updatesBest) {}

    static RunSave prepareSave(ModelArtifact model, RunCheckpoint checkpoint, Path target, boolean edited) throws IOException {
        // Only the path writer can distinguish newly authored bytes from a stream with an unknown base.
        if (checkpoint == null || checkpoint.directory().isEmpty()) return new RunSave(model, false);
        var directory = checkpoint.directory().orElseThrow();
        var targetPath = documentPath(target);
        boolean sameDirectory = targetPath.getParent().equals(directory);
        boolean retainsRun = model.runSection().isPresent();
        var opening = checkpoint.opening().orElse(null);
        var source = opening == null ? directory.resolve(targetPath.getFileName()) : opening.path();
        var best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        boolean updatesBest = best != null && Files.isDirectory(best.getParent()) && (ArtifactPaths.samePublicationPath(best, targetPath)
                || Files.isSymbolicLink(best) && Files.exists(best)
                && ArtifactPaths.samePublicationPath(best.toRealPath(), targetPath));
        if (updatesBest && opening != null && (!retainsRun || checkpoint.bestDestinationVersion().isPresent()
                || checkpoint.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isPresent()
                || !ArtifactPaths.samePublicationPath(source, targetPath)))
            throw new IOException("This document cannot replace the monitored file. Save As a different file: " + best);
        if (!retainsRun) return new RunSave(model, false);
        // A byte-identical published best may use its own token. An ordinary alias
        // does not retain its opening role after a copy, even with no other edits.
        if (sameDirectory && checkpoint.publishedBest() && !edited) return new RunSave(model, updatesBest);
        var rebased = RunFiles.rebase(checkpoint, source, targetPath);
        if (rebased == checkpoint) return new RunSave(model, updatesBest);
        // Keep the edited presentation; only the continuation's paths or receipt changed.
        var section = RunFiles.encode(rebased).runSection().orElseThrow();
        return new RunSave(model.withRunSection(section), updatesBest);
    }

    static RunCheckpoint withOpeningVersion(RunCheckpoint checkpoint, String version) {
        var opened = checkpoint.opening().orElseThrow();
        if (opened.version().equals(version)) return checkpoint;
        var opening = new RunCheckpoint.OpenedDocument(opened.path(), version, opened.bestAlias());
        return new RunCheckpoint(checkpoint.model(), checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                checkpoint.metrics(), checkpoint.validationSource(), checkpoint.configuration(), checkpoint.directory(),
                checkpoint.pendingBestSave(), Optional.of(opening), checkpoint.publishedBest(),
                checkpoint.bestDestinationVersion(), checkpoint.requiresDirectory());
    }

    public static String inputBinding(ModelArtifact artifact) {
        return artifact.program().metadata().map(metadata -> metadata.properties().getOrDefault(INPUT_BINDING, "")).orElse("");
    }

    public static ModelArtifact withInputBinding(ModelArtifact artifact, String binding) {
        return ModelProperties.update(artifact, properties -> {
            if (binding.isBlank()) properties.remove(INPUT_BINDING); else properties.put(INPUT_BINDING, binding);
        });
    }

}
