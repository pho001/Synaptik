package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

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
        var run = model.runSection().orElse(null);
        if (run == null) return model;
        var directory = run.directory().orElse(null);
        // Only the path writer can distinguish newly authored bytes from a stream with an unknown base.
        if (directory == null) return model;
        var targetPath = documentPath(target);
        if (targetPath.getParent().equals(directory)) return model;
        var source = origin == null ? directory.resolve(targetPath.getFileName()) : origin.path();
        var checkpoint = (origin == null ? RunFiles.decode(model)
                : RunFiles.decode(new Artifacts.Opened(model, origin.version()), source)).orElseThrow();
        return RunFiles.encode(RunFiles.rebase(checkpoint, source, targetPath));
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
