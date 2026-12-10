package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Locale;

public record ModelFile(ModelArtifact model, io.github.pho001.synaptik.execution.run.RunCheckpoint checkpoint) {
    private static final String INPUT_BINDING = "workbench.inputBinding";
    public static boolean isOnnx(Path path) {
        return path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx");
    }

    public static ModelFile read(Path path, boolean repair) throws IOException {
        var name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        if (name.endsWith(".synrun")) {
            var checkpoint = RunCheckpoints.load(path);
            return new ModelFile(checkpoint.model(), checkpoint);
        }
        if (!isOnnx(path)) return new ModelFile(Artifacts.load(path), null);
        return new ModelFile(repair ? Onnx.readWithBatchDiagnostics(path, true).model() : Onnx.read(path), null);
    }

    public static String inputBinding(ModelArtifact artifact) {
        return artifact.program().metadata().map(metadata -> metadata.properties().getOrDefault(INPUT_BINDING, "")).orElse("");
    }

    public static ModelArtifact withInputBinding(ModelArtifact artifact, String binding) {
        var properties = ModelProperties.copy(artifact);
        if (binding.isBlank()) properties.remove(INPUT_BINDING); else properties.put(INPUT_BINDING, binding);
        return ModelProperties.replace(artifact, properties);
    }

}
