package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.state.StateSnapshot;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/** A packaged editor source describes the saved phases, bindings and exact stored values. */
public final class PackagedSource {
    private static final String PREFIX = ModelMetadata.EMBEDDED_ONNX_SOURCE_PREFIX;

    private PackagedSource() {}

    public static Optional<ModelMetadata> without(Optional<ModelMetadata> metadata) {
        var original = metadata.orElse(null);
        if (original == null || original.properties().keySet().stream().noneMatch(key -> key.startsWith(PREFIX)))
            return metadata;
        var properties = new LinkedHashMap<>(original.properties());
        properties.keySet().removeIf(key -> key.startsWith(PREFIX));
        return Optional.of(new ModelMetadata(original.graphName(), original.producerName(), original.producerVersion(),
                original.sourceDomain(), original.sourceVersion(), original.document(), properties,
                original.graphDocument(), original.graphProperties()));
    }

    public static ModelProgram without(ModelProgram program) {
        var metadata = without(program.metadata());
        return metadata == program.metadata() ? program : program.withMetadata(metadata.orElseThrow());
    }

    public static boolean present(Optional<ModelMetadata> metadata) {
        var description = metadata.orElse(null);
        return description != null && description.properties().containsKey(PREFIX + "size");
    }

    // Only sessions carrying a package need to retain the original immutable snapshot.
    public static ModelArtifact originalIfPresent(ModelArtifact artifact) {
        return present(artifact.program().metadata()) ? artifact : null;
    }

    public static ModelArtifact snapshot(ModelArtifact original, ModelProgram program, StateSnapshot state,
                                         Map<String, StoredValue> storedValues) {
        if (original != null && (!storedValues.equals(original.storedValues()) || !matches(original.state(), state)))
            program = without(program);
        return new ModelArtifact(program, state, storedValues);
    }

    private static boolean matches(StateSnapshot original, StateSnapshot state) {
        if (original == state) return true;
        if (!original.schema().equals(state.schema())) return false;
        for (var entry : original.schema().entries()) {
            var name = entry.name();
            if (original.data(name).mismatch(state.data(name)) != -1) return false;
        }
        return true;
    }
}
