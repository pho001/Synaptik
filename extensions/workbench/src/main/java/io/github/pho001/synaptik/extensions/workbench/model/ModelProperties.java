package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import java.util.LinkedHashMap;
import java.util.Map;

public final class ModelProperties {
    private ModelProperties() {}

    public static Map<String, String> copy(ModelArtifact model) {
        return new LinkedHashMap<>(model.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of));
    }

    public static ModelArtifact replace(ModelArtifact model, Map<String, String> properties) {
        var old = model.program().metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var metadata = new ModelMetadata(old.graphName(), old.producerName(), old.producerVersion(), old.sourceDomain(),
                old.sourceVersion(), old.document(), properties, old.graphDocument(), old.graphProperties());
        return new ModelArtifact(model.program().withMetadata(metadata), model.state(), model.storedValues());
    }
}
