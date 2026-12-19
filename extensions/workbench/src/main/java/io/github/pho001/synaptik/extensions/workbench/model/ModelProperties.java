package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Consumer;

public final class ModelProperties {
    private ModelProperties() {}

    public static ModelArtifact update(ModelArtifact model, Consumer<Map<String, String>> edit) {
        var metadata = editedMetadata(model, edit);
        return new ModelArtifact(model.program().withMetadata(metadata), model.state(), model.storedValues(), model.runSection());
    }

    public static ModelMetadata editedMetadata(ModelArtifact model, Consumer<Map<String, String>> edit) {
        var old = model.program().metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new LinkedHashMap<>(old.properties());
        edit.accept(properties);
        return new ModelMetadata(old.graphName(), old.producerName(), old.producerVersion(), old.sourceDomain(),
                old.sourceVersion(), old.document(), properties, old.graphDocument(), old.graphProperties());
    }
}
