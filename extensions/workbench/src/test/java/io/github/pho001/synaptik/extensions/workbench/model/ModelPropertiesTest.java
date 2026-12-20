package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.RunSection;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

class ModelPropertiesTest {
    @Test void editingInputBindingPreservesForeignMetadataStateAndStoredValues(@TempDir Path directory) throws IOException {
        var scalar = new TensorDescriptor(DataType.INT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.BUFFER, scalar)));
        var weight = new StructuredGraph.Port("parameter", new ValueType.Tensor(scalar));
        var storedWeight = new StructuredGraph.Port("stored_weight", weight.type());
        var text = new ValueType.Text(Shape.scalar());
        var label = new StructuredGraph.Port("label", text);
        var graph = new StructuredGraph(new StructuredGraph.Block(List.of(), List.of(
                new StructuredGraph.ValueConstant(storedWeight, List.of(), List.of("weight")),
                new StructuredGraph.Builtin(StructuredGraph.Kind.STATE_VALUE, List.of(storedWeight.name()), List.of(weight), 0, false),
                new StructuredGraph.StoredInput(label, "labels/current", text, -1)), List.of(weight, label)), schema);
        var metadata = new ModelMetadata("graph", "producer", "2", "domain", 7, "model notes",
                Map.of("owner", "external", "workbench.inputBinding", "public"), "graph notes", Map.of("graph-key", "kept"),
                Map.of("studio.training.loss", "DENSE"));
        var model = new ModelArtifact(ModelProgram.structured(graph).withMetadata(metadata),
                StateSnapshot.of(schema, Map.of("weight", new byte[]{42, 0, 0, 0})),
                Map.of("labels/current", new StoredValue.Text(text, List.of("cat"))))
                .withRunSection(new RunSection(new byte[]{1, 2, 3}));

        assertEquals("", ModelFile.inputBinding(model));
        var bound = ModelFile.withInputBinding(model, "features=16");
        var path = directory.resolve("roundtrip.synmodel");
        Artifacts.save(path, bound);
        var loaded = Artifacts.load(path);
        assertEquals("features=16", ModelFile.inputBinding(loaded));
        assertEquals(metadata.properties(), loaded.program().metadata().orElseThrow().properties());
        assertEquals("DENSE", loaded.program().metadata().orElseThrow().applicationProperties().get("studio.training.loss"));
        assertEquals(metadata, model.program().metadata().orElseThrow());
        var cleared = ModelFile.withInputBinding(loaded, "");
        assertSame(loaded.state(), cleared.state());
        Artifacts.save(path, cleared);
        var restored = Artifacts.load(path);
        assertEquals(metadata, restored.program().metadata().orElseThrow());
        assertEquals(-1L, model.state().data("weight").mismatch(restored.state().data("weight")));
        assertEquals(model.storedValues(), restored.storedValues());
        assertArrayEquals(model.runSection().orElseThrow().bytes(), restored.runSection().orElseThrow().bytes());
    }
}
