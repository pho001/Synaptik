package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class EditableModelFileTest {
    @TempDir Path directory;

    @Test void aStaleEditorCannotReplaceAnotherSave() throws IOException {
        var path = directory.resolve("model.synmodel");
        var original = linear(2).artifact();
        Artifacts.save(path, original);
        var first = editable(path);
        var second = editable(path);
        assertNotNull(first);
        assertNotNull(second);
        var replacement = linear(3).artifact();
        assertEquals(path, first.save(replacement).options().model());
        assertThrows(IOException.class, () -> second.save(linear(4).artifact()));
        assertEquals(replacement.program(), Artifacts.load(path).program());
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.filter(p -> StudioArtifact.named(p) != null).toList()); }
    }

    @Test void addingOnlyRunStateInvalidatesAPreviouslyOpenedEditor() throws IOException {
        var path = directory.resolve("model.synmodel");
        var built = linear(2);
        var model = built.prepareTraining(0, built.model().orElseThrow().outputDescriptor(),
                (output, target) -> output.meanSquaredError(target, LossReduction.NONE), new Sgd(.01));
        Artifacts.save(path, model);
        var stale = editable(path);
        assertNotNull(stale);

        var cursor = new BatchSourceState("example", "input", 0, 0, new byte[0]);
        RunFiles.save(path, new RunCheckpoint(model, RunOptions.epochs(2), cursor,
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        byte[] current = Files.readAllBytes(path);
        assertThrows(IOException.class, () -> stale.save(linear(3).artifact()));
        assertArrayEquals(current, Files.readAllBytes(path));
        assertEquals(cursor, ArtifactInspection.open(path).document().run().source());
    }

    @Test void optimizerProgressAndChangedWeightsProtectTheArtifact() throws IOException {
        var path = directory.resolve("model.synmodel");
        var built = linear(2);
        var optimizer = new Sgd(.01);
        var fresh = built.prepareTraining(0, built.model().orElseThrow().outputDescriptor(),
                (output, target) -> output.meanSquaredError(target, LossReduction.NONE), optimizer);
        Artifacts.save(path, fresh);
        assertNotNull(editable(path));

        var values = new HashMap<String, MemorySegment>();
        fresh.state().schema().entries().forEach(entry -> values.put(entry.name(), fresh.state().data(entry.name())));
        values.put(LearningRateState.stepState(optimizer), MemorySegment.ofArray(new long[] {1}));
        var trained = new ModelArtifact(fresh.program(), StateSnapshot.copyOf(fresh.state().schema(), values));
        Artifacts.save(path, trained);
        assertNull(editable(path));

        var projected = trained.inferenceOnly();
        var learned = projected.state().data("head/weight").toArray(ValueLayout.JAVA_BYTE);
        learned[0] ^= 1;
        values.clear();
        projected.state().schema().entries().forEach(entry -> values.put(entry.name(), projected.state().data(entry.name())));
        values.put("head/weight", MemorySegment.ofArray(learned));
        var inference = new ModelArtifact(projected.program(), StateSnapshot.copyOf(projected.state().schema(), values));
        Artifacts.save(path, inference);
        assertNull(editable(path));
    }

    private static EditableModelFile editable(Path path) throws IOException {
        var document = ArtifactInspection.open(path).document();
        return EditableModelFile.verify(path, document, ModelRevision.open(document.model()));
    }

    private static ModelRevision.Built linear(int width) {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
        var output = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, width));
        var draft = ModelRevision.create(List.of(input), PrecisionPolicy.FLOAT32);
        var head = new ModelStructure(new LayerInfo("head", "Linear", List.of(input), List.of(output), List.of()),
                List.of(), Map.of("outFeatures", Integer.toString(width), "input/0", "in:0"));
        return draft.withDefinition(new ModelStructure(draft.definition().layer(), List.of(head),
                Map.of("precision", "FLOAT32", "output/0", "out:0:head"))).build(false);
    }
}
