package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.layers.EmbeddingBuilder;
import io.github.pho001.synaptik.nn.layers.EmbeddingWeights;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.*;

class AuthoredEmbeddingRevisionTest {
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(2));
    private static final TensorDescriptor TABLE = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2));

    @TempDir Path directory;

    @Test void seededEmbeddingReinitializesFromItsRecipeRatherThanTheSnapshot() throws IOException {
        String slot = "tokens/weight";
        var model = Model.builder().inputExact(IDS).seed(913).named("tokens").embedding(3, 2).build();
        var seeded = model.initialState();
        var supplied = model.initialState(Map.of(slot, floats(1, 2, 3, 4, 5, 6)));
        assertNotEquals(-1L, seeded.data(slot).mismatch(supplied.data(slot)));
        var saved = roundTrip("seeded", ModelPreparation.inference(model, supplied));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var embedding = use(source, "tokens");
        var id = use(model.source().orElseThrow(), "tokens").useId().orElseThrow();
        assertEquals(id, embedding.useId().orElseThrow());
        assertEquals(model.source().orElseThrow().stateSlots().get(slot), source.stateSlots().get(slot));
        assertEquals("weight", source.stateSlots().get(slot).localName());
        assertEquals(List.of(slot), names(source.computation().schema().entries()));
        assertEmbedding(source, embedding, dataFormal(source), slot);

        var fresh = revision.build(false);
        assertEquals(List.of(slot), names(fresh.initialized()));
        assertTrue(fresh.retained().isEmpty());
        assertEquals(-1L, seeded.data(slot).mismatch(fresh.artifact().state().data(slot)));

        var kept = revision.withUseName(id, "lookup").build(true);
        assertEquals(List.of(slot), names(kept.retained()));
        assertTrue(kept.initialized().isEmpty());
        var renamed = roundTrip("renamed", kept.artifact());
        var renamedSource = renamed.program().source().orElseThrow();
        var lookup = use(renamedSource, "lookup");
        assertEquals(id, lookup.useId().orElseThrow());
        assertEquals(source.stateSlots().get(slot), renamedSource.stateSlots().get(slot));
        assertEmbedding(renamedSource, lookup, dataFormal(renamedSource), slot);
        assertEquals(-1L, supplied.data(slot).mismatch(renamed.state().data(slot)));
    }

    @Test void borrowedEmbeddingConsumesComputedIdsAndTheLinearCanonicalWeight() throws IOException {
        String slot = "scores/weight";
        // Both uses receive the same symbolic declaration, not just equally shaped tables.
        var weight = Tensor.input(TABLE);
        var shared = Model.builder().input(DataType.FLOAT32, 2, 2).named("scores").linear(weight)
                .named("ids").argMax(-1, false).named("tokens").embedding(weight).build();
        var supplied = shared.initialState(Map.of(slot, floats(1, 2, -3, 4, 5, -6)));
        var saved = roundTrip("borrowed", ModelPreparation.inference(shared, supplied));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var scores = use(source, "scores");
        var ids = use(source, "ids");
        var tokens = use(source, "tokens");
        var authored = shared.source().orElseThrow();
        assertEquals(use(authored, "scores").useId().orElseThrow(), scores.useId().orElseThrow());
        assertEquals(use(authored, "tokens").useId().orElseThrow(), tokens.useId().orElseThrow());
        assertNotEquals(scores.useId(), tokens.useId());
        assertEquals(authored.stateSlots().get(slot), source.stateSlots().get(slot));
        assertEquals(List.of(slot), names(source.computation().schema().entries()));
        assertEquals(List.of(new ModelStructure.StateUse("weight", slot)), scores.stateUses());
        var ports = new AuthoredPorts(source.graph());
        assertEquals(List.of(dataFormal(source)), ports.inputs(scores));
        assertEquals(List.of(result(scores)), ports.inputs(ids));
        assertEmbedding(source, tokens, result(ids), slot);

        var kept = revision.build(true);
        assertEquals(List.of(slot), names(kept.retained()));
        assertTrue(kept.initialized().isEmpty());
        assertEquals(-1L, supplied.data(slot).mismatch(kept.artifact().state().data(slot)));
    }

    @Test void frozenPretrainedTableReopensWithItsRowsInIdOrder() throws IOException {
        String slot = "tokens/weight";
        // Distinct rows for IDs 0 (padding), 1 (unknown), and 2 (ordinary token).
        float[] rows = {0, 0, -7, 9, 3, -4};
        var model = EmbeddingBuilder.pretrained("tokens", IDS, EmbeddingWeights.copyOf(3, 2, rows))
                .trainable(false).build();
        var saved = roundTrip("pretrained", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var embedding = use(source, "tokens");
        assertEquals(use(model.source().orElseThrow(), "tokens").useId().orElseThrow(), embedding.useId().orElseThrow());
        assertFalse(source.stateSlots().get(slot).trainable());
        assertEmbedding(source, embedding, dataFormal(source), slot);
        assertArrayEquals(rows, saved.state().data(slot).toArray(JAVA_FLOAT_UNALIGNED));

        // The reopened executable looks up the saved table by row, without an external initializer.
        var inference = saved.program().inference();
        var graph = inference.graph().graph();
        assertGather(new AuthoredPorts(graph), inference.graph().forwardOutputs().getFirst(),
                stateFormal(inference, slot), graph.inputs().getFirst());
        var kept = revision.build(true);
        assertEquals(List.of(slot), names(kept.retained()));
        var reopened = kept.model().orElseThrow();
        assertEquals(List.of(slot), reopened.parameters());
        assertTrue(reopened.trainableParameters().isEmpty());
        assertArrayEquals(rows, reopened.initialState().data(slot).toArray(JAVA_FLOAT_UNALIGNED));
    }

    private ModelArtifact roundTrip(String name, ModelArtifact artifact) throws IOException {
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, artifact);
        assertEquals(23, ByteBuffer.wrap(Files.readAllBytes(file)).getInt(Long.BYTES));
        return Artifacts.load(file);
    }

    private static void assertEmbedding(Model.Source source, ModelStructure use, ValueId indices, String slot) {
        assertEquals("Embedding", use.layer().kind());
        assertEquals(List.of(new ModelStructure.StateUse("weight", slot)), use.stateUses());
        var ports = new AuthoredPorts(source.graph());
        assertEquals(List.of(indices), ports.inputs(use));
        assertGather(ports, result(use), stateFormal(source.computation(), slot), indices);
    }

    private static void assertGather(AuthoredPorts ports, ValueId result, ValueId table, ValueId indices) {
        var gather = ports.producer(result);
        assertEquals(new GraphOperation.Primitive(new IndexOperation.Gather(0)), gather.operation());
        assertEquals(table, gather.inputs().getFirst());
        var actual = gather.inputs().getLast();
        while (!indices.equals(actual) && ports.producer(actual) != null
                && ports.producer(actual).operation() instanceof GraphOperation.Alias) {
            actual = ports.producer(actual).inputs().getFirst();
        }
        assertEquals(indices, actual);
    }

    private static ModelStructure use(Model.Source source, String name) {
        return source.structure().children().stream().filter(child -> child.layer().name().equals(name))
                .findFirst().orElseThrow();
    }

    private static ValueId dataFormal(Model.Source source) {
        return source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
    }

    private static ValueId stateFormal(StatefulGraph computation, String slot) {
        var binding = computation.bindings().get(computation.schema().indexOf(slot));
        return computation.graph().graph().inputs().get(binding.inputIndex());
    }

    private static ValueId result(ModelStructure use) {
        return use.anchor().orElseThrow().result();
    }

    private static List<String> names(List<StateEntry> entries) {
        return entries.stream().map(StateEntry::name).toList();
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        bytes.asFloatBuffer().put(values);
        return bytes.array();
    }
}
