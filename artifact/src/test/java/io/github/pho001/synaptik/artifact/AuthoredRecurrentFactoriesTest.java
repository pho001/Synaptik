package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredRecurrentFactoriesTest {
    @Test void acceptsExternallyProvidedParameterWithoutInventingAnInitializer(@TempDir Path temp) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var name = "block/weight";
        state.bind(new StateEntry(name, StateRole.PARAMETER, input), Tensor.input(input), null);
        var model = state.authoredModel("block", "ExternalParameter", Map.of(), List.of(input), List.of("input"), List.of("output"),
                (inputs, bindings, mode) -> ForwardResult.of(inputs.getFirst().mul(bindings.get(name))));
        var bytes = MemorySegment.ofArray(new float[]{3.5f, -7f});
        var path = temp.resolve("external-parameter.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState(Map.of(name, bytes.toArray(ValueLayout.JAVA_BYTE)))));
        var revision = ModelRevision.open(Artifacts.load(path));
        var restored = revision.build(true);
        assertEquals(-1L, bytes.mismatch(restored.artifact().state().data(name)));
        assertEquals(List.of(name), restored.model().orElseThrow().trainableParameters());
        var missing = assertThrows(IllegalArgumentException.class, () -> revision.build(false));
        assertEquals("No authored initializer for state: " + name, missing.getMessage());
    }

    @Test void integerBufferColdInitializationDoesNotResetRetainedState(@TempDir Path temp) throws IOException {
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var name = "block/counter";
        state.bind(new StateEntry(name, StateRole.BUFFER, descriptor), Tensor.input(descriptor),
                new Model.Initialization(Initializers.zeros(), 3));
        var model = state.authoredModel("block", "Counter", Map.of(), List.of(descriptor), List.of("input"), List.of("output"),
                (inputs, bindings, mode) -> ForwardResult.of(inputs.getFirst().add(bindings.get(name))));
        var bytes = MemorySegment.ofArray(new long[]{37}).toArray(ValueLayout.JAVA_BYTE);
        var path = temp.resolve("integer-buffer.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState(Map.of(name, bytes))));
        var revision = ModelRevision.open(Artifacts.load(path));
        assertEquals(37L, revision.build(true).artifact().state().data(name).get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
        assertEquals(0L, revision.build(false).artifact().state().data(name).get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
    }

    @ParameterizedTest
    @EnumSource(value = PrecisionPolicy.class, names = {"FLOAT32", "FLOAT16", "BFLOAT16", "MIXED_FLOAT16", "MIXED_BFLOAT16"})
    void infersMissingHistoricalRecurrentPrecisionAndKeepsTheFrozenPhase(PrecisionPolicy policy, @TempDir Path temp)
            throws IOException {
        boolean cell = policy != PrecisionPolicy.FLOAT32;
        var input = new TensorDescriptor(policy.parameterType(), cell ? Shape.of(1, 3) : Shape.of(2, 1, 3));
        var initialization = InitializationOptions.defaults(23);
        var original = cell ? Recurrent.rnnCell("cell", input, 2, policy, initialization)
                : Recurrent.bidirectionalLstm("stack", input, 2, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT,
                        policy, initialization);
        var slot = original.parameters().getFirst();
        var bytes = original.initialState().data(slot).toArray(ValueLayout.JAVA_BYTE);
        bytes[0] ^= 1;
        var learned = original.initialState(Map.of(slot, bytes));
        var captured = ModelPreparation.inference(original, learned);
        var boundary = new LayerInfo(cell ? "cell" : "stack", cell ? "RNNCell" : "BidirectionalLSTM",
                original.inputDescriptors(), original.outputDescriptors(), original.parameters());
        var attributes = cell
                ? Map.of("hiddenSize", "2", "initialState", "INPUT", "bias", "true", "direction", "FORWARD")
                : Map.of("hiddenSize", "2", "initialState", "INPUT", "bias", "true", "lengthAware", "true");
        var detached = new ModelStructure(boundary, List.of(), attributes);
        var graph = captured.program().inference();
        var historical = new ModelProgram(graph, Optional.empty(), Map.of());
        var path = temp.resolve("recurrent-v22.synmodel");
        LegacyV22Fixture.save(path, new ArtifactMigration.Archive(new ModelArtifact(historical, learned), Optional.of(detached)));

        var archive = ArtifactMigration.load(path);
        var saved = archive.model();
        assertTrue(saved.program().source().isEmpty());
        assertFalse(archive.hierarchy().orElseThrow().attributes().containsKey("precision"));
        var promoted = ArtifactMigration.promoteDefinition(archive);
        assertEquals(graph, promoted.program().inference());
        assertEquals(saved.program().inputNames(), promoted.program().inputNames());
        assertEquals(saved.program().outputNames(), promoted.program().outputNames());
        var current = temp.resolve("recurrent.synmodel");
        Artifacts.save(current, promoted);
        var revision = ModelRevision.open(Artifacts.load(current));
        assertEquals(cell ? "RNNCell" : "BidirectionalLSTM", revision.definition().layer().kind());
        var reopened = revision.build(true);
        var model = reopened.model().orElseThrow();
        assertEquals(policy, model.precision());
        assertEquals(original.inputDescriptors(), model.inputDescriptors());
        assertEquals(original.outputDescriptors(), model.outputDescriptors());
        assertEquals(original.schema().entries(), reopened.retained());
        assertEquals(graph, reopened.artifact().program().inference());
        for (var entry : original.schema().entries())
            assertEquals(-1L, learned.data(entry.name()).mismatch(reopened.artifact().state().data(entry.name())), entry.name());
    }

    @Test void distinctDirectionsRetainTheirOwnersAndSeedsAfterReopening(@TempDir Path temp) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 3));
        var model = Recurrent.bidirectionalLstm("stack", input, 2, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT,
                PrecisionPolicy.FLOAT32, InitializationOptions.defaults(23));
        var initial = model.initialState();
        var path = temp.resolve("recurrent.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        var revision = ModelRevision.open(Artifacts.load(path));
        var slots = revision.authoredSource().orElseThrow().stateSlots();
        var forward = slots.get("stack/forward/inputWeight").ownerId();
        var reverse = slots.get("stack/reverse/inputWeight").ownerId();
        assertNotEquals(forward, reverse);
        assertNotEquals(-1L, initial.data("stack/forward/inputWeight").mismatch(initial.data("stack/reverse/inputWeight")));
        for (String role : List.of("hiddenWeight", "bias")) {
            assertEquals(forward, slots.get("stack/forward/" + role).ownerId());
            assertEquals(reverse, slots.get("stack/reverse/" + role).ownerId());
        }
        var cold = revision.build(false);
        assertEquals(initial.schema().entries(), cold.initialized());
        for (var entry : initial.schema().entries())
            assertEquals(-1L, initial.data(entry.name()).mismatch(cold.artifact().state().data(entry.name())), entry.name());
    }
}
