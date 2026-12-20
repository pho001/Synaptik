package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.*;

class OnnxAffineParametersTest {
    private static final Shape MATRIX = Shape.of(1, 1);
    @TempDir Path directory;

    private GraphProto.Builder pair(boolean shared, boolean overridable) {
        var type = OnnxTensor.FLOAT32;
        var graph = GraphProto.newBuilder().setName("pair").addInput(valueInfo("x", type.descriptor(MATRIX)))
                .addInitializer(tensor("w", type, MATRIX).addFloatData(2))
                .addInitializer(tensor("b", type, Shape.of(1)).addFloatData(1));
        if (!shared) graph.addInitializer(tensor("v", type, MATRIX).addFloatData(2));
        if (overridable) graph.addInput(valueInfo("b", type.descriptor(Shape.of(1))));
        return graph.addNode(node("Gemm", "left", "x", "w", "b").setName("first"))
                .addNode(node("Gemm", "right", "x", shared ? "w" : "v", "b").setName("second"))
                .addNode(node("Add", "sum", "left", "right").setName("combine"))
                .addOutput(valueInfo("sum", type.descriptor(MATRIX)));
    }

    private ModelArtifact read(GraphProto.Builder graph) throws IOException {
        return read(graph, 18);
    }

    private ModelArtifact read(GraphProto.Builder graph, int opset) throws IOException {
        var file = directory.resolve("pair.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var model = Onnx.read(file);
        Files.delete(file);
        return model;
    }

    private static String slot(ModelArtifact model, int branch, int role) {
        return model.program().source().orElseThrow().structure().children().get(branch).stateUses().get(role).slot();
    }

    @ParameterizedTest @ValueSource(ints = {6, 7})
    void exactMatrixBiasCanBeFrozenWithOrWithoutAShapeAssertion(int opset) throws IOException {
        var graph = pair(true, false).setInitializer(1, tensor("b", OnnxTensor.FLOAT32, MATRIX).addFloatData(1));
        var file = directory.resolve("exact.synmodel");
        Artifacts.save(file, read(graph, opset));
        var original = Artifacts.load(file);
        var weight = slot(original, 0, 0);
        var bias = slot(original, 0, 1);
        var converted = ModelRevision.open(original).withParameters(Map.of(weight, true, bias, false)).build(true).artifact();
        assertEquals(List.of(weight), converted.program().source().orElseThrow().trainableParameters());
        assertEquals(StateRole.PARAMETER, converted.state().schema().entry(bias).role());
        assertEquals(-1L, original.state().data(bias).mismatch(converted.state().data(bias)));
    }

    @ParameterizedTest @ValueSource(booleans = {true, false})
    void promotesTheChosenSlotsWithoutSplittingOrMergingOwners(boolean shared) throws Exception {
        var original = read(pair(shared, false));
        var revision = ModelRevision.open(original);
        var w = slot(original, 0, 0);
        var v = slot(original, 1, 0);
        var b = slot(original, 0, 1);
        assertEquals(shared, w.equals(v));
        assertEquals(shared ? Set.of(w, b) : Set.of(w, b, v), revision.convertibleBuffers());
        var built = revision.withParameters(Map.of(w, true, b, false)).build(true);
        assertTrue(built.initialized().isEmpty());
        assertEquals(built.artifact().program().schema().entries(), built.retained());
        var file = directory.resolve("pair.synmodel");
        Artifacts.save(file, built.artifact());
        var saved = Artifacts.load(file);
        var before = original.program().source().orElseThrow();
        var after = saved.program().source().orElseThrow();
        assertEquals(List.of(w), after.trainableParameters());
        assertEquals(before.computation().bindings(), after.computation().bindings());
        assertEquals(before.structure(), after.structure());
        for (var entry : saved.program().schema().entries()) {
            var name = entry.name();
            var expected = name.equals(w) || name.equals(b) ? StateRole.PARAMETER : StateRole.BUFFER;
            assertEquals(expected, entry.role());
            assertEquals(StateRole.BUFFER, original.program().schema().entry(name).role());
            assertEquals(before.stateSlots().get(name).ownerId(), after.stateSlots().get(name).ownerId());
            assertEquals(before.stateSlots().get(name).localName(), after.stateSlots().get(name).localName());
            assertEquals(-1L, saved.state().data(name).mismatch(original.state().data(name)));
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var model : List.of(original, saved)) {
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    assertArrayEquals(new float[]{6}, session.run(List.of(HostValue.floats(MATRIX, 1))).getFirst().toFloatArray());
                }
            }
        }
    }

    @Test void rejectsTheWholeSelectionIfOneSlotIsAPublicDefault() throws Exception {
        var model = read(pair(true, true));
        var w = slot(model, 0, 0);
        var b = slot(model, 0, 1);
        var revision = ModelRevision.open(model);
        assertEquals(Set.of(w), revision.convertibleBuffers());
        assertThrows(IllegalArgumentException.class, () -> revision.withParameters(Map.of(w, true, b, true)));
        assertSame(model, revision.build(true).artifact());
        var changed = revision.withParameters(Map.of(w, true)).build(true).artifact();
        assertEquals(model.program().inputDefaults(), changed.program().inputDefaults());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var inputs = List.of(HostValue.floats(MATRIX, 1));
            assertArrayEquals(new float[]{10}, session.run(inputs, Map.of("b", HostValue.floats(Shape.of(1), 3)))
                    .getFirst().toFloatArray());
            assertArrayEquals(new float[]{6}, session.run(inputs).getFirst().toFloatArray());
        }
    }

    @Test void rejectsAWeightAlsoUsedOutsideTheAffineComputation() throws Exception {
        var graph = pair(true, false).addNode(node("Add", "other", "x", "w"))
                .addOutput(valueInfo("other", OnnxTensor.FLOAT32.descriptor(MATRIX)));
        var model = read(graph);
        var revision = ModelRevision.open(model);
        assertEquals(Set.of(slot(model, 0, 1)), revision.convertibleBuffers());
        assertThrows(IllegalArgumentException.class, () -> revision.withParameters(Map.of(slot(model, 0, 0), true)));
    }
}
