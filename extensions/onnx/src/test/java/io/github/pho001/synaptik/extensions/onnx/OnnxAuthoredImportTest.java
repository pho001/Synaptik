package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static org.junit.jupiter.api.Assertions.*;

class OnnxAuthoredImportTest {
    @TempDir Path directory;

    private static ModelProto.Builder relu() {
        var input = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        return ModelProto.newBuilder().setIrVersion(8).setDocString("test model")
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .setGraph(GraphProto.newBuilder().setName("single").addInput(valueInfo("features", input))
                        .addNode(node("Relu", "scores", "features").setName("activation").setDocString("clip negatives"))
                        .addOutput(valueInfo("scores", input)));
    }

    private ModelArtifact reopen(ModelArtifact artifact, String name) throws IOException {
        var path = directory.resolve(name + ".synmodel");
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name))
                .findFirst().orElseThrow();
    }

    @Test void importsEditsAndVerifiesNamedReluAcrossNativeSaves() throws Exception {
        var file = directory.resolve("relu.onnx");
        Files.write(file, relu().build().toByteArray());
        var imported = Onnx.read(file);
        for (var artifact : List.of(imported, Onnx.readWithBatchDiagnostics(file, true).model())) {
            var p = artifact.program();
            assertEquals(List.of("features"), p.inputNames());
            assertEquals(List.of("scores"), p.outputNames());
            assertEquals(Model.InputPolicy.EXACT, p.source().orElseThrow().inputs().getFirst().policy());
            assertEquals("test model", p.metadata().orElseThrow().document());
            assertEquals("activation", p.annotations().orElseThrow().nodes().values().iterator().next().name());
            assertTrue(p.phaseOrigins().isPresent());
        }
        Files.delete(file);
        var original = reopen(imported, "a");
        var revision = ModelRevision.open(original);
        var activation = use(revision, "activation");
        assertEquals("ReLU", activation.layer().kind());
        var id = activation.useId().orElseThrow();
        var tanh = Model.builder().inputExact(activation.layer().inputs().getFirst()).tanh().build();
        var changed = revision.withUseName(id, "rectify")
                .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of()).build(true).artifact();
        var edited = reopen(changed, "b");
        assertEquals(id, use(ModelRevision.open(edited), "rectify").useId().orElseThrow());
        assertEquals(original.program().metadata(), edited.program().metadata());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var inputs = List.of(HostValue.floats(Shape.of(2), -2, 1));
            for (var artifact : List.of(imported, original, edited)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    assertArrayEquals(new float[]{0, artifact == edited ? (float) Math.tanh(1) : 1},
                            session.run(inputs).getFirst().toFloatArray(), 1e-6f);
                }
            }
        }
        var p = original.program();
        var swapped = new ModelProgram(edited.program().tensorInference(), p.training(), p.dimensions(), p.evaluation(),
                p.portNames(), p.metadata(), p.inputDefaults(), p.annotations(), p.structuredInference(),
                p.statefulTraining(), p.source(), p.phaseOrigins());
        var bad = directory.resolve("bad.synmodel");
        var error = assertThrows(IOException.class, () -> Artifacts.save(bad, new ModelArtifact(swapped, original.state())));
        assertTrue(error.getMessage().contains("inference"), error::getMessage);
        assertFalse(Files.exists(bad));
    }

    private ModelArtifact gemm() throws IOException {
        var path = directory.resolve("gemm.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            Files.copy(stream, path);
        }
        var original = Onnx.read(path);
        Files.delete(path);
        return reopen(original, "a");
    }

    private static ModelStructure.Anchor input(ModelRevision revision, int index) {
        var source = revision.authoredSource().orElseThrow();
        return new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(index).graphInputIndex()));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsGemmAtItsDataBoundaryWithoutFoldingScalesIntoWeights(String provider) throws IOException {
        var original = gemm();
        var revision = ModelRevision.open(original);
        var linear = use(revision, "linear");
        var activation = use(revision, "activation");
        assertEquals("Gemm", linear.layer().kind());
        assertEquals("2.0", linear.attributes().get("alpha"));
        assertEquals("0.5", linear.attributes().get("beta"));
        assertEquals("true", linear.attributes().get("transB"));
        assertEquals(List.of("weight", "bias"), linear.stateUses().stream().map(ModelStructure.StateUse::role).toList());
        assertEquals(List.of("Gemm", "ReLU"), revision.definition().children().stream()
                .map(child -> child.layer().kind()).filter(kind -> !kind.startsWith("Scope")).toList());
        var id = linear.useId().orElseThrow();
        var relu = activation.useId().orElseThrow();
        assertTrue(revision.canInsertBeforeUse(id, 0));
        assertEquals(List.of(0, 1, 2), revision.editablePublications());
        assertThrows(IllegalArgumentException.class, () -> revision.withOperand(relu, 0, activation.anchor().orElseThrow()));
        assertThrows(IllegalArgumentException.class, () -> revision.withOperand(id, 0, input(revision, 1)));
        assertFalse(Files.exists(directory.resolve("b.synmodel")));

        var data = linear.layer().inputs().getFirst();
        var added = revision.withUseName(relu, "rectify").withDataInput("other", data);
        var tanh = Model.builder().inputExact(data).tanh().build();
        var changed = added.withOperand(id, 0, input(added, 2))
                .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of()).build(true).artifact();
        var edited = reopen(changed, "b");
        var reopened = ModelRevision.open(edited);
        assertEquals(List.of("linear", "rectify"), edited.program().annotations().orElseThrow().nodes().values()
                .stream().map(node -> node.name()).toList());
        assertEquals(id, use(reopened, "linear").useId().orElseThrow());
        assertEquals(relu, use(reopened, "rectify").useId().orElseThrow());
        assertEquals(List.of("features/čísla", "state_1", "other"), edited.program().inputNames());
        assertEquals(List.of("activated", "scores", "state_1"), edited.program().outputNames());
        assertEquals(original.state().schema(), edited.state().schema());
        for (var entry : original.state().schema().entries())
            assertEquals(-1L, original.state().data(entry.name()).mismatch(edited.state().data(entry.name())));
        var duplicate = reopen(revision.withPublication(0, linear.anchor().orElseThrow()).build(true).artifact(), "c");
        assertEquals(original.program().outputNames(), duplicate.program().outputNames());
        var retained = duplicate.program().annotations().orElseThrow();
        assertTrue(retained.exportGraph().isPresent());
        retained.check(duplicate.program().inference().graph().graph());
        var restored = ModelRevision.open(duplicate).withPublication(0, use(ModelRevision.open(duplicate), "activation")
                .anchor().orElseThrow()).build(true).artifact();
        assertEquals(original.program().annotations().orElseThrow().nodes(), restored.program().annotations().orElseThrow().nodes());
        var first = HostValue.floats(Shape.of(1, 3), 1, 0, 0);
        var other = HostValue.floats(Shape.of(1, 3), -1, 0, 0);
        var side = HostValue.floats(Shape.scalar(), 7);
        float t = (float) Math.tanh(1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            try (var session = Execution.on(runtime).load(edited).compileInference()) {
                for (var x : List.of(first, other)) {
                    var results = session.run(List.of(x, side, other));
                    assertArrayEquals(new float[]{0, 1.5f + 2 * t}, results.getFirst().toFloatArray(), 1e-5f);
                    assertArrayEquals(new float[]{-1 - 2 * t, 1.5f + 2 * t}, results.get(1).toFloatArray(), 1e-5f);
                    assertEquals(7, results.getLast().toFloatArray()[0]);
                }
            }
            try (var session = Execution.on(runtime).load(duplicate).compileInference()) {
                var results = session.run(List.of(first, side));
                assertArrayEquals(new float[]{1, -.5f}, results.getFirst().toFloatArray());
                assertArrayEquals(results.getFirst().toFloatArray(), results.get(1).toFloatArray());
                assertEquals(7, results.getLast().toFloatArray()[0]);
            }
        }
    }

    @Test void refusesAnUnverifiedGemmInletEvenWithTheRightDescriptor() throws IOException {
        var original = gemm();
        var revision = ModelRevision.open(original);
        var source = revision.authoredSource().orElseThrow();
        var root = source.structure();
        var block = root.children().getFirst();
        var inlet = block.children().getFirst();
        var invalid = new ModelStructure(inlet.layer(), inlet.children(), inlet.attributes(), inlet.useId(),
                inlet.stateUses(), Optional.of(input(revision, 0)));
        var children = new ArrayList<>(root.children());
        children.set(0, new ModelStructure(block.layer(), List.of(invalid), block.attributes(), block.useId(),
                block.stateUses(), block.anchor()));
        var tree = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var damaged = new Model.Source(source.computation(), tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        var model = Model.fromSource(damaged, original.state());
        var draft = ModelRevision.open(ModelPreparation.inference(model, original.state()));
        var id = block.useId().orElseThrow();
        assertFalse(draft.canInsertBeforeUse(id, 0));
        assertThrows(IllegalArgumentException.class, () -> draft.withOperand(id, 0, input(draft, 0)));
    }

    @Test void leavesTrainingInfoInChargeOfItsInferenceAndAlgorithm() throws Exception {
        var file = directory.resolve("training.onnx");
        var model = relu().addTrainingInfo(TrainingInfoProto.newBuilder()
                .setAlgorithm(GraphProto.newBuilder().setName("step")));
        Files.write(file, model.build().toByteArray());
        var program = reopen(Onnx.read(file), "training").program();
        assertTrue(program.source().isEmpty());
        assertEquals("step", program.statefulTraining().orElseThrow().algorithms().getFirst().name());
    }
}
