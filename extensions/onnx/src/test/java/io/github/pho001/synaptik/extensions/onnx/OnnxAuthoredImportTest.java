package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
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
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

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
