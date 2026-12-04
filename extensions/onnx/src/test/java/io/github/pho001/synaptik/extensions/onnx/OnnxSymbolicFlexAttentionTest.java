package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardingSpecProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorAnnotation;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxSymbolicFlexAttentionTest {
    @Test void specializationChangesTheHeadRatioAndRejectsNonintegralGrouping(@TempDir Path directory) throws Exception {
        var source = directory.resolve("heads.onnx");
        var graph = GraphProto.newBuilder().setName("head_groups")
                .addInput(port("q", "Q")).addInput(port("k", "KV")).addInput(port("v", "KV"))
                .addNode(node("FlexAttention", "o", "q", "k", "v").setDomain("ai.onnx.preview"))
                .addOutput(port("o", "Q"));
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.preview").setVersion(1))
                .build().toByteArray());
        var saved = directory.resolve("heads.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var restored = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("normalized.onnx");
        Onnx.write(exported, restored);
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var pairs = session.run(inputs(4, 4, 9)).getFirst();
                        assertEquals(Shape.of(1, 4, 1, 1), pairs.descriptor().shape());
                        assertArrayEquals(new float[]{4, 4, 9, 9}, pairs.toFloatArray());
                        var triples = session.run(inputs(6, 4, 9)).getFirst();
                        assertEquals(Shape.of(1, 6, 1, 1), triples.descriptor().shape());
                        assertArrayEquals(new float[]{4, 4, 4, 9, 9, 9}, triples.toFloatArray());
                        assertThrows(IllegalArgumentException.class, () -> session.run(inputs(5, 4, 9)));
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void phaseMetadataKeepsFormalLocalAndCapturedValuesAfterReload(boolean placement, @TempDir Path directory) throws Exception {
        var source = directory.resolve("annotated.onnx");
        var original = annotatedModel(placement, "metadata_scale");
        Files.write(source, original.toByteArray());
        var saved = directory.resolve("annotated.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var restored = Artifacts.loadCurrent(saved);
        var phases = restored.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(If.class::isInstance).map(If.class::cast).map(If::whenTrue).toList();
        assertEquals(List.of("score_phase", "probability_phase"),
                phases.stream().map(body -> body.description().orElseThrow().name()).toList());
        assertEquals("metadata_scale", phases.getFirst().quantization().getFirst().parameters().get("SCALE_TENSOR"));
        assertEquals("gain", phases.getLast().quantization().getFirst().parameters().get("SCALE_TENSOR"));

        var exported = directory.resolve("standard.onnx");
        Onnx.write(exported, restored);
        var standard = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(standard.getOpsetImportList().stream().allMatch(opset -> opset.getDomain().isEmpty()));
        assertEquals(original.getConfigurationList(), standard.getConfigurationList());
        var root = standard.getGraph();
        var branches = root.getNodeList().stream().filter(node -> node.getOpType().equals("If")).toList();
        assertEquals(2, branches.size());
        var score = selected(branches.getFirst());
        var probability = selected(branches.getLast());
        assertEquals("score_phase", score.getName());
        assertEquals("probability_phase", probability.getName());
        var add = nodeOf(score, "Add");
        var mul = nodeOf(probability, "Mul");
        assertEquals(add.getOutput(0), score.getQuantizationAnnotation(0).getTensorName());
        assertEquals(mul.getOutput(0), probability.getQuantizationAnnotation(0).getTensorName());
        var calibration = score.getQuantizationAnnotation(0).getQuantParameterTensorNames(0).getValue();
        assertNotEquals(calibration, add.getInput(1), "The score's metadata-only scale is not the score bias");
        assertTrue(root.getInitializerList().stream().anyMatch(tensor -> tensor.getName().equals(calibration))
                || root.getNodeList().stream().anyMatch(node -> node.getOutputList().contains(calibration)));
        assertEquals(mul.getInput(1), probability.getQuantizationAnnotation(0).getQuantParameterTensorNames(0).getValue());
        assertNotEquals(add.getInput(0), mul.getInput(0), "Identically named formals bind separate attention phases");
        var softmax = nodeOf(root, "Softmax");
        assertEquals(branches.getFirst().getOutput(0), softmax.getInput(0));
        assertTrue(probability.getNodeList().stream().anyMatch(node -> node.getOpType().equals("Identity")
                && node.getInput(0).equals(softmax.getOutput(0)) && node.getOutput(0).equals(mul.getInput(0))));
        if (placement) {
            assertShard(add, 3, add.getInput(0), add.getInput(1));
            assertShard(mul, 4, mul.getInput(0), mul.getInput(1));
        }
        OnnxConformance.checkReferenceContract(exported, "flex-modifier-metadata");

        // Zero Q/K produce zero logits. The score bias [0, log(3)] gives probabilities
        // [1/4, 3/4]; the probability modifier doubles only the first without renormalizing.
        var q = HostValue.floats(Shape.of(1, 1, 1, 1), 0);
        var k = HostValue.floats(Shape.of(1, 1, 2, 1), 0, 0);
        var v = HostValue.floats(Shape.of(1, 1, 2, 1), 2, 10);
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, reimported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        assertArrayEquals(new float[]{8.5f}, session.run(List.of(q, k, v)).getFirst().toFloatArray(), 1e-5f);
                    }
                }
            }
        }
    }

    @Test void refusesAnUnboundQuantizationParameterInTheCorrectPhase(@TempDir Path directory) throws Exception {
        var source = directory.resolve("unbound.onnx");
        Files.write(source, annotatedModel(false, "missing_scale").toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("score_mod"), failure::getMessage);
        assertTrue(failure.getMessage().contains("missing_scale"), failure::getMessage);
    }

    @Test void refusesStatefulRandomnessInTheCorrectScopedPhase(@TempDir Path directory) throws Exception {
        var model = annotatedModel(false, "metadata_scale").toBuilder();
        model.getGraphBuilder().getNodeBuilder(0).getAttributeBuilder(1).getGBuilder()
                .setNode(0, node("RandomUniformLike", "weighted_probabilities", "q"));
        var source = directory.resolve("random-probability.onnx");
        Files.write(source, model.build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("prob_mod"), failure::getMessage);
        assertTrue(failure.getMessage().contains("RNG state updates"), failure::getMessage);
    }

    private static ModelProto annotatedModel(boolean placement, String scoreScale) {
        var queryShape = Shape.of(1, 1, 1, 1);
        var kvShape = Shape.of(1, 1, 2, 1);
        var scoreShape = Shape.of(1, 1, 1, 2);
        var phaseType = OnnxTensor.FLOAT32.descriptor(scoreShape);
        var add = node("Add", "biased_scores", "q", "score_bias");
        var mul = node("Mul", "weighted_probabilities", "q", "gain");
        if (placement) {
            add.addDeviceConfigurations(shard(3, "q", "score_bias"));
            mul.addDeviceConfigurations(shard(4, "q", "gain"));
        }
        var score = GraphProto.newBuilder().setName("score_phase").addInput(valueInfo("q", phaseType))
                .addNode(add).addOutput(valueInfo("biased_scores", phaseType))
                .addQuantizationAnnotation(quantization("biased_scores", scoreScale));
        var probability = GraphProto.newBuilder().setName("probability_phase").addInput(valueInfo("q", phaseType))
                .addInitializer(tensor("gain", OnnxTensor.FLOAT32, scoreShape).addFloatData(2).addFloatData(1))
                .addNode(mul).addOutput(valueInfo("weighted_probabilities", phaseType))
                .addQuantizationAnnotation(quantization("weighted_probabilities", "gain"));
        var graph = GraphProto.newBuilder().setName("annotated_attention")
                .addInput(valueInfo("q", OnnxTensor.FLOAT32.descriptor(queryShape)))
                .addInput(valueInfo("k", OnnxTensor.FLOAT32.descriptor(kvShape)))
                .addInput(valueInfo("v", OnnxTensor.FLOAT32.descriptor(kvShape)))
                .addOutput(valueInfo("y", OnnxTensor.FLOAT32.descriptor(queryShape)))
                .addInitializer(tensor("score_bias", OnnxTensor.FLOAT32, scoreShape).addFloatData(0).addFloatData((float) Math.log(3)))
                .addInitializer(tensor("metadata_scale", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(0.125f))
                .addNode(node("FlexAttention", "y", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(modifier("score_mod", score)).addAttribute(modifier("prob_mod", probability)));
        var model = ModelProto.newBuilder().setIrVersion(11).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.preview").setVersion(1));
        if (placement) model.addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(1).addDevice("worker"));
        return model.build();
    }

    private static AttributeProto.Builder modifier(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }

    private static TensorAnnotation.Builder quantization(String value, String scale) {
        return TensorAnnotation.newBuilder().setTensorName(value).addQuantParameterTensorNames(
                StringStringEntryProto.newBuilder().setKey("SCALE_TENSOR").setValue(scale));
    }

    private static NodeDeviceConfigurationProto.Builder shard(int stage, String first, String second) {
        return NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh").setPipelineStage(stage)
                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName(first).addDevice(0))
                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName(second).addDevice(0));
    }

    private static void assertShard(NodeProto node, int stage, String first, String second) {
        assertEquals(1, node.getDeviceConfigurationsCount());
        assertEquals(shard(stage, first, second).build(), node.getDeviceConfigurations(0));
    }

    private static GraphProto selected(NodeProto node) {
        return node.getAttributeList().stream().filter(attr -> attr.getName().equals("then_branch")).findFirst().orElseThrow().getG();
    }

    private static NodeProto nodeOf(GraphProto graph, String op) {
        return graph.getNodeList().stream().filter(node -> node.getOpType().equals(op)).findFirst().orElseThrow();
    }

    private static ValueInfoProto.Builder port(String name, String heads) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number).getShapeBuilder();
        shape.addDimBuilder().setDimValue(1);
        shape.addDimBuilder().setDimParam(heads);
        shape.addDimBuilder().setDimValue(1);
        shape.addDimBuilder().setDimValue(1);
        return value;
    }

    private static List<HostValue> inputs(int queries, float... values) {
        var kvShape = Shape.of(1, values.length, 1, 1);
        return List.of(HostValue.floats(Shape.of(1, queries, 1, 1), new float[queries]),
                HostValue.floats(kvShape, new float[values.length]), HostValue.floats(kvShape, values));
    }
}
