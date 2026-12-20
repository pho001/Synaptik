package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxImportTest {
    @TempDir Path directory;

    @Test void preservesInputOrderAndPublishesBothAnIntermediateAndABypassAlongsideLstm() throws Exception {
        var graph = GraphProto.newBuilder().setName("preparation")
                .addInput(tensor("features", 2, 1, 1)).addInput(vector("separate"))
                .addOutput(tensor("sequence", 2, 1, 1, 1)).addOutput(tensor("prepared", 2, 1, 1)).addOutput(vector("separate"))
                .addInitializer(recurrentWeight("W")).addInitializer(recurrentWeight("R"))
                .addNode(NodeProto.newBuilder().setName("prepare").setOpType("Identity").addInput("features").addOutput("prepared"))
                .addNode(NodeProto.newBuilder().setName("recurrent").setOpType("LSTM")
                        .addAttribute(AttributeProto.newBuilder().setName("hidden_size").setType(AttributeProto.AttributeType.INT).setI(1))
                        .addInput("prepared").addInput("W").addInput("R").addOutput("sequence"));

        var artifact = read(graph);
        assertEquals(List.of("features", "separate"), artifact.program().inputNames());
        assertEquals(List.of("sequence", "prepared", "separate"), artifact.program().outputNames());
        var features = HostValue.floats(Shape.of(2, 1, 1), 2, -3);
        var separate = HostValue.floats(Shape.of(2), 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            var outputs = session.run(List.of(features, separate));
            assertEquals(Shape.of(2, 1, 1, 1), outputs.get(0).descriptor().shape());
            assertArrayEquals(new float[]{0, 0}, outputs.get(0).toFloatArray());
            assertArrayEquals(features.toFloatArray(), outputs.get(1).toFloatArray());
            assertArrayEquals(separate.toFloatArray(), outputs.get(2).toFloatArray());
        }
    }

    @Test void keepsSharedInitializerOutOfPublicInputsAndPreservesConcatOrder() throws Exception {
        var graph = GraphProto.newBuilder().setName("inputs")
                .addInput(vector("left")).addInput(vector("right")).addOutput(tensor("result", 4))
                .addInitializer(TensorProto.newBuilder().setName("offset").setDataType(OnnxTensor.FLOAT32.number).addFloatData(1))
                .addNode(NodeProto.newBuilder().setOpType("Add").addInput("offset").addInput("right").addOutput("shifted"))
                .addNode(NodeProto.newBuilder().setOpType("Add").addInput("shifted").addInput("offset").addOutput("twice"))
                .addNode(NodeProto.newBuilder().setOpType("Concat").addInput("left").addInput("twice").addOutput("result")
                        .addAttribute(AttributeProto.newBuilder().setName("axis").setType(AttributeProto.AttributeType.INT).setI(0)));

        var artifact = read(graph);
        assertEquals(List.of("left", "right"), artifact.program().inputNames());
        assertEquals(1, artifact.state().schema().entries().size());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            var outputs = session.run(List.of(HostValue.floats(Shape.of(2), -4, 2), HostValue.floats(Shape.of(2), 3, 5)));
            assertArrayEquals(new float[]{-4, 2, 5, 7}, outputs.getFirst().toFloatArray());
        }
    }

    @Test void sharesSliceWeightsAndFoldsTheirIndices() throws Exception {
        var weights = TensorProto.newBuilder().setName("local.weight").setDataType(OnnxTensor.FLOAT32.number)
                .addDims(4).addDims(5);
        for (int i = 0; i < 4 * 5; i++) weights.addFloatData(i);
        var graph = GraphProto.newBuilder().setName("shared_weights").addOutput(tensor("result", 4, 5))
                .addInitializer(weights).addInitializer(index("zero", 0)).addInitializer(index("split", 2))
                .addInitializer(index("limit", 4))
                .addNode(NodeProto.newBuilder().setName("first").setOpType("Slice")
                        .addInput("local.weight").addInput("zero").addInput("split").addInput("zero").addOutput("head"))
                .addNode(NodeProto.newBuilder().setName("second").setOpType("Slice")
                        .addInput("local.weight").addInput("split").addInput("limit").addInput("zero").addOutput("tail"))
                .addNode(NodeProto.newBuilder().setName("join").setOpType("Concat").addInput("head").addInput("tail")
                        .addOutput("result").addAttribute(AttributeProto.newBuilder().setName("axis")
                                .setType(AttributeProto.AttributeType.INT).setI(0)));

        var artifact = read(graph);
        assertTrue(artifact.program().inputNames().isEmpty());
        assertEquals(1, artifact.state().schema().entries().size());
        assertEquals(Shape.of(4, 5), artifact.state().schema().entries().getFirst().descriptor().shape());
    }

    @Test void rejectsUnresolvedOperandsAndOutputs() throws Exception {
        var graph = GraphProto.newBuilder().setName("invalid").addInput(vector("input")).addOutput(vector("result"))
                .addNode(identity("first", "middle", "middle")).addNode(identity("second", "middle", "result"));
        var cycle = assertThrows(IOException.class, () -> read(graph));
        assertTrue(cycle.getMessage().contains("middle"), cycle::getMessage);

        graph.getNodeBuilder(0).setInput(0, "input");
        graph.removeNode(1);
        var missingOutput = assertThrows(IOException.class, () -> read(graph));
        assertTrue(missingOutput.getMessage().contains("result"), missingOutput::getMessage);
    }

    private ModelArtifact read(GraphProto.Builder graph) throws IOException {
        var file = directory.resolve("model.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        return Onnx.read(file);
    }

    private static TensorProto.Builder index(String name, long value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(value);
    }

    private static NodeProto.Builder identity(String name, String input, String output) {
        return NodeProto.newBuilder().setName(name).setOpType("Identity").addInput(input).addOutput(output);
    }

    private static TensorProto.Builder recurrentWeight(String name) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.FLOAT32.number)
                .addDims(1).addDims(4).addDims(1).addFloatData(0).addFloatData(0).addFloatData(0).addFloatData(0);
    }

    private static ValueInfoProto.Builder vector(String name) {
        return tensor(name, 2);
    }

    private static ValueInfoProto.Builder tensor(String name, long... axes) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number).getShapeBuilder();
        for (long axis : axes) shape.addDimBuilder().setDimValue(axis);
        return value;
    }
}
