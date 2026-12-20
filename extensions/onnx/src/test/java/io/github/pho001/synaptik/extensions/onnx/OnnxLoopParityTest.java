package io.github.pho001.synaptik.extensions.onnx;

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
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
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

class OnnxLoopParityTest {
    @TempDir Path directory;

    @Test void denseLoop1WithOnlyTripCountIgnoresFalseBodyCondition() throws Exception {
        var body = body().addInput(port("previous", OnnxTensor.FLOAT32))
                .addOutput(port("next", OnnxTensor.FLOAT32))
                .addNode(node("Identity", "stop").addOutput("continue"))
                .addNode(node("Add", "previous", "delta").addOutput("next"));
        var graph = GraphProto.newBuilder().setName("historical_loop")
                .addInput(port("limit", OnnxTensor.INT64)).addInput(port("initial", OnnxTensor.FLOAT32))
                .addInput(port("delta", OnnxTensor.FLOAT32)).addInput(port("stop", OnnxTensor.BOOL))
                .addOutput(port("final", OnnxTensor.FLOAT32))
                .addNode(loop(body, "limit", "", "initial").addOutput("final"));
        check(graph, 1, List.of(
                new Example(List.of(integer(3), decimal(2), decimal(5), flags(Shape.scalar(), (byte) 0)), List.of(decimal(17))),
                new Example(List.of(integer(0), decimal(2), decimal(5), flags(Shape.scalar(), (byte) 0)), List.of(decimal(2))),
                new Example(List.of(integer(-4), decimal(2), decimal(5), flags(Shape.scalar(), (byte) 0)), List.of(decimal(2)))));
    }

    @Test void doesNotMergeAnInitialCarryWithAnIndependentCaptureOfTheSameValue() throws Exception {
        var body = body().addInput(port("previous", OnnxTensor.FLOAT32))
                .addOutput(port("next", OnnxTensor.FLOAT32))
                .addNode(node("Identity", "active").addOutput("continue"))
                .addNode(node("Add", "previous", "x").addOutput("next"));
        var graph = GraphProto.newBuilder().setName("shared_carry")
                .addInput(port("limit", OnnxTensor.INT64)).addInput(port("x", OnnxTensor.FLOAT32))
                .addInput(port("other", OnnxTensor.FLOAT32)).addOutput(port("final", OnnxTensor.FLOAT32))
                .addNode(loop(body, "limit", "", "x").addOutput("final"));
        assertTrue(Onnx.read(write(graph, 11)).program().source().isEmpty());
        check(graph, 11, List.of(new Example(List.of(integer(2), decimal(3), decimal(10)), List.of(decimal(9)))));
    }

    @Test void loop11WithTrailingConditionOmittedStacksHistoryWithoutCarries() throws Exception {
        var body = body().addOutput(port("sample", OnnxTensor.INT64))
                .addInitializer(falseValue("stop"))
                .addNode(node("Identity", "stop").addOutput("continue"))
                .addNode(node("Add", "iteration", "offset").addOutput("sample"));
        var graph = GraphProto.newBuilder().setName("history_only_loop")
                .addInitializer(TensorProto.newBuilder().setName("limit").setDataType(OnnxTensor.INT64.number).addInt64Data(3))
                .addInput(port("offset", OnnxTensor.INT64)).addOutput(port("history", OnnxTensor.INT64, 3))
                .addNode(loop(body, "limit").addOutput("history"));
        check(graph, 11, List.of(new Example(List.of(integer(10)), List.of(HostValue.longs(Shape.of(3), 10, 11, 12)))));
    }

    @Test void boundedLoopKeepsHeterogeneousCarriesAndHistoriesInPosition() throws Exception {
        var body = body().addInput(port("previous_integer", OnnxTensor.INT64))
                .addInput(port("previous_vector", OnnxTensor.FLOAT32, 2))
                .addOutput(port("next_integer", OnnxTensor.INT64)).addOutput(port("next_vector", OnnxTensor.FLOAT32, 2))
                .addOutput(port("integer_sample", OnnxTensor.INT64)).addOutput(port("vector_sample", OnnxTensor.FLOAT32, 2))
                .addOutput(port("condition_sample", OnnxTensor.BOOL))
                .addInitializer(falseValue("stop"))
                .addInitializer(TensorProto.newBuilder().setName("one").setDataType(OnnxTensor.INT64.number).addInt64Data(1))
                .addNode(node("Identity", "stop").addOutput("continue"))
                .addNode(node("Add", "previous_integer", "one").addOutput("next_integer"))
                .addNode(node("Add", "previous_vector", "delta").addOutput("next_vector"))
                .addNode(node("Identity", "previous_integer").addOutput("integer_sample"))
                .addNode(node("Identity", "next_vector").addOutput("vector_sample"))
                .addNode(node("Identity", "active").addOutput("condition_sample"));
        var graph = GraphProto.newBuilder().setName("multi_state_loop")
                .addInput(port("limit", OnnxTensor.INT64)).addInput(port("initial_integer", OnnxTensor.INT64))
                .addInput(port("initial_vector", OnnxTensor.FLOAT32, 2)).addInput(port("delta", OnnxTensor.FLOAT32, 2))
                .addOutput(port("final_integer", OnnxTensor.INT64)).addOutput(port("final_vector", OnnxTensor.FLOAT32, 2))
                .addOutput(history("integers", OnnxTensor.INT64)).addOutput(history("vectors", OnnxTensor.FLOAT32, 2))
                .addOutput(history("conditions", OnnxTensor.BOOL))
                .addNode(loop(body, "limit", "", "initial_integer", "initial_vector")
                        .addAllOutput(List.of("final_integer", "final_vector", "integers", "vectors", "conditions")));
        var vector = HostValue.floats(Shape.of(2), 2, -1);
        var delta = HostValue.floats(Shape.of(2), 3, -4);
        var empty = List.of(integer(10), vector, HostValue.longs(Shape.of(0)), HostValue.floats(Shape.of(0, 2)), flags(Shape.of(0)));
        check(graph, 17, List.of(new Example(List.of(integer(3), integer(10), vector, delta),
                        List.of(integer(13), HostValue.floats(Shape.of(2), 11, -13), HostValue.longs(Shape.of(3), 10, 11, 12),
                                HostValue.floats(Shape.of(3, 2), 5, -5, 8, -9, 11, -13), flags(Shape.of(3), (byte) 1, (byte) 0, (byte) 0))),
                new Example(List.of(integer(0), integer(10), vector, delta), empty),
                new Example(List.of(integer(-2), integer(10), vector, delta), empty)));
    }

    @Test void loopRejectsOmittingBothTerminationInputs() throws Exception {
        var body = body().addOutput(port("sample", OnnxTensor.INT64))
                .addNode(node("Identity", "active").addOutput("continue"))
                .addNode(node("Identity", "iteration").addOutput("sample"));
        for (var inputs : List.of(new String[0], new String[]{"", ""})) {
            var graph = GraphProto.newBuilder().setName("unconditional_loop")
                    .addOutput(history("history", OnnxTensor.INT64)).addNode(loop(body, inputs).addOutput("history"));
            var error = assertThrows(IOException.class, () -> Onnx.read(write(graph, 11)));
            assertTrue(error.getMessage().contains("Loop requires a trip count or an initial condition to terminate"), error::getMessage);
        }
    }

    private record Example(List<HostValue> inputs, List<HostValue> outputs) {}

    private void check(GraphProto.Builder graph, int opset, List<Example> examples) throws Exception {
        var imported = Onnx.read(write(graph, opset));
        if (graph.getName().equals("historical_loop")) {
            var loop = imported.program().source().orElseThrow().structure().children().getFirst();
            assertEquals("RegionLoop", loop.layer().kind());
            assertEquals(List.of("input/0", "input/2", "capture/0", "capture/1"),
                    loop.children().stream().map(child -> child.attributes().get("role")).toList());
        }
        var export = directory.resolve("export.onnx");
        Onnx.write(export, imported);
        var models = List.of(imported, Onnx.read(export));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var example : examples) {
                            var actual = session.run(example.inputs());
                            assertEquals(example.outputs().stream().map(HostValue::descriptor).toList(),
                                    actual.stream().map(HostValue::descriptor).toList(), provider);
                            for (int i = 0; i < actual.size(); i++)
                                assertArrayEquals(example.outputs().get(i).toByteArray(), actual.get(i).toByteArray(), provider + " output " + i);
                        }
                    }
                }
            }
        }
    }

    private Path write(GraphProto.Builder graph, int opset) throws IOException {
        var model = ModelProto.newBuilder().setIrVersion(opset == 1 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build();
        return Files.write(directory.resolve("source.onnx"), model.toByteArray());
    }

    private static GraphProto.Builder body() {
        return GraphProto.newBuilder().setName("step").addInput(port("iteration", OnnxTensor.INT64))
                .addInput(port("active", OnnxTensor.BOOL)).addOutput(port("continue", OnnxTensor.BOOL));
    }

    private static ValueInfoProto.Builder history(String name, OnnxTensor type, long... trailing) {
        var value = port(name, type);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        shape.addDimBuilder();
        for (long dimension : trailing) shape.addDimBuilder().setDimValue(dimension);
        return value;
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static NodeProto.Builder node(String op, String... inputs) {
        return NodeProto.newBuilder().setOpType(op).addAllInput(List.of(inputs));
    }

    private static NodeProto.Builder loop(GraphProto.Builder body, String... inputs) {
        return node("Loop", inputs).addAttribute(AttributeProto.newBuilder().setName("body")
                .setType(AttributeProto.AttributeType.GRAPH).setG(body));
    }

    private static TensorProto.Builder falseValue(String name) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.BOOL.number).addInt32Data(0);
    }

    private static HostValue integer(long value) { return HostValue.longs(Shape.scalar(), value); }

    private static HostValue decimal(float value) { return HostValue.floats(Shape.scalar(), value); }

    private static HostValue flags(Shape shape, byte... values) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape), values);
    }
}
