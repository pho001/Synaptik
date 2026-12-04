package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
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
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxScan8Test {
    @TempDir Path directory;

    @Test void mixedDirectionsMaskEachRowAndDoNotExecuteThePaddedSteps() throws Exception {
        checkMaskedRows(graph(true, 0, 1), "Scan");
    }

    @Test void runtimeIntermediatesKeepMaskedReverseRowsAndEmptyShapes() throws Exception {
        checkMaskedRows(dynamicGraph(true), "Loop");
    }

    @Test void runtimeIntermediatesReverseTheEntireRowWhenLengthsAreAbsent() throws Exception {
        var initial = HostValue.floats(Shape.of(1, 2), 2, 20);
        var inputs = List.of(initial, HostValue.floats(Shape.of(1, 3, 2), 1, 10, 2, 20, 3, 30),
                HostValue.longs(Shape.of(1, 3), 0, 0, 1));
        var expected = List.of(HostValue.floats(Shape.of(1, 2), 48, 480),
                HostValue.floats(Shape.of(1, 3, 2), 23, 230, 35, 350, 48, 480));
        check(dynamicGraph(false), false, "Loop", List.of(new Sample(inputs, expected)), List.of());
    }

    @Test void maskedRowsOnlyAdvanceRandomStateForActiveSteps() throws Exception {
        var graph = graph(true, 0, 1);
        var body = graph.getNodeBuilder(0).getAttributeBuilder(1).getGBuilder();
        body.setNode(3, node("RandomUniform", "history")
                .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeProto.AttributeType.FLOAT).setF(17))
                .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeProto.AttributeType.INTS).addInts(2)));
        var models = roundTrip(graph, true, "Loop");
        var inputs = List.of(HostValue.longs(Shape.of(3), 0, 1, 2), HostValue.floats(Shape.of(3, 2), new float[6]),
                HostValue.floats(Shape.of(3, 3, 2), new float[18]),
                HostValue.longs(Shape.of(3, 3), 99, 99, 99, 0, 99, 99, 0, 1, 99));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                float[] saved = null;
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var history = session.run(inputs).getLast().toFloatArray();
                        var state = session.snapshot();
                        var rng = state.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG)
                                .findFirst().orElseThrow();
                        assertEquals(6, state.data(rng.name()).getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, 1), provider);
                        assertArrayEquals(new float[6], Arrays.copyOfRange(history, 0, 6), 0f, provider);
                        assertArrayEquals(new float[4], Arrays.copyOfRange(history, 8, 12), 0f, provider);
                        assertArrayEquals(new float[2], Arrays.copyOfRange(history, 16, 18), 0f, provider);
                        if (saved == null) saved = history;
                        else assertArrayEquals(saved, history, 0f, provider);
                    }
                }
            }
        }
    }

    private static GraphProto.Builder dynamicGraph(boolean masked) {
        var graph = graph(masked, 0, 1);
        var body = GraphProto.newBuilder(graph.getNode(0).getAttribute(1).getG())
                .clearNode()
                .addInitializer(TensorProto.newBuilder().setName("shapes").setDataType(OnnxTensor.INT64.number)
                        .addDims(2).addDims(2).addAllInt64Data(List.of(1L, 2L, 2L, 1L)))
                .addInitializer(TensorProto.newBuilder().setName("vector_shape").setDataType(OnnxTensor.INT64.number)
                        .addDims(1).addInt64Data(2))
                .addNode(node("Gather", "row", "table", "index"))
                .addNode(node("Gather", "target", "shapes", "index"))
                .addNode(node("Reshape", "matrix", "sample", "target"))
                .addNode(node("Squeeze", "squeezed", "matrix"))
                .addNode(node("Reshape", "vector", "squeezed", "vector_shape"))
                .addNode(node("Add", "sum", "state", "vector"))
                .addNode(node("Add", "next", "sum", "row"))
                .addNode(node("Identity", "history", "next"));
        graph.getNodeBuilder(0).getAttributeBuilder(1).setG(body);
        return graph;
    }

    private void checkMaskedRows(GraphProto.Builder graph, String control) throws Exception {
        var initial = HostValue.floats(Shape.of(3, 2), 5, 50, 1, 10, 2, 20);
        var data = HostValue.floats(Shape.of(3, 3, 2), 90, 900, 91, 910, 92, 920, 1, 2, 3, 4, 5, 6, 1, 10, 2, 20, 3, 30);
        // The body gathers a captured table. Padded indices would fail if the body executed eagerly.
        var indices = HostValue.longs(Shape.of(3, 3), 99, 99, 99, 0, 1, 99, 1, 0, 1);
        var input = List.of(HostValue.longs(Shape.of(3), 0, 2, 3), initial, data, indices);
        var expected = List.of(HostValue.floats(Shape.of(3, 2), 5, 50, 35, 316, 58, 580),
                HostValue.floats(Shape.of(3, 3, 2), 0, 0, 0, 0, 0, 0, 22, 212, 35, 316, 0, 0, 23, 230, 35, 350, 58, 580));
        var zeroTimeInitial = HostValue.floats(Shape.of(2, 2), 5, 50, 1, 10);
        var zeroTimeData = HostValue.floats(Shape.of(2, 0, 2));
        var zeroTimeIndices = HostValue.longs(Shape.of(2, 0));
        var zeroBatchInitial = HostValue.floats(Shape.of(0, 2));
        var zeroBatchData = HostValue.floats(Shape.of(0, 3, 2));
        check(graph, true, control, List.of(new Sample(input, expected),
                        new Sample(List.of(HostValue.longs(Shape.of(2), 0, 0), zeroTimeInitial, zeroTimeData, zeroTimeIndices),
                                List.of(zeroTimeInitial, zeroTimeData)),
                        new Sample(List.of(HostValue.longs(Shape.of(0)), zeroBatchInitial, zeroBatchData,
                                HostValue.longs(Shape.of(0, 3))), List.of(zeroBatchInitial, zeroBatchData))),
                List.of(List.of(HostValue.longs(Shape.of(3), -1, 2, 3), initial, data, indices),
                        List.of(HostValue.longs(Shape.of(3), 0, 4, 3), initial, data, indices),
                        List.of(HostValue.longs(Shape.of(2), 0, 1), zeroTimeInitial, zeroTimeData, zeroTimeIndices)));
    }

    @Test void absentLengthsUseEveryTimePositionAndPreserveTraversalOrder() throws Exception {
        var initial = HostValue.floats(Shape.of(1, 2), 2, 20);
        var input = List.of(initial, HostValue.floats(Shape.of(1, 3, 2), 1, 10, 2, 20, 3, 30),
                HostValue.longs(Shape.of(1, 3), 0, 0, 1));
        var terminal = HostValue.floats(Shape.of(1, 2), 48, 480);
        var history = Shape.of(1, 3, 2);
        check(graph(false, 0, 1), false,
                List.of(new Sample(input, List.of(terminal, HostValue.floats(history, 23, 230, 35, 350, 48, 480)))), List.of());
        check(graph(false), false,
                List.of(new Sample(input, List.of(terminal, HostValue.floats(history, 13, 130, 25, 250, 48, 480)))), List.of());
    }

    @Test void rejectsWrongLengthDescriptorAndInvalidDirections() throws Exception {
        var wrongType = graph(true);
        wrongType.getInputBuilder(0).getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.INT32.number);
        var typeError = assertThrows(IOException.class, () -> Onnx.read(source(wrongType)));
        assertTrue(typeError.getMessage().contains("sequence_lens must be INT64[B]"), typeError::getMessage);
        var directionError = assertThrows(IOException.class, () -> Onnx.read(source(graph(false, 0, 2))));
        assertTrue(directionError.getMessage().contains("Invalid directions flag"), directionError::getMessage);
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private void check(GraphProto.Builder graph, boolean masked, List<Sample> samples,
                       List<List<HostValue>> rejected) throws Exception {
        check(graph, masked, "Scan", samples, rejected);
    }

    private void check(GraphProto.Builder graph, boolean masked, String control, List<Sample> samples,
                       List<List<HostValue>> rejected) throws Exception {
        var models = roundTrip(graph, masked, control);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (int modelIndex = 0; modelIndex < models.size(); modelIndex++) {
                    String context = provider + (modelIndex == 0 ? " saved artifact" : " reimported ONNX");
                    try (var session = Execution.on(runtime).load(models.get(modelIndex)).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size(), context);
                            for (int i = 0; i < actual.size(); i++) {
                                assertEquals(sample.outputs().get(i).descriptor(), actual.get(i).descriptor(), context);
                                assertArrayEquals(sample.outputs().get(i).toFloatArray(), actual.get(i).toFloatArray(), 0f, context);
                            }
                        }
                        for (var inputs : rejected) {
                            var failure = assertThrows(IllegalArgumentException.class, () -> session.run(inputs), context);
                            assertTrue(failure.getMessage().contains("Index is outside its data axis"), failure::getMessage);
                        }
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, boolean masked, String control) throws Exception {
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, Onnx.read(source(graph)));
        var loaded = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, loaded);
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(proto.getOpsetImport(0).getVersion() >= 9);
        var rows = controlBody(proto.getGraph(), control);
        var time = controlBody(rows, control);
        assertEquals(masked, time.getNodeList().stream().anyMatch(node -> node.getOpType().equals("If")));
        return List.of(loaded, Onnx.read(exported));
    }

    private static GraphProto controlBody(GraphProto graph, String control) {
        var node = graph.getNodeList().stream().filter(candidate -> candidate.getOpType().equals(control)).findFirst().orElseThrow();
        assertTrue(node.getAttributeList().stream().noneMatch(attr -> attr.getName().equals("directions")));
        return node.getAttributeList().stream().filter(attr -> attr.getName().equals("body")).findFirst().orElseThrow().getG();
    }

    private Path source(GraphProto.Builder graph) throws IOException {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(4).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(8)).build().toByteArray());
        return source;
    }

    private static GraphProto.Builder graph(boolean masked, long... directions) {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("state", OnnxTensor.FLOAT32, 2)).addInput(port("sample", OnnxTensor.FLOAT32, 2))
                .addInput(port("index", OnnxTensor.INT64))
                .addNode(node("Gather", "row", "table", "index"))
                .addNode(node("Add", "sum", "state", "sample"))
                .addNode(node("Add", "next", "sum", "row"))
                .addNode(node("Identity", "history", "next"))
                .addOutput(port("next", OnnxTensor.FLOAT32, 2)).addOutput(port("history", OnnxTensor.FLOAT32, 2));
        var scan = node("Scan", "final", masked ? "lengths" : "", "initial", "data", "indices").addOutput("histories")
                .addAttribute(AttributeProto.newBuilder().setName("num_scan_inputs").setType(AttributeProto.AttributeType.INT).setI(2))
                .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body));
        if (directions.length != 0) {
            var flags = AttributeProto.newBuilder().setName("directions").setType(AttributeProto.AttributeType.INTS);
            for (long direction : directions) flags.addInts(direction);
            scan.addAttribute(flags);
        }
        var graph = GraphProto.newBuilder().setName("legacy_scan");
        if (masked) graph.addInput(port("lengths", OnnxTensor.INT64, "length_batch"));
        return graph.addInput(port("initial", OnnxTensor.FLOAT32, "state_batch", 2))
                .addInput(port("data", OnnxTensor.FLOAT32, "batch", "time", 2))
                .addInput(port("indices", OnnxTensor.INT64, "index_batch", "index_time"))
                .addInitializer(TensorProto.newBuilder().setName("table").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(2).addDims(2).addAllFloatData(List.of(10f, 100f, 20f, 200f)))
                .addOutput(port("final", OnnxTensor.FLOAT32, "batch", 2))
                .addOutput(port("histories", OnnxTensor.FLOAT32, "batch", "time", 2))
                .addNode(scan);
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Object... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (Object dimension : dimensions) {
            if (dimension instanceof String symbol) shape.addDimBuilder().setDimParam(symbol);
            else shape.addDimBuilder().setDimValue(((Number) dimension).longValue());
        }
        return info;
    }
}
