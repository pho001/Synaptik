package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxShortTimeFourierTest {
    @TempDir Path directory;

    @Test void nativeWindowUsesOnlyCompleteFramesAcrossSymbolicSignalLengths() throws Exception {
        var one = new StaticDimension(1);
        var signal = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(one, new DynamicDimension("time"), one));
        var window = Tensor.input(DataType.FLOAT64, Shape.of(3));
        var output = Signal.stft(signal, 2, window, null, true);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(signal, window)),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var weights = HostValue.doubles(Shape.of(3), 1, 0, 1);
        check(artifact, List.of(new Sample(List.of(HostValue.doubles(Shape.of(1, 5, 1), 1, 1, 3, 0, 5), weights),
                        HostValue.doubles(Shape.of(1, 2, 2, 2), 4, 0, -.5, 1.5 * Math.sqrt(3), 8, 0, .5, 2.5 * Math.sqrt(3))),
                new Sample(List.of(HostValue.doubles(Shape.of(1, 2, 1), 1, 2), weights),
                        HostValue.doubles(Shape.of(1, 0, 2, 2)))), List.of());
    }

    @Test void runtimeWindowLengthAndHopPreserveBothComponents() throws Exception {
        var graph = GraphProto.newBuilder().setName("complex_stft")
                .addInput(port("signal", OnnxTensor.FLOAT32, 1, 3, 2))
                .addInput(port("hop", OnnxTensor.INT32)).addInput(port("window", OnnxTensor.FLOAT32, -1))
                .addInput(port("length", OnnxTensor.INT32)).addOutput(port("spectra", OnnxTensor.FLOAT32, 1, -1, -1, 2))
                .addNode(NodeProto.newBuilder().setOpType("STFT").addAllInput(List.of("signal", "hop", "window", "length"))
                        .addOutput("spectra").addAttribute(AttributeProto.newBuilder().setName("onesided")
                                .setType(AttributeProto.AttributeType.INT).setI(0)));
        var signal = HostValue.floats(Shape.of(1, 3, 2), 1, 2, 3, 4, 5, 6);
        var two = HostValue.ints(Shape.scalar(), 2);
        var one = HostValue.ints(Shape.scalar(), 1);
        var weights = HostValue.floats(Shape.of(2), 1, 2);
        var imported = read(graph, 17);
        var block = imported.program().source().orElseThrow().structure().children().getFirst();
        assertEquals("STFT", block.layer().kind());
        assertEquals("false", block.attributes().get("onesided"));
        assertEquals(List.of("signal", "frameStep", "window", "frameLength"),
                block.children().stream().map(child -> child.attributes().get("role")).toList());
        check(imported, List.of(new Sample(List.of(signal, one, weights, two),
                        HostValue.floats(Shape.of(1, 2, 2, 2), 7, 10, -5, -6, 13, 16, -7, -8)),
                new Sample(List.of(signal, two, HostValue.floats(Shape.of(1), 1), one),
                        HostValue.floats(Shape.of(1, 2, 1, 2), 1, 2, 5, 6))),
                List.of(List.of(signal, HostValue.ints(Shape.scalar(), 0), weights, two), List.of(signal, one, weights, one)));
    }

    @Test void fixedStepAndLengthSurviveAsSettingsWithoutInventingRuntimePorts() throws Exception {
        var graph = GraphProto.newBuilder().setName("fixed")
                .addInput(port("signal", OnnxTensor.FLOAT32, 1, 6, 1))
                .addOutput(port("spectrum", OnnxTensor.FLOAT32, 1, 3, 2, 2))
                .addNode(NodeProto.newBuilder().setOpType("STFT").addAllInput(List.of("signal", "hop", "", "length"))
                        .addOutput("spectrum"));
        for (String name : List.of("hop", "length"))
            graph.addInitializer(TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addInt64Data(2));
        var file = directory.resolve("fixed.synmodel");
        Artifacts.save(file, read(graph, 17));
        var block = Artifacts.load(file).program().source().orElseThrow().structure().children().getFirst();
        assertEquals("STFT", block.layer().kind());
        assertEquals(1, block.layer().inputs().size());
        assertEquals("2", block.attributes().get("frameStep"));
        assertEquals("2", block.attributes().get("frameLength"));
    }

    @Test void anotherConsumerOfAFoldedStepDoesNotCreateAWireToTheSpectrum() throws Exception {
        var graph = GraphProto.newBuilder().setName("shared_step")
                .addInput(port("signal", OnnxTensor.FLOAT32, 1, 6, 1)).addInput(port("other", OnnxTensor.INT64))
                .addOutput(port("spectrum", OnnxTensor.FLOAT32, 1, 3, 2, 2)).addOutput(port("sum", OnnxTensor.INT64))
                .addNode(NodeProto.newBuilder().setOpType("Add").addAllInput(List.of("a", "b")).addOutput("step"))
                .addNode(NodeProto.newBuilder().setOpType("STFT").addAllInput(List.of("signal", "step", "", "length"))
                        .addOutput("spectrum"))
                .addNode(NodeProto.newBuilder().setOpType("Add").addAllInput(List.of("other", "step")).addOutput("sum"));
        for (String name : List.of("a", "b", "length"))
            graph.addInitializer(TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number)
                    .addInt64Data(name.equals("length") ? 2 : 1));
        var block = read(graph, 17).program().source().orElseThrow().structure().children().stream()
                .filter(use -> use.layer().kind().equals("STFT")).findFirst().orElseThrow();
        assertEquals("2", block.attributes().get("frameStep"));
        assertEquals(List.of("signal"), block.children().stream().map(child -> child.attributes().get("role")).toList());

        // With symbolic time the IR still uses the shared scalar to validate a fixed descriptor range.
        graph.setInput(0, port("signal", OnnxTensor.FLOAT32, 1, -1, 1))
                .setOutput(0, port("spectrum", OnnxTensor.FLOAT32, 1, -1, 2, 2));
        graph.getNodeBuilder(1).setInput(1, "length").setInput(3, "step");
        assertTrue(read(graph, 17).program().source().isEmpty());
    }

    @Test void gradientRebindsAFoldedHopWithAnOmittedWindow() throws Exception {
        String training = "ai.onnx.preview.training";
        var graph = GraphProto.newBuilder().setName("stft_at_replacement")
                .addInput(port("signal", OnnxTensor.FLOAT32, 1, 3, 2))
                .addInput(port("hop_at", OnnxTensor.INT32))
                .addInitializer(TensorProto.newBuilder().setName("hop").setDataType(OnnxTensor.INT32.number).addInt32Data(1))
                .addInitializer(TensorProto.newBuilder().setName("length").setDataType(OnnxTensor.INT32.number).addInt32Data(2))
                .addNode(NodeProto.newBuilder().setOpType("STFT").addAllInput(List.of("signal", "hop", "", "length"))
                        .addOutput("spectra").addAttribute(AttributeProto.newBuilder().setName("onesided")
                                .setType(AttributeProto.AttributeType.INT).setI(0)))
                .addNode(NodeProto.newBuilder().setOpType("Mul").addAllInput(List.of("spectra", "spectra")).addOutput("energy"))
                .addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput("energy").addOutput("loss")
                        .addAttribute(AttributeProto.newBuilder().setName("keepdims").setType(AttributeProto.AttributeType.INT).setI(0)))
                .addNode(NodeProto.newBuilder().setDomain(training).setOpType("Gradient")
                        .addAllInput(List.of("signal", "hop_at")).addOutput("gradient")
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("signal")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("hop"))))
                .addOutput(port("gradient", OnnxTensor.FLOAT32, 1, 3, 2));
        var source = directory.resolve("stft-at-replacement.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(source);
        var signal = HostValue.floats(Shape.of(1, 3, 2), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            // Each length-two spectrum has twice the energy of its frame. Hop 1 reuses the middle sample.
            assertArrayEquals(new float[]{4, 8, 24, 32, 20, 24},
                    session.run(List.of(signal, HostValue.ints(Shape.scalar(), 1))).getFirst().toFloatArray(), 1e-5f);
            assertArrayEquals(new float[]{4, 8, 12, 16, 0, 0},
                    session.run(List.of(signal, HostValue.ints(Shape.scalar(), 2))).getFirst().toFloatArray(), 1e-5f);
        }
    }

    @Test void floatingRangeSupportsDescendingFractionalStepsAndRejectsZeroAcrossFormats() throws Exception {
        var graph = GraphProto.newBuilder().setName("fractional_range")
                .addInput(port("start", OnnxTensor.FLOAT64)).addInput(port("limit", OnnxTensor.FLOAT64))
                .addInput(port("step", OnnxTensor.FLOAT64)).addOutput(port("output", OnnxTensor.FLOAT64, -1))
                .addNode(NodeProto.newBuilder().setOpType("Range").addAllInput(List.of("start", "limit", "step")).addOutput("output"));
        var start = HostValue.doubles(Shape.scalar(), 2);
        var limit = HostValue.doubles(Shape.scalar(), -1);
        var step = HostValue.doubles(Shape.scalar(), -.75);
        check(read(graph, 17), List.of(new Sample(List.of(start, limit, step), HostValue.doubles(Shape.of(4), 2, 1.25, .5, -.25)),
                        new Sample(List.of(limit, start, step), HostValue.doubles(Shape.of(0)))),
                List.of(List.of(start, limit, HostValue.doubles(Shape.scalar(), 0))));
    }

    private ModelArtifact read(GraphProto.Builder graph, int opset) throws Exception {
        var file = directory.resolve("source.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(file);
    }

    private void check(ModelArtifact artifact, List<Sample> samples, List<List<HostValue>> invalid) throws Exception {
        var file = directory.resolve("signal.synmodel");
        Artifacts.save(file, artifact);
        var restored = Artifacts.load(file);
        var export = directory.resolve("signal.onnx");
        Onnx.write(export, restored);
        var reimported = Onnx.read(export);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, reimported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs()).getFirst();
                            assertEquals(sample.output().descriptor(), actual.descriptor(), provider);
                            if (actual.descriptor().dataType() == DataType.FLOAT64) {
                                assertArrayEquals(sample.output().toDoubleArray(), actual.toDoubleArray(), 1e-12, provider);
                            } else {
                                assertArrayEquals(sample.output().toFloatArray(), actual.toFloatArray(), 1e-5f, provider);
                            }
                        }
                        for (var input : invalid) assertThrows(IllegalArgumentException.class, () -> session.run(input), provider);
                    }
                }
            }
        }
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... extents) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (var extent : extents) {
            var axis = shape.addDimBuilder();
            if (extent >= 0) axis.setDimValue(extent);
        }
        return port;
    }

    private record Sample(List<HostValue> inputs, HostValue output) {}
}
