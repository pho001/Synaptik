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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Direction;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Gru;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Layout;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Lstm;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Options;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Output;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.PackedWeights;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.ResetMode;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.Weights;
import io.github.pho001.synaptik.tensor.RecurrentActivation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.tensor.RecurrentActivation.Kind.AFFINE;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class ConfiguredRecurrentOnnxTest {
    @TempDir Path directory;

    @Test void persistedNativeAndOnnxPackedLstmAgreeOnPeepholesAndCoupledClippedGates() throws Exception {
        var x = input(1, 1, 1);
        var c = input(1, 1, 1);
        var w = input(1, 4, 1);
        var r = input(1, 4, 1);
        var p = input(1, 3);
        var identity = new RecurrentActivation(AFFINE, 1, 0);
        var result = ConfiguredRecurrentScan.apply(x, null, null, c, new Weights(w, r, null, null, p),
                new Options(Layout.TIME_MAJOR, Direction.FORWARD, List.of(new Lstm(identity, identity,
                        new RecurrentActivation(AFFINE, 2, 1), true)), .5f, Set.of(Output.FINAL_HIDDEN, Output.FINAL_CELL)));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(result.finalHidden(), result.finalCell()))
                .withInputs(List.of(x, w, r, c, p)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("x", "w", "r", "c", "p"), List.of("h", "cell"));
        var nativeModel = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("configured.synmodel");
        Artifacts.save(nativePath, nativeModel);
        var saved = Artifacts.loadCurrent(nativePath);
        var nativeArgs = List.of(values(Shape.of(1, 1, 1), 1), values(Shape.of(1, 4, 1), .125, .25, 2, -.25),
                values(Shape.of(1, 4, 1), 0, 0, 0, 0), values(Shape.of(1, 1, 1), 1), values(Shape.of(1, 3), .25, -.25, .5));

        var node = NodeProto.newBuilder().setOpType("LSTM").addAllInput(List.of("x", "w", "r", "", "", "", "c", "p"))
                .addAllOutput(List.of("", "h", "cell"))
                .addAttribute(integer("input_forget", 1)).addAttribute(activations(3))
                .addAttribute(attribute("clip", AttributeProto.AttributeType.FLOAT).setF(.5f))
                .addAttribute(floats("activation_alpha", 1, 1, 2)).addAttribute(floats("activation_beta", 0, 0, 1));
        var wire = importGraph(GraphProto.newBuilder().setName("wire_lstm")
                .addInput(port("x", 1, 1, 1)).addInput(port("w", 1, 4, 1)).addInput(port("r", 1, 4, 1))
                .addInput(port("c", 1, 1, 1)).addInput(port("p", 1, 3)).addNode(node)
                .addOutput(port("h", 1, 1, 1)).addOutput(port("cell", 1, 1, 1)), "wire_lstm");
        var onnxArgs = List.of(nativeArgs.get(0), values(Shape.of(1, 4, 1), .125, -.25, .25, 2),
                nativeArgs.get(2), nativeArgs.get(3), values(Shape.of(1, 3), .25, .5, -.25));
        var expected = List.of(values(Shape.of(1, 1, 1), .41015625), values(Shape.of(1, 1, 1), .8125));
        check(saved, nativeArgs, expected);
        check(roundTrip(saved, "native_lstm"), nativeArgs, expected);
        check(roundTrip(wire, "reexport_lstm"), onnxArgs, expected);
        OnnxConformance.checkNativeExport(directory.resolve("native_lstm.onnx"), "native-configured-lstm");
    }

    @Test void onnxGruReadsBothResetModesWithSeparatePackedBiasesAndTerminalOnly() throws Exception {
        var graph = GraphProto.newBuilder().setName("wire_gru")
                .addInput(port("x", 1, 1, 1)).addInput(port("w", 1, 6, 1)).addInput(port("r", 1, 6, 2))
                .addInput(port("b", 1, 12)).addInput(port("h", 1, 1, 2));
        for (int mode = 0; mode <= 1; mode++) {
            String y = "terminal_" + mode;
            graph.addNode(NodeProto.newBuilder().setOpType("GRU").addAllInput(List.of("x", "w", "r", "b", "", "h"))
                    .addAllOutput(List.of("", y)).addAttribute(integer("linear_before_reset", mode))
                    .addAttribute(activations(2)).addAttribute(floats("activation_alpha", 1, 1)))
                    .addOutput(port(y, 1, 1, 2));
        }
        var model = roundTrip(importGraph(graph, "wire_gru"), "reexport_gru");
        check(model, List.of(values(Shape.of(1, 1, 1), 1), values(Shape.of(1, 6, 1), .25, .5, .5, .75, 1, 2),
                        values(Shape.of(1, 6, 2), 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0),
                        values(Shape.of(1, 12), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -1), values(Shape.of(1, 1, 2), 2, 4)),
                List.of(values(Shape.of(1, 1, 2), 5, 3), values(Shape.of(1, 1, 2), 3.5, 3.375)));
    }

    @Test void exportsBothNativelyConfiguredGruResetModes() throws Exception {
        var x = input(1, 1, 1);
        var h = input(1, 1, 2);
        var w = input(1, 6, 1);
        var r = input(1, 6, 2);
        var bias = input(1, 12);
        var identity = new RecurrentActivation(AFFINE, 1, 0);
        var weights = new PackedWeights(w, r, bias, null, 2, List.of(1, 0, 2), List.of());
        var outcomes = List.of(ResetMode.BEFORE_LINEAR, ResetMode.AFTER_LINEAR).stream().map(mode ->
                ConfiguredRecurrentScan.applyPacked(x, null, h, null, weights, new Options(Layout.TIME_MAJOR, Direction.FORWARD,
                        List.of(new Gru(identity, identity, mode)), Float.POSITIVE_INFINITY, Set.of(Output.FINAL_HIDDEN)))
                        .finalHidden()).toList();
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outcomes).withInputs(List.of(x, w, r, bias, h)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("x", "w", "r", "bias", "h"), List.of("before", "after"));
        var file = directory.resolve("configured_gru.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var model = Artifacts.loadCurrent(file);
        var inputs = List.of(values(Shape.of(1, 1, 1), 1), values(Shape.of(1, 6, 1), .25, .5, .5, .75, 1, 2),
                values(Shape.of(1, 6, 2), 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0),
                values(Shape.of(1, 12), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -1), values(Shape.of(1, 1, 2), 2, 4));
        var expected = List.of(values(Shape.of(1, 1, 2), 5, 3), values(Shape.of(1, 1, 2), 3.5, 3.375));
        check(model, inputs, expected);
        check(roundTrip(model, "native_gru"), inputs, expected);
        OnnxConformance.checkNativeExport(directory.resolve("native_gru.onnx"), "native-configured-gru");
    }

    private ModelArtifact importGraph(GraphProto.Builder graph, String name) throws IOException {
        var path = directory.resolve(name + ".onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(22)).build().toByteArray());
        return Onnx.read(path);
    }

    private ModelArtifact roundTrip(ModelArtifact model, String name) throws IOException {
        var path = directory.resolve(name + ".onnx");
        Onnx.write(path, model);
        return Onnx.read(path);
    }

    private static void check(ModelArtifact artifact, List<HostValue> inputs, List<HostValue> expected) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                var actual = session.run(inputs);
                assertEquals(expected.size(), actual.size(), provider);
                for (int i = 0; i < expected.size(); i++) {
                    assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor(), provider);
                    assertArrayEquals(expected.get(i).toDoubleArray(), actual.get(i).toDoubleArray(), 1e-12, provider);
                }
            }
        }
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }
    private static HostValue values(Shape shape, double... values) { return HostValue.doubles(shape, values); }
    private static AttributeProto.Builder attribute(String name, AttributeProto.AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }
    private static AttributeProto.Builder integer(String name, long value) {
        return attribute(name, AttributeProto.AttributeType.INT).setI(value);
    }
    private static AttributeProto.Builder floats(String name, float... values) {
        var attribute = attribute(name, AttributeProto.AttributeType.FLOATS);
        for (float value : values) attribute.addFloats(value);
        return attribute;
    }
    private static AttributeProto.Builder activations(int count) {
        var attribute = attribute("activations", AttributeProto.AttributeType.STRINGS);
        for (int i = 0; i < count; i++) attribute.addStrings(ByteString.copyFromUtf8("Affine"));
        return attribute;
    }
    private static ValueInfoProto.Builder port(String name, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT64.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return port;
    }
}
