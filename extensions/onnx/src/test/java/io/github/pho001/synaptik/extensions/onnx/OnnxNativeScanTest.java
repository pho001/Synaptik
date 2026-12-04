package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.port;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxNativeScanTest {
    @TempDir Path directory;

    @Test void scanHonorsEachAxisAndDirectionWithLexicalCapture() throws Exception {
        var time = new DynamicDimension("T");
        var two = new StaticDimension(2);
        var state = text(Shape.of(2));
        var complex = complex(ComplexPrecision.COMPLEX128, Shape.of(2));
        var wordOutput = text(Shape.ofDimensions(two, time));
        var laneInput = complex(ComplexPrecision.COMPLEX128, Shape.ofDimensions(time, two));
        var laneOutput = complex(ComplexPrecision.COMPLEX128, Shape.ofDimensions(two, time));
        var body = GraphProto.newBuilder().setName("body")
                .addInput(port("carry", state)).addInput(port("word", state)).addInput(port("lane", complex))
                .addNode(node("StringConcat", List.of("next"), "word", "suffix"))
                .addNode(node("Identity", List.of("emitWord"), "next"))
                .addNode(node("Identity", List.of("emitLane"), "lane"))
                .addOutput(port("next", state)).addOutput(port("emitWord", state)).addOutput(port("emitLane", complex));
        var graph = GraphProto.newBuilder().setName("mixed_scan")
                .addInput(port("initial", state)).addInput(port("words", wordOutput)).addInput(port("lanes", laneInput))
                .addNode(node("Constant", List.of("suffix"))
                        .addAttribute(attribute("value_string", AttributeType.STRING).setS(ByteString.copyFromUtf8("!"))))
                .addNode(scan(body, List.of("final", "allWords", "allLanes"), 2, "initial", "words", "lanes")
                        .addAttribute(vector("scan_input_axes", -1, 0)).addAttribute(vector("scan_input_directions", 1, 0))
                        .addAttribute(vector("scan_output_axes", 1, -1)).addAttribute(vector("scan_output_directions", 1, 0)))
                .addOutput(port("final", state)).addOutput(port("allWords", wordOutput)).addOutput(port("allLanes", laneOutput));
        var models = roundTrip(graph, 20);
        var initial = strings(Shape.of(2), "start", "");
        double nan = Double.longBitsToDouble(0x7ff8000000000057L);
        check(models, List.of(initial, strings(Shape.of(2, 3), "a", "b", "c", "α", "猫", "🙂"),
                doubles(Shape.of(3, 2), -0.0, nan, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)), result -> {
            assertText(result.get(0), Shape.of(2), "a!", "α!");
            assertText(result.get(1), Shape.of(2, 3), "a!", "b!", "c!", "α!", "猫!", "🙂!");
            assertComplex(result.get(2), Shape.of(2, 3), -0.0, nan, 2, -2, 4, -4, 1, -1, 3, -3, 5, -5);
        });
        check(models, List.of(initial, strings(Shape.of(2, 0)), doubles(Shape.of(0, 2))), result -> {
            assertText(result.get(0), Shape.of(2), "start", "");
            assertText(result.get(1), Shape.of(2, 0));
            assertComplex(result.get(2), Shape.of(2, 0));
        });
        checkError(models, List.of(initial, strings(Shape.of(2, 0)), doubles(Shape.of(1, 2), 1, 2, 3, 4)));
    }

    @Test void scan8MasksEachRowAndPadsBothDtypesAfterReverse() throws Exception {
        var batch = new DynamicDimension("B");
        var many = Shape.ofDimensions(batch, OnnxValueTypes.unknown());
        var one = Shape.ofDimensions(batch);
        var text = text(Shape.scalar());
        var complex = complex(ComplexPrecision.COMPLEX64, Shape.scalar());
        var body = GraphProto.newBuilder().setName("body")
                .addInput(port("carry", complex)).addInput(port("stringItem", text)).addInput(port("complexItem", complex))
                .addNode(node("Identity", List.of("next"), "complexItem"))
                .addNode(node("Identity", List.of("stringOut"), "stringItem"))
                .addNode(node("Identity", List.of("complexOut"), "complexItem"))
                .addOutput(port("next", complex)).addOutput(port("stringOut", text)).addOutput(port("complexOut", complex));
        var graph = GraphProto.newBuilder().setName("legacy_scan")
                .addInput(port("lengths", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, one))))
                .addInput(port("initial", complex(ComplexPrecision.COMPLEX64, one)))
                .addInput(port("strings", text(many))).addInput(port("lanes", complex(ComplexPrecision.COMPLEX64, many)))
                .addNode(scan(body, List.of("last", "words", "all"), 2, "lengths", "initial", "strings", "lanes")
                        .addAttribute(vector("directions", 1, 1)))
                .addOutput(port("last", complex(ComplexPrecision.COMPLEX64, one))).addOutput(port("words", text(many)))
                .addOutput(port("all", complex(ComplexPrecision.COMPLEX64, many)));
        var models = roundTrip(graph, 8);
        var start = floats(Shape.of(3), 55, -55, 56, -56, 57, -57);
        var strings = strings(Shape.of(3, 4), "unused", "a", "b", "c", "ž", "犬", "extra", "extra", "a", "b", "c", "d");
        float[] lanes = new float[24];
        for (int i = 0; i < 12; i++) { lanes[2 * i] = i; lanes[2 * i + 1] = -i; }
        lanes[11] = -0.0f;
        var data = floats(Shape.of(3, 4), lanes);
        check(models, List.of(HostValue.longs(Shape.of(3), 0, 2, 4), start, strings, data), result -> {
            assertText(result.get(1), Shape.of(3, 4), "", "", "", "", "犬", "ž", "", "", "d", "c", "b", "a");
            assertArrayEquals(new float[] {55, -55, 4, -4, 8, -8}, ((ComplexTensorValue) result.get(0)).interleaved().toFloatArray());
            var output = ((ComplexTensorValue) result.get(2)).interleaved().toFloatArray();
            assertArrayEquals(new float[] {0, 0, 0, 0, 0, 0, 0, 0, 5, -0.0f, 4, -4, 0, 0, 0, 0,
                    11, -11, 10, -10, 9, -9, 8, -8}, output);
            assertEquals(Integer.MIN_VALUE, Float.floatToRawIntBits(output[9]));
        });
        check(models, List.of(HostValue.longs(Shape.of(3), 0, 0, 0), start, strings, data), result -> {
            assertEquals(java.util.Collections.nCopies(12, ""), ((StringTensorValue) result.get(1)).strings());
            assertArrayEquals(start.interleaved().toFloatArray(), ((ComplexTensorValue) result.get(0)).interleaved().toFloatArray());
        });
        check(models, List.of(HostValue.longs(Shape.of(0)), floats(Shape.of(0)), strings(Shape.of(0, 4)), floats(Shape.of(0, 4))), result -> {
            assertText(result.get(1), Shape.of(0, 4));
            assertEquals(Shape.of(0), ((ComplexTensorValue) result.get(0)).shape());
            assertEquals(Shape.of(0, 4), ((ComplexTensorValue) result.get(2)).shape());
        });
        checkError(models, List.of(HostValue.longs(Shape.of(3), -1, 2, 4), start, strings, data));
        checkError(models, List.of(HostValue.longs(Shape.of(3), 0, 2, 5), start, strings, data));
        checkError(models, List.of(HostValue.longs(Shape.of(3), 0, 2, 3), start, strings, floats(Shape.of(3, 3), new float[18])));
        checkError(models, List.of(HostValue.longs(Shape.of(0)), floats(Shape.of(0)), strings(Shape.of(0, 4)), floats(Shape.of(0, 3))));
        graph.removeInput(0).getNodeBuilder(0).setInput(0, "");
        var noLengths = roundTrip(graph, 8);
        check(noLengths, List.of(floats(Shape.of(0)), strings(Shape.of(0, 4)), floats(Shape.of(0, 4))), result -> {
            assertText(result.get(1), Shape.of(0, 4));
            assertEquals(Shape.of(0, 4), ((ComplexTensorValue) result.get(2)).shape());
        });
        checkError(noLengths, List.of(floats(Shape.of(0)), strings(Shape.of(0, 4)), floats(Shape.of(0, 3))));
    }

    @Test void scan8ChecksMixedStreamTimeExtentsWithoutLengthsOrEmissions() throws Exception {
        var batch = new DynamicDimension("B");
        var values = new ValueType.Tensor(OnnxTensor.INT64.descriptor(Shape.ofDimensions(batch, OnnxValueTypes.unknown())));
        var state = new ValueType.Tensor(OnnxTensor.INT64.descriptor(Shape.ofDimensions(batch)));
        var scalar = new ValueType.Tensor(OnnxTensor.INT64.descriptor(Shape.scalar()));
        var labels = text(Shape.ofDimensions(batch, OnnxValueTypes.unknown()));
        var row = GraphProto.newBuilder().setName("sum")
                .addInput(port("carry", scalar)).addInput(port("x", scalar)).addInput(port("ignored", text(Shape.scalar())))
                .addNode(node("Add", List.of("sum"), "carry", "x")).addOutput(port("sum", scalar));
        var graph = GraphProto.newBuilder().setName("mixed_time")
                .addInput(port("initial", state)).addInput(port("numbers", values)).addInput(port("labels", labels))
                .addNode(scan(row, List.of("final"), 2, "", "initial", "numbers", "labels")).addOutput(port("final", state));
        var models = roundTrip(graph, 8);
        check(models, List.of(HostValue.longs(Shape.of(1), 1), HostValue.longs(Shape.of(1, 2), 7, -3),
                strings(Shape.of(1, 2), "犬", "猫")), result -> assertArrayEquals(new long[]{5},
                ((HostValue) result.getFirst()).toLongArray()));
        var noRows = HostValue.longs(Shape.of(0));
        var emptyNumbers = HostValue.longs(Shape.of(0, 2));
        check(models, List.of(noRows, emptyNumbers, strings(Shape.of(0, 2))), result ->
                assertEquals(Shape.of(0), ((HostValue) result.getFirst()).descriptor().shape()));
        checkError(models, List.of(noRows, emptyNumbers, strings(Shape.of(0, 3))));

        graph.addInput(port("lengths", state)).getNodeBuilder(0).setInput(0, "lengths")
                .addAttribute(vector("directions", 1, 0));
        var masked = roundTrip(graph, 8);
        var initial = HostValue.longs(Shape.of(1), 1);
        var oneStep = HostValue.longs(Shape.of(1), 1);
        var zeroSteps = HostValue.longs(Shape.of(1), 0);
        var emptyTime = HostValue.longs(Shape.of(1, 0));
        var emptyLabels = strings(Shape.of(1, 0));
        check(masked, List.of(initial, emptyTime, emptyLabels, zeroSteps), result ->
                assertArrayEquals(new long[]{1}, ((HostValue) result.getFirst()).toLongArray()));
        checkError(masked, List.of(initial, emptyTime, emptyLabels, oneStep));
        checkError(masked, List.of(initial, emptyTime, emptyLabels, HostValue.longs(Shape.of(1), -1)));
        check(masked, List.of(initial, HostValue.longs(Shape.of(1, 2), 7, -3),
                strings(Shape.of(1, 2), "犬", "猫"), oneStep), result ->
                assertArrayEquals(new long[]{8}, ((HostValue) result.getFirst()).toLongArray()));
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(OnnxExport.irVersion(opset)).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var file = directory.resolve("model.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var restored = Artifacts.loadCurrent(file);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        return List.of(restored, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<? extends Value> inputs, Consumer<List<Value>> verify) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    verify.accept(session.runValues(inputs));
                }
            }
        }
    }

    private static void checkError(List<ModelArtifact> models, List<? extends Value> inputs) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(inputs), provider);
                }
            }
        }
    }

    private static ValueType.Text text(Shape shape) { return new ValueType.Text(shape); }
    private static ValueType.Complex complex(ComplexPrecision precision, Shape shape) { return new ValueType.Complex(precision, shape); }
    private static StringTensorValue strings(Shape shape, String... values) { return StringTensorValue.of(shape, List.of(values)); }
    private static ComplexTensorValue doubles(Shape shape, double... values) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX128, shape, HostValue.doubles(Shape.of(values.length), values));
    }
    private static ComplexTensorValue floats(Shape shape, float... values) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX64, shape, HostValue.floats(Shape.of(values.length), values));
    }
    private static void assertText(Value value, Shape shape, String... expected) {
        assertEquals(shape, ((StringTensorValue) value).shape());
        assertEquals(List.of(expected), ((StringTensorValue) value).strings());
    }
    private static void assertComplex(Value value, Shape shape, double... expected) {
        var complex = (ComplexTensorValue) value;
        assertEquals(shape, complex.shape());
        var actual = complex.interleaved().toDoubleArray();
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < actual.length; i++) assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]));
    }
    private static NodeProto.Builder node(String kind, List<String> output, String... input) {
        return NodeProto.newBuilder().setOpType(kind).addAllInput(List.of(input)).addAllOutput(output);
    }
    private static NodeProto.Builder scan(GraphProto.Builder body, List<String> output, int streams, String... input) {
        return node("Scan", output, input).addAttribute(OnnxExport.integer("num_scan_inputs", streams))
                .addAttribute(attribute("body", AttributeType.GRAPH).setG(body));
    }
    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }
    private static AttributeProto.Builder vector(String name, long... values) {
        var result = attribute(name, AttributeType.INTS);
        for (var value : values) result.addInts(value);
        return result;
    }
}
