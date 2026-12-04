package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueOrderOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxNativeUniqueTest {
    @TempDir Path directory;

    @Test void flattenedStringOrderAndOmittedOutputSlotsSurviveBothRoundtrips() throws Exception {
        var type = text(3, 4);
        String supplementary = "\uD800\uDC00";
        String bmp = "\uE000";
        var input = StringTensorValue.of(type.shape(), List.of(supplementary, "z", bmp, supplementary,
                "", "a", "a\0", "z", "a", "", "a\0", bmp));
        var graph = graph(type)
                .addNode(unique("sorted", "", "inverse", "counts"))
                .addNode(unique("original", "", "").addAttribute(OnnxExport.integer("sorted", 0)))
                .addOutput(OnnxValueTypes.port("sorted", text(6)))
                .addOutput(OnnxValueTypes.port("inverse", indices(12)))
                .addOutput(OnnxValueTypes.port("counts", indices(6)))
                .addOutput(OnnxValueTypes.port("original", text(6)));
        var trip = roundTrip(graph, 11);
        var nodes = trip.wire().getNodeList().stream().filter(node -> node.getOpType().equals("Unique")).toList();
        assertEquals(2, nodes.size());
        assertEquals(4, nodes.getFirst().getOutputCount());
        assertEquals("", nodes.getFirst().getOutput(1));
        assertEquals(1, nodes.getLast().getOutputCount());
        check(trip, input, results -> {
            assertText(results.get(0), Shape.of(6), "", "a", "a\0", "z", bmp, supplementary);
            assertIndices(results.get(1), 5, 3, 4, 5, 0, 1, 2, 3, 1, 0, 2, 4);
            assertIndices(results.get(2), 2, 2, 2, 2, 2, 2);
            assertText(results.get(3), Shape.of(6), supplementary, "z", bmp, "", "a", "a\0");
        });
    }

    @Test void nativeUniquePublishesInverseAndCountsForDistinctUnicodeLabels() throws Exception {
        var input = new Port("words", new ValueType.Text(Shape.ofDimensions(new DynamicDimension("word_count"))));
        var unique = ValueOrderOps.unique(input, OptionalLong.empty(), true, "distinct",
                Optional.empty(), Optional.of("inverse"), Optional.of("counts"));
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(input), List.of(unique), unique.outputs());
        var path = directory.resolve("native-unique.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(path);
        var exported = directory.resolve("native-unique.onnx");
        Onnx.write(exported, nativeModel);
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        var models = new RoundTrip(List.of(nativeModel, Onnx.read(exported)), wire);
        var labels = List.of("猫\0", "a", "猫", "a", "", "猫\0", "e\u0301", "é");
        check(models, StringTensorValue.of(Shape.of(labels.size()), labels), values -> {
            assertText(values.get(0), Shape.of(6), "", "a", "e\u0301", "é", "猫", "猫\0");
            assertIndices(values.get(1), 5, 1, 4, 1, 0, 5, 2, 3);
            assertIndices(values.get(2), 1, 2, 1, 1, 1, 2);
        });
        check(models, StringTensorValue.of(Shape.of(0), List.of()), values -> {
            assertText(values.getFirst(), Shape.of(0));
            assertIndices(values.get(1));
            assertIndices(values.get(2));
        });
        OnnxConformance.checkNativeExport(exported, "native-host-unique");
    }

    @Test void negativeAxisOrdersNoncontiguousStringSlicesByTheirFirstOccurrence() throws Exception {
        var type = text(2, 4, 2);
        var graph = graph(type)
                .addNode(unique("y", "first", "inverse", "counts")
                        .addAttribute(OnnxExport.integer("axis", -2)).addAttribute(OnnxExport.integer("sorted", 0)))
                .addOutput(OnnxValueTypes.port("y", text(2, 3, 2)))
                .addOutput(OnnxValueTypes.port("first", indices(3)))
                .addOutput(OnnxValueTypes.port("inverse", indices(4)))
                .addOutput(OnnxValueTypes.port("counts", indices(3)));
        var input = StringTensorValue.of(type.shape(), List.of("z", "a", "a", "b", "z", "a", "a", "b",
                "u", "r", "s", "q", "u", "r", "t", "q"));
        check(roundTrip(graph, 28), input, results -> {
            assertText(results.get(0), Shape.of(2, 3, 2), "z", "a", "a", "b", "a", "b", "u", "r", "s", "q", "t", "q");
            assertIndices(results.get(1), 0, 1, 3);
            assertIndices(results.get(2), 0, 1, 0, 2);
            assertIndices(results.get(3), 2, 1, 1);
        });
    }

    @Test void complexScalarOrderingCollapsesAllNaNsAndPreservesChosenBits() throws Exception {
        for (var precision : ComplexPrecision.values()) {
            boolean single = precision == ComplexPrecision.COMPLEX64;
            long negZero = single ? 0x80000000L : Long.MIN_VALUE;
            long nanA = single ? 0x7f800023L : 0x7ff0000000000023L;
            long nanB = single ? 0xffc00004L : 0xfff8000000000004L;
            long one = single ? 0x3f800000L : 0x3ff0000000000000L;
            long two = single ? 0x40000000L : 0x4000000000000000L;
            long three = single ? 0x40400000L : 0x4008000000000000L;
            long[] bits = { nanA, nanB, negZero, 0, three, nanA, 0, negZero, nanB, one,
                    two, nanA, one, negZero, two, nanB, one | negZero, 0 };
            var type = new ValueType.Complex(precision, Shape.of(3, 3));
            var result = new ValueType.Complex(precision, Shape.of(4));
            var graph = graph(type)
                    .addNode(unique("sorted", "first", "inverse", "counts"))
                    .addNode(unique("original", "originalFirst", "originalInverse", "originalCounts")
                            .addAttribute(OnnxExport.integer("sorted", 0)))
                    .addOutput(OnnxValueTypes.port("sorted", result))
                    .addOutput(OnnxValueTypes.port("first", indices(4)))
                    .addOutput(OnnxValueTypes.port("inverse", indices(9)))
                    .addOutput(OnnxValueTypes.port("counts", indices(4)))
                    .addOutput(OnnxValueTypes.port("original", result))
                    .addOutput(OnnxValueTypes.port("originalFirst", indices(4)))
                    .addOutput(OnnxValueTypes.port("originalInverse", indices(9)))
                    .addOutput(OnnxValueTypes.port("originalCounts", indices(4)));
            check(roundTrip(graph, single ? 11 : 28), complex(type, bits), results -> {
                assertBits(results.get(0), result, bits, 8, 1, 6, 5);
                assertIndices(results.get(1), 8, 1, 6, 5);
                assertIndices(results.get(2), 3, 1, 3, 1, 3, 3, 2, 3, 0);
                assertIndices(results.get(3), 1, 2, 1, 5);
                assertBits(results.get(4), result, bits, 1, 5, 6, 8);
                assertIndices(results.get(5), 1, 5, 6, 8);
                assertIndices(results.get(6), 1, 0, 1, 0, 1, 1, 2, 1, 3);
                assertIndices(results.get(7), 2, 5, 1, 1);
            });
        }
    }

    @Test void complexAxisSlicesKeepDistinctNaNsAndStableSignedZeroRepresentatives() throws Exception {
        var precision = ComplexPrecision.COMPLEX128;
        long nanA = 0x7ff0000000000023L, nanB = 0xfff8000000000004L, zero = Long.MIN_VALUE;
        long one = 0x3ff0000000000000L, two = 0x4000000000000000L;
        long[] bits = { nanA, 0, nanB, 0, zero, zero, 0, 0, two, 0, two, 0, one, zero, one, 0 };
        var type = new ValueType.Complex(precision, Shape.of(2, 4));
        var result = new ValueType.Complex(precision, Shape.of(2, 3));
        var graph = graph(type)
                .addNode(unique("y", "first", "inverse", "counts").addAttribute(OnnxExport.integer("axis", 1)))
                .addOutput(OnnxValueTypes.port("y", result))
                .addOutput(OnnxValueTypes.port("first", indices(3)))
                .addOutput(OnnxValueTypes.port("inverse", indices(4)))
                .addOutput(OnnxValueTypes.port("counts", indices(3)));
        check(roundTrip(graph, 28), complex(type, bits), results -> {
            assertBits(results.get(0), result, bits, 2, 0, 1, 6, 4, 5);
            assertIndices(results.get(1), 2, 0, 1);
            assertIndices(results.get(2), 1, 2, 0, 0);
            assertIndices(results.get(3), 2, 1, 1);
        });
    }

    @Test void emptySlicesCollapseOnlyWhenTheSelectedAxisHasElements() throws Exception {
        var type = text(2, 0, 3);
        var graph = graph(type)
                .addNode(unique("empty", "emptyFirst", "emptyInverse", "emptyCounts")
                        .addAttribute(OnnxExport.integer("axis", 1)))
                .addNode(unique("slice", "first", "inverse", "counts").addAttribute(OnnxExport.integer("axis", 0)))
                .addNode(unique("last", "", "", "lastCounts").addAttribute(OnnxExport.integer("axis", 2)))
                .addNode(unique("flat", "", "flatInverse"))
                .addOutput(OnnxValueTypes.port("empty", type))
                .addOutput(OnnxValueTypes.port("emptyFirst", indices(0)))
                .addOutput(OnnxValueTypes.port("emptyInverse", indices(0)))
                .addOutput(OnnxValueTypes.port("emptyCounts", indices(0)))
                .addOutput(OnnxValueTypes.port("slice", text(1, 0, 3)))
                .addOutput(OnnxValueTypes.port("first", indices(1)))
                .addOutput(OnnxValueTypes.port("inverse", indices(2)))
                .addOutput(OnnxValueTypes.port("counts", indices(1)))
                .addOutput(OnnxValueTypes.port("last", text(2, 0, 1)))
                .addOutput(OnnxValueTypes.port("lastCounts", indices(1)))
                .addOutput(OnnxValueTypes.port("flat", text(0)))
                .addOutput(OnnxValueTypes.port("flatInverse", indices(0)));
        check(roundTrip(graph, 11), StringTensorValue.of(type.shape(), List.of()), results -> {
            assertText(results.get(0), Shape.of(2, 0, 3));
            assertIndices(results.get(1));
            assertIndices(results.get(2));
            assertIndices(results.get(3));
            assertText(results.get(4), Shape.of(1, 0, 3));
            assertIndices(results.get(5), 0);
            assertIndices(results.get(6), 0, 0);
            assertIndices(results.get(7), 2);
            assertText(results.get(8), Shape.of(2, 0, 1));
            assertIndices(results.get(9), 3);
            assertText(results.get(10), Shape.of(0));
            assertIndices(results.get(11));
        });
    }

    @Test void rejectsInvalidOpsetControlsAndAnnotations() {
        var inputs = List.<ValueType>of(text(2, 3));
        var node = unique("y", "", "inverse").build();
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(node, 10, inputs, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(unique("y")
                .addAttribute(OnnxExport.integer("axis", -3)).build(), 28, inputs, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(unique("y")
                .addAttribute(OnnxExport.integer("sorted", 2)).build(), 28, inputs, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(unique("", "first").build(), 28, inputs, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(node, 28, inputs, Map.of("inverse", indices(2, 3))));
        assertThrows(IllegalArgumentException.class, () -> OnnxNativeUnique.read(node, 28, inputs, Map.of("inverse", indices(5))));
    }

    private RoundTrip roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(OnnxExport.irVersion(opset)).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var artifact = directory.resolve("model.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var snapshot = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, snapshot, Onnx.WeightStorage.EMBEDDED);
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported));
        return new RoundTrip(List.of(snapshot, Onnx.read(exported)), wire.getGraph());
    }

    private record RoundTrip(List<ModelArtifact> models, GraphProto wire) {}

    private static void check(RoundTrip trip, Value input, Consumer<List<Value>> inspect) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : trip.models()) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        inspect.accept(session.runValues(List.of(input)));
                    }
                }
            }
        }
    }

    private static GraphProto.Builder graph(ValueType input) {
        return GraphProto.newBuilder().setName("unique").addInput(OnnxValueTypes.port("x", input));
    }

    private static NodeProto.Builder unique(String... outputs) {
        return NodeProto.newBuilder().setOpType("Unique").addInput("x").addAllOutput(List.of(outputs));
    }

    private static ValueType.Text text(long... shape) { return new ValueType.Text(Shape.of(shape)); }

    private static ValueType.Tensor indices(long... shape) {
        return new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(shape)));
    }

    private static void assertText(Value actual, Shape shape, String... values) {
        var result = (StringTensorValue) actual;
        assertEquals(shape, result.shape());
        assertEquals(List.of(values), result.strings());
    }

    private static void assertIndices(Value actual, long... values) {
        var result = (HostValue) actual;
        assertEquals(indices(values.length).descriptor(), result.descriptor());
        assertArrayEquals(values, result.toLongArray());
    }

    private static ComplexTensorValue complex(ValueType.Complex type, long[] bits) {
        boolean single = type.precision() == ComplexPrecision.COMPLEX64;
        var data = ByteBuffer.allocate(bits.length * (single ? Integer.BYTES : Long.BYTES)).order(ByteOrder.nativeOrder());
        for (long bit : bits) {
            if (single) data.putInt((int) bit);
            else data.putLong(bit);
        }
        var lanes = new TensorDescriptor(single ? DataType.FLOAT32 : DataType.FLOAT64, Shape.of(bits.length));
        return ComplexTensorValue.of(type.precision(), type.shape(), HostValue.copyOf(lanes, data.array()));
    }

    private static void assertBits(Value actual, ValueType.Complex type, long[] bits, int... order) {
        var result = (ComplexTensorValue) actual;
        assertEquals(type, result.type());
        assertEquals(Shape.of(order.length * 2L), result.interleaved().descriptor().shape());
        var data = result.interleaved().data();
        for (int i = 0; i < order.length; i++) for (int j = 0; j < 2; j++) {
            long expected = bits[order[i] * 2 + j];
            if (type.precision() == ComplexPrecision.COMPLEX64)
                assertEquals((int) expected, data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i * 2L + j));
            else assertEquals(expected, data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i * 2L + j));
        }
    }
}
