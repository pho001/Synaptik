package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueIndexingOps;
import io.github.pho001.synaptik.artifact.ValueType;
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
import io.github.pho001.synaptik.image.Image.ChannelPacking;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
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
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxNativeIndexingTest {
    @TempDir Path directory;

    @Test void legacySliceAttributesSurviveExportAsInitializerInputs() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy-slice")
                .addInput(OnnxValueTypes.port("x", text(2, 3)))
                .addNode(node("Slice", "out", "x").addAttribute(vector("starts", -2))
                        .addAttribute(vector("ends", Long.MAX_VALUE)).addAttribute(vector("axes", 1)))
                .addOutput(OnnxValueTypes.port("out", text(2, 2)));
        check(roundTrip(graph, 1), List.of(strings(2, 3)), result ->
                assertStrings(result.getFirst(), "b", "c", "e", "f"));
    }

    @Test void modernSliceRestoresBlankAxesSlotAndPreservesComplex32BitComponents() throws Exception {
        var precision = ValueType.ComplexPrecision.COMPLEX64;
        var graph = GraphProto.newBuilder().setName("reverse-slice")
                .addInput(OnnxValueTypes.port("x", new ValueType.Complex(precision, Shape.of(3))))
                .addInput(OnnxValueTypes.port("start", dense(DataType.INT32, 1)))
                .addInput(OnnxValueTypes.port("end", dense(DataType.INT32, 1)))
                .addInput(OnnxValueTypes.port("step", dense(DataType.INT32, 1)))
                .addNode(node("Slice", "out", "x", "start", "end", "", "step"))
                .addOutput(OnnxValueTypes.port("out", new ValueType.Complex(precision, Shape.of(2))));
        int[] bits = {0x7fc000a7, Integer.MIN_VALUE, 0, 0x40000000, 0xffc00031, Integer.MIN_VALUE};
        var components = new float[bits.length];
        for (int i = 0; i < bits.length; i++) components[i] = Float.intBitsToFloat(bits[i]);
        var input = ComplexTensorValue.of(precision, Shape.of(3), HostValue.floats(Shape.of(6), components));
        check(roundTrip(graph, 13), List.of(input, HostValue.ints(Shape.of(1), Integer.MAX_VALUE),
                HostValue.ints(Shape.of(1), Integer.MIN_VALUE), HostValue.ints(Shape.of(1), -2)), result -> {
            var value = (ComplexTensorValue) result.getFirst();
            assertEquals(precision, value.type().precision());
            var out = value.interleaved().toFloatArray();
            var actual = new int[out.length];
            for (int i = 0; i < out.length; i++) actual[i] = Float.floatToRawIntBits(out[i]);
            assertArrayEquals(new int[] {bits[4], bits[5], bits[0], bits[1]}, actual);
        });
    }

    @Test void nativeComplexSliceRebindsRuntimeBoundsWithoutLosingEitherLane() throws Exception {
        var precision = ValueType.ComplexPrecision.COMPLEX64;
        var data = new Port("pixels", new ValueType.Complex(precision, Shape.of(3)));
        var starts = new Port("start", dense(DataType.INT32, 1));
        var ends = new Port("end", dense(DataType.INT32, 1));
        var strides = new Port("stride", dense(DataType.INT32, 1));
        var old = ValueIndexingOps.slice(new Port("old_pixels", data.type()), new Port("old_start", starts.type()),
                new Port("old_end", ends.type()), Optional.empty(), Optional.of(new Port("old_stride", strides.type())), "old");
        var inputs = List.of(data, starts, ends, strides);
        var window = ValueIndexingOps.rebind(old, inputs, "selected");
        var schema = new StateSchema(List.of());
        var root = new Block(inputs, List.of(window), window.outputs());
        var nativePath = directory.resolve("slice.synmodel");
        Artifacts.save(nativePath, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var loaded = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("slice.onnx");
        Onnx.write(exported, loaded);
        var variants = List.of(loaded, Onnx.read(exported));
        int[] bits = {0x7fc000a7, Integer.MIN_VALUE, 0, 0x40000000, 0xffc00031, Integer.MIN_VALUE};
        var lanes = new float[bits.length];
        for (int i = 0; i < bits.length; i++) lanes[i] = Float.intBitsToFloat(bits[i]);
        var pixels = ComplexTensorValue.of(precision, Shape.of(3), HostValue.floats(Shape.of(6), lanes));
        for (var test : List.of(new int[]{Integer.MAX_VALUE, Integer.MIN_VALUE, -2, 2, 0},
                new int[]{0, 3, 1, 0, 1, 2}, new int[]{0, 0, 1})) {
            check(variants, List.of(pixels, HostValue.ints(Shape.of(1), test[0]), HostValue.ints(Shape.of(1), test[1]),
                    HostValue.ints(Shape.of(1), test[2])), values -> {
                var result = (ComplexTensorValue) values.getFirst();
                assertEquals(Shape.of(test.length - 3), result.shape());
                var actual = result.interleaved().toFloatArray();
                for (int i = 3; i < test.length; i++) for (int lane = 0; lane < 2; lane++)
                    assertEquals(bits[2 * test[i] + lane], Float.floatToRawIntBits(actual[2 * (i - 3) + lane]));
            });
        }
        OnnxConformance.checkNativeExport(exported, "native-bitwise-complex-slice");
    }

    @Test void gathersTilesCompressesAndReversesStringTensors() throws Exception {
        var graph = GraphProto.newBuilder().setName("string-indexing")
                .addInput(OnnxValueTypes.port("x", text(2, 3)))
                .addInput(OnnxValueTypes.port("elements", dense(DataType.INT32, 2, 2)))
                .addInput(OnnxValueTypes.port("tuples", dense(DataType.INT64, 2, 2, 1)))
                .addInput(OnnxValueTypes.port("repeats", dense(DataType.INT64, 2)))
                .addInput(OnnxValueTypes.port("condition", dense(DataType.BOOL, 2)))
                .addInput(OnnxValueTypes.port("lengths", dense(DataType.INT64, 2)))
                .addNode(node("GatherElements", "gathered", "x", "elements").addAttribute(OnnxExport.integer("axis", -1)))
                .addNode(node("GatherND", "batched", "x", "tuples").addAttribute(OnnxExport.integer("batch_dims", 1)))
                .addNode(node("Tile", "tiled", "x", "repeats"))
                .addNode(node("Compress", "compressed", "x", "condition").addAttribute(OnnxExport.integer("axis", -1)))
                .addNode(node("Compress", "flat", "x", "condition"))
                .addNode(node("ReverseSequence", "reversed", "x", "lengths")
                        .addAttribute(OnnxExport.integer("batch_axis", 0)).addAttribute(OnnxExport.integer("time_axis", 1)))
                .addOutput(OnnxValueTypes.port("gathered", text(2, 2)))
                .addOutput(OnnxValueTypes.port("batched", text(2, 2)))
                .addOutput(OnnxValueTypes.port("tiled", text(2, 6)))
                .addOutput(OnnxValueTypes.port("compressed", text(2, 1)))
                .addOutput(OnnxValueTypes.port("flat", text(1)))
                .addOutput(OnnxValueTypes.port("reversed", text(2, 3)));
        check(roundTrip(graph, 13), List.of(strings(2, 3), HostValue.ints(Shape.of(2, 2), -1, 0, 1, -1),
                HostValue.longs(Shape.of(2, 2, 1), 1, 0, -1, 0), HostValue.longs(Shape.of(2), 1, 2),
                HostValue.copyOf(dense(DataType.BOOL, 2).descriptor(), new byte[] {0, 1}), HostValue.longs(Shape.of(2), 3, 0)), result -> {
            assertStrings(result.get(0), "c", "a", "e", "f");
            assertStrings(result.get(1), "b", "a", "f", "d");
            assertStrings(result.get(2), "a", "b", "c", "a", "b", "c", "d", "e", "f", "d", "e", "f");
            assertStrings(result.get(3), "b", "e");
            assertStrings(result.get(4), "b");
            assertStrings(result.get(5), "c", "b", "a", "d", "e", "f");
        });
    }

    @Test void bothSpatialModesKeepComplex128PayloadsAndExportCrdSpaceToDepthAt28() throws Exception {
        var precision = ValueType.ComplexPrecision.COMPLEX128;
        var source = new ValueType.Complex(precision, Shape.of(1, 2, 2, 4));
        var target = new ValueType.Complex(precision, Shape.of(1, 8, 1, 2));
        var mode = AttributeProto.newBuilder().setName("mode").setType(AttributeType.STRING)
                .setS(ByteString.copyFromUtf8("CRD"));
        var graph = GraphProto.newBuilder().setName("spatial")
                .addInput(OnnxValueTypes.port("x", source))
                .addNode(node("SpaceToDepth", "dcr", "x").addAttribute(OnnxExport.integer("blocksize", 2)))
                .addNode(node("SpaceToDepth", "crd", "x").addAttribute(OnnxExport.integer("blocksize", 2)).addAttribute(mode))
                .addNode(node("DepthToSpace", "dcr_inverse", "dcr").addAttribute(OnnxExport.integer("blocksize", 2)))
                .addNode(node("DepthToSpace", "crd_inverse", "crd").addAttribute(OnnxExport.integer("blocksize", 2)).addAttribute(mode))
                .addOutput(OnnxValueTypes.port("dcr", target)).addOutput(OnnxValueTypes.port("crd", target))
                .addOutput(OnnxValueTypes.port("dcr_inverse", source)).addOutput(OnnxValueTypes.port("crd_inverse", source));
        var raw = new long[32];
        var components = new double[raw.length];
        for (int i = 0; i < raw.length; i += 2) {
            raw[i] = 0x7ff8000000000000L + i;
            raw[i + 1] = Long.MIN_VALUE;
            components[i] = Double.longBitsToDouble(raw[i]);
            components[i + 1] = Double.longBitsToDouble(raw[i + 1]);
        }
        var input = ComplexTensorValue.of(precision, source.shape(), HostValue.doubles(Shape.of(raw.length), components));
        check(roundTrip(graph, 28), List.of(input), result -> {
            assertComplexBits(result.get(0), raw, 0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15);
            assertComplexBits(result.get(1), raw, 0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
            assertComplexBits(result.get(2), raw, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            assertComplexBits(result.get(3), raw, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        });
    }

    @Test void nativeChannelPackingRoundTripsTextAndRejectsInvalidEmptyBatches() throws Exception {
        var image = new Port("image", new ValueType.Text(Shape.ofDimensions(new DynamicDimension("batch"),
                new StaticDimension(2), new DynamicDimension("height"), new DynamicDimension("width"))));
        var blocks = ValueImageOps.spaceToDepth(image, 2, ChannelPacking.BLOCK_FIRST, "blocks");
        var channels = ValueImageOps.spaceToDepth(image, 2, ChannelPacking.CHANNEL_FIRST, "channels");
        var restored = ValueImageOps.depthToSpace(channels.outputs().getFirst(), 2, ChannelPacking.CHANNEL_FIRST, "restored");
        var root = new Block(List.of(image), List.of(blocks, channels, restored),
                List.of(blocks.outputs().getFirst(), channels.outputs().getFirst(), restored.outputs().getFirst()));
        var state = new StateSchema(List.of());
        var path = directory.resolve("host-packing.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)), StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(path);
        var wire = directory.resolve("host-packing.onnx");
        Onnx.write(wire, cold);
        var models = List.of(cold, Onnx.read(wire));
        String[] labels = new String[16];
        for (int i = 0; i < labels.length; i++) labels[i] = i == 0 ? "猫\0" : "v" + i;
        var words = StringTensorValue.of(Shape.of(1, 2, 2, 4), List.of(labels));
        var empty = StringTensorValue.of(Shape.of(0, 2, 4, 2), List.of());
        var invalid = StringTensorValue.of(Shape.of(0, 2, 3, 2), List.of());
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var outputs = session.runValues(List.of(words));
                assertStrings(outputs.getFirst(), selected(labels, 0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15));
                assertStrings(outputs.get(1), selected(labels, 0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15));
                assertStrings(outputs.getLast(), labels);
                assertThrows(RuntimeException.class, () -> session.runValues(List.of(invalid)));
                var zero = session.runValues(List.of(empty));
                assertEquals(new ValueType.Text(Shape.of(0, 8, 2, 1)), zero.getFirst().type());
                assertEquals(empty.type(), zero.getLast().type());
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-host-channel-packing");
    }

    private static String[] selected(String[] labels, int... indices) {
        var result = new String[indices.length];
        for (int i = 0; i < indices.length; i++) result[i] = labels[indices[i]];
        return result;
    }

    @Test void rejectsInvalidStaticControlsAndSchemaVersions() {
        var tile = node("Tile", "out", "data", "repeats").build();
        assertThrows(IllegalArgumentException.class,
                () -> OnnxNativeIndexing.read(tile, 5, List.of(text(2), dense(DataType.INT64, 1)), Map.of()));
        var gather = node("GatherND", "out", "data", "indices").build();
        assertThrows(IllegalArgumentException.class,
                () -> OnnxNativeIndexing.read(gather, 13, List.of(text(2), dense(DataType.INT64, 3, 2)), Map.of()));
        var slice = node("Slice", "out", "data", "starts", "ends").build();
        assertThrows(IllegalArgumentException.class,
                () -> OnnxNativeIndexing.read(slice, 13, List.of(text(2), dense(DataType.INT64, 1), dense(DataType.INT32, 1)), Map.of()));
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(OnnxExport.irVersion(opset)).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var file = directory.resolve("model.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var snapshot = Artifacts.loadCurrent(file);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, snapshot, Onnx.WeightStorage.EMBEDDED);
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported));
        if (opset == 28) assertEquals(28, wire.getOpsetImport(0).getVersion());
        if (graph.getName().equals("legacy-slice")) {
            assertEquals(3, wire.getGraph().getInitializerCount());
            assertEquals(4, wire.getGraph().getNode(0).getInputCount());
        } else if (graph.getName().equals("reverse-slice")) {
            assertEquals(5, wire.getGraph().getNode(0).getInputCount());
            assertEquals("", wire.getGraph().getNode(0).getInput(3));
        }
        return List.of(snapshot, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<? extends Value> inputs, Consumer<List<Value>> inspect) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        inspect.accept(session.runValues(inputs));
                    }
                }
            }
        }
    }

    private static void assertStrings(Value result, String... expected) {
        assertEquals(List.of(expected), ((StringTensorValue) result).strings());
    }

    private static void assertComplexBits(Value result, long[] source, int... order) {
        var value = (ComplexTensorValue) result;
        var actual = value.interleaved().toDoubleArray();
        assertEquals(order.length * 2, actual.length);
        for (int i = 0; i < order.length; i++) {
            assertEquals(source[order[i] * 2], Double.doubleToRawLongBits(actual[i * 2]));
            assertEquals(source[order[i] * 2 + 1], Double.doubleToRawLongBits(actual[i * 2 + 1]));
        }
    }

    private static StringTensorValue strings(long... dimensions) {
        return StringTensorValue.of(Shape.of(dimensions), List.of("a", "b", "c", "d", "e", "f"));
    }

    private static ValueType.Text text(long... dimensions) { return new ValueType.Text(Shape.of(dimensions)); }

    private static ValueType.Tensor dense(DataType dtype, long... dimensions) {
        return new ValueType.Tensor(new TensorDescriptor(dtype, Shape.of(dimensions)));
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder vector(String name, long element) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addInts(element);
    }
}
