package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.image.ResizeOptions.Aspect;
import io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeResizeTest {
    @TempDir Path directory;

    @Test void legacyV10AndV11StringNearestKeepTheirDistinctCoordinates() throws Exception {
        var x = strings(Shape.of(3), "", "é", "🐾");
        var scale = HostValue.floats(Shape.of(1), 1.5f);
        var old = graph(List.of("x", "scale"), List.of(x, scale))
                .addNode(resize("y", "x", "scale")).addOutput(textPort("y", 4));
        check(roundTrip(old, 10), List.of(x, scale), out -> assertText(out.getFirst(), Shape.of(4), "", "", "é", "🐾"));
        var roi = HostValue.floats(Shape.of(0));
        var args = List.of(x, roi, scale);
        var later = graph(List.of("x", "roi", "scale"), args)
                .addNode(resize("y", "x", "roi", "scale").addAttribute(text("coordinate_transformation_mode", "tf_half_pixel_for_nn"))
                        .addAttribute(text("nearest_mode", "round_prefer_floor"))).addOutput(textPort("y", 4));
        // Legacy coordinates: 1/3, 1, 5/3, 7/3.
        check(roundTrip(later, 11), args, out -> assertText(out.getFirst(), Shape.of(4), "", "é", "🐾", "🐾"));
    }

    @Test void legacyV12CeilAndUpwardTiesExportAsExplicitGatherCoordinates() throws Exception {
        var x = strings(Shape.of(3), "a", "b", "c");
        var empty = HostValue.floats(Shape.of(0));
        var args = List.of(x, empty, HostValue.floats(Shape.of(1), 1.5f), HostValue.longs(Shape.of(1), 3));
        var graph = graph(List.of("x", "empty", "scale", "size"), args)
                .addNode(resize("ceil", "x", "empty", "scale").addAttribute(text("coordinate_transformation_mode", "tf_half_pixel_for_nn"))
                        .addAttribute(text("nearest_mode", "ceil"))).addOutput(textPort("ceil", 4))
                .addNode(resize("up", "x", "empty", "empty", "size").addAttribute(text("coordinate_transformation_mode", "tf_half_pixel_for_nn"))
                        .addAttribute(text("nearest_mode", "round_prefer_ceil"))).addOutput(textPort("up", 3));
        check(roundTrip(graph, 12), args, out -> {
            assertText(out.get(0), Shape.of(4), "b", "b", "c", "c");
            assertText(out.get(1), Shape.of(3), "b", "c", "c");
        });
    }

    @Test void modernStringAxesAspectAndSymmetricScaleKeepLabelsExact() throws Exception {
        var x = strings(Shape.of(2, 3), "a", "b", "c", "A", "B", "C");
        var scale = HostValue.floats(Shape.of(1), 1.5f);
        var size = HostValue.longs(Shape.of(2), 5, 3);
        var args = List.of(x, scale, size);
        var graph = graph(List.of("x", "scale", "size"), args)
                .addNode(resize("symmetric", "x", "", "scale").addAttribute(axes(-1))
                        .addAttribute(text("coordinate_transformation_mode", "half_pixel_symmetric")))
                .addOutput(textPort("symmetric", 2, 4))
                .addNode(resize("aspect", "x", "", "", "size").addAttribute(axes(-1, 0))
                        .addAttribute(text("keep_aspect_ratio_policy", "not_larger")))
                .addOutput(textPort("aspect", 3, 5));
        check(roundTrip(graph, 19), args, out -> {
            assertText(out.get(0), Shape.of(2, 4), "a", "b", "b", "c", "A", "B", "B", "C");
            assertText(out.get(1), Shape.of(3, 5), "a", "a", "b", "c", "c", "a", "a", "b", "c", "c", "A", "A", "B", "C", "C");
        });
    }

    @Test void aspectPoliciesPreserveEmptyAxesWithoutLettingThemSetTheScale() throws Exception {
        var input = strings(Shape.of(0, 2, 4));
        var sizes = HostValue.longs(Shape.of(3), 0, 4, 12);
        var args = List.of(input, sizes);
        var graph = graph(List.of("x", "sizes"), args)
                .addNode(resize("smaller", "x", "", "", "sizes").addAttribute(text("keep_aspect_ratio_policy", "not_larger")))
                .addOutput(textPort("smaller", 0, 4, 8))
                .addNode(resize("larger", "x", "", "", "sizes").addAttribute(text("keep_aspect_ratio_policy", "not_smaller")))
                .addOutput(textPort("larger", 0, 6, 12));
        var models = roundTrip(graph, 19);
        check(models, args, out -> {
            assertText(out.getFirst(), Shape.of(0, 4, 8));
            assertText(out.getLast(), Shape.of(0, 6, 12));
        });
        var invalid = HostValue.longs(Shape.of(3), 1, 4, 12);
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> check(models, List.of(input, invalid), out -> {})).getMessage().contains("empty input axis"));
    }

    @Test void complexNearestPreservesBitsOfBothPrecisions() throws Exception {
        float fnan = Float.intBitsToFloat(0x7fc01234);
        double dnan = Double.longBitsToDouble(0x7ff8000000123456L);
        var f = complex64(Shape.of(2), -0.0f, fnan, 17, -2);
        var d = complex128(Shape.of(2), dnan, -0.0, -3, 9);
        var args = List.of(f, d, HostValue.longs(Shape.of(1), 3));
        var graph = graph(List.of("f", "d", "size"), args)
                .addNode(resize("fp", "f", "", "", "size")).addOutput(complexPort("fp", ComplexPrecision.COMPLEX64, 3))
                .addNode(resize("dp", "d", "", "", "size").addAttribute(text("nearest_mode", "round_prefer_ceil")))
                .addOutput(complexPort("dp", ComplexPrecision.COMPLEX128, 3));
        check(roundTrip(graph, 13), args, out -> {
            var actualF = (ComplexTensorValue) out.get(0);
            assertEquals(new ValueType.Complex(ComplexPrecision.COMPLEX64, Shape.of(3)), actualF.type());
            var lanes = actualF.interleaved().toFloatArray();
            var expected = new float[]{-0.0f, fnan, -0.0f, fnan, 17, -2};
            for (int i = 0; i < lanes.length; i++) assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(lanes[i]));
            var actualD = (ComplexTensorValue) out.get(1);
            assertEquals(new ValueType.Complex(ComplexPrecision.COMPLEX128, Shape.of(3)), actualD.type());
            assertArrayEquals(Arrays.stream(new double[]{dnan, -0.0, -3, 9, -3, 9}).mapToLong(Double::doubleToRawLongBits).toArray(),
                    Arrays.stream(actualD.interleaved().toDoubleArray()).mapToLong(Double::doubleToRawLongBits).toArray());
        });
    }

    @Test void nativeSizeOnlyResizeKeepsComplexBitsWhenLegacyCeilNeedsADecomposition() throws Exception {
        var precision = ComplexPrecision.COMPLEX128;
        double nan = Double.longBitsToDouble(0x7ff8000000123456L);
        var pixels = complex128(Shape.of(3), 4, -7, nan, -0.0, -0.0, 11);
        var source = new Port("pixels", pixels.type());
        var sizes = new Port("sizes", HostValue.longs(Shape.of(1), 0).type());
        var options = new ResizeOptions(Interpolation.NEAREST, Coordinates.TF_HALF_PIXEL, Nearest.CEIL,
                Aspect.STRETCH, false, false, -0.75, 0);
        var operation = ValueImageOps.resize(source, Optional.empty(), Optional.empty(), Optional.of(sizes),
                Optional.empty(), options, "result");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(source, sizes), List.of(operation), operation.outputs());
        var path = directory.resolve("size-only.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(path);
        var exported = directory.resolve("size-only.onnx");
        Onnx.write(exported, nativeModel);
        var models = List.of(nativeModel, Onnx.read(exported));
        for (String cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (int size : new int[]{1, 4, 9}) {
                    var output = (ComplexTensorValue) session.runValues(List.of(pixels, HostValue.longs(Shape.of(1), size))).getFirst();
                    assertEquals(new ValueType.Complex(precision, Shape.of(size)), output.type());
                    var lanes = output.interleaved().toDoubleArray();
                    for (int j = 0; j < size; j++) {
                        boolean middle = j < (size == 9 ? 3 : size == 4 ? 1 : 0);
                        assertEquals(Double.doubleToRawLongBits(middle ? nan : -0.0), Double.doubleToRawLongBits(lanes[2 * j]));
                        assertEquals(Double.doubleToRawLongBits(middle ? -0.0 : 11), Double.doubleToRawLongBits(lanes[2 * j + 1]));
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-host-resize-size-only");
    }

    @Test void nativeLegacyNearestResizeSelectsTheOnlyNonemptyRuntimeControl() throws Exception {
        var words = strings(Shape.of(3), "a\0", "é", "猫");
        var source = new Port("pixels", words.type());
        var scales = new Port("scales", new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(
                Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var sizes = new Port("sizes", new ValueType.Tensor(OnnxTensor.INT64.descriptor(
                Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var options = new ResizeOptions(Interpolation.NEAREST, Coordinates.TF_HALF_PIXEL, Nearest.CEIL,
                Aspect.STRETCH, false, false, -0.75, 0);
        var operation = ValueImageOps.resize(source, Optional.empty(), Optional.of(scales), Optional.of(sizes),
                Optional.empty(), options, "result");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(source, scales, sizes), List.of(operation), operation.outputs());
        var path = directory.resolve("either-control.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var model = Artifacts.loadCurrent(path);
        var wire = directory.resolve("either-control.onnx");
        Onnx.write(wire, model);
        var exported = Onnx.read(wire);
        var byScale = HostValue.floats(Shape.of(1), 2);
        var bySize = HostValue.longs(Shape.of(1), 3);
        var noScale = HostValue.floats(Shape.of(0));
        var noSize = HostValue.longs(Shape.of(0));
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var artifact : List.of(model, exported)) try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                assertText(session.runValues(List.of(words, byScale, noSize)).getFirst(), Shape.of(6), "é", "é", "猫", "猫", "猫", "猫");
                assertText(session.runValues(List.of(words, noScale, bySize)).getFirst(), Shape.of(3), "é", "猫", "猫");
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(words, byScale, bySize)), cpu);
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(words, noScale, noSize)), cpu);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(words, HostValue.floats(Shape.of(2), 2, 1), noSize)), cpu);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(words, HostValue.floats(Shape.of(1), 0), noSize)), cpu);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(words, noScale, HostValue.longs(Shape.of(1), -1))), cpu);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-host-resize-either-control");
    }

    @Test void nativeLegacyResizeExportsTheActualDataRank() throws Exception {
        var pixels = new Port("pixels", new ValueType.Text(Shape.ofDimensions(OnnxValueTypes.unknown())));
        var layout = new Port("layout", new ValueType.Tensor(OnnxTensor.INT64.descriptor(
                Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var sizes = new Port("sizes", new ValueType.Tensor(OnnxTensor.INT64.descriptor(
                Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var reshaped = ValueLayoutOps.reshape(pixels, layout, false, "reshaped");
        var options = new ResizeOptions(Interpolation.NEAREST, Coordinates.TF_HALF_PIXEL, Nearest.CEIL,
                Aspect.STRETCH, false, false, -0.75, 0);
        var resized = ValueImageOps.resize(reshaped.outputs().getFirst(), Optional.empty(), Optional.empty(), Optional.of(sizes),
                Optional.empty(), options, "resized");
        var flatten = StructuredOps.kernel(List.of(), List.of("flatten"), ignored ->
                List.of(Tensor.full(Shape.of(1), ScalarValue.int64(-1))));
        var words = ValueLayoutOps.reshape(resized.outputs().getFirst(), flatten.outputs().getFirst(), false, "words");
        var shape = ValueLayoutOps.shapeOf(resized.outputs().getFirst(), 0, Integer.MAX_VALUE, "result_shape");
        var schema = new StateSchema(List.of());
        var block = new Block(List.of(pixels, layout, sizes), List.of(reshaped, resized, flatten, words, shape),
                List.of(words.outputs().getFirst(), shape.outputs().getFirst()));
        var path = directory.resolve("rank-changing-resize.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, schema)), StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(path);
        var wire = directory.resolve("rank-changing-resize.onnx");
        Onnx.write(wire, cold);
        var exported = Onnx.read(wire);
        var input = strings(Shape.of(6), "a", "β", "c", "δ", "猫", "ζ");
        var zero = HostValue.longs(Shape.of(0));
        var single = strings(Shape.of(1), "雪");
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var model : List.of(cold, exported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var vector = session.runValues(List.of(input, HostValue.longs(Shape.of(1), 6), HostValue.longs(Shape.of(1), 3)));
                assertText(vector.getFirst(), Shape.of(3), "β", "δ", "ζ");
                assertArrayEquals(new long[]{3}, ((HostValue) vector.getLast()).toLongArray(), cpu);
                var matrix = session.runValues(List.of(input, HostValue.longs(Shape.of(2), 2, 3), HostValue.longs(Shape.of(2), 3, 2)));
                assertText(matrix.getFirst(), Shape.of(6), "猫", "ζ", "猫", "ζ", "猫", "ζ");
                assertArrayEquals(new long[]{3, 2}, ((HostValue) matrix.getLast()).toLongArray(), cpu);
                var empty = session.runValues(List.of(strings(Shape.of(0)), HostValue.longs(Shape.of(2), 0, 3),
                        HostValue.longs(Shape.of(2), 0, 2)));
                assertText(empty.getFirst(), Shape.of(0));
                assertArrayEquals(new long[]{0, 2}, ((HostValue) empty.getLast()).toLongArray(), cpu);
                var scalar = session.runValues(List.of(single, zero, zero));
                assertText(scalar.getFirst(), Shape.of(1), "雪");
                assertEquals(Shape.of(0), ((HostValue) scalar.getLast()).descriptor().shape(), cpu);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(single, zero, HostValue.longs(Shape.of(1), 1))), cpu);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-host-runtime-rank-resize");
    }

    @Test void complexFiltersUseBothLanesAndCropExtrapolationIsReal() throws Exception {
        var f = complex64(Shape.of(4), 0, 8, 4, 0, 0, 8, 4, 0);
        var d = complex128(Shape.of(2), 0, 8, 4, 0);
        var roi = HostValue.doubles(Shape.of(2), -0.5, 1.5);
        var args = List.of(f, d, roi, HostValue.longs(Shape.of(1), 2), HostValue.floats(Shape.of(1), 2), HostValue.longs(Shape.of(1), 3));
        var graph = graph(List.of("f", "d", "roi", "down", "up", "cropSize"), args)
                .addNode(resize("linear", "f", "", "", "down").addAttribute(text("mode", "linear"))
                        .addAttribute(OnnxExport.integer("antialias", 1)).addAttribute(OnnxExport.integer("exclude_outside", 1)))
                .addOutput(complexPort("linear", ComplexPrecision.COMPLEX64, 2))
                .addNode(resize("cubic", "d", "", "up").addAttribute(text("mode", "cubic")))
                .addOutput(complexPort("cubic", ComplexPrecision.COMPLEX128, 4))
                .addNode(resize("crop", "d", "roi", "", "cropSize").addAttribute(text("mode", "linear"))
                        .addAttribute(text("coordinate_transformation_mode", "tf_crop_and_resize"))
                        .addAttribute(real("extrapolation_value", 99)))
                .addOutput(complexPort("crop", ComplexPrecision.COMPLEX128, 3))
                .addNode(resize("cubicDown", "f", "", "", "down").addAttribute(text("mode", "cubic"))
                        .addAttribute(OnnxExport.integer("antialias", 1)).addAttribute(OnnxExport.integer("exclude_outside", 1)))
                .addOutput(complexPort("cubicDown", ComplexPrecision.COMPLEX64, 2));
        check(roundTrip(graph, 18), args, out -> {
            assertArrayEquals(new float[]{12f / 7, 32f / 7, 16f / 7, 24f / 7},
                    ((ComplexTensorValue) out.get(0)).interleaved().toFloatArray(), 1e-6f);
            assertArrayEquals(new double[]{-0.421875, 8.84375, 0.90625, 6.1875, 3.09375, 1.8125, 4.421875, -0.84375},
                    ((ComplexTensorValue) out.get(1)).interleaved().toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{99, 0, 2, 4, 99, 0}, ((ComplexTensorValue) out.get(2)).interleaved().toDoubleArray(), 1e-12);
            assertArrayEquals(new float[]{396f / 245, 1168f / 245, 584f / 245, 792f / 245},
                    ((ComplexTensorValue) out.get(3)).interleaved().toFloatArray(), 1e-6f);
        });
    }

    @Test void stringInterpolationAndActualNumericExtrapolationAreRejected() throws Exception {
        var x = strings(Shape.of(2), "a", "b");
        var size = HostValue.longs(Shape.of(1), 3);
        for (var mode : List.of("linear", "cubic")) {
            var invalid = graph(List.of("x", "size"), List.of(x, size))
                    .addNode(resize("y", "x", "", "", "size").addAttribute(text("mode", mode))).addOutput(textPort("y", 3));
            assertTrue(assertThrows(IOException.class, () -> read(invalid, 19)).getMessage().contains("STRING"));
        }
        var inside = HostValue.doubles(Shape.of(2), 0, 1);
        var crop = graph(List.of("x", "roi", "size"), List.of(x, inside, size))
                .addNode(resize("y", "x", "roi", "", "size").addAttribute(text("coordinate_transformation_mode", "tf_crop_and_resize")))
                .addOutput(textPort("y", 3));
        var models = roundTrip(crop, 19);
        check(models, List.of(x, inside, size), out -> assertText(out.getFirst(), Shape.of(3), "a", "a", "b"));
        var outside = HostValue.doubles(Shape.of(2), -1, 1);
        assertTrue(assertThrows(IllegalArgumentException.class, () -> check(models, List.of(x, outside, size), out -> {}))
                .getMessage().contains("extrapolation for STRING"));
    }

    private ModelArtifact read(GraphProto.Builder graph, int opset) throws Exception {
        var path = directory.resolve("source.onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(path);
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var original = read(graph, opset);
        var path = directory.resolve("resize.synmodel");
        Artifacts.save(path, original);
        var restored = Artifacts.loadCurrent(path);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored, Onnx.WeightStorage.EMBEDDED);
        return List.of(original, restored, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<? extends Value> inputs, Consumer<List<Value>> inspect) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var model : models) {
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    inspect.accept(session.runValues(inputs));
                }
            }
        }
    }

    private static GraphProto.Builder graph(List<String> names, List<? extends Value> inputs) {
        var graph = GraphProto.newBuilder().setName("native_resize");
        for (int i = 0; i < names.size(); i++) graph.addInput(OnnxValueTypes.port(names.get(i), inputs.get(i).type()));
        return graph;
    }

    private static NodeProto.Builder resize(String y, String... x) { return NodeProto.newBuilder().setOpType("Resize").addOutput(y).addAllInput(List.of(x)); }
    private static AttributeProto.Builder text(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }
    private static AttributeProto.Builder axes(long... axes) {
        return AttributeProto.newBuilder().setName("axes").setType(AttributeProto.AttributeType.INTS).addAllInts(Arrays.stream(axes).boxed().toList());
    }
    private static AttributeProto.Builder real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value);
    }
    private static ValueInfoProto textPort(String name, long... dims) {
        return OnnxValueTypes.port(name, new ValueType.Text(Shape.of(dims)));
    }
    private static ValueInfoProto complexPort(String name, ComplexPrecision precision, long... dims) {
        return OnnxValueTypes.port(name, new ValueType.Complex(precision, Shape.of(dims)));
    }
    private static StringTensorValue strings(Shape shape, String... labels) { return StringTensorValue.of(shape, List.of(labels)); }
    private static void assertText(Value value, Shape shape, String... labels) {
        var text = (StringTensorValue) value;
        assertEquals(shape, text.shape());
        assertEquals(List.of(labels), text.strings());
    }
    private static ComplexTensorValue complex64(Shape shape, float... lanes) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX64, shape, HostValue.floats(Shape.of(lanes.length), lanes));
    }
    private static ComplexTensorValue complex128(Shape shape, double... lanes) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX128, shape, HostValue.doubles(Shape.of(lanes.length), lanes));
    }
}
