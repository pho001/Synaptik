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
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.image.Resize;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.image.ResizeOptions.Aspect;
import io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ResizeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxResizeTest {
    @TempDir Path directory;

    @Test void nativeResizeGraphExportsExactTiesAndAntialiasAsStandardOnnx() throws Exception {
        var image = Tensor.input(DataType.INT64, Shape.of(3));
        var signal = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var lower = Resize.resize(image, Resize.sizes(6), new ResizeOptions(Interpolation.NEAREST, Coordinates.ASYMMETRIC,
                ResizeOps.Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, false, false, -0.75, 0));
        var upper = Resize.resize(image, Resize.sizes(6), new ResizeOptions(Interpolation.NEAREST, Coordinates.ASYMMETRIC,
                ResizeOps.Nearest.ROUND_PREFER_CEIL, Aspect.STRETCH, false, false, -0.75, 0));
        var filtered = Resize.resize(signal, Resize.sizes(2), new ResizeOptions(Interpolation.LINEAR, Coordinates.HALF_PIXEL,
                ResizeOps.Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, true, true, -0.75, 0));
        var inputs = List.of(image, signal);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(lower, upper, filtered)).withInputs(inputs),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        long a = (1L << 56) + 1, b = Long.MIN_VALUE + 1, c = Long.MAX_VALUE;
        check(roundTrip(artifact), List.of(new Sample(
                List.of(HostValue.longs(Shape.of(3), a, b, c), HostValue.doubles(Shape.of(4), 0, 4, 0, 4)),
                List.of(HostValue.longs(Shape.of(6), a, a, b, b, c, c), HostValue.longs(Shape.of(6), a, b, b, c, c, c),
                        HostValue.doubles(Shape.of(2), 12.0 / 7, 16.0 / 7)))));
        var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx")));
        assertTrue(exported.getGraph().getNodeList().stream()
                .allMatch(node -> node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx")));
    }

    @Test void runtimeSizesScalesAndRoiSurviveShapePlanningAndExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_resize")
                .addInput(port("image", OnnxTensor.FLOAT32, 4)).addInput(port("sizes", OnnxTensor.INT64, 1))
                .addInput(port("scales", OnnxTensor.FLOAT32, 1)).addInput(port("roi", OnnxTensor.FLOAT64, -1))
                .addOutput(port("filtered", OnnxTensor.FLOAT32, -1)).addOutput(port("scaled", OnnxTensor.FLOAT32, -1))
                .addOutput(port("cropped", OnnxTensor.FLOAT32, 3))
                .addInitializer(size("crop_size", 3))
                .addNode(node("Resize", "filtered", "image", "", "", "sizes")
                        .addAttribute(text("mode", "linear")).addAttribute(flag("antialias")))
                .addNode(node("Resize", "scaled", "image", "", "scales")
                        .addAttribute(text("coordinate_transformation_mode", "asymmetric"))
                        .addAttribute(text("nearest_mode", "floor")))
                .addNode(node("Resize", "cropped", "image", "roi", "", "crop_size")
                        .addAttribute(text("mode", "linear")).addAttribute(text("coordinate_transformation_mode", "tf_crop_and_resize"))
                        .addAttribute(real("extrapolation_value", 99)));
        var image = HostValue.floats(Shape.of(4), 0, 4, 0, 4);
        var artifact = read(graph, 19);
        assertFalse(GraphSpecializer.shapeValueInputs(artifact.program().inference().graph()).isEmpty());
        check(roundTrip(artifact), List.of(
                new Sample(List.of(image, HostValue.longs(Shape.of(1), 2), HostValue.floats(Shape.of(1), 1.5f),
                        HostValue.doubles(Shape.of(2), -0.5, 1.5)), List.of(
                                HostValue.floats(Shape.of(2), 1.5f, 2.5f), HostValue.floats(Shape.of(6), 0, 0, 4, 0, 0, 4),
                                HostValue.floats(Shape.of(3), 99, 2, 99))),
                new Sample(List.of(image, HostValue.longs(Shape.of(1), 4), HostValue.floats(Shape.of(1), 0.5f),
                        HostValue.doubles(Shape.of(2), 1, 0)), List.of(
                                image, HostValue.floats(Shape.of(2), 0, 0), HostValue.floats(Shape.of(3), 4, 2, 0))),
                new Sample(List.of(image, HostValue.longs(Shape.of(1), 2), HostValue.floats(Shape.of(1), 0.5f),
                        HostValue.doubles(Shape.of(0))), List.of(
                                HostValue.floats(Shape.of(2), 1.5f, 2.5f), HostValue.floats(Shape.of(2), 0, 0),
                                HostValue.floats(Shape.of(3), 0, 2, 4)))));
    }

    @Test void nativeCropUsesTheFullSourceForAnEmptyRuntimeRoi() throws Exception {
        var image = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var roi = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(OnnxValueTypes.unknown()));
        var output = Resize.resize(image, Resize.sizes(3), Optional.of(roi),
                new ResizeOptions(Interpolation.LINEAR, Coordinates.TF_CROP,
                        ResizeOps.Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, false, false, -0.75, 99));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(image, roi)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("image", "roi"), List.of("cropped"));
        var models = roundTrip(new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var pixels = HostValue.doubles(Shape.of(4), 0, 4, 0, 4);
        var empty = HostValue.doubles(Shape.of(0));
        var outside = HostValue.doubles(Shape.of(2), -0.5, 1.5);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                assertArrayEquals(new double[]{99, 2, 99}, session.run(List.of(pixels, outside)).getFirst().toDoubleArray(), 1e-14);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(pixels, HostValue.doubles(Shape.of(1), 0))));
                assertArrayEquals(new double[]{0, 2, 4}, session.run(List.of(pixels, empty)).getFirst().toDoubleArray(), 1e-14);
            }
        }
        OnnxConformance.checkNativeExport(directory.resolve("exported.onnx"), "native-crop-runtime-roi");
    }

    @Test void literalScalesAndComputedSizesStayDescriptorDerived() throws Exception {
        var graph = GraphProto.newBuilder().setName("descriptor_resize")
                .addInput(port("image", OnnxTensor.INT64, -1)).addInput(port("target", OnnxTensor.INT64, -1))
                .addOutput(port("scaled", OnnxTensor.INT64, -1)).addOutput(port("resized", OnnxTensor.INT64, -1))
                .addInitializer(TensorProto.newBuilder().setName("scale").setDataType(OnnxTensor.FLOAT32.number).addDims(1).addFloatData(1.5f))
                .addNode(node("Resize", "scaled", "image", "", "scale"))
                .addNode(node("Shape", "sizes", "target"))
                .addNode(node("Resize", "resized", "image", "", "", "sizes"));
        var artifact = read(graph, 19);
        var models = roundTrip(artifact);
        for (var model : models) assertTrue(GraphSpecializer.shapeValueInputs(model.program().inference().graph()).isEmpty());
        check(models, List.of(
                new Sample(List.of(HostValue.longs(Shape.of(3), 10, 20, 30), HostValue.longs(Shape.of(2), 0, 0)),
                        List.of(HostValue.longs(Shape.of(4), 10, 10, 20, 30), HostValue.longs(Shape.of(2), 10, 30))),
                new Sample(List.of(HostValue.longs(Shape.of(1), 8), HostValue.longs(Shape.of(3), 0, 0, 0)),
                        List.of(HostValue.longs(Shape.of(1), 8), HostValue.longs(Shape.of(3), 8, 8, 8)))));
    }

    @Test void upsampleOneUsesNchwAttributesAndAsymmetricBilinearSampling() throws Exception {
        var shape = Shape.of(1, 1, 2, 2);
        var graph = GraphProto.newBuilder().setName("legacy_upsample")
                .addInput(port("image", OnnxTensor.FLOAT32, 1, 1, 2, 2))
                .addOutput(port("scaled", OnnxTensor.FLOAT32, 1, 1, 3, 4))
                .addNode(node("Upsample", "scaled", "image").addAttribute(text("mode", "bilinear"))
                        .addAttribute(real("height_scale", 1.5f)).addAttribute(real("width_scale", 2)));
        check(roundTrip(read(graph, 1)), List.of(new Sample(List.of(HostValue.floats(shape, 0, 4, 6, 10)),
                List.of(HostValue.floats(Shape.of(1, 1, 3, 4), 0, 2, 4, 4, 4, 6, 8, 8, 6, 8, 10, 10)))));
    }

    @Test void resizeElevenSupportsLegacyHalfPixelAndPreservesIntegralOutputType() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy_resize")
                .addInput(port("image", OnnxTensor.INT32, 3))
                .addOutput(port("nearest", OnnxTensor.INT32, 3)).addOutput(port("linear", OnnxTensor.INT32, 6))
                .addInitializer(TensorProto.newBuilder().setName("no_roi").setDataType(OnnxTensor.FLOAT32.number).addDims(0))
                .addInitializer(TensorProto.newBuilder().setName("same").setDataType(OnnxTensor.FLOAT32.number).addDims(1).addFloatData(1))
                .addInitializer(TensorProto.newBuilder().setName("double").setDataType(OnnxTensor.FLOAT32.number).addDims(1).addFloatData(2))
                .addNode(node("Resize", "nearest", "image", "no_roi", "same")
                        .addAttribute(text("coordinate_transformation_mode", "tf_half_pixel_for_nn"))
                        .addAttribute(text("nearest_mode", "ceil")))
                .addNode(node("Resize", "linear", "image", "no_roi", "double").addAttribute(text("mode", "linear")));
        check(roundTrip(read(graph, 11)), List.of(new Sample(List.of(HostValue.ints(Shape.of(3), 10, 20, 31)),
                List.of(HostValue.ints(Shape.of(3), 20, 31, 31), HostValue.ints(Shape.of(6), 10, 12, 18, 23, 28, 31)))));
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private ModelArtifact read(GraphProto.Builder graph, int version) throws Exception {
        var path = directory.resolve("input.onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(version == 1 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(version)).build().toByteArray());
        return Onnx.read(path);
    }

    private List<ModelArtifact> roundTrip(ModelArtifact model) throws Exception {
        var nativeFile = directory.resolve("resize.synmodel");
        Artifacts.save(nativeFile, model);
        var restored = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        var imported = Onnx.read(exported);
        assertEquals(restored.program().inputNames(), imported.program().inputNames());
        assertEquals(restored.program().outputNames(), imported.program().outputNames());
        return List.of(restored, imported);
    }

    private static void check(List<ModelArtifact> models, List<Sample> samples) throws Exception {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                var observed = actual.get(i);
                                assertEquals(expected.descriptor(), observed.descriptor(), provider);
                                switch (expected.descriptor().dataType()) {
                                    case INT32 -> assertArrayEquals(expected.toIntArray(), observed.toIntArray(), provider);
                                    case INT64 -> assertArrayEquals(expected.toLongArray(), observed.toLongArray(), provider);
                                    case FLOAT32 -> assertArrayEquals(expected.toFloatArray(), observed.toFloatArray(), 1e-6f, provider);
                                    case FLOAT64 -> assertArrayEquals(expected.toDoubleArray(), observed.toDoubleArray(), 1e-14, provider);
                                    default -> throw new AssertionError(expected.descriptor());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dimensions) {
            var dim = shape.addDimBuilder();
            if (dimension >= 0) dim.setDimValue(dimension);
        }
        return port;
    }

    private static TensorProto.Builder size(String name, long size) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(size);
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder text(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static AttributeProto.Builder flag(String name) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(1);
    }

    private static AttributeProto.Builder real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value);
    }
}
