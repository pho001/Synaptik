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
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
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

class OnnxRoiImageTest {
    @TempDir Path directory;

    @Test void fixedAlignDistinguishesWeightedMaxAndInclusiveBoundary() throws Exception {
        var graph = alignGraph(OnnxTensor.FLOAT32)
                .addOutput(port("average", OnnxTensor.FLOAT32, "boxes", 2, 1, 1))
                .addOutput(port("maximum", OnnxTensor.FLOAT32, "boxes", 2, 1, 1))
                .addNode(align("average").addAttribute(integer("sampling_ratio", 1)))
                .addNode(align("maximum").addAttribute(integer("sampling_ratio", 1)).addAttribute(string("mode", "max")));
        var boxes = floats(5, 4, 1, 1, 1, 1, 2.5f, 2.5f, 2.5f, 2.5f, -.5f, -.5f, -.5f, -.5f,
                -.75f, 1, -.75f, 1, 2.75f, 1, 2.75f, 1);
        var batch = HostValue.longs(Shape.of(5), 0, 1, 1, 0, 1);
        var shape = Shape.of(5, 2, 1, 1);
        var zero = HostValue.floats(shape, new float[10]);
        var empty = HostValue.floats(Shape.of(0, 2, 1, 1));
        check(graph, 16, List.of(
                new Sample(List.of(image(), boxes, batch), List.of(
                        HostValue.floats(shape, -10, 10, 14, -14, 2, -2, 0, 0, 0, 0),
                        HostValue.floats(shape, -1, 4, 14, 0, 2, 0, 0, 0, 0, 0))),
                new Sample(List.of(HostValue.floats(Shape.of(2, 2, 0, 2)), boxes, batch), List.of(zero, zero)),
                new Sample(List.of(image(), floats(0, 4), HostValue.longs(Shape.of(0))), List.of(empty, empty))));
    }

    @Test void adaptiveAlignUsesEachRuntimeGridAndReturnsZeroForEmptyLattice() throws Exception {
        var graph = alignGraph(OnnxTensor.FLOAT32)
                .addOutput(port("average", OnnxTensor.FLOAT32, "boxes", 2, 1, 1))
                .addOutput(port("maximum", OnnxTensor.FLOAT32, "boxes", 2, 1, 1))
                .addNode(align("average"))
                .addNode(align("maximum").addAttribute(string("mode", "max")));
        var boxes = floats(4, 4, .5f, .5f, 2.5f, 2.5f, 1, 1, 1.5f, 1.5f,
                10, 10, 9, 9, .5f, -64.5f, 2.5f, 2.5f);
        var shape = Shape.of(4, 2, 1, 1);
        check(graph, 22, List.of(new Sample(List.of(image(), boxes, HostValue.longs(Shape.of(4), 1, 0, 0, 1)), List.of(
                HostValue.floats(shape, 11, -11, -12.5f, 12.5f, 0, 0, 27f / 67, -27f / 67),
                HostValue.floats(shape, 14, 0, -.5f, 9, 0, 0, 14, 0)))));
    }

    @Test void legacyAlignKeepsUnshiftedCoordinatesAndMinimumExtent() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy_align")
                .addInput(port("image", OnnxTensor.FLOAT64, 1, 1, 2, 2))
                .addInput(port("rois", OnnxTensor.FLOAT64, 2, 4)).addInput(port("batch", OnnxTensor.INT64, 2))
                .addOutput(port("output", OnnxTensor.FLOAT64, 2, 1, 1, 1))
                .addNode(align("output").addAttribute(scale(2)).addAttribute(integer("sampling_ratio", 1)));
        check(graph, 10, List.of(new Sample(List.of(HostValue.doubles(Shape.of(1, 1, 2, 2), 1, 2, 3, 4),
                HostValue.doubles(Shape.of(2, 4), 0, 0, 0, 0, .25, .25, .25, .25), HostValue.longs(Shape.of(2), 0, 0)),
                List.of(HostValue.doubles(Shape.of(2, 1, 1, 1), 2.5, 4)))));
    }

    @Test void historicalPoolRoundsAwayFromZeroAndClipsInclusiveWindows() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy_pool")
                .addInput(port("image", OnnxTensor.FLOAT32, 2, 2, "height", "width"))
                .addInput(port("packed", OnnxTensor.FLOAT32, "boxes", 5))
                .addOutput(port("output", OnnxTensor.FLOAT32, "boxes", 2, 2, 2))
                .addNode(pool("output", 2, 2).addAttribute(scale(.5f)));
        var boxes = floats(5, 5, 0, 0, 0, 2, 2, 1, -1, -1, 2, 2, 0, 6, 6, 8, 8,
                0, 2, 2, 0, 0, 0, 1, 0, 1, 0);
        var expected = HostValue.floats(Shape.of(5, 2, 2, 2),
                -8, -4, -12, -16, 8, 4, 12, 16, 2, 6, 10, 14, -2, -2, -2, -2,
                0, 0, 0, 0, 0, 0, 0, 0, -16, -16, -16, -16, 16, 16, 16, 16, -4, -4, -4, -4, 4, 4, 4, 4);
        check(graph, 1, List.of(new Sample(List.of(image(), boxes), List.of(expected)),
                new Sample(List.of(image(), floats(0, 5)), List.of(HostValue.floats(Shape.of(0, 2, 2, 2))))));
    }

    @Test void opset22PreservesBothHalfPrecisionTypes() throws Exception {
        for (var type : List.of(OnnxTensor.FLOAT16, OnnxTensor.BFLOAT16)) {
            var nativeType = type == OnnxTensor.FLOAT16 ? DataType.FLOAT16 : DataType.BFLOAT16;
            var graph = GraphProto.newBuilder().setName("half_precision_rois")
                    .addInput(port("image", type, 1, 1, 2, 2)).addInput(port("rois", type, 1, 4))
                    .addInput(port("batch", OnnxTensor.INT64, 1)).addInput(port("packed", type, 1, 5))
                    .addOutput(port("maximum", type, 1, 1, 1, 1)).addOutput(port("average", type, 1, 1, 1, 1))
                    .addNode(pool("maximum", 1, 1))
                    .addNode(align("average").addAttribute(integer("sampling_ratio", 1)));
            check(graph, 22, List.of(new Sample(List.of(
                    HostValue.fromNestedArray(nativeType, new float[][][][]{{{{-8, -4}, {-12, -16}}}}),
                    HostValue.fromNestedArray(nativeType, new float[][]{{1, 1, 1, 1}}), HostValue.longs(Shape.of(1), 0),
                    HostValue.fromNestedArray(nativeType, new float[][]{{0, 0, 0, 1, 1}})), List.of(
                    HostValue.fromNestedArray(nativeType, new float[][][][]{{{{-4}}}}),
                    HostValue.fromNestedArray(nativeType, new float[][][][]{{{{-10}}}})))));
        }
    }

    @Test void nativeRoiPoolingAndAlignmentSurviveOnnxRoundTrip() throws Exception {
        var count = new DynamicDimension("regions");
        var image = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), new StaticDimension(1),
                new DynamicDimension("height"), new DynamicDimension("width")));
        var boxes = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(count, new StaticDimension(4)));
        var batch = Tensor.input(DataType.INT64, Shape.ofDimensions(count));
        var packed = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(count, new StaticDimension(5)));
        var average = Image.roiAlign(image, boxes, batch, 1, 1, 1f, 1, true, false);
        var maximum = Image.roiAlign(image, boxes, batch, 1, 1, 1f, 1, true, true);
        var pooled = Image.maxRoiPool(image, packed, 1, 1, 1f);
        var inputs = List.of(image, boxes, batch, packed);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(average, maximum, pooled)).withInputs(inputs),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("image", "boxes", "batch", "packed"), List.of("average", "weighted_max", "pooled"));
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var pixels = HostValue.floats(Shape.of(2, 1, 2, 2), 1, 2, 3, 4, 8, 4, 12, 16);
        var pair = Shape.of(2, 1, 1, 1);
        var single = Shape.of(1, 1, 1, 1);
        var empty = HostValue.floats(Shape.of(0, 1, 1, 1));
        var exported = check(artifact, List.of(
                new Sample(List.of(pixels, floats(2, 4, 0, 0, 2, 2, .5f, .5f, 1.5f, 1.5f),
                                HostValue.longs(Shape.of(2), 1, 0), floats(2, 5, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0)),
                        List.of(HostValue.floats(pair, 10, 2.5f), HostValue.floats(pair, 4, 1), HostValue.floats(pair, 16, 2))),
                new Sample(List.of(HostValue.floats(Shape.of(2, 1, 1, 2), 1, 5, 8, 16), floats(1, 4, 0, 0, 2, 2),
                                HostValue.longs(Shape.of(1), 0), floats(1, 5, 0, 0, 0, 1, 1)),
                        List.of(HostValue.floats(single, 3), HostValue.floats(single, 2.5f), HostValue.floats(single, 5))),
                new Sample(List.of(pixels, floats(0, 4), HostValue.longs(Shape.of(0)), floats(0, 5)),
                        List.of(empty, empty, empty))));
        OnnxConformance.checkNativeExport(exported, "native-roi-geometry");
    }

    private void check(GraphProto.Builder graph, int version, List<Sample> cases) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(version == 1 ? 3 : 10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(version)).build().toByteArray());
        check(Onnx.read(source), cases);
    }

    private Path check(ModelArtifact artifact, List<Sample> cases) throws Exception {
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, artifact);
        var nativeModel = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, nativeModel);
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : cases) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size());
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                var value = actual.get(i);
                                var description = provider + (model == nativeModel ? " native" : " ONNX") + " output " + i;
                                assertEquals(expected.descriptor(), value.descriptor(), description);
                                if (expected.descriptor().dataType() == DataType.FLOAT32)
                                    assertArrayEquals(expected.toFloatArray(), value.toFloatArray(), 1e-5f, description);
                                else
                                    assertArrayEquals(expected.toByteArray(), value.toByteArray(), description);
                            }
                        }
                    }
                }
            }
        }
        return exported;
    }

    private static GraphProto.Builder alignGraph(OnnxTensor type) {
        return GraphProto.newBuilder().setName("symbolic_align")
                .addInput(port("image", type, 2, 2, "height", "width"))
                .addInput(port("rois", type, "boxes", 4)).addInput(port("batch", OnnxTensor.INT64, "batch_indices"));
    }

    private static HostValue image() {
        return HostValue.floats(Shape.of(2, 2, 2, 2), -8, -4, -12, -16, 8, 4, 12, 16, 2, 6, 10, 14, -2, -6, -10, -14);
    }

    private static HostValue floats(long rows, long columns, float... data) {
        return HostValue.floats(Shape.of(rows, columns), data);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Object... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (var dimension : dimensions) {
            var field = shape.addDimBuilder();
            if (dimension instanceof String symbol) field.setDimParam(symbol);
            else field.setDimValue(((Number) dimension).longValue());
        }
        return info;
    }

    private static NodeProto.Builder align(String output) {
        return NodeProto.newBuilder().setOpType("RoiAlign").addOutput(output).addAllInput(List.of("image", "rois", "batch"));
    }

    private static NodeProto.Builder pool(String output, long height, long width) {
        return NodeProto.newBuilder().setOpType("MaxRoiPool").addOutput(output).addAllInput(List.of("image", "packed"))
                .addAttribute(AttributeProto.newBuilder().setName("pooled_shape").setType(AttributeProto.AttributeType.INTS)
                        .addInts(height).addInts(width));
    }

    private static AttributeProto.Builder scale(float scale) {
        return AttributeProto.newBuilder().setName("spatial_scale").setType(AttributeProto.AttributeType.FLOAT).setF(scale);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder string(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}
}
