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
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxDetectionTest {
    @TempDir Path directory;

    @Test void nativeDetectionReturnsActualRowsToConsumersAfterBothRoundTrips() throws Exception {
        var boxes = Tensor.input(DataType.FLOAT32, Shape.of(1, 4, 4));
        var scores = Tensor.input(DataType.FLOAT32, Shape.of(1, 2, 4));
        var limit = Tensor.input(DataType.INT64, Shape.scalar());
        var iou = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var cutoff = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var rows = Image.nonMaxSuppression(boxes, scores, limit, iou, Optional.of(cutoff), false);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(rows, scores.gatherNd(rows)))
                .withInputs(List.of(boxes, scores, limit, iou, cutoff)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("boxes", "scores", "limit", "iou", "cutoff"), List.of("rows", "retained_scores"));
        var model = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("detection.synmodel");
        var exported = directory.resolve("detection.onnx");
        Artifacts.save(saved, model);
        var decoded = Artifacts.loadCurrent(saved);
        Onnx.write(exported, decoded);
        var detection = Onnx.read(exported);

        var corners = HostValue.floats(Shape.of(1, 4, 4), 1, 1, 0, 0, 0, 0, 1, 1,
                0, 1, 1, 2, 0, 0, 0, 1);
        var logits = HostValue.floats(Shape.of(1, 2, 4), .75f, .75f, .5f, .25f, 0, -.5f, 1, .75f);
        var inputs = List.of(corners, logits, HostValue.longs(Shape.scalar(), 4), HostValue.floats(Shape.scalar(), 0));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(decoded, detection)) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        // Same shape and output count, different scores: no stale specialization data.
                        var normal = request(inputs, logits, .25f);
                        check(session.run(normal), new long[]{0, 0, 0, 0, 0, 2, 0, 1, 2, 0, 1, 3},
                                new float[]{.75f, .5f, 1, .75f}, provider);
                        var other = HostValue.floats(Shape.of(1, 2, 4), .5f, .75f, 1, 0, 0, 0, .5f, .75f);
                        check(session.run(request(inputs, other, .25f)), new long[]{0, 0, 2, 0, 0, 1, 0, 1, 3, 0, 1, 2},
                                new float[]{1, .75f, .75f, .5f}, provider);
                        check(session.run(request(inputs, logits, 1)), new long[0], new float[0], provider);
                        var halfOverlap = HostValue.floats(Shape.of(1, 4, 4), 0, 0, 1, 2, 0, 0, 1, 1,
                                0, 1, 1, 2, 0, 0, 0, 1);
                        check(session.run(List.of(halfOverlap, logits, inputs.get(2), HostValue.floats(Shape.scalar(), .5f),
                                        HostValue.floats(Shape.scalar(), .25f))),
                                new long[]{0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 1, 2, 0, 1, 3},
                                new float[]{.75f, .75f, .5f, 1, .75f}, provider);
                        check(session.run(normal), new long[]{0, 0, 0, 0, 0, 2, 0, 1, 2, 0, 1, 3},
                                new float[]{.75f, .5f, 1, .75f}, provider);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-detection-suppression");
    }

    @Test void gradientUsesTheNumberOfDetectionsAtTheReplacementScoreThreshold() throws Exception {
        var training = "ai.onnx.preview.training";
        var graph = GraphProto.newBuilder().setName("replacement_detection_threshold")
                .addInput(port("x", OnnxTensor.FLOAT32))
                .addInput(port("boxes", OnnxTensor.FLOAT32, 1, 2, 4))
                .addInput(port("scores", OnnxTensor.FLOAT32, 1, 1, 2))
                .addInput(port("limit", OnnxTensor.INT64, 1))
                .addInput(port("cutoff_bits", OnnxTensor.INT32))
                .addInput(port("point_bits", OnnxTensor.INT32))
                .addNode(OnnxQuantizedTest.node("BitCast", "cutoff", "cutoff_bits")
                        .addAttribute(OnnxExport.integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(OnnxQuantizedTest.node("NonMaxSuppression", "rows", "boxes", "scores", "limit", "", "cutoff")
                        .addAttribute(OnnxExport.integer("center_point_box", 1)))
                .addNode(OnnxQuantizedTest.node("Size", "size", "rows"))
                .addNode(OnnxQuantizedTest.node("CastLike", "factor", "size", "x"))
                .addNode(OnnxQuantizedTest.node("Mul", "loss", "x", "factor"))
                .addNode(OnnxQuantizedTest.node("Gradient", "dx", "x", "boxes", "scores", "limit", "point_bits")
                        .setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                                .addAllStrings(List.of("boxes", "scores", "limit", "cutoff_bits").stream()
                                        .map(ByteString::copyFromUtf8).toList())))
                .addOutput(port("size", OnnxTensor.INT64))
                .addOutput(port("dx", OnnxTensor.FLOAT32));
        var file = directory.resolve("detection-gradient.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(26))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var artifact = Onnx.read(file);
        var boxes = HostValue.floats(Shape.of(1, 2, 4), 0, 0, 1, 1, 4, 4, 1, 1);
        var scores = HostValue.floats(Shape.of(1, 1, 2), 0.8f, 0.2f);
        var scalar = Shape.scalar();
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                                                        var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
            for (float point : new float[]{0.1f, 0.9f}) {
                var outputs = session.run(List.of(HostValue.floats(scalar, 2), boxes, scores, HostValue.longs(Shape.of(1), 2),
                        HostValue.ints(scalar, Float.floatToRawIntBits(0.5f)),
                        HostValue.ints(scalar, Float.floatToRawIntBits(point))));
                assertArrayEquals(new long[]{3}, outputs.getFirst().toLongArray(), provider);
                assertArrayEquals(new float[]{point < 0.5f ? 6 : 0}, outputs.getLast().toFloatArray(), 0, provider);
            }
        }
    }

    @Test void nmsImportRejectsPredatingOpsetAndIncompatibleBoxCounts() throws Exception {
        assertTrue(rejection(9, 2).getMessage().contains("requires opset 10"));
        assertTrue(rejection(11, 3).getMessage().contains("matching batch and box counts"));
    }

    private IOException rejection(int opset, long scoreCount) throws IOException {
        var graph = GraphProto.newBuilder().setName("detection")
                .addInput(port("boxes", OnnxTensor.FLOAT32, 1, 2, 4))
                .addInput(port("scores", OnnxTensor.FLOAT32, 1, 1, scoreCount))
                .addOutput(port("rows", OnnxTensor.INT64, -1, 3))
                .addNode(NodeProto.newBuilder().setOpType("NonMaxSuppression")
                        .addAllInput(List.of("boxes", "scores")).addOutput("rows"));
        var file = directory.resolve("invalid.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return assertThrows(IOException.class, () -> Onnx.read(file));
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var tensor = info.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number);
        var shape = tensor.getShapeBuilder();
        for (long extent : dimensions) {
            var dim = shape.addDimBuilder();
            if (extent >= 0) dim.setDimValue(extent);
        }
        return info;
    }

    private static List<HostValue> request(List<HostValue> common, HostValue scores, float cutoff) {
        return List.of(common.get(0), scores, common.get(2), common.get(3), HostValue.floats(Shape.scalar(), cutoff));
    }

    private static void check(List<HostValue> actual, long[] rows, float[] scores, String provider) {
        assertEquals(Shape.of(scores.length, 3), actual.get(0).descriptor().shape(), provider);
        assertEquals(Shape.of(scores.length), actual.get(1).descriptor().shape(), provider);
        assertArrayEquals(rows, actual.get(0).toLongArray(), provider);
        assertArrayEquals(scores, actual.get(1).toFloatArray(), provider);
    }
}
