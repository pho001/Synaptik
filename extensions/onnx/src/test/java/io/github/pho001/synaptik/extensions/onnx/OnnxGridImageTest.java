package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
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
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Mode;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Padding;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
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

class OnnxGridImageTest {
    @TempDir Path directory;

    @Test void periodicReflectionAndZerosUseSymbolicSourceWidth() throws Exception {
        var one = new StaticDimension(1);
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, one, new DynamicDimension("width")));
        var field = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 4, 2));
        var reflection = Image.gridSample(input, field, Mode.LINEAR, Padding.REFLECTION, false);
        var output = Shape.of(1, 1, 1, 4);
        var xy = HostValue.doubles(Shape.of(1, 1, 4, 2), -6, -20, -1.5, 1, 0.5, 0, 2, 6);
        var authored = model(List.of(input, field), List.of(reflection));
        var named = new ModelArtifact(authored.program().withPortNames(List.of("image", "grid"), List.of("samples")), authored.state());
        check(roundTrip(named), List.of(
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 3), 2, 4, 8), xy),
                        List.of(HostValue.floats(output, 4, 2.5f, 7, 4))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 2), 2, 6), xy),
                        List.of(HostValue.floats(output, 4, 2, 6, 4))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 1), -3), xy),
                        List.of(HostValue.floats(output, -3, -3, -3, -3)))));
        OnnxConformance.checkNativeExport(directory.resolve("image.onnx"), "native-grid-reflection");

        var zeros = Image.gridSample(input, field, Mode.LINEAR, Padding.ZEROS, false);
        check(roundTrip(model(List.of(input, field), List.of(zeros))), List.of(new Sample(
                List.of(HostValue.floats(Shape.of(1, 1, 1, 0)), xy), List.of(HostValue.floats(output, 0, 0, 0, 0)))));
    }

    @Test void nearestEvenKeepsWideIntegersAndDoubleCoordinatePrecision() throws Exception {
        var input = Tensor.input(DataType.INT64, Shape.of(1, 1, 3));
        var field = Tensor.input(DataType.FLOAT64, Shape.of(1, 4, 1));
        var sampled = GridSampleOps.sample(input, field, Mode.NEAREST, Padding.ZEROS, true);
        long a = Long.MAX_VALUE - 3, b = -9_007_199_254_740_997L, c = Long.MIN_VALUE + 5;
        check(roundTrip(model(List.of(input, field), List.of(sampled))), List.of(new Sample(List.of(
                HostValue.longs(Shape.of(1, 1, 3), a, b, c),
                HostValue.doubles(Shape.of(1, 4, 1), -0.5, -0.5 + 0x1p-50, 0.5, 15)),
                List.of(HostValue.longs(Shape.of(1, 1, 4), a, b, c, 0)))));
    }

    @Test void cubicSupportsFourSpatialAxesAndReverseTupleOrder() throws Exception {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 2, 1, 2, 4));
        var field = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 1, 1, 1, 4));
        var sampled = GridSampleOps.sample(input, field, Mode.CUBIC, Padding.BORDER, true);
        check(roundTrip(model(List.of(input, field), List.of(sampled))), List.of(new Sample(List.of(
                HostValue.doubles(Shape.of(1, 1, 2, 1, 2, 4), 2, 2, 2, 2, 3, 3, 3, 3, 0, 1, 0, 0, 4, 4, 4, 4),
                HostValue.floats(Shape.of(1, 1, 1, 1, 1, 4), 0, -1, 7, 1)),
                List.of(HostValue.doubles(Shape.of(1, 1, 1, 1, 1, 1), 0.59375)))));
    }

    @Test void linearSamplingDifferentiatesValuesAndCoordinates() throws Exception {
        var x = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 3));
        var coordinates = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 1));
        var y = Image.gridSample(x, coordinates, Mode.LINEAR, Padding.ZEROS, true).sum();
        var authored = model(List.of(x, coordinates), List.of(Autograd.grad(y, x), Autograd.grad(y, coordinates)));
        var named = new ModelArtifact(authored.program().withPortNames(List.of("image", "grid"), List.of("d_image", "d_grid")),
                authored.state());
        check(roundTrip(named), List.of(
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 3), 1, 3, 7),
                        HostValue.floats(Shape.of(1, 1, 1), -0.75f)),
                        List.of(HostValue.floats(Shape.of(1, 1, 3), 0.75f, 0.25f, 0),
                                HostValue.floats(Shape.of(1, 1, 1), 2))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 3), 1, 3, 7),
                        HostValue.floats(Shape.of(1, 1, 1), 0.25f)),
                        List.of(HostValue.floats(Shape.of(1, 1, 3), 0, 0.75f, 0.25f),
                                HostValue.floats(Shape.of(1, 1, 1), 4)))));
        OnnxConformance.checkNativeExport(directory.resolve("image.onnx"), "native-grid-linear-vjp");
    }

    @Test void runtimeRankSamplingRoundTripsWithRankedPublicPorts() throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(8));
        var field = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("coordinates")));
        var dataSizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("imageRank")));
        var fieldSizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("gridRank")));
        var image = RuntimeShapeOps.reshape(data, dataSizes, true);
        var grid = RuntimeShapeOps.reshape(field, fieldSizes, true);
        var sampled = Image.gridSample(image, grid, Mode.LINEAR, Padding.ZEROS, true);
        var flat = RuntimeShapeOps.reshape(sampled, Tensor.full(Shape.of(1), ScalarValue.int64(2)), true, Shape.of(2));
        var authored = model(List.of(data, field, dataSizes, fieldSizes), List.of(flat));
        var named = new ModelArtifact(authored.program()
                .withPortNames(List.of("image", "grid", "image_shape", "grid_shape"), List.of("samples")), authored.state());
        var models = roundTrip(named);
        var wire = directory.resolve("image.onnx");
        var model = ModelProto.parseFrom(Files.readAllBytes(wire));
        assertEquals(1, model.getGraph().getNodeList().stream()
                .filter(node -> node.getDomain().isEmpty() && node.getOpType().equals("GridSample")).count());

        var pixels = HostValue.floats(Shape.of(8), 2, 4, 8, 12, 16, 20, 24, 28);
        check(models, List.of(
                new Sample(List.of(pixels, HostValue.floats(Shape.of(4), -1, -1, 1, 1),
                        HostValue.longs(Shape.of(4), 1, 1, 2, 4), HostValue.longs(Shape.of(4), 1, 1, 2, 2)),
                        List.of(HostValue.floats(Shape.of(2), 2, 28))),
                new Sample(List.of(pixels, HostValue.floats(Shape.of(6), 1, -1, -1, -1, 1, 1),
                        HostValue.longs(Shape.of(5), 1, 1, 2, 2, 2), HostValue.longs(Shape.of(5), 1, 1, 1, 2, 3)),
                        List.of(HostValue.floats(Shape.of(2), 4, 24)))));
        OnnxConformance.checkNativeExport(wire, "native-runtime-grid-sample");
    }

    @Test void runtimeGridVjpExportsWeightedPullbacksForDifferentRanks() throws Exception {
        var models = roundTrip(runtimeGridVjp(DataType.FLOAT32, DataType.FLOAT32, Mode.LINEAR, Padding.ZEROS, true));
        var wire = directory.resolve("image.onnx");
        assertStandardGridVjp(wire);

        var signal = floats(2, 6, 10, 18);
        var empty = floats();
        var image = floats(2, 6, 10, 18, 4, 8, 16, 24);
        var locations = floats(-.5f, .5f, .5f, -.5f, -.5f, -.5f, -1, -1);
        var weights = floats(2, -4, 3, -2);
        var imageShape = sizes(2, 1, 2, 2);
        var gridShape = sizes(2, 2, 1, 2);
        check(models, List.of(
                // Two channels share the coordinates. Each uses weights (.75,.25) then (.25,.75).
                new Sample(List.of(signal, floats(-.5f, .5f), floats(2, -4, -2, 3),
                        sizes(1, 2, 2), sizes(1, 2, 1), sizes(1, 2, 2)),
                        List.of(floats(.5f, -2.5f, -.75f, 1.75f), floats(-4, 4))),
                // Two batches with unequal x/y slopes; the last point lands exactly on a pixel.
                new Sample(List.of(image, locations, weights, imageShape, gridShape, sizes(2, 1, 2, 1)),
                        List.of(floats(-.375f, -2.125f, .875f, -.375f, -.3125f, .5625f, .5625f, .1875f),
                                floats(7, 9, -10, -22, 7.5f, 19.5f, -4, -12))),
                new Sample(List.of(signal, empty, empty, sizes(1, 2, 2), sizes(1, 0, 1), sizes(1, 2, 0)),
                        List.of(floats(0, 0, 0, 0), empty)),
                new Sample(List.of(empty, floats(-.5f, .5f), floats(2, -4, -2, 3),
                        sizes(1, 2, 0), sizes(1, 2, 1), sizes(1, 2, 2)), List.of(empty, floats(0, 0)))),
                // The seed has the right rank and lane count, but its final two axes are swapped.
                List.of(List.of(image, locations, weights, imageShape, gridShape, sizes(2, 1, 1, 2))));
        OnnxConformance.checkNativeExport(wire, "native-runtime-grid-vjp");
    }

    @Test void runtimeGridVjpKeepsNearestTiesAndZeroCoordinatePullback() throws Exception {
        var models = roundTrip(runtimeGridVjp(DataType.FLOAT32, DataType.FLOAT32, Mode.NEAREST, Padding.ZEROS, true));
        assertStandardGridVjp(directory.resolve("image.onnx"));
        // Aligned pixel positions (.5,1.5,2.5,3.5) round to (0,2,2,4).
        check(models, List.of(new Sample(List.of(floats(2, 3, 5, 7, 11), floats(-.75f, -.25f, .25f, .75f),
                floats(2, -3, 5, 7), sizes(1, 1, 5), sizes(1, 4, 1), sizes(1, 1, 4)),
                List.of(floats(2, 0, 2, 0, 7), floats(0, 0, 0, 0)))));
    }

    @Test void runtimeGridVjpKeepsTheSingletonBorderAxisConstant() throws Exception {
        var models = roundTrip(runtimeGridVjp(DataType.FLOAT32, DataType.FLOAT32, Mode.LINEAR, Padding.BORDER, true));
        assertStandardGridVjp(directory.resolve("image.onnx"));
        // A 3-D grid tuple is (x,y,z). Only x=.25 and z=.75 contribute interpolation slopes.
        check(models, List.of(new Sample(List.of(floats(2, 6, 10, 18), floats(-.5f, 5, .5f), floats(2),
                sizes(1, 1, 2, 1, 2), sizes(1, 1, 1, 1, 3), sizes(1, 1, 1, 1, 1)),
                List.of(floats(.375f, .125f, 1.125f, .375f), floats(7, 0, 9)))));
    }

    @Test void runtimeGridVjpReflectsCubicTapsAndKeepsMixedGradientTypes() throws Exception {
        var models = roundTrip(runtimeGridVjp(DataType.FLOAT64, DataType.FLOAT16, Mode.CUBIC, Padding.REFLECTION, false));
        assertStandardGridVjp(directory.resolve("image.onnx"));
        // g=1.5 folds to .5 (unaligned source position 2.5). Taps (1,2,3,3) carry
        // weights (-3,19,19,-3)/32; the coordinate slope is 8.25 * (-2) before seeding.
        check(models, List.of(new Sample(List.of(HostValue.doubles(Shape.of(4), 1, 2, 6, 14),
                grid16(DataType.FLOAT16, Shape.of(1), 1.5f), HostValue.doubles(Shape.of(1), 2),
                sizes(1, 1, 4), sizes(1, 1, 1), sizes(1, 1, 1)),
                List.of(HostValue.doubles(Shape.of(4), 0, -.1875, 1.1875, 1),
                        grid16(DataType.FLOAT16, Shape.of(1), -33)))));
    }

    private static ModelArtifact runtimeGridVjp(DataType dataType, DataType gridType, Mode mode, Padding padding,
                                               boolean alignCorners) {
        var data = vector(dataType, "image_lanes");
        var field = vector(gridType, "grid_lanes");
        var weights = vector(dataType, "seed_lanes");
        var dataSizes = vector(DataType.INT64, "image_rank");
        var fieldSizes = vector(DataType.INT64, "grid_rank");
        var weightSizes = vector(DataType.INT64, "seed_rank");
        var image = RuntimeShapeOps.reshape(data, dataSizes, true);
        var grid = RuntimeShapeOps.reshape(field, fieldSizes, true);
        var seed = RuntimeShapeOps.reshape(weights, weightSizes, true);
        var gradients = Autograd.vjp(Image.gridSample(image, grid, mode, padding, alignCorners), seed);
        var dImage = RuntimeShapeOps.reshape(gradients.get(image), RuntimeShapeOps.shape(data), true, data.descriptor().shape());
        var dGrid = RuntimeShapeOps.reshape(gradients.get(grid), RuntimeShapeOps.shape(field), true, field.descriptor().shape());
        var authored = model(List.of(data, field, weights, dataSizes, fieldSizes, weightSizes), List.of(dImage, dGrid));
        return new ModelArtifact(authored.program().withPortNames(
                List.of("image", "grid", "seed", "image_shape", "grid_shape", "seed_shape"), List.of("d_image", "d_grid")),
                authored.state());
    }

    private static Tensor vector(DataType type, String length) {
        return Tensor.input(type, Shape.ofDimensions(new DynamicDimension(length)));
    }

    private static HostValue floats(float... values) {
        return HostValue.floats(Shape.of(values.length), values);
    }

    private static HostValue sizes(long... values) {
        return HostValue.longs(Shape.of(values.length), values);
    }

    private static void assertStandardGridVjp(Path export) throws IOException {
        var wire = ModelProto.parseFrom(Files.readAllBytes(export));
        assertEquals(List.of(OperatorSetIdProto.newBuilder().setVersion(26).build()), wire.getOpsetImportList());
        assertTrue(wire.getGraph().getNodeList().stream()
                .allMatch(node -> node.getDomain().isEmpty() && !node.getOpType().equals("Gradient")));
    }

    @Test void gradientSpecializesRuntimeSamplingRanksAtTheReplacementGrid() throws Exception {
        var training = "ai.onnx.preview.training";
        var graph = GraphProto.newBuilder().setName("runtime_grid_gradient")
                .addInput(port("image", OnnxTensor.FLOAT32, 4))
                .addInput(port("grid", OnnxTensor.FLOAT32, 2))
                .addInput(port("point", OnnxTensor.FLOAT32, 2))
                .addInput(port("image_shape", OnnxTensor.INT64, "image_rank"))
                .addInput(port("grid_shape", OnnxTensor.INT64, "grid_rank"))
                .addOutput(port("d_image", OnnxTensor.FLOAT32, 4))
                .addOutput(port("d_grid", OnnxTensor.FLOAT32, 2))
                .addNode(NodeProto.newBuilder().setOpType("Reshape")
                        .addInput("image").addInput("image_shape").addOutput("reshaped_image"))
                .addNode(NodeProto.newBuilder().setOpType("Reshape")
                        .addInput("grid").addInput("grid_shape").addOutput("reshaped_grid"))
                .addNode(NodeProto.newBuilder().setOpType("GridSample")
                        .addInput("reshaped_image").addInput("reshaped_grid").addOutput("samples")
                        .addAttribute(OnnxExport.integer("align_corners", 1)))
                .addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput("samples").addOutput("loss")
                        .addAttribute(OnnxExport.integer("keepdims", 0)))
                .addNode(NodeProto.newBuilder().setDomain(training).setOpType("Gradient")
                        .addInput("image").addInput("point").addInput("image_shape").addInput("grid_shape")
                        .addOutput("d_image").addOutput("d_grid")
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("image")).addStrings(ByteString.copyFromUtf8("grid")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("image_shape")).addStrings(ByteString.copyFromUtf8("grid_shape"))));
        var wire = directory.resolve("runtime-grid-gradient.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var archive = directory.resolve("runtime-grid-gradient.synmodel");
        Artifacts.save(archive, Onnx.read(wire));
        var cold = Artifacts.loadCurrent(archive);
        var image = HostValue.floats(Shape.of(4), 2, 6, 10, 18);
        var grid = HostValue.floats(Shape.of(2), 0, 0);
        var point = HostValue.floats(Shape.of(2), -.5f, .5f);
        var samples = List.of(
                // In 1-D the replacement grid selects locations .75 and 2.25; each slope is scaled by 3/2.
                new Sample(List.of(image, grid, point, HostValue.longs(Shape.of(3), 1, 1, 4),
                        HostValue.longs(Shape.of(3), 1, 2, 1)),
                        List.of(HostValue.floats(Shape.of(4), .25f, .75f, .75f, .25f),
                                HostValue.floats(Shape.of(2), 6, 12))),
                // In 2-D the same flat grid selects (x=.25, y=.75), with bilinear pixel slopes (7, 9).
                new Sample(List.of(image, grid, point, HostValue.longs(Shape.of(4), 1, 1, 2, 2),
                        HostValue.longs(Shape.of(4), 1, 1, 1, 2)),
                        List.of(HostValue.floats(Shape.of(4), .1875f, .0625f, .5625f, .1875f),
                                HostValue.floats(Shape.of(2), 3.5f, 4.5f))));

        var export = directory.resolve("runtime-grid-gradient-export.onnx");
        Onnx.write(export, cold);
        assertStandardGridVjp(export);
        check(List.of(cold, Onnx.read(export)), samples);
    }

    @Test void runtimeAffineSizeValidatesBatchAndCentersSingletonAxesAcrossRoundTrips() throws Exception {
        var graph = GraphProto.newBuilder().setName("dynamic_affine_grid")
                .addInput(port("theta", OnnxTensor.FLOAT64, "N", 2, 3)).addInput(port("size", OnnxTensor.INT64, 4))
                .addOutput(port("grid", OnnxTensor.FLOAT64, "N", "H", "W", 2))
                .addNode(NodeProto.newBuilder().setOpType("AffineGrid").addInput("theta").addInput("size").addOutput("grid")
                        .addAttribute(AttributeProto.newBuilder().setName("align_corners")
                                .setType(AttributeProto.AttributeType.INT).setI(1)));
        var source = directory.resolve("affine.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20)).build().toByteArray());
        var models = new ArrayList<>(roundTrip(Onnx.read(source)));
        var matrix = Tensor.input(DataType.FLOAT64,
                Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(2), new StaticDimension(3)));
        var size = Tensor.input(DataType.INT64, Shape.of(4));
        var authored = model(List.of(matrix, size), List.of(Image.affineGrid(matrix, size, 2, true)));
        var named = new ModelArtifact(authored.program().withPortNames(List.of("theta", "size"), List.of("grid")), authored.state());
        models.addAll(roundTrip(named));
        var theta = HostValue.doubles(Shape.of(1, 2, 3), 2, 3, 0.125, -4, 5, -0.5);
        var sizeShape = Shape.of(4);
        check(models, List.of(
                new Sample(List.of(theta, HostValue.longs(sizeShape, 1, -41, 1, 3)),
                        List.of(HostValue.doubles(Shape.of(1, 1, 3, 2), -1.875, 3.5, 0.125, -0.5, 2.125, -4.5))),
                new Sample(List.of(theta, HostValue.longs(sizeShape, 1, 0, 2, 1)),
                        List.of(HostValue.doubles(Shape.of(1, 2, 1, 2), -2.875, -5.5, 3.125, 4.5))),
                new Sample(List.of(theta, HostValue.longs(sizeShape, 1, 0, 0, 3)),
                        List.of(HostValue.doubles(Shape.of(1, 0, 3, 2))))));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(theta, HostValue.longs(sizeShape, 2, 0, 0, 3))));
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(theta, HostValue.longs(sizeShape, 1, 0, -2, 3))));
            }
        }
        OnnxConformance.checkNativeExport(directory.resolve("image.onnx"), "native-affine-runtime-grid");
    }

    @Test void stringGridSampleNearestKeepsLabelsAtTiesAndReflectedBorders() throws Exception {
        var x = StringTensorValue.of(Shape.of(1, 1, 1, 5), List.of("α", "b", "c", "", "🐈"));
        var grid = HostValue.doubles(Shape.of(1, 1, 7, 2),
                -0.75, 0, -0.25, 0, 0.25, 0, 0.75, 0, -1.75, 0, 2.25, 0, 5.25, 0);
        var output = new ValueType.Text(Shape.of(1, 1, 1, 7));
        var graph = gridGraph(x, grid).addNode(gridNode("border", "nearest", "border", true))
                .addNode(gridNode("reflect", "nearest", "reflection", true))
                .addOutput(OnnxValueTypes.port("border", output)).addOutput(OnnxValueTypes.port("reflect", output));
        for (int opset : List.of(16, 20, 22)) {
            checkTyped(typedRoundTrip(graph, opset), session -> {
                var result = session.runValues(List.of(x, grid));
                assertText(result.get(0), output, "α", "c", "c", "🐈", "α", "🐈", "🐈");
                assertText(result.get(1), output, "α", "c", "c", "🐈", "c", "c", "🐈");
            });
        }
    }

    @Test void nativeGridSamplingKeepsExactLabelsAtRuntimeWidthsAndTies() throws Exception {
        var input = new Port("words", new ValueType.Text(Shape.of(1, 1, 1, 5)));
        var locations = new Port("grid", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT64,
                Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), new DynamicDimension("points"), new StaticDimension(2)))));
        var sample = ValueImageOps.gridSample(input, locations, Mode.NEAREST, Padding.BORDER, true, "sampled");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(input, locations), List.of(sample), sample.outputs());
        var path = directory.resolve("native-label-sampling.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(path);
        var exported = directory.resolve("native-label-sampling.onnx");
        Onnx.write(exported, nativeModel);
        var words = StringTensorValue.of(Shape.of(1, 1, 1, 5), List.of("猫\0", "b", "", "d", "犬"));
        checkTyped(List.of(nativeModel, Onnx.read(exported)), session -> {
            var field = HostValue.doubles(Shape.of(1, 1, 6, 2), -0.75, 0, -0.25, 0, 0.25, 0, 0.75, 0, -2, 0, 2, 0);
            assertText(session.runValues(List.of(words, field)).getFirst(), new ValueType.Text(Shape.of(1, 1, 1, 6)),
                    "猫\0", "", "", "犬", "猫\0", "犬");
            var fewer = HostValue.doubles(Shape.of(1, 1, 2, 2), 0.5, 0, -0.5, 0);
            assertText(session.runValues(List.of(words, fewer)).getFirst(), new ValueType.Text(Shape.of(1, 1, 1, 2)), "d", "b");
        });
        OnnxConformance.checkNativeExport(exported, "native-host-grid-sample");
    }

    @Test void stringGridSampleSupportsUnalignedOneDimensionalBatchesAndChannels() throws Exception {
        var x = StringTensorValue.of(Shape.of(2, 2, 4), List.of(
                "a", "b", "c", "d", "A", "B", "C", "D", "e", "f", "g", "h", "E", "F", "G", "H"));
        var grid = HostValue.floats(Shape.of(2, 3, 1), -1, 0, 2, -2, 0, 1);
        var output = new ValueType.Text(Shape.of(2, 2, 3));
        var graph = gridGraph(x, grid).addNode(gridNode("y", "nearest", "reflection", false))
                .addOutput(OnnxValueTypes.port("y", output));
        assertTrue(assertThrows(IOException.class, () -> readGrid(graph, 16)).getMessage().contains("rank-four"));
        checkTyped(typedRoundTrip(graph, 20), session -> assertText(session.runValues(List.of(x, grid)).getFirst(),
                output, "a", "c", "b", "A", "C", "B", "f", "g", "h", "F", "G", "H"));
    }

    @Test void stringGridSampleRejectsInterpolationAndOnlyRejectsZeroPaddingWhenSampled() throws Exception {
        var x = StringTensorValue.of(Shape.of(1, 1, 1, 5), List.of("", "b", "0", "d", "e"));
        var grid = HostValue.floats(Shape.of(1, 1, 2, 2), -0.75f, 0, -0.25f, 0);
        var outside = HostValue.floats(grid.descriptor().shape(), -0.75f, 0, 2.25f, 0);
        var output = new ValueType.Text(Shape.of(1, 1, 1, 2));
        for (int opset : List.of(16, 20, 22)) {
            for (String mode : opset == 16 ? List.of("bilinear", "bicubic") : List.of("linear", "cubic")) {
                var invalid = gridGraph(x, grid).addNode(gridNode("y", mode, "border", true))
                        .addOutput(OnnxValueTypes.port("y", output));
                assertTrue(assertThrows(IOException.class, () -> readGrid(invalid, opset)).getMessage().contains("STRING"));
            }
        }
        var graph = gridGraph(x, grid).addNode(gridNode("y", "nearest", "zeros", true))
                .addOutput(OnnxValueTypes.port("y", output));
        checkTyped(typedRoundTrip(graph, 22), session -> {
            assertText(session.runValues(List.of(x, grid)).getFirst(), output, "", "0");
            assertTrue(assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(x, outside)))
                    .getMessage().contains("zero padding does not define a STRING value"));
        });
    }

    @Test void complexGridSampleInterpolatesBothLanesAcrossOpsets() throws Exception {
        var gridShape = Shape.of(1, 1, 4, 2);
        float[] coordinates = {-0.5f, -0.5f, 0.25f, 0.5f, 1.5f, 0, -2.25f, 0.5f};
        var shape = Shape.of(1, 1, 1, 4);
        for (int opset : List.of(16, 20, 22)) {
            var precision = opset == 20 ? ComplexPrecision.COMPLEX128 : ComplexPrecision.COMPLEX64;
            var x = complex(precision, Shape.of(1, 1, 2, 3), 1, 2, 3, -4, 8, 6, -2, 5, 4, -7, 10, 3);
            var grid = opset == 16 ? grid16(DataType.FLOAT16, gridShape, coordinates) : HostValue.floats(gridShape, coordinates);
            var linear = opset == 16 ? "bilinear" : "linear";
            var cubic = opset == 16 ? "bicubic" : "cubic";
            var out = new ValueType.Complex(precision, shape);
            var graph = gridGraph(x, grid).addNode(gridNode("linear_zeros", linear, "zeros", true))
                    .addNode(gridNode("linear_border", linear, "border", true))
                    .addNode(gridNode("cubic_zeros", cubic, "zeros", true))
                    .addNode(gridNode("cubic_reflect", cubic, "reflection", true));
            for (String name : List.of("linear_zeros", "linear_border", "cubic_zeros", "cubic_reflect"))
                graph.addOutput(OnnxValueTypes.port(name, out));
            var expected = List.of(
                    complex(precision, shape, 1.75, -1, 5.1875, -3.75, 4.5, 2.25, 0, 0),
                    complex(precision, shape, 1.75, -1, 5.1875, -3.75, 9, 4.5, -1.25, 4.25),
                    complex(precision, shape, 1.49365234375, -1.9224853515625, 6.7860107421875, -5.7450714111328125,
                            5.9560546875, 3.78515625, 0.1577911376953125, -0.5186920166015625),
                    complex(precision, shape, 1.1142578125, -1.287109375, 5.9400634765625, -5.080810546875,
                            7.140625, -0.40625, 5.9400634765625, -5.080810546875));
            checkTyped(typedRoundTrip(graph, opset), session -> {
                var result = session.runValues(List.of(x, grid));
                for (int i = 0; i < expected.size(); i++) assertComplex(expected.get(i), result.get(i));
            });
        }
    }

    @Test void complexGridSampleNearestPreservesBitsInThreeSpatialDimensionsWithBfloatGrid() throws Exception {
        var precision = ComplexPrecision.COMPLEX128;
        double nan = Double.longBitsToDouble(0x7ff8000000000123L);
        var x = complex(precision, Shape.of(1, 1, 2, 1, 2), nan, -0.0, 3, 4, 11, 12, 13, 14);
        var grid = grid16(DataType.BFLOAT16, Shape.of(1, 1, 1, 4, 3),
                0, 0, -1, 1, 0, -1, -1, 0, 1, 3, 0, -1);
        var expected = complex(precision, Shape.of(1, 1, 1, 1, 4), nan, -0.0, 3, 4, 11, 12, 0, 0);
        var graph = gridGraph(x, grid).addNode(gridNode("y", "nearest", "zeros", true))
                .addOutput(OnnxValueTypes.port("y", expected.type()));
        assertTrue(assertThrows(IOException.class, () -> readGrid(graph, 20)).getMessage().contains("grid dtype"));
        checkTyped(typedRoundTrip(graph, 22),
                session -> assertComplex(expected, session.runValues(List.of(x, grid)).getFirst()));
    }

    private static NodeProto.Builder gridNode(String output, String mode, String padding, boolean align) {
        return NodeProto.newBuilder().setOpType("GridSample").addInput("x").addInput("grid").addOutput(output)
                .addAttribute(AttributeProto.newBuilder().setName("mode").setType(AttributeProto.AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(mode)))
                .addAttribute(AttributeProto.newBuilder().setName("padding_mode").setType(AttributeProto.AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(padding)))
                .addAttribute(AttributeProto.newBuilder().setName("align_corners").setType(AttributeProto.AttributeType.INT)
                        .setI(align ? 1 : 0));
    }

    private static GraphProto.Builder gridGraph(Value x, HostValue grid) {
        return GraphProto.newBuilder().setName("typed_grid_sample")
                .addInput(OnnxValueTypes.port("x", x.type())).addInput(OnnxValueTypes.port("grid", grid.type()));
    }

    private ModelArtifact readGrid(GraphProto.Builder graph, int opset) throws IOException {
        var source = directory.resolve("typed-grid.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(source);
    }

    private List<ModelArtifact> typedRoundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var original = readGrid(graph, opset);
        var restored = roundTrip(original);
        return List.of(original, restored.getFirst(), restored.getLast());
    }

    private static void checkTyped(List<ModelArtifact> models, Consumer<InferenceSession> check) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models)
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        check.accept(session);
                    }
            }
        }
    }

    private static void assertText(Value value, ValueType.Text expected, String... labels) {
        assertEquals(expected, value.type());
        assertEquals(List.of(labels), ((StringTensorValue) value).strings());
    }

    private static ComplexTensorValue complex(ComplexPrecision precision, Shape shape, double... lanes) {
        var storage = Shape.of(lanes.length);
        if (precision == ComplexPrecision.COMPLEX128)
            return ComplexTensorValue.of(precision, shape, HostValue.doubles(storage, lanes));
        var narrow = new float[lanes.length];
        for (int i = 0; i < lanes.length; i++) narrow[i] = (float) lanes[i];
        return ComplexTensorValue.of(precision, shape, HostValue.floats(storage, narrow));
    }

    private static void assertComplex(ComplexTensorValue expected, Value value) {
        assertEquals(expected.type(), value.type());
        assertArrayEquals(expected.interleaved().data().toArray(ValueLayout.JAVA_BYTE),
                ((ComplexTensorValue) value).interleaved().data().toArray(ValueLayout.JAVA_BYTE));
    }

    private static HostValue grid16(DataType type, Shape shape, float... values) {
        var bits = new short[values.length];
        for (int i = 0; i < values.length; i++)
            bits[i] = type == DataType.BFLOAT16 ? BFloat16Bits.fromFloat(values[i]) : Float.floatToFloat16(values[i]);
        return HostValue.copyOf(new TensorDescriptor(type, shape), MemorySegment.ofArray(bits));
    }

    private record Sample(List<HostValue> input, List<HostValue> expected) {}

    private static ModelArtifact model(List<Tensor> inputs, List<Tensor> outputs) {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
    }

    private List<ModelArtifact> roundTrip(ModelArtifact model) throws Exception {
        var artifact = directory.resolve("image.synmodel");
        Artifacts.save(artifact, model);
        var stored = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("image.onnx");
        Onnx.write(exported, stored);
        return List.of(stored, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<Sample> samples) {
        check(models, samples, List.of());
    }

    private static void check(List<ModelArtifact> models, List<Sample> samples, List<List<HostValue>> invalid) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (int modelIndex = 0; modelIndex < models.size(); modelIndex++) {
                    try (var session = Execution.on(runtime).load(models.get(modelIndex)).polymorphic().compileInference()) {
                        for (int sampleIndex = 0; sampleIndex < samples.size(); sampleIndex++) {
                            var sample = samples.get(sampleIndex);
                            var actual = session.run(sample.input());
                            assertEquals(sample.expected().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.expected().get(i);
                                String context = provider + " model " + modelIndex + " sample " + sampleIndex + " output " + i;
                                assertEquals(expected.descriptor(), actual.get(i).descriptor(), context);
                                assertArrayEquals(expected.data().toArray(ValueLayout.JAVA_BYTE),
                                        actual.get(i).data().toArray(ValueLayout.JAVA_BYTE), context);
                            }
                        }
                        for (var input : invalid)
                            assertThrows(IllegalArgumentException.class, () -> session.run(input), provider);
                    }
                }
            }
        }
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Object... dimensions) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (var dimension : dimensions) {
            var axis = shape.addDimBuilder();
            if (dimension instanceof String symbol) axis.setDimParam(symbol);
            else axis.setDimValue(((Number) dimension).longValue());
        }
        return value;
    }
}
