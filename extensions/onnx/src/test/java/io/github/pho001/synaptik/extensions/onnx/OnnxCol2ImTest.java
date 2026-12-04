package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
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
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxCol2ImTest {
    @TempDir Path directory;

    @Test void overlappingContributionsRemainIndependentAcrossBatchAndChannel() throws Exception {
        var outputShape = Shape.ofDimensions(new StaticDimension(2), new StaticDimension(2), OnnxValueTypes.unknown(), OnnxValueTypes.unknown());
        var graph = GraphProto.newBuilder().setName("fold")
                .addInput(OnnxValueTypes.port("columns", OnnxValueTypes.readTensor(OnnxTensor.FLOAT32.number, Shape.of(2, 8, 4))))
                .addInput(OnnxValueTypes.port("image_shape", OnnxValueTypes.readTensor(OnnxTensor.INT64.number, Shape.of(2))))
                .addInput(OnnxValueTypes.port("block_shape", OnnxValueTypes.readTensor(OnnxTensor.INT64.number, Shape.of(2))))
                .addOutput(OnnxValueTypes.port("image", OnnxValueTypes.readTensor(OnnxTensor.FLOAT32.number, outputShape)))
                .addNode(NodeProto.newBuilder().setOpType("Col2Im").addAllInput(List.of("columns", "image_shape", "block_shape")).addOutput("image"));
        var source = directory.resolve("fold.onnx");
        Files.write(source, ModelProto.newBuilder().setGraph(graph).setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var saved = directory.resolve("fold.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var artifact = Artifacts.loadCurrent(saved);
        var export = directory.resolve("exported.onnx");
        Onnx.write(export, artifact);
        var samples = new float[64];
        for (int i = 0; i < 4; i++) Arrays.fill(samples, i * 16, i * 16 + 16, i + 1);
        var columns = HostValue.floats(Shape.of(2, 8, 4), samples);
        var block = HostValue.longs(Shape.of(2), 2, 2);
        for (var model : List.of(artifact, Onnx.read(export))) {
            for (var provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var square = session.run(List.of(columns, HostValue.longs(Shape.of(2), 3, 3), block)).getFirst();
                    check(square, Shape.of(2, 2, 3, 3), new int[]{1, 2, 1, 2, 4, 2, 1, 2, 1});
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(columns, HostValue.longs(Shape.of(2), 4, 4), block)), provider);
                    var rectangle = session.run(List.of(columns, HostValue.longs(Shape.of(2), 2, 5), block)).getFirst();
                    check(rectangle, Shape.of(2, 2, 2, 5), new int[]{1, 2, 2, 2, 1, 1, 2, 2, 2, 1});
                }
            }
        }
    }

    @Test void complexComponentsSumOverlapsAndIgnorePaddedContributions() throws Exception {
        var inputShape = Shape.of(1, 2, 3);
        var outShape = Shape.of(1, 1, 1, 3);
        var vector = OnnxValueTypes.readTensor(OnnxTensor.INT64.number, Shape.of(2));
        for (var precision : ValueType.ComplexPrecision.values()) {
            var graph = GraphProto.newBuilder().setName("complex_fold")
                    .addInput(OnnxValueTypes.port("x", new ValueType.Complex(precision, inputShape)))
                    .addInput(OnnxValueTypes.port("size", vector)).addInput(OnnxValueTypes.port("block", vector))
                    .addOutput(OnnxValueTypes.port("y", new ValueType.Complex(precision, outShape)))
                    .addNode(NodeProto.newBuilder().setOpType("Col2Im").addAllInput(List.of("x", "size", "block"))
                            .addOutput("y").addAttribute(AttributeProto.newBuilder().setName("pads")
                                    .setType(AttributeProto.AttributeType.INTS).addAllInts(List.of(0L, 1L, 0L, 0L))));
            var source = directory.resolve("complex.onnx");
            Files.write(source, ModelProto.newBuilder().setGraph(graph).setIrVersion(8)
                    .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
            var saved = directory.resolve("complex.synmodel");
            Artifacts.save(saved, Onnx.read(source));
            var artifact = Artifacts.loadCurrent(saved);
            var export = directory.resolve("complex-exported.onnx");
            Onnx.write(export, artifact);
            var data = precision == ValueType.ComplexPrecision.COMPLEX64
                    ? HostValue.floats(Shape.of(12), Float.NaN, Float.NaN, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6)
                    : HostValue.doubles(Shape.of(12), Double.NaN, Double.NaN, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6);
            var x = ComplexTensorValue.of(precision, inputShape, data);
            for (var model : List.of(artifact, Onnx.read(export))) {
                for (String provider : List.of("xla", "iree")) {
                    try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                         var session = Execution.on(runtime).load(model).compileInference()) {
                        var result = (ComplexTensorValue) session.runValues(List.of(x,
                                HostValue.longs(Shape.of(2), 1, 3), HostValue.longs(Shape.of(2), 1, 2))).getFirst();
                        assertEquals(new ValueType.Complex(precision, outShape), result.type());
                        if (precision == ValueType.ComplexPrecision.COMPLEX64)
                            assertArrayEquals(new float[]{6, -6, 8, -8, 6, -6}, result.interleaved().toFloatArray());
                        else assertArrayEquals(new double[]{6, -6, 8, -8, 6, -6}, result.interleaved().toDoubleArray());
                    }
                }
            }
        }
    }

    @Test void nativeComplexFoldResolvesImageSizeAtEachCall() throws Exception {
        var precision = ValueType.ComplexPrecision.COMPLEX128;
        var columns = new Port("columns", new ValueType.Complex(precision, Shape.of(1, 2, 3)));
        var control = HostValue.longs(Shape.of(2), 0, 0).type();
        var size = new Port("size", control);
        var block = new Port("block", control);
        var fold = ValueImageOps.foldColumns(columns, size, block, List.of(0L, 1L, 0L, 0L), List.of(1L, 1L), List.of(1L, 1L), "image");
        var root = new Block(List.of(columns, size, block), List.of(fold), fold.outputs());
        var schema = new StateSchema(List.of());
        var path = directory.resolve("host-fold.synmodel");
        Artifacts.save(path, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(path);
        var file = directory.resolve("host-fold.onnx");
        Onnx.write(file, cold);
        var models = List.of(cold, Onnx.read(file));
        var lanes = HostValue.doubles(Shape.of(12), Double.NaN, Double.NaN, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6);
        var source = ComplexTensorValue.of(precision, Shape.of(1, 2, 3), lanes);
        var kernel = HostValue.longs(Shape.of(2), 1, 2);
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (boolean vertical : List.of(false, true)) {
                    int height = vertical ? 3 : 1, width = vertical ? 1 : 3;
                    var actual = (ComplexTensorValue) session.runValues(List.of(source, HostValue.longs(Shape.of(2), height, width), kernel)).getFirst();
                    assertEquals(new ValueType.Complex(precision, Shape.of(1, 1, height, width)), actual.type());
                    assertArrayEquals(vertical ? new double[]{4, -4, 5, -5, 6, -6} : new double[]{6, -6, 8, -8, 6, -6},
                            actual.interleaved().toDoubleArray());
                }
            }
        }
        OnnxConformance.checkNativeExport(file, "native-host-column-fold");
    }

    @Test void overlapsPreserveLogicalBitsAndRoundHalfPrecisionOnce() throws Exception {
        var columnsShape = Shape.of(1, 3, 3);
        var imageShape = Shape.of(1, 1, 1, 3);
        var vectorShape = Shape.of(2);
        var cases = List.of(
                new Lanes(OnnxTensor.BOOL, new long[]{1, 0, 1, 0, 1, 0, 0, 0, 1}, new long[]{0, 1, 0}),
                new Lanes(OnnxTensor.INT8, new long[]{34, 125, -128, 5, -1, -5, 0, 0, 34}, new long[]{-126, 127, -5}),
                new Lanes(OnnxTensor.UINT32, new long[]{17, 0xffff_ffffL, 0x8000_0000L, 2, 0x8000_0000L, 0x8000_0001L, 0, 0, 17},
                        new long[]{1, 0, 0x8000_0001L}),
                new Lanes(OnnxTensor.UINT64, new long[]{Long.MIN_VALUE, -1, Long.MIN_VALUE, 2, Long.MIN_VALUE, -1, 0, 0, -1},
                        new long[]{1, 0, -1}),
                // At the center, 2048 + 1 + 1 in FP16 and 256 + 1 + 1 in BF16 lose both increments
                // with per-update rounding. Padded NaNs must not touch the output.
                new Lanes(OnnxTensor.FLOAT16, new long[]{0x7e00, 0, 0x6800, 0, 0x3c00, 0, 0x3c00, 0, 0x7e00},
                        new long[]{0, 0x6801, 0}),
                new Lanes(OnnxTensor.BFLOAT16, new long[]{0x7fc0, 0, 0x4380, 0, 0x3f80, 0, 0x3f80, 0, 0x7fc0},
                        new long[]{0, 0x4381, 0}));
        var size = Tensor.input(DataType.INT64, vectorShape);
        var block = Tensor.input(DataType.INT64, vectorShape);
        var graph = GraphProto.newBuilder().setName("typed_fold")
                .addInput(OnnxExport.valueInfo("size", size.descriptor()))
                .addInput(OnnxExport.valueInfo("block", block.descriptor()));
        var formals = new ArrayList<>(List.of(size, block));
        var outputs = new ArrayList<Tensor>();
        var inputs = new ArrayList<>(List.of(HostValue.longs(vectorShape, 1, 3), HostValue.longs(vectorShape, 1, 3)));
        var expected = new ArrayList<HostValue>();
        for (var lanes : cases) {
            var x = Tensor.input(lanes.format().descriptor(columnsShape));
            String in = "x_" + lanes.format();
            String out = "y_" + lanes.format();
            graph.addInput(OnnxExport.valueInfo(in, x.descriptor()))
                    .addOutput(OnnxExport.valueInfo(out, lanes.format().descriptor(imageShape)))
                    .addNode(NodeProto.newBuilder().setOpType("Col2Im").addAllInput(List.of(in, "size", "block"))
                            .addOutput(out).addAttribute(AttributeProto.newBuilder().setName("pads")
                                    .setType(AttributeProto.AttributeType.INTS).addAllInts(List.of(0L, 1L, 0L, 1L))));
            formals.add(x);
            outputs.add(Image.foldColumns(x, size, block, new long[]{0, 1, 0, 1},
                    new long[]{1, 1}, new long[]{1, 1}));
            inputs.add(value(lanes.format(), columnsShape, lanes.columns()));
            expected.add(value(lanes.format(), imageShape, lanes.image()));
        }
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(formals), schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var source = directory.resolve("typed.onnx");
        Files.write(source, ModelProto.newBuilder().setGraph(graph).setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var imported = Onnx.read(source);
        var export = directory.resolve("typed-exported.onnx");
        Onnx.write(export, imported);
        var proto = ModelProto.parseFrom(Files.readAllBytes(export));
        // BOOL must not count true updates in a fixed-width integer accumulator.
        assertTrue(proto.getGraph().getNodeList().stream().anyMatch(node -> node.getOpType().equals("ScatterND")
                && node.getAttributeList().stream().anyMatch(attr -> attr.getName().equals("reduction")
                && attr.getS().toStringUtf8().equals("max"))));
        // Re-import alone would hide narrow scatter arithmetic in the exported model: native scatter widens it.
        assertEquals(2, proto.getGraph().getNodeList().stream().filter(node -> node.getOpType().equals("Cast")
                && node.getAttributeList().stream().anyMatch(attr -> attr.getName().equals("to")
                && attr.getI() == OnnxTensor.FLOAT32.number)).count());
        var models = List.of(nativeModel, imported, Onnx.read(export));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var result = session.run(inputs);
                        assertEquals(expected.size(), result.size(), provider);
                        for (int i = 0; i < expected.size(); i++) {
                            var kind = cases.get(i).format().name();
                            assertEquals(expected.get(i).descriptor(), result.get(i).descriptor(), kind);
                            assertArrayEquals(expected.get(i).toByteArray(), result.get(i).toByteArray(), kind);
                        }
                    }
                }
            }
        }
    }

    private static HostValue value(OnnxTensor format, Shape shape, long[] lanes) {
        var descriptor = format.descriptor(shape);
        if (format == OnnxTensor.BOOL) {
            var bytes = new byte[lanes.length];
            for (int i = 0; i < lanes.length; i++) bytes[i] = (byte) lanes[i];
            return HostValue.copyOf(descriptor, bytes);
        }
        if (format.type == DataType.FLOAT16 || format.type == DataType.BFLOAT16) {
            var bits = new short[lanes.length];
            for (int i = 0; i < lanes.length; i++) bits[i] = (short) lanes[i];
            return HostValue.copyOf(descriptor, MemorySegment.ofArray(bits));
        }
        return HostValue.copyOf(descriptor, format.type == DataType.INT64 ? MemorySegment.ofArray(lanes)
                : MemorySegment.ofArray(Arrays.stream(lanes).mapToInt(Math::toIntExact).toArray()));
    }

    private record Lanes(OnnxTensor format, long[] columns, long[] image) {}

    private static void check(HostValue result, Shape shape, int[] coverage) {
        assertEquals(shape, result.descriptor().shape());
        var expected = new float[4 * coverage.length];
        for (int i = 0; i < expected.length; i++) expected[i] = coverage[i % coverage.length] * (i / coverage.length + 1);
        assertArrayEquals(expected, result.toFloatArray());
    }
}
