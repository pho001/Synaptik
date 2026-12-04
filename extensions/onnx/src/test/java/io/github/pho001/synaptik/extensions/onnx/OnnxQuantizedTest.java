package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxQuantizedTest {
    @Test void castLikeThenWhereGatherAndReductionKeepUnsignedValues(@TempDir Path directory) throws Exception {
        var vector = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("unsigned")
                .addInput(OnnxExport.valueInfo("x", OnnxTensor.INT64.descriptor(vector)))
                .addInitializer(ints("limit", OnnxTensor.UINT8, vector, 1, 7, 13))
                .addInitializer(TensorProto.newBuilder().setName("indices").setDataType(OnnxTensor.INT64.number)
                        .addDims(3).addAllInt64Data(List.of(2L, 0L, 1L)))
                .addNode(node("CastLike", "bounded", "x", "limit"))
                .addNode(node("Less", "pick", "bounded", "limit"))
                .addNode(node("Where", "chosen", "pick", "bounded", "limit"))
                .addNode(node("Gather", "y", "chosen", "indices"))
                .addNode(node("ReduceMax", "max", "y"))
                .addOutput(OnnxExport.valueInfo("y", OnnxTensor.UINT8.descriptor(vector)))
                .addOutput(OnnxExport.valueInfo("max", OnnxTensor.UINT8.descriptor(Shape.of(1))));
        run(directory, graph, List.of(HostValue.longs(vector, -1, 261, 511)), results -> {
            assertEquals(OnnxTensor.UINT8.descriptor(vector), results.getFirst().descriptor());
            assertArrayEquals(new int[]{13, 1, 5}, results.getFirst().toIntArray());
            assertArrayEquals(new int[]{13}, results.getLast().toIntArray());
        });
    }

    @Test void groupedDilatedConvolutionCentersPaddingAndWrapsBiasBeforeScaling(@TempDir Path directory) throws Exception {
        var input = OnnxTensor.UINT8.descriptor(Shape.of(1, 2, 4));
        var vector = Shape.of(2);
        var scalar = Shape.scalar();
        var graph = GraphProto.newBuilder().setName("quantized_convolution")
                .addInput(OnnxExport.valueInfo("x", input))
                .addInitializer(scale("xs", scalar, 1)).addInitializer(ints("xz", OnnxTensor.UINT8, scalar, 10))
                .addInitializer(ints("w", OnnxTensor.INT8, Shape.of(2, 1, 2), 1, 4, -3, 0))
                .addInitializer(scale("ws", vector, 1, 0.5f)).addInitializer(ints("wz", OnnxTensor.INT8, vector, -1, -2))
                .addInitializer(scale("ys", scalar, 1)).addInitializer(ints("yz", OnnxTensor.UINT8, scalar, 1))
                .addInitializer(ints("bias", OnnxTensor.INT32, vector, Integer.MAX_VALUE, -2))
                .addNode(node("QLinearConv", "y", "x", "xs", "xz", "w", "ws", "wz", "ys", "yz", "bias")
                        .addAttribute(AttributeProto.newBuilder().setName("group").setType(AttributeProto.AttributeType.INT).setI(2))
                        .addAttribute(AttributeProto.newBuilder().setName("dilations").setType(AttributeProto.AttributeType.INTS).addInts(2))
                        .addAttribute(AttributeProto.newBuilder().setName("pads").setType(AttributeProto.AttributeType.INTS).addInts(1).addInts(1)))
                .addOutput(OnnxExport.valueInfo("y", input));
        run(directory, graph, List.of(HostValue.copyOf(input, MemorySegment.ofArray(new int[]{11, 14, 10, 8, 15, 9, 14, 18}))),
                results -> assertArrayEquals(new int[]{0, 0, 255, 255, 0, 2, 8, 0}, results.getFirst().toIntArray()));
    }

    @Test void packedFloatCastTruncatesFractionsAndZerosUnrepresentableValues(@TempDir Path directory) throws Exception {
        var shape = Shape.of(9);
        var graph = GraphProto.newBuilder().setName("packed_cast")
                .addInput(OnnxExport.valueInfo("x", OnnxTensor.FLOAT32.descriptor(shape)))
                .addNode(node("Cast", "y", "x").addAttribute(AttributeProto.newBuilder()
                        .setName("to").setType(AttributeProto.AttributeType.INT).setI(OnnxTensor.INT4.number)))
                .addOutput(OnnxExport.valueInfo("y", OnnxTensor.INT4.descriptor(shape)));
        run(directory, graph, List.of(HostValue.floats(shape, -9, -8.75f, -0.75f, 0.75f, 7.99f, 8,
                        Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)),
                results -> assertArrayEquals(new int[]{0, -8, 0, 0, 7, 0, 0, 0, 0}, results.getFirst().toIntArray()));
    }

    private static void run(Path dir, GraphProto.Builder graph, List<HostValue> inputs, Consumer<List<HostValue>> check) throws Exception {
        run(dir, graph, 10, 21, inputs, check);
    }

    static void run(Path dir, GraphProto.Builder graph, int ir, int opset, List<HostValue> inputs,
                    Consumer<List<HostValue>> check) throws Exception {
        var source = writeModel(dir, graph, ir, opset);
        var artifact = dir.resolve("model.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var nativeModel = Artifacts.loadCurrent(artifact);
        var exported = dir.resolve("roundtrip.onnx");
        Onnx.write(exported, nativeModel);
        for (var model : List.of(nativeModel, Onnx.read(exported))) {
            for (var provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    check.accept(session.run(inputs));
                }
            }
        }
    }

    static Path writeModel(Path dir, GraphProto.Builder graph, int ir, int opset) throws Exception {
        var source = dir.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(ir).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return source;
    }

    static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addAllInput(List.of(inputs)).addOutput(output);
    }

    static TensorProto.Builder ints(String name, OnnxTensor format, Shape shape, int... values) {
        var tensor = tensor(name, format, shape);
        for (int value : values) tensor.addInt32Data(value);
        return tensor;
    }

    private static TensorProto.Builder scale(String name, Shape shape, float... values) {
        var tensor = tensor(name, OnnxTensor.FLOAT32, shape);
        for (float value : values) tensor.addFloatData(value);
        return tensor;
    }

    static TensorProto.Builder tensor(String name, OnnxTensor format, Shape shape) {
        var tensor = TensorProto.newBuilder().setName(name).setDataType(format.number);
        for (long dim : shape.toLongArray()) tensor.addDims(dim);
        return tensor;
    }
}
