package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxMaxPoolIndicesTest {
    @TempDir Path directory;

    @Test void ceilModeExcludesPadsEvenWhenRealValuesAreNegativeInfinity() throws Exception {
        var pool = pool().addAttribute(integers("kernel_shape", 2, 1))
                .addAttribute(integers("dilations", 2, 1)).addAttribute(integers("strides", 3, 1))
                .addAttribute(integers("pads", 1, 0, 1, 0)).addAttribute(integer("ceil_mode", 1))
                .addAttribute(integer("storage_order", 1));
        var output = Shape.of(1, 2, 2, 2);
        var allPadding = Shape.of(1, 2, 1, 2);
        float low = Float.NEGATIVE_INFINITY;
        check(pool, port("x", OnnxTensor.FLOAT32, 1, 2, -1, 2), List.of(
                new Variant(HostValue.floats(Shape.of(1, 2, 5, 2),
                        low, low, low, low, low, low, low, low, low, low,
                        1, 2, 3, 4, 3, 4, 6, 7, 3, 4),
                        HostValue.floats(output, low, low, low, low, 3, 4, 3, 4),
                        HostValue.longs(output, 1, 6, 2, 7, 11, 16, 12, 17)),
                new Variant(HostValue.floats(Shape.of(1, 2, 0, 2)),
                        HostValue.floats(allPadding, low, low, low, low),
                        HostValue.longs(allPadding, -1, -1, -1, -1))));
    }

    @Test void symbolicSameLowerUsesRuntimePaddingAndBatchOffsets() throws Exception {
        var pool = pool().addAttribute(integers("kernel_shape", 3)).addAttribute(integers("strides", 2))
                .addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeProto.AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("SAME_LOWER")));
        var output = Shape.of(2, 1, 2);
        var empty = Shape.of(2, 1, 0);
        check(pool, port("x", OnnxTensor.FLOAT32, 2, 1, -1), List.of(
                new Variant(HostValue.floats(Shape.of(2, 1, 3), -1, -2, -3, 4, 4, 0),
                        HostValue.floats(output, -1, -2, 4, 4), HostValue.longs(output, 0, 1, 3, 4)),
                new Variant(HostValue.floats(Shape.of(2, 1, 4), -1, -2, -3, -4, 4, 4, 0, 0),
                        HostValue.floats(output, -1, -2, 4, 4), HostValue.longs(output, 0, 1, 4, 5)),
                new Variant(HostValue.floats(empty), HostValue.floats(empty), HostValue.longs(empty))));
    }

    @Test void signedByteMinimumDoesNotWinOverARealEqualSample() throws Exception {
        var pool = pool().addAttribute(integers("kernel_shape", 2)).addAttribute(integers("pads", 2, 0));
        var shape = Shape.of(1, 1, 3);
        check(pool, port("x", OnnxTensor.INT8, 1, 1, 2), List.of(new Variant(
                signedBytes(Shape.of(1, 1, 2), -128, -128), signedBytes(shape, -128, -128, -128),
                HostValue.longs(shape, -1, 0, 0))));
    }

    private static HostValue signedBytes(Shape shape, int... lanes) {
        var bytes = ByteBuffer.allocate(lanes.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int lane : lanes) bytes.putInt(lane);
        return HostValue.copyOf(new TensorDescriptor(NarrowInteger.INT8, shape), bytes.array());
    }

    private record Variant(HostValue input, HostValue values, HostValue indices) {}

    private void check(NodeProto.Builder pool, ValueInfoProto.Builder input, List<Variant> variants) throws Exception {
        int rank = input.getType().getTensorType().getShape().getDimCount();
        var type = OnnxTensor.of(input.getType().getTensorType().getElemType());
        var graph = GraphProto.newBuilder().setName("max_pool_indices").addInput(input).addNode(pool)
                .addOutput(output("values", type, rank)).addOutput(output("indices", OnnxTensor.INT64, rank));
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var model = Onnx.read(source);
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, model);
        var reimported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(model, reimported)) {
                    try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                        for (var sample : variants) {
                            var result = session.run(List.of(sample.input()));
                            var values = result.getFirst();
                            var indices = result.getLast();
                            assertEquals(sample.values().descriptor(), values.descriptor(), provider);
                            assertEquals(sample.indices().descriptor(), indices.descriptor(), provider);
                            if (type == OnnxTensor.FLOAT32)
                                assertArrayEquals(sample.values().toFloatArray(), values.toFloatArray(), 0.0f, provider);
                            else assertArrayEquals(sample.values().toByteArray(), values.toByteArray(), provider);
                            assertArrayEquals(sample.indices().toByteArray(), indices.toByteArray(), provider);
                        }
                    }
                }
            }
        }
    }

    private static NodeProto.Builder pool() {
        return NodeProto.newBuilder().setOpType("MaxPool").addInput("x").addOutput("values").addOutput("indices");
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder integers(String name, long... values) {
        var result = AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INTS);
        for (long value : values) result.addInts(value);
        return result;
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long extent : dimensions) {
            var dimension = shape.addDimBuilder();
            if (extent >= 0) dimension.setDimValue(extent);
            else dimension.setDimParam("S");
        }
        return port;
    }

    private static ValueInfoProto.Builder output(String name, OnnxTensor type, int rank) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (int axis = 0; axis < rank; axis++) shape.addDimBuilder();
        return port;
    }
}
