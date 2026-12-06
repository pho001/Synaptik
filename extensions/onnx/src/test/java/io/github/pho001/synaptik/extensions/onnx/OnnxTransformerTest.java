package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxTransformerTest {
    @TempDir Path directory;

    @Test void partialRotaryRotatesEachPackedHeadAndKeepsItsTail() throws Exception {
        var node = op("RotaryEmbedding", List.of("x", "cos", "sin", "position_ids"), "y")
                .addAttribute(integer("num_heads", 2)).addAttribute(integer("interleaved", 1))
                .addAttribute(integer("rotary_embedding_dim", 4));
        var source = model(23, node, List.of(port("x", 1, 2, 12), port("cos", 2, 3), port("sin", 2, 3),
                        port("position_ids", OnnxTensor.INT64, 1, 2)), List.of(port("y", 1, 2, 12)));
        assertRoundTrip(source, "Gather", List.of(
                HostValue.floats(Shape.of(1, 2, 12), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32),
                HostValue.floats(Shape.of(2, 3), 1, 1, 97, 0, 0, 98),
                HostValue.floats(Shape.of(2, 3), 0, 0, 96, 1, 1, 95),
                HostValue.longs(Shape.of(1, 2), -1, 0)), List.of(
                HostValue.floats(Shape.of(1, 2, 12), -2, 1, -4, 3, 5, 6, -8, 7, -10, 9, 11, 12,
                        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)));
    }

    @Test void rotaryAcceptsAnOmittedPositionInputAndIgnoresPackedHeadCountOnRankFour() throws Exception {
        var node = op("RotaryEmbedding", List.of("x", "cos", "sin", ""), "y").addAttribute(integer("num_heads", 9));
        var source = model(23, node, List.of(port("x", 1, 1, 2, 4), port("cos", 1, 2, 2), port("sin", 1, 2, 2)),
                List.of(port("y", 1, 1, 2, 4)));
        assertRoundTrip(source, "Concat", List.of(
                HostValue.floats(Shape.of(1, 1, 2, 4), 1, 2, 3, 4, 5, 6, 7, 8),
                HostValue.floats(Shape.of(1, 2, 2), 0, 0, 1, 0),
                HostValue.floats(Shape.of(1, 2, 2), 1, 1, 0, 1)),
                List.of(HostValue.floats(Shape.of(1, 1, 2, 4), -3, -4, 1, 2, 5, -8, 7, 6)));
    }

    @Test void swiGluScalesOnlyTheSigmoidArgument() throws Exception {
        var node = op("SwiGLU", List.of("gate", "value"), "y").addAttribute(floating("alpha", .5f));
        var source = model(28, node, List.of(port("gate", 2), port("value", 2)), List.of(port("y", 2)));
        assertRoundTrip(source, "Sigmoid", List.of(HostValue.floats(Shape.of(2), 2, -2),
                        HostValue.floats(Shape.of(2), 3, 4)),
                List.of(HostValue.floats(Shape.of(2), (float) (6 / (1 + Math.exp(-1))), (float) (-8 / (1 + Math.exp(1))))));
    }

    @Test void defaultSwiGluKeepsTheSmallNegativeGateInFloat16() throws Exception {
        var node = op("SwiGLU", List.of("gate", "value"), "y");
        var source = model(28, node,
                List.of(port("gate", OnnxTensor.FLOAT16, 1), port("value", OnnxTensor.FLOAT16, 1)),
                List.of(port("y", OnnxTensor.FLOAT16, 1)));
        // The F16 sigmoid at -12 is subnormal, but the result of the SiLU is normal.
        float activated = Float.float16ToFloat(Float.floatToFloat16((float) (-12 / (1 + Math.exp(12)))));
        assertRoundTrip(source, "Swish", List.of(half(-12), half(1024)), List.of(half(activated * 1024)));
    }

    private static HostValue half(float value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.FLOAT16, Shape.of(1)),
                MemorySegment.ofArray(new short[]{Float.floatToFloat16(value)}));
    }

    @Test void linearAttentionScansGatedDeltaWithGroupedQueryAndSharedBeta() throws Exception {
        var node = op("LinearAttention", List.of("q", "k", "v", "past", "decay", "beta"), "y", "next")
                .addAttribute(integer("q_num_heads", 4)).addAttribute(integer("kv_num_heads", 2))
                .addAttribute(integer("chunk_size", 1)).addAttribute(floating("scale", 2));
        var source = model(27, node, List.of(port("q", 1, 2, 8), port("k", 1, 2, 4), port("v", 1, 2, 2),
                        port("past", 1, 2, 2, 1), port("decay", 1, 2, 4), port("beta", 1, 2, 1)),
                List.of(port("y", 1, 2, 4), port("next", 1, 2, 2, 1)));
        float half = (float) Math.log(.5);
        assertRoundTrip(source, "Scan", List.of(
                HostValue.floats(Shape.of(1, 2, 8), 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1),
                HostValue.floats(Shape.of(1, 2, 4), 1, 0, 0, 1, 0, 1, 1, 0),
                HostValue.floats(Shape.of(1, 2, 2), 8, 10, 12, 14),
                HostValue.floats(Shape.of(1, 2, 2, 1), 2, 4, 6, 8),
                HostValue.floats(Shape.of(1, 2, 4), half, 0, half, 0, 0, half, 0, half),
                HostValue.floats(Shape.of(1, 2, 1), .5f, .25f)), List.of(
                HostValue.floats(Shape.of(1, 2, 4), 9, 8, 6, 18, 9, 9, 11.5f, 9),
                HostValue.floats(Shape.of(1, 2, 2, 1), 4.5f, 4.5f, 5.75f, 4.5f)));
    }

    @Test void linearAttentionEmptySequenceReturnsTheIncomingState() throws Exception {
        var node = op("LinearAttention", List.of("q", "k", "v", "past"), "y", "next")
                .addAttribute(integer("q_num_heads", 2)).addAttribute(integer("kv_num_heads", 1))
                .addAttribute(AttributeProto.newBuilder().setName("update_rule").setType(AttributeType.STRING)
                        .setS(com.google.protobuf.ByteString.copyFromUtf8("linear")));
        var source = model(27, node, List.of(port("q", 1, 0, 4), port("k", 1, 0, 2), port("v", 1, 0, 1),
                        port("past", 1, 1, 2, 1)), List.of(port("y", 1, 0, 2), port("next", 1, 1, 2, 1)));
        var past = HostValue.floats(Shape.of(1, 1, 2, 1), 2, -3);
        assertRoundTrip(source, "ConstantOfShape", List.of(HostValue.floats(Shape.of(1, 0, 4)), HostValue.floats(Shape.of(1, 0, 2)),
                HostValue.floats(Shape.of(1, 0, 1)), past), List.of(HostValue.floats(Shape.of(1, 0, 2)), past));
    }

    @Test void rejectsPreSchemaVersionsAndInvalidDescriptors() throws Exception {
        var swiGlu = op("SwiGLU", List.of("gate", "value"), "y");
        reject(model(27, swiGlu, List.of(port("gate", 2), port("value", 2)), List.of(port("y", 2))), "requires opset 28");
        reject(model(28, swiGlu, List.of(port("gate", 2), port("value", 1)), List.of(port("y", 2))), "no broadcasting");
        var rotary = op("RotaryEmbedding", List.of("x", "cos", "sin", "positions"), "y");
        reject(model(23, rotary, List.of(port("x", 1, 1, 4), port("cos", 2, 2), port("sin", 2, 2),
                port("positions", OnnxTensor.INT64, 1, 1)), List.of(port("y", 1, 1, 4))), "requires positive num_heads");
        var linear = op("LinearAttention", List.of("q", "k", "v"), "y", "next", "states");
        reject(model(27, linear, List.of(port("q", 1, 1, 2), port("k", 1, 1, 2), port("v", 1, 1, 2)),
                List.of(port("y", 1, 1, 2), port("next", 1, 1, 2, 2), port("states", 1, 1, 1, 2, 2))), "requires 2 named outputs");
    }

    private void reject(Path source, String message) {
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(source)).getMessage().contains(message));
    }

    private void assertRoundTrip(Path source, String standardOp, List<HostValue> inputs, List<HostValue> expected) throws Exception {
        var nativeFile = directory.resolve("native.synmodel");
        Artifacts.save(nativeFile, Onnx.read(source));
        var restored = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(proto.getGraph().getNodeList().stream().anyMatch(node -> node.getOpType().equals(standardOp)));
        var imported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(restored, imported)) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        var results = session.run(inputs);
                        assertEquals(expected.size(), results.size());
                        for (int i = 0; i < results.size(); i++) {
                            assertEquals(expected.get(i).descriptor(), results.get(i).descriptor());
                            if (expected.get(i).descriptor().dataType() == DataType.FLOAT16) {
                                assertArrayEquals(expected.get(i).toByteArray(), results.get(i).toByteArray(), provider);
                            } else {
                                assertArrayEquals(expected.get(i).toFloatArray(), results.get(i).toFloatArray(), 1e-5f, provider);
                            }
                        }
                    }
                }
            }
        }
    }

    private Path model(int opset, NodeProto.Builder node, List<ValueInfoProto> inputs, List<ValueInfoProto> outputs) throws IOException {
        var graph = GraphProto.newBuilder().setName("transformer").addAllInput(inputs).addAllOutput(outputs).addNode(node);
        var model = ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build();
        return Files.write(directory.resolve("source.onnx"), model.toByteArray());
    }

    private static NodeProto.Builder op(String name, List<String> inputs, String... outputs) {
        return NodeProto.newBuilder().setOpType(name).addAllInput(inputs).addAllOutput(List.of(outputs));
    }

    private static ValueInfoProto port(String name, long... shape) {
        return port(name, OnnxTensor.FLOAT32, shape);
    }

    private static ValueInfoProto port(String name, OnnxTensor type, long... shape) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var tensor = value.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number);
        var descriptor = tensor.getShapeBuilder();
        for (long size : shape) descriptor.addDimBuilder().setDimValue(size);
        return value.build();
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder floating(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }
}
