package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.run;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxAttentionTest {
    @Test void localAttentionWithExternalCacheKeepsHeadMaskBroadcastAndZeroesEmptyRows(@TempDir Path directory) throws Exception {
        var node = node("Attention", "y", "q", "k", "v", "mask", "", "", "nonpad")
                .addOutput("").addOutput("").addOutput("probabilities")
                .addAttribute(integer("is_causal", 1)).addAttribute(integer("left_window_size", 0))
                .addAttribute(integer("right_window_size", 1)).addAttribute(integer("qk_matmul_output_mode", 3))
                .addAttribute(integer("softmax_precision", OnnxTensor.FLOAT64.number));
        var graph = GraphProto.newBuilder().setName("local_attention")
                .addInput(port("q", OnnxTensor.FLOAT32, 2, 2, 2, 1))
                .addInput(port("k", OnnxTensor.FLOAT32, 2, 1, 3, 1))
                .addInput(port("v", OnnxTensor.FLOAT32, 2, 1, 3, 1))
                .addInput(port("mask", OnnxTensor.BOOL, 2, 2, 2))
                .addInput(port("nonpad", OnnxTensor.INT64, 2))
                .addOutput(port("y", OnnxTensor.FLOAT32, 2, 2, 2, 1))
                .addOutput(port("probabilities", OnnxTensor.FLOAT32, 2, 2, 2, 3)).addNode(node);
        float inf = Float.POSITIVE_INFINITY;
        var mask = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of(2, 2, 2)),
                new byte[]{1, 1, 1, 1, 1, 1, 0, 1});
        run(directory, graph, 10, 28, List.of(
                HostValue.floats(Shape.of(2, 2, 2, 1), inf, 0, inf, 0, 0, 0, 0, 0),
                HostValue.floats(Shape.of(2, 1, 3, 1), 1, 1, 1, 1, 1, 1),
                HostValue.floats(Shape.of(2, 1, 3, 1), 11, 13, 99, 21, 23, 99),
                mask, HostValue.longs(Shape.of(2), 1, 2)), results -> {
            assertEquals(2, results.size());
            assertArrayEquals(new float[]{0, 11, 0, 0, 21, 23, 21, 23}, results.getFirst().toFloatArray());
            assertEquals(DataType.FLOAT32, results.getLast().descriptor().dataType());
            assertArrayEquals(new float[]{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                    1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0}, results.getLast().toFloatArray());
        });
    }

    @Test void packedGroupsKeepUnrepeatedCacheAndRawScoresBeforeSoftcap(@TempDir Path directory) throws Exception {
        var node = node("Attention", "y", "q", "k", "v", "", "past_k", "past_v")
                .addOutput("present_k").addOutput("present_v").addOutput("raw")
                .addAttribute(integer("q_num_heads", 4)).addAttribute(integer("kv_num_heads", 2))
                .addAttribute(integer("is_causal", 1)).addAttribute(floating("scale", 1))
                .addAttribute(floating("softcap", 1));
        var graph = GraphProto.newBuilder().setName("packed_attention")
                .addInput(port("q", OnnxTensor.FLOAT32, 1, 1, 4))
                .addInput(port("k", OnnxTensor.FLOAT32, 1, 1, 2))
                .addInput(port("v", OnnxTensor.FLOAT32, 1, 1, 4))
                .addInput(port("past_k", OnnxTensor.FLOAT32, 1, 2, 1, 1))
                .addInput(port("past_v", OnnxTensor.FLOAT32, 1, 2, 1, 2))
                .addOutput(port("y", OnnxTensor.FLOAT32, 1, 1, 8))
                .addOutput(port("present_k", OnnxTensor.FLOAT32, 1, 2, 2, 1))
                .addOutput(port("present_v", OnnxTensor.FLOAT32, 1, 2, 2, 2))
                .addOutput(port("raw", OnnxTensor.FLOAT32, 1, 4, 1, 2)).addNode(node);
        run(directory, graph, 10, 23, List.of(
                HostValue.floats(Shape.of(1, 1, 4), 2, 3, 5, 7),
                HostValue.floats(Shape.of(1, 1, 2), 2, 4),
                HostValue.floats(Shape.of(1, 1, 4), 30, 31, 50, 51),
                HostValue.floats(Shape.of(1, 2, 1, 1), 1, 3),
                HostValue.floats(Shape.of(1, 2, 1, 2), 10, 11, 20, 21)), results -> {
            assertEquals(Shape.of(1, 1, 8), results.getFirst().descriptor().shape());
            assertArrayEquals(new float[]{1, 2, 3, 4}, results.get(1).toFloatArray());
            assertArrayEquals(new float[]{10, 11, 30, 31, 20, 21, 50, 51}, results.get(2).toFloatArray());
            var raw = new float[]{2, 4, 3, 6, 15, 20, 21, 28};
            assertArrayEquals(raw, results.getLast().toFloatArray());
            var expected = new float[8];
            for (int i = 0; i < raw.length; i += 2) {
                double currentWeight = 1 / (1 + Math.exp(Math.tanh(raw[i]) - Math.tanh(raw[i + 1])));
                expected[i] = (float) (i < 4 ? 10 + 20 * currentWeight : 20 + 30 * currentWeight);
                expected[i + 1] = expected[i] + 1;
            }
            assertArrayEquals(expected, results.getFirst().toFloatArray(), 0.00001f);
        });
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... extents) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (long extent : extents) shape.addDimBuilder().setDimValue(extent);
        return value;
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder floating(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }
}
