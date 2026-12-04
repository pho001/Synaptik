package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.run;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxTypedLinearTest {
    @Test void integerEinsumWrapsAndUnsignedPReluPreservesHighBits(@TempDir Path directory) throws Exception {
        var graph = GraphProto.newBuilder().setName("typed_linear");
        var inputs = new ArrayList<HostValue>();
        var expected = new ArrayList<HostValue>();
        var formats = List.of(OnnxTensor.INT8, OnnxTensor.UINT8, OnnxTensor.INT16, OnnxTensor.UINT16,
                OnnxTensor.UINT32, OnnxTensor.UINT64);
        for (var format : formats) {
            var left = "left_" + format;
            var right = "right_" + format;
            var output = "contracted_" + format;
            var data = host(format, Shape.of(1, 2), -1, 2);
            var weights = host(format, Shape.of(2, 1), 2, 3);
            inputs.add(data);
            inputs.add(weights);
            graph.addInput(valueInfo(left, data.descriptor())).addInput(valueInfo(right, weights.descriptor()));
            graph.addNode(node("Einsum", output, left, right).addAttribute(AttributeProto.newBuilder()
                    .setName("equation").setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("ik,kj->ij"))));
            expected.add(host(format, Shape.of(1, 1), 4));
            graph.addOutput(valueInfo(output, expected.getLast().descriptor()));
            if (format == OnnxTensor.UINT32 || format == OnnxTensor.UINT64) {
                var slope = "slope_" + format;
                var positive = "positive_" + format;
                var slopes = host(format, Shape.of(2), 3, -1);
                inputs.add(slopes);
                graph.addInput(valueInfo(slope, slopes.descriptor()));
                graph.addNode(node("PRelu", positive, left, slope)).addOutput(valueInfo(positive, data.descriptor()));
                expected.add(data);
            }
        }
        run(directory, graph, 8, 16, inputs, results -> {
            assertEquals(expected.size(), results.size());
            for (int i = 0; i < expected.size(); i++) {
                assertEquals(expected.get(i).descriptor(), results.get(i).descriptor());
                assertArrayEquals(expected.get(i).toByteArray(), results.get(i).toByteArray());
            }
        });
    }

    private static HostValue host(OnnxTensor format, Shape shape, long... lanes) {
        var bytes = ByteBuffer.allocate(format.width * lanes.length).order(ByteOrder.nativeOrder());
        for (long lane : lanes) {
            lane = switch (format) {
                case UINT8 -> lane & 0xffL;
                case UINT16 -> lane & 0xffffL;
                case UINT32 -> lane & 0xffff_ffffL;
                default -> lane;
            };
            switch (format.width) {
                case 1 -> bytes.put((byte) lane);
                case 2 -> bytes.putShort((short) lane);
                case 4 -> bytes.putInt((int) lane);
                case 8 -> bytes.putLong(lane);
                default -> throw new AssertionError(format);
            }
        }
        return HostValue.copyOf(format.descriptor(shape), bytes.array());
    }
}
