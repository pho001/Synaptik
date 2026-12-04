package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto.DataType;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxImageDecoderTest {
    @TempDir Path directory;

    @Test void imageDimensionsFeedTheNextKernelAndInvalidStreamsProduceEmptyImages() throws Exception {
        int uint8 = DataType.UINT8.getNumber(), int64 = DataType.INT64.getNumber();
        var decoded = OnnxValueTypes.port("picture", OnnxValueTypes.readTensor(uint8, Shape.ofDimensions(
                OnnxValueTypes.unknown(), OnnxValueTypes.unknown(), new StaticDimension(3))));
        var graph = GraphProto.newBuilder().setName("stream_decoder")
                .addInput(OnnxValueTypes.port("bytes", OnnxValueTypes.readTensor(uint8, Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addOutput(decoded).addOutput(OnnxValueTypes.port("pixels", OnnxValueTypes.readTensor(int64, Shape.scalar())))
                .addNode(NodeProto.newBuilder().setOpType("ImageDecoder").addInput("bytes").addOutput("picture")
                        .addAttribute(AttributeProto.newBuilder().setName("pixel_format").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("BGR"))))
                .addNode(NodeProto.newBuilder().setOpType("Size").addInput("picture").addOutput("pixels"));
        var source = directory.resolve("decoder.onnx");
        Files.write(source, ModelProto.newBuilder().setGraph(graph).setIrVersion(10)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20)).build().toByteArray());
        var nativeModel = directory.resolve("decoder.synmodel");
        Artifacts.save(nativeModel, Onnx.read(source));
        var restored = Artifacts.loadCurrent(nativeModel);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        for (var artifact : List.of(restored, Onnx.read(exported))) {
            for (var provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var rgb = new int[]{255, 0, 17, 30, 70, 255};
                    for (int height : new int[]{1, 2}) {
                        int width = 2 / height;
                        var result = session.run(List.of(ppm(width, height, rgb)));
                        assertEquals(Shape.of(height, width, 3), result.getFirst().descriptor().shape(), provider);
                        assertArrayEquals(new int[]{17, 0, 255, 255, 70, 30}, result.getFirst().data().toArray(ValueLayout.JAVA_INT_UNALIGNED), provider);
                        assertArrayEquals(new long[]{6}, result.getLast().toLongArray(), provider);
                    }
                    for (var invalid : List.of(bytes(new byte[]{(byte) 255, 0}), ppm(2, 1, new int[]{0, 0, 0}))) {
                        var result = session.run(List.of(invalid));
                        assertEquals(Shape.of(0, 0, 3), result.getFirst().descriptor().shape(), provider);
                        assertArrayEquals(new long[]{0}, result.getLast().toLongArray(), provider);
                    }
                }
            }
        }
    }

    static HostValue ppm(int width, int height, int[] rgb) {
        var header = ("P6\n" + width + " " + height + "\n255\n").getBytes(StandardCharsets.US_ASCII);
        var stream = new byte[header.length + rgb.length];
        System.arraycopy(header, 0, stream, 0, header.length);
        for (int i = 0; i < rgb.length; i++) stream[header.length + i] = (byte) rgb[i];
        return bytes(stream);
    }

    static HostValue bytes(byte[] encoded) {
        var lanes = ByteBuffer.allocate(encoded.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (byte lane : encoded) lanes.putInt(Byte.toUnsignedInt(lane));
        return HostValue.copyOf(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(encoded.length)), lanes.array());
    }
}
