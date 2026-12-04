package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayOutputStream;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SecureDirectoryStream;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class OnnxNarrowTensorTest {
    @Test void decodesRawAndTypedValuesIntoExactLogicalDescriptors() {
        check(OnnxTensor.INT2, new int[]{-2, -1, 0, 1, -1}, new int[]{0x4e, 3}, "4e03");
        check(OnnxTensor.UINT2, new int[]{0, 3, 2, 1, 2}, new int[]{0x6c, 2}, "6c02");
        check(OnnxTensor.INT4, new int[]{-8, -1, 7}, new int[]{0xf8, 7}, "f807");
        check(OnnxTensor.UINT4, new int[]{0, 15, 9}, new int[]{0xf0, 9}, "f009");
        check(OnnxTensor.INT8, new int[]{-128, -1, 127}, new int[]{-128, -1, 127}, "80ff7f");
        check(OnnxTensor.UINT8, new int[]{0, 255, 128}, new int[]{0, 255, 128}, "00ff80");
        check(OnnxTensor.INT16, new int[]{-32768, -1, 32767}, new int[]{-32768, -1, 32767}, "0080ffffff7f");
        check(OnnxTensor.UINT16, new int[]{0, 65535, 32768}, new int[]{0, 65535, 32768}, "0000ffff0080");
    }

    @Test void rejectsWrongPayloadCountsAndNoncanonicalHostLanes() {
        var format = OnnxTensor.INT2;
        var tensor = tensor(format, 1);
        assertThrows(IllegalArgumentException.class,
                () -> format.initializer(tensor.clone().addInt32Data(256).build(), Integer.BYTES));
        assertThrows(IllegalArgumentException.class,
                () -> format.initializer(tensor.clone().setRawData(ByteString.copyFrom(new byte[4])).build(), Integer.BYTES));
        assertThrows(IllegalArgumentException.class, () -> format.encode(MemorySegment.ofArray(new int[]{2})));
        assertThrows(IllegalArgumentException.class, () -> OnnxTensor.UINT8.initializer(
                tensor(OnnxTensor.UINT8, 1).addInt32Data(-1).build(), Integer.BYTES));
    }

    @Test void streamsAnOffsetPackedSliceAcrossMultipleHostChunks(@TempDir Path directory) throws Exception {
        try (var stream = Files.newDirectoryStream(directory)) {
            assumeTrue(stream instanceof SecureDirectoryStream<?>);
        }
        int groups = 16_385;
        var lanes = new int[(groups - 1) * 4 + 1];
        for (int i = 0; i < lanes.length; i++) lanes[i] = i % 4 - 2;
        var host = MemorySegment.ofArray(lanes);
        byte[] expected = host.toArray(ValueLayout.JAVA_BYTE);
        var format = OnnxTensor.INT2;
        var sidecar = new byte[groups + 3];
        Arrays.fill(sidecar, 2, sidecar.length - 2, (byte) 0x4e);
        sidecar[sidecar.length - 2] = 2;
        Files.write(directory.resolve("weights.bin"), sidecar);
        var initializer = tensor(format, lanes.length).setDataLocation(TensorProto.DataLocation.EXTERNAL)
                .addExternalData(entry("location", "weights.bin")).addExternalData(entry("offset", "2"))
                .addExternalData(entry("length", Integer.toString(groups))).build();
        assertEquals(groups, format.wireBytes(host.byteSize()));
        assertArrayEquals(Arrays.copyOfRange(sidecar, 2, sidecar.length - 1), format.encode(host));
        try (var resolver = new OnnxExternalData(directory.toRealPath())) {
            var literal = format.literal(initializer, expected.length, resolver);
            var output = new ByteArrayOutputStream();
            literal.write(output);
            assertArrayEquals(expected, output.toByteArray());
            assertArrayEquals(expected, literal.data(expected.length));
        }
    }

    @Test void exportedSidecarUsesPackedLengthsAndAdjacentOffsets(@TempDir Path directory) throws Exception {
        try (var stream = Files.newDirectoryStream(directory)) {
            assumeTrue(stream instanceof SecureDirectoryStream<?>);
        }
        var formatA = OnnxTensor.INT2;
        var formatB = OnnxTensor.UINT16;
        var rawA = HexFormat.of().parseHex("4e02");
        var rawB = HexFormat.of().parseHex("00ffff7f0080");
        var graph = GraphProto.newBuilder().setName("packed_weights");
        for (var weight : List.of(tensor(formatA, 5).setName("a").setRawData(ByteString.copyFrom(rawA)).build(),
                tensor(formatB, 3).setName("b").setRawData(ByteString.copyFrom(rawB)).build())) {
            graph.addInitializer(weight).addOutput(OnnxExport.valueInfo(weight.getName(),
                    OnnxTensor.of(weight.getDataType()).descriptor(Shape.of(weight.getDims(0)))));
        }
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(13).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(25)).build().toByteArray());
        var external = directory.resolve("external.onnx");
        Onnx.write(external, Onnx.read(source), Onnx.WeightStorage.EXTERNAL);
        var weights = ModelProto.parseFrom(Files.readAllBytes(external)).getGraph().getInitializerList();
        assertEquals(2, weights.size());
        int offset = 0;
        for (var weight : weights) {
            var fields = weight.getExternalDataList().stream()
                    .collect(Collectors.toMap(StringStringEntryProto::getKey, StringStringEntryProto::getValue));
            var expected = weight.getDataType() == formatA.number ? rawA : rawB;
            assertEquals(Integer.toString(offset), fields.get("offset"));
            assertEquals(Integer.toString(expected.length), fields.get("length"));
            var sidecar = Files.readAllBytes(directory.resolve(fields.get("location")));
            assertEquals(rawA.length + rawB.length, sidecar.length);
            assertArrayEquals(expected, Arrays.copyOfRange(sidecar, offset, offset + expected.length));
            offset += expected.length;
        }
        var embedded = directory.resolve("embedded.onnx");
        Onnx.write(embedded, Onnx.read(external), Onnx.WeightStorage.EMBEDDED);
        for (var weight : ModelProto.parseFrom(Files.readAllBytes(embedded)).getGraph().getInitializerList())
            assertArrayEquals(weight.getDataType() == formatA.number ? rawA : rawB, weight.getRawData().toByteArray());
    }

    private static void check(OnnxTensor format, int[] values, int[] typed, String wireHex) {
        var descriptor = format.descriptor(Shape.of(values.length));
        assertEquals(DataType.INT32, descriptor.dataType());
        assertEquals(format.name(), descriptor.narrowInteger().orElseThrow().name());
        assertEquals(format, OnnxTensor.of(descriptor));
        assertEquals(OnnxTensor.INT32, OnnxTensor.of(descriptor.dataType()));
        var host = MemorySegment.ofArray(values);
        var wire = HexFormat.of().parseHex(wireHex);
        var initializer = tensor(format, values.length);
        var raw = initializer.clone().setRawData(ByteString.copyFrom(wire)).build();
        for (int value : typed) initializer.addInt32Data(value);
        var expected = host.toArray(ValueLayout.JAVA_BYTE);
        int length = Onnx.tensorBytes(descriptor);
        assertEquals(expected.length, length);
        assertEquals(wire.length, format.wireBytes(length));
        assertArrayEquals(expected, format.initializer(raw, length));
        assertArrayEquals(expected, format.initializer(initializer.build(), length));
        assertArrayEquals(wire, format.encode(host));
    }

    private static TensorProto.Builder tensor(OnnxTensor format, int elements) {
        return TensorProto.newBuilder().setName("weight").setDataType(format.number).addDims(elements);
    }

    private static StringStringEntryProto entry(String key, String value) {
        return StringStringEntryProto.newBuilder().setKey(key).setValue(value).build();
    }
}
