package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SecureDirectoryStream;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class OnnxEncodedTensorTest {
    private static final HexFormat HEX = HexFormat.of();

    @Test void unsignedRawAndTypedPayloadsPreserveHighBitsOnLongCarriers() {
        checkUnsigned(OnnxTensor.UINT32, new long[]{0, 0x8000_0000L, 0xffff_ffffL}, "0000000000000080ffffffff");
        checkUnsigned(OnnxTensor.UINT64, new long[]{0, Long.MIN_VALUE, -1},
                "00000000000000000000000000000080ffffffffffffffff");
        assertTrue(OnnxTensor.UINT32.needsTranscoding());
        assertFalse(OnnxTensor.UINT64.needsTranscoding());
        assertSame(OnnxTensor.INT64, OnnxTensor.of(DataType.INT64));
    }

    @Test void lowFloatPayloadsPreserveSignedZeroNaNsAndEveryWirePacking() {
        checkFloat(OnnxTensor.FLOAT8E4M3FN, new int[]{0, 0x80, 0x7e, 0x7f, 0xff}, "00807e7fff");
        checkFloat(OnnxTensor.FLOAT8E4M3FNUZ, new int[]{0, 0x80, 0x7f, 0xff}, "00807fff");
        checkFloat(OnnxTensor.FLOAT8E5M2, new int[]{0x80, 0x7c, 0xfc, 0x7d, 0xff}, "807cfc7dff");
        checkFloat(OnnxTensor.FLOAT8E5M2FNUZ, new int[]{0, 0x80, 0x7f, 0xff}, "00807fff");
        checkFloat(OnnxTensor.FLOAT8E8M0, new int[]{0, 0x7f, 0xfe, 0xff}, "007ffeff");
        checkFloat(OnnxTensor.FLOAT4E2M1, new int[]{0, 8, 7, 15, 1}, "80f701", 0x80, 0xf7, 1);
        for (var format : List.of(OnnxTensor.FLOAT6E2M3, OnnxTensor.FLOAT6E3M2)) {
            checkFloat(format, new int[]{63}, "3f");
            checkFloat(format, new int[]{63, 63}, "ff0f");
            checkFloat(format, new int[]{1, 34, 53, 63, 42, 17, 6}, "8158ff6a6400");
        }
        assertSame(OnnxTensor.INT32, OnnxTensor.of(DataType.INT32));
    }

    @Test void unusedRawBitsAreNotLanesAndAreZeroWhenWritten() {
        var fp4 = OnnxTensor.FLOAT4E2M1;
        var fp6 = OnnxTensor.FLOAT6E2M3;
        assertArrayEquals(MemorySegment.ofArray(new int[]{7}).toArray(ValueLayout.JAVA_BYTE),
                fp4.initializer(raw(fp4, 1, HEX.parseHex("e7")), Integer.BYTES));
        assertArrayEquals(MemorySegment.ofArray(new int[]{63, 63}).toArray(ValueLayout.JAVA_BYTE),
                fp6.initializer(raw(fp6, 2, HEX.parseHex("ffff")), 2 * Integer.BYTES));
        assertArrayEquals(HEX.parseHex("07"), fp4.encode(MemorySegment.ofArray(new int[]{7})));
        assertArrayEquals(HEX.parseHex("ff0f"), fp6.encode(MemorySegment.ofArray(new int[]{63, 63})));
    }

    @Test void rejectsInvalidCodesWireLengthsAndTypedFields() {
        var u32 = OnnxTensor.UINT32;
        for (long value : new long[]{-1, 1L << 32}) {
            assertThrows(IllegalArgumentException.class, () -> u32.encode(MemorySegment.ofArray(new long[]{value})));
            assertThrows(IllegalArgumentException.class,
                    () -> u32.initializer(tensor(u32, 1).addUint64Data(value).build(), Long.BYTES));
        }
        var u64 = OnnxTensor.UINT64;
        assertThrows(IllegalArgumentException.class,
                () -> u64.initializer(tensor(u64, 1).addInt64Data(-1).build(), Long.BYTES));
        assertThrows(IllegalArgumentException.class, () -> u64.initializer(tensor(u64, 1)
                .setRawData(ByteString.copyFrom(new byte[Long.BYTES])).addUint64Data(0).build(), Long.BYTES));
        var fp6 = OnnxTensor.FLOAT6E2M3;
        assertThrows(IllegalArgumentException.class, () -> fp6.encode(MemorySegment.ofArray(new int[]{64})));
        assertThrows(IllegalArgumentException.class,
                () -> fp6.initializer(tensor(fp6, 1).addInt32Data(64).build(), Integer.BYTES));
        assertThrows(IllegalArgumentException.class,
                () -> fp6.initializer(raw(fp6, 1, new byte[3]), Integer.BYTES));
        var fp4 = OnnxTensor.FLOAT4E2M1;
        assertThrows(IllegalArgumentException.class, () -> fp4.initializer(tensor(fp4, 2)
                .addInt32Data(1).addInt32Data(2).build(), 2 * Integer.BYTES));
        var fp8 = OnnxTensor.FLOAT8E5M2;
        assertThrows(IllegalArgumentException.class,
                () -> fp8.initializer(tensor(fp8, 1).addInt32Data(-1).build(), Integer.BYTES));
    }

    @Test void sidecarPreservesFp6AcrossWireChunksAndAdjacentUnsignedOffset(@TempDir Path directory) throws Exception {
        try (var stream = Files.newDirectoryStream(directory)) {
            assumeTrue(stream instanceof SecureDirectoryStream<?>);
        }
        int groups = 22_000, lanes = groups * 4 + 1;
        var fp6 = new byte[groups * 3 + 1];
        for (int i = 0; i < fp6.length - 1; i += 3) {
            fp6[i] = (byte) 0x81;
            fp6[i + 1] = 0x58;
            fp6[i + 2] = (byte) 0xff;
        }
        fp6[fp6.length - 1] = 0x3f;
        var u32 = HEX.parseHex("00000080ffffffff");
        var graph = GraphProto.newBuilder().setName("encoded_weights");
        for (var weight : List.of(raw(OnnxTensor.FLOAT6E3M2, lanes, fp6), raw(OnnxTensor.UINT32, 2, u32))) {
            var format = OnnxTensor.of(weight.getDataType());
            graph.addInitializer(weight).addOutput(OnnxExport.valueInfo(weight.getName(),
                    format.descriptor(Shape.of(weight.getDims(0)))));
        }
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(14).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(26)).build().toByteArray());
        var external = directory.resolve("external.onnx");
        Onnx.write(external, Onnx.read(source), Onnx.WeightStorage.EXTERNAL);
        var weights = ModelProto.parseFrom(Files.readAllBytes(external)).getGraph().getInitializerList();
        assertEquals(2, weights.size());
        int offset = 0;
        for (var weight : weights) {
            var fields = weight.getExternalDataList().stream()
                    .collect(Collectors.toMap(StringStringEntryProto::getKey, StringStringEntryProto::getValue));
            var expected = weight.getDataType() == OnnxTensor.FLOAT6E3M2.number ? fp6 : u32;
            assertEquals(Integer.toString(offset), fields.get("offset"));
            assertEquals(Integer.toString(expected.length), fields.get("length"));
            var sidecar = Files.readAllBytes(directory.resolve(fields.get("location")));
            assertEquals(fp6.length + u32.length, sidecar.length);
            assertEquals(HEX.formatHex(MessageDigest.getInstance("SHA-1").digest(sidecar)), fields.get("checksum"));
            assertArrayEquals(expected, Arrays.copyOfRange(sidecar, offset, offset + expected.length));
            offset += expected.length;
        }
        var embedded = directory.resolve("embedded.onnx");
        Onnx.write(embedded, Onnx.read(external), Onnx.WeightStorage.EMBEDDED);
        for (var weight : ModelProto.parseFrom(Files.readAllBytes(embedded)).getGraph().getInitializerList())
            assertArrayEquals(weight.getDataType() == OnnxTensor.FLOAT6E3M2.number ? fp6 : u32,
                    weight.getRawData().toByteArray());
    }

    @Test void conformanceComparesLowFloatNumericallyButUnsignedExactly() throws IOException {
        var fp8 = OnnxTensor.FLOAT8E5M2;
        OnnxConformance.compareOutput(0, value(fp8, "007d7c"), value(fp8, "80ff7c"));
        assertThrows(IllegalStateException.class,
                () -> OnnxConformance.compareOutput(0, value(fp8, "7c"), value(fp8, "fc")));
        var fp6 = OnnxTensor.FLOAT6E3M2;
        OnnxConformance.compareOutput(0, value(fp6, "00"), value(fp6, "20"));
        assertThrows(IllegalStateException.class,
                () -> OnnxConformance.compareOutput(0, value(fp6, "04"), value(fp6, "05")));
        var u64 = OnnxTensor.UINT64;
        assertThrows(IllegalStateException.class, () -> OnnxConformance.compareOutput(0,
                value(u64, "ffffffffffffffff"), value(u64, "feffffffffffffff")));
    }

    private static HostValue value(OnnxTensor format, String hex) throws IOException {
        var wire = HEX.parseHex(hex);
        int count = wire.length * Byte.SIZE / format.encodedDataType.bitWidth();
        var descriptor = format.descriptor(Shape.of(count));
        byte[] host = format.initializer(raw(format, count, wire), Onnx.tensorBytes(descriptor));
        return HostValue.readFrom(descriptor, new ByteArrayInputStream(host), ByteOrder.nativeOrder());
    }

    private static void checkUnsigned(OnnxTensor format, long[] lanes, String wireHex) {
        var typed = tensor(format, lanes.length);
        for (long lane : lanes) typed.addUint64Data(lane);
        check(format, lanes.length, MemorySegment.ofArray(lanes), typed.build(), wireHex);
    }

    private static void checkFloat(OnnxTensor format, int[] lanes, String wireHex, int... packedTyped) {
        var typed = tensor(format, lanes.length);
        for (int lane : packedTyped.length == 0 ? lanes : packedTyped) typed.addInt32Data(lane);
        assertTrue(format.needsTranscoding());
        check(format, lanes.length, MemorySegment.ofArray(lanes), typed.build(), wireHex);
    }

    private static void check(OnnxTensor format, int lanes, MemorySegment host, TensorProto typed, String wireHex) {
        var descriptor = format.descriptor(Shape.of(lanes));
        assertSame(format.encodedDataType, descriptor.encodedDataType().orElseThrow());
        assertSame(format.encodedDataType.carrier(), descriptor.dataType());
        assertSame(format, OnnxTensor.of(descriptor));
        assertSame(format, OnnxTensor.of(typed.getDataType()));
        var expected = host.toArray(ValueLayout.JAVA_BYTE);
        var wire = HEX.parseHex(wireHex);
        assertEquals(expected.length, Onnx.tensorBytes(descriptor));
        assertEquals(wire.length, format.wireBytes(expected.length));
        assertArrayEquals(expected, format.initializer(raw(format, lanes, wire), expected.length));
        assertArrayEquals(expected, format.initializer(typed, expected.length));
        assertArrayEquals(wire, format.encode(host));
    }

    private static TensorProto raw(OnnxTensor format, int lanes, byte[] wire) {
        return tensor(format, lanes).setRawData(ByteString.copyFrom(wire)).build();
    }

    private static TensorProto.Builder tensor(OnnxTensor format, int lanes) {
        return TensorProto.newBuilder().setName(format.name()).setDataType(format.number).addDims(lanes);
    }
}
