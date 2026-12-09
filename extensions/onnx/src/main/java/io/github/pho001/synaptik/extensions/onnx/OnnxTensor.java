package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Dense ONNX element encodings with a corresponding Synaptik tensor representation. */
enum OnnxTensor {
    FLOAT32(DataType.FLOAT32, TensorProto.DataType.FLOAT),
    FLOAT64(DataType.FLOAT64, TensorProto.DataType.DOUBLE),
    FLOAT16(DataType.FLOAT16, TensorProto.DataType.FLOAT16),
    BFLOAT16(DataType.BFLOAT16, TensorProto.DataType.BFLOAT16),
    INT32(DataType.INT32, TensorProto.DataType.INT32),
    INT64(DataType.INT64, TensorProto.DataType.INT64),
    BOOL(DataType.BOOL, TensorProto.DataType.BOOL),
    INT2(NarrowInteger.INT2, TensorProto.DataType.INT2),
    UINT2(NarrowInteger.UINT2, TensorProto.DataType.UINT2),
    INT4(NarrowInteger.INT4, TensorProto.DataType.INT4),
    UINT4(NarrowInteger.UINT4, TensorProto.DataType.UINT4),
    INT8(NarrowInteger.INT8, TensorProto.DataType.INT8),
    UINT8(NarrowInteger.UINT8, TensorProto.DataType.UINT8),
    INT16(NarrowInteger.INT16, TensorProto.DataType.INT16),
    UINT16(NarrowInteger.UINT16, TensorProto.DataType.UINT16),
    UINT32(EncodedDataType.UINT32, TensorProto.DataType.UINT32),
    UINT64(EncodedDataType.UINT64, TensorProto.DataType.UINT64),
    FLOAT8E4M3FN(EncodedDataType.FLOAT8E4M3FN, TensorProto.DataType.FLOAT8E4M3FN),
    FLOAT8E4M3FNUZ(EncodedDataType.FLOAT8E4M3FNUZ, TensorProto.DataType.FLOAT8E4M3FNUZ),
    FLOAT8E5M2(EncodedDataType.FLOAT8E5M2, TensorProto.DataType.FLOAT8E5M2),
    FLOAT8E5M2FNUZ(EncodedDataType.FLOAT8E5M2FNUZ, TensorProto.DataType.FLOAT8E5M2FNUZ),
    FLOAT4E2M1(EncodedDataType.FLOAT4E2M1, TensorProto.DataType.FLOAT4E2M1),
    FLOAT8E8M0(EncodedDataType.FLOAT8E8M0, TensorProto.DataType.FLOAT8E8M0),
    FLOAT6E2M3(EncodedDataType.FLOAT6E2M3, TensorProto.DataType.FLOAT6E2M3),
    FLOAT6E3M2(EncodedDataType.FLOAT6E3M2, TensorProto.DataType.FLOAT6E3M2),
    // Same wire types, but native Synaptik storage uses one byte rather than an INT32 carrier.
    NATIVE_FLOAT8E4M3FN(DataType.FLOAT8_E4M3, TensorProto.DataType.FLOAT8E4M3FN),
    NATIVE_FLOAT8E5M2(DataType.FLOAT8_E5M2, TensorProto.DataType.FLOAT8E5M2);

    private static final ValueLayout.OfInt WIRE_INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    final DataType type;
    final NarrowInteger narrowInteger;
    final EncodedDataType encodedDataType;
    final int number, width;
    private final int bits, elementsPerGroup, groupBytes, mask;

    OnnxTensor(DataType type, TensorProto.DataType onnx) {
        this(type, null, null, onnx);
    }

    OnnxTensor(NarrowInteger narrowInteger, TensorProto.DataType onnx) {
        this(DataType.INT32, narrowInteger, null, onnx);
    }

    OnnxTensor(EncodedDataType encodedDataType, TensorProto.DataType onnx) {
        this(encodedDataType.carrier(), null, encodedDataType, onnx);
    }

    private OnnxTensor(DataType type, NarrowInteger narrowInteger, EncodedDataType encodedDataType, TensorProto.DataType onnx) {
        this.type = type;
        this.narrowInteger = narrowInteger;
        this.encodedDataType = encodedDataType;
        number = onnx.getNumber();
        width = type.bitWidth() / Byte.SIZE;
        bits = narrowInteger != null ? narrowInteger.bitWidth()
                : encodedDataType != null ? encodedDataType.bitWidth() : type.bitWidth();
        elementsPerGroup = bits == 6 ? 4 : Math.max(1, Byte.SIZE / bits);
        groupBytes = elementsPerGroup * bits / Byte.SIZE;
        mask = bits < Integer.SIZE ? (1 << bits) - 1 : 0;
    }

    static OnnxTensor of(int number) {
        for (var format : values()) if (format.number == number) return format;
        var type = TensorProto.DataType.forNumber(number);
        throw new IllegalArgumentException("Unsupported ONNX tensor dtype: " + (type == null ? number : type));
    }

    static OnnxTensor of(DataType type) {
        for (var format : values())
            if (format.narrowInteger == null && format.encodedDataType == null && format.type == type) return format;
        throw new IllegalArgumentException("Unsupported Synaptik tensor dtype for ONNX: " + type);
    }

    static OnnxTensor of(TensorDescriptor descriptor) {
        var narrow = descriptor.narrowInteger().orElse(null);
        var encoded = descriptor.encodedDataType().orElse(null);
        if (narrow == null && encoded == null) return of(descriptor.dataType());
        for (var format : values())
            if (format.narrowInteger == narrow && format.encodedDataType == encoded) return format;
        throw new IllegalArgumentException("Unsupported Synaptik tensor dtype for ONNX: " + descriptor);
    }

    TensorDescriptor descriptor(Shape shape) {
        if (narrowInteger != null) return new TensorDescriptor(narrowInteger, shape);
        if (encodedDataType != null) return new TensorDescriptor(encodedDataType, shape);
        return new TensorDescriptor(type, shape);
    }

    static boolean nativeFloat8(DataType type) {
        return type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2;
    }

    boolean needsTranscoding() { return bits != type.bitWidth(); }

    int wireBytes(long hostBytes) {
        require(hostBytes % width == 0, "Unaligned ONNX tensor storage for " + this);
        long elements = hostBytes / width;
        return Math.toIntExact(Math.ceilDiv(Math.multiplyExact(elements, bits), Byte.SIZE));
    }

    int hostChunkBytes(int wireBytes, int remainingHostBytes) {
        return Math.min(remainingHostBytes, (wireBytes * Byte.SIZE / bits) * width);
    }

    int wireChunkBytes(int hostCapacity) {
        return hostCapacity / (elementsPerGroup * width) * groupBytes;
    }

    int alignedWireBytes(int wireCapacity) { return wireCapacity / groupBytes * groupBytes; }

    private int extend(int value) {
        int sign = 1 << (bits - 1);
        return narrowInteger != null && narrowInteger.signed() ? (value ^ sign) - sign : value;
    }

    void decodeChunk(ByteBuffer wire, ByteBuffer host, int hostBytes) {
        int elements = hostBytes / width;
        if (this == UINT32) {
            wire.order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < elements; i++) host.putLong(Integer.toUnsignedLong(wire.getInt(i * Integer.BYTES)));
            return;
        }
        for (int i = 0, offset = 0; i < elements; offset += groupBytes) {
            int lanes = Math.min(elementsPerGroup, elements - i);
            int bytes = lanes == elementsPerGroup ? groupBytes : Math.ceilDiv(lanes * bits, Byte.SIZE);
            int group = 0;
            for (int j = 0; j < bytes; j++) group |= Byte.toUnsignedInt(wire.get(offset + j)) << (j * Byte.SIZE);
            // High padding bits in the final byte aren't elements.
            for (int lane = 0; lane < lanes; lane++, i++) host.putInt(extend((group >>> (lane * bits)) & mask));
        }
    }

    byte[] encode(MemorySegment data) {
        var packed = new byte[wireBytes(data.byteSize())];
        encodeChunk(data, 0, MemorySegment.ofArray(packed), packed.length);
        return packed;
    }

    void encodeChunk(MemorySegment data, long offset, MemorySegment scratch, int length) {
        if (!needsTranscoding()) {
            copyLittleEndian(data, offset, scratch, length);
            return;
        }
        if (this == UINT32) {
            long element = offset / Integer.BYTES;
            for (int i = 0; i < length; i += Integer.BYTES, element++) {
                long value = data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, element);
                if ((value >>> Integer.SIZE) != 0)
                    throw new IllegalArgumentException("Noncanonical ONNX UINT32 value: " + value);
                scratch.set(WIRE_INT, i, (int) value);
            }
            return;
        }
        long element = offset / groupBytes * elementsPerGroup;
        long end = data.byteSize() / width;
        for (int i = 0; i < length; i += groupBytes) {
            int group = 0;
            for (int lane = 0; lane < elementsPerGroup && element < end; lane++, element++) {
                int value = data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, element);
                if (!validCode(value))
                    throw new IllegalArgumentException("Noncanonical ONNX " + this + " value: " + value);
                group |= (value & mask) << (lane * bits);
            }
            for (int j = 0, bytes = Math.min(groupBytes, length - i); j < bytes; j++)
                scratch.set(ValueLayout.JAVA_BYTE, i + j, (byte) (group >>> (j * Byte.SIZE)));
        }
    }

    private boolean validCode(int value) {
        return narrowInteger == null ? value >= 0 && value <= mask
                : value >= narrowInteger.minValue() && value <= narrowInteger.maxValue();
    }

    private void copyLittleEndian(MemorySegment data, long offset, MemorySegment scratch, int length) {
        if (ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN || width == 1) {
            MemorySegment.copy(data, offset, scratch, 0, length);
            return;
        }
        ValueLayout lanes = switch (width) {
            case Short.BYTES -> ValueLayout.JAVA_SHORT_UNALIGNED;
            case Integer.BYTES -> ValueLayout.JAVA_INT_UNALIGNED;
            case Long.BYTES -> ValueLayout.JAVA_LONG_UNALIGNED;
            default -> throw new IllegalStateException("Unexpected ONNX lane width: " + width);
        };
        MemorySegment.copy(data, lanes, offset, scratch, lanes.withOrder(ByteOrder.LITTLE_ENDIAN), 0, length / width);
    }

    Literal literal(TensorProto tensor, int length, OnnxExternalData resolver) {
        if (tensor.getDataLocation() != TensorProto.DataLocation.EXTERNAL)
            return new Literal(tensor, length, initializer(tensor, length), null);
        require(resolver != null, "External initializer requires a file resolver: " + tensor.getName());
        if (tensor.hasSegment() || !tensor.getUnknownFields().asMap().isEmpty() || tensor.hasRawData() || typedCount(tensor) != 0)
            throw new IllegalArgumentException("Inline or unsupported payload fields contradict " + OnnxExternalData.label(tensor));
        return new Literal(tensor, length, null, resolver.slice(tensor, wireBytes(length)));
    }

    Literal hostLiteral(TensorProto metadata, byte[] bytes) {
        return new Literal(metadata, bytes.length, bytes, null);
    }

    final class Literal {
        private final TensorProto metadata;
        private final int length;
        private final OnnxExternalData.Slice external;
        private byte[] data;

        private Literal(TensorProto metadata, int length, byte[] data, OnnxExternalData.Slice external) {
            this.metadata = metadata;
            this.length = length;
            this.external = external;
            this.data = data;
        }

        TensorProto metadata() { return metadata; }
        OnnxExternalData.Slice external() { return external; }

        // Only called after an operator has bounded its compile-time parameter size.
        byte[] data(int expected) {
            require(expected == length, "Invalid initializer length: " + metadata.getName());
            if (data == null) {
                try { data = external.read(OnnxTensor.this, length); }
                catch (IOException failure) { throw new UncheckedIOException(failure); }
            }
            return data;
        }

        void write(OutputStream destination) throws IOException {
            if (data == null) external.write(OnnxTensor.this, length, destination);
            else destination.write(data);
        }
    }

    private static int typedCount(TensorProto tensor) {
        return tensor.getFloatDataCount() + tensor.getDoubleDataCount() + tensor.getInt32DataCount()
                + tensor.getInt64DataCount() + tensor.getUint64DataCount() + tensor.getStringDataCount();
    }

    byte[] initializer(TensorProto tensor, int length) {
        require(tensor.getDataLocation() == TensorProto.DataLocation.DEFAULT && tensor.getExternalDataCount() == 0
                        && !tensor.hasSegment() && tensor.getUnknownFields().asMap().isEmpty(),
                "External or segmented initializers are unsupported: " + tensor.getName());
        int total = typedCount(tensor);
        if (tensor.hasRawData()) {
            require(tensor.getRawData().size() == wireBytes(length) && total == 0,
                    "Invalid raw initializer length or duplicate payload: " + tensor.getName());
            if (!needsTranscoding()) return swapOrder(tensor.getRawData().toByteArray());
            var host = ByteBuffer.allocate(length).order(ByteOrder.nativeOrder());
            decodeChunk(tensor.getRawData().asReadOnlyByteBuffer(), host, length);
            return host.array();
        }
        if (narrowInteger != null || encodedDataType != null && !encodedDataType.unsigned())
            return codedTyped(tensor, length, total);
        int count = switch (this) {
            case FLOAT32 -> tensor.getFloatDataCount();
            case FLOAT64 -> tensor.getDoubleDataCount();
            case INT64 -> tensor.getInt64DataCount();
            case UINT32, UINT64 -> tensor.getUint64DataCount();
            default -> tensor.getInt32DataCount();
        };
        require(count == length / width && count == total, "Invalid typed initializer payload: " + tensor.getName());
        var bytes = ByteBuffer.allocate(length).order(ByteOrder.nativeOrder());
        switch (this) {
            case FLOAT32 -> tensor.getFloatDataList().forEach(value -> bytes.putInt(Float.floatToRawIntBits(value)));
            case FLOAT64 -> tensor.getDoubleDataList().forEach(value -> bytes.putLong(Double.doubleToRawLongBits(value)));
            case INT32 -> tensor.getInt32DataList().forEach(bytes::putInt);
            case INT64 -> tensor.getInt64DataList().forEach(bytes::putLong);
            case UINT64 -> tensor.getUint64DataList().forEach(bytes::putLong);
            case UINT32 -> {
                for (long value : tensor.getUint64DataList()) {
                    if ((value >>> Integer.SIZE) != 0)
                        throw new IllegalArgumentException("Invalid UINT32 value in initializer: " + tensor.getName());
                    bytes.putLong(value);
                }
            }
            case FLOAT16, BFLOAT16, BOOL -> {
                for (int value : tensor.getInt32DataList()) {
                    require(value >= 0 && value <= (this == BOOL ? 1 : 0xffff),
                            "Invalid " + type + " value in initializer: " + tensor.getName());
                    if (this == BOOL) bytes.put((byte) value);
                    else bytes.putShort((short) value);
                }
            }
            default -> throw new IllegalStateException("Unexpected typed initializer format: " + this);
        }
        return bytes.array();
    }

    private byte[] codedTyped(TensorProto tensor, int length, int total) {
        int elements = length / width;
        int lanes = bits == 6 ? 1 : elementsPerGroup;
        int groups = Math.ceilDiv(elements, lanes);
        require(tensor.getInt32DataCount() == groups && total == groups,
                "Invalid typed initializer payload: " + tensor.getName());
        var host = ByteBuffer.allocate(length).order(ByteOrder.nativeOrder());
        for (int value : tensor.getInt32DataList()) {
            if (lanes == 1) {
                if (!validCode(value))
                    throw new IllegalArgumentException("Invalid " + this + " value in initializer: " + tensor.getName());
                host.putInt(value);
            } else {
                if (value < 0 || value > 0xff)
                    throw new IllegalArgumentException("Invalid packed " + this + " value in initializer: " + tensor.getName());
                for (int lane = 0; lane < lanes && host.hasRemaining(); lane++) {
                    host.putInt(extend((value >>> (lane * bits)) & mask));
                }
            }
        }
        return host.array();
    }

    byte[] scalar(ScalarValue value) {
        if (needsTranscoding()) {
            return type == DataType.INT64 ? encode(MemorySegment.ofArray(new long[] {value.int64Value()}))
                    : encode(MemorySegment.ofArray(new int[] {value.int32Value()}));
        }
        var bytes = ByteBuffer.allocate(width).order(ByteOrder.LITTLE_ENDIAN);
        switch (this) {
            case FLOAT32 -> bytes.putInt(Float.floatToRawIntBits(value.float32Value()));
            case FLOAT64 -> bytes.putLong(Double.doubleToRawLongBits(value.float64Value()));
            case FLOAT16 -> bytes.putShort(value.float16Bits());
            case BFLOAT16 -> bytes.putShort(value.bfloat16Bits());
            case NATIVE_FLOAT8E4M3FN -> bytes.put(value.float8E4m3Bits());
            case NATIVE_FLOAT8E5M2 -> bytes.put(value.float8E5m2Bits());
            case INT32 -> bytes.putInt(value.int32Value());
            case INT64, UINT64 -> bytes.putLong(value.int64Value());
            case BOOL -> bytes.put((byte) (value.booleanValue() ? 1 : 0));
            default -> throw new IllegalStateException("Unexpected scalar format: " + this);
        }
        return bytes.array();
    }

    ScalarValue scalar(byte[] bytes) {
        var data = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        return switch (this) {
            case FLOAT32 -> ScalarValue.float32(data.getFloat());
            case FLOAT64 -> ScalarValue.float64(data.getDouble());
            case FLOAT16 -> ScalarValue.float16Bits(data.getShort());
            case BFLOAT16 -> ScalarValue.bfloat16Bits(data.getShort());
            case NATIVE_FLOAT8E4M3FN -> ScalarValue.float8E4m3Bits(data.get());
            case NATIVE_FLOAT8E5M2 -> ScalarValue.float8E5m2Bits(data.get());
            case INT32 -> ScalarValue.int32(data.getInt());
            case INT64, UINT32, UINT64 -> ScalarValue.int64(data.getLong());
            case BOOL -> {
                byte value = data.get();
                require(value == 0 || value == 1, "Invalid Boolean scalar");
                yield ScalarValue.bool(value == 1);
            }
            default -> ScalarValue.int32(data.getInt());
        };
    }

    List<String> preview(TensorProto tensor, int[] indices, OnnxExternalData external) throws IOException {
        var result = new ArrayList<String>(indices.length);
        if (tensor.hasRawData() || tensor.getDataLocation() == TensorProto.DataLocation.EXTERNAL) {
            var positions = new int[indices.length];
            for (int i = 0; i < indices.length; i++) positions[i] = indices[i] / elementsPerGroup * groupBytes;
            var raw = tensor.getRawData();
            byte[][] samples = null;
            if (tensor.getDataLocation() == TensorProto.DataLocation.EXTERNAL) {
                var shape = Shape.of(tensor.getDimsList().stream().mapToLong(Long::longValue).toArray());
                int bytes = wireBytes(Onnx.tensorBytes(descriptor(shape)));
                samples = external.slice(tensor, bytes).sample(positions, groupBytes);
            }
            for (int i = 0; i < indices.length; i++) {
                byte[] sample = samples == null
                        ? raw.substring(positions[i], Math.min(raw.size(), positions[i] + groupBytes)).toByteArray()
                        : samples[i];
                result.add(previewValue(rawBits(sample, indices[i] % elementsPerGroup)));
            }
        } else {
            for (int index : indices) result.add(previewValue(typedBits(tensor, index)));
        }
        return result;
    }

    private long rawBits(byte[] sample, int lane) {
        if (needsTranscoding() && this != UINT32) {
            int group = 0;
            for (int i = 0; i < sample.length; i++) group |= Byte.toUnsignedInt(sample[i]) << (Byte.SIZE * i);
            return extend((group >>> (lane * bits)) & mask);
        }
        var data = ByteBuffer.wrap(sample).order(ByteOrder.LITTLE_ENDIAN);
        return switch (groupBytes) {
            case Byte.BYTES -> data.get();
            case Short.BYTES -> data.getShort();
            case Integer.BYTES -> data.getInt();
            case Long.BYTES -> data.getLong();
            default -> throw new IllegalStateException("Unexpected ONNX element width " + groupBytes);
        };
    }

    private long typedBits(TensorProto tensor, int index) {
        return switch (this) {
            case FLOAT32 -> Float.floatToRawIntBits(tensor.getFloatData(index));
            case FLOAT64 -> Double.doubleToRawLongBits(tensor.getDoubleData(index));
            case INT64 -> tensor.getInt64Data(index);
            case UINT32, UINT64 -> tensor.getUint64Data(index);
            default -> {
                int lanes = bits == 6 ? 1 : elementsPerGroup;
                int value = tensor.getInt32Data(index / lanes);
                yield lanes == 1 ? value : extend((value >>> (index % lanes * bits)) & mask);
            }
        };
    }

    private String previewValue(long code) {
        return switch (this) {
            case FLOAT32 -> Float.toString(Float.intBitsToFloat((int) code));
            case FLOAT64 -> Double.toString(Double.longBitsToDouble(code));
            case FLOAT16 -> Float.toString(Float.float16ToFloat((short) code));
            case BFLOAT16 -> Float.toString(Float.intBitsToFloat((int) code << 16));
            case FLOAT8E4M3FN, NATIVE_FLOAT8E4M3FN -> Float.toString(Float8E4M3Bits.toFloat((byte) code));
            case FLOAT8E5M2, NATIVE_FLOAT8E5M2 -> Float.toString(Float8E5M2Bits.toFloat((byte) code));
            case BOOL -> Boolean.toString(code != 0);
            case UINT32 -> Integer.toUnsignedString((int) code);
            case UINT64 -> Long.toUnsignedString(code);
            // shortcut: show exact hex codes here until these formats have a host scalar decoder.
            case FLOAT8E4M3FNUZ, FLOAT8E5M2FNUZ, FLOAT8E8M0, FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2 ->
                    "0x" + Long.toHexString(code);
            default -> Long.toString(code);
        };
    }

    /** Reverses each lane when host bytes and little-endian ONNX bytes have different order. */
    byte[] swapOrder(byte[] bytes) {
        swapOrder(bytes, bytes.length);
        return bytes;
    }

    void swapOrder(byte[] bytes, int length) {
        if (ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN) {
            for (int i = 0; i < length; i += width) {
                for (int j = 0; j < width / 2; j++) {
                    int other = i + width - 1 - j;
                    byte first = bytes[i + j];
                    bytes[i + j] = bytes[other];
                    bytes[other] = first;
                }
            }
        }
    }
}
