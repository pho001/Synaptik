package io.github.pho001.synaptik.tensor.dtype;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/** Logical element formats carried in ordinary integer ABI lanes. */
public enum EncodedDataType {
    UINT32(DataType.INT64, 32),
    UINT64(DataType.INT64, 64),
    FLOAT8E4M3FN(DataType.INT32, 8),
    FLOAT8E4M3FNUZ(DataType.INT32, 8),
    FLOAT8E5M2(DataType.INT32, 8),
    FLOAT8E5M2FNUZ(DataType.INT32, 8),
    FLOAT4E2M1(DataType.INT32, 4),
    FLOAT8E8M0(DataType.INT32, 8),
    FLOAT6E2M3(DataType.INT32, 6),
    FLOAT6E3M2(DataType.INT32, 6);

    private final DataType carrier;
    private final int bitWidth;

    EncodedDataType(DataType carrier, int bitWidth) {
        this.carrier = carrier;
        this.bitWidth = bitWidth;
    }

    /** Returns the physical ABI lane type. */
    public DataType carrier() { return carrier; }

    /** Returns the logical code width. */
    public int bitWidth() { return bitWidth; }

    /** Whether this format denotes an unsigned integer instead of a floating-point value. */
    public boolean unsigned() { return carrier == DataType.INT64; }

    /** Returns the explicit fraction width of the finite signed FP4 and FP6 formats. */
    public int finiteFloatFractionBits() {
        return switch (this) {
            case FLOAT4E2M1 -> 1;
            case FLOAT6E2M3 -> 3;
            case FLOAT6E3M2 -> 2;
            default -> throw new IllegalArgumentException("Not a finite signed compact float: " + this);
        };
    }

    /** Returns the exponent bias of the finite signed FP4 and FP6 formats. */
    public int finiteFloatExponentBias() {
        return (1 << (bitWidth - finiteFloatFractionBits() - 2)) - 1;
    }

    /** Whether the carrier bits are a canonical lane for this format. */
    public boolean isCanonical(long lane) {
        return bitWidth == Long.SIZE || lane >>> bitWidth == 0;
    }

    /** Checks that all lanes in an exact-width dense payload have canonical carrier bits. */
    public boolean hasCanonicalLanes(MemorySegment lanes, ByteOrder order) {
        if (lanes.byteSize() % (carrier.bitWidth() / Byte.SIZE) != 0) return false;
        if (this == UINT64) return true;
        if (this == UINT32) {
            var layout = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(order);
            for (long offset = 0; offset < lanes.byteSize(); offset += Long.BYTES)
                if (!isCanonical(lanes.get(layout, offset))) return false;
        } else {
            var layout = ValueLayout.JAVA_INT_UNALIGNED.withOrder(order);
            for (long offset = 0; offset < lanes.byteSize(); offset += Integer.BYTES)
                if (!isCanonical(lanes.get(layout, offset))) return false;
        }
        return true;
    }
}
