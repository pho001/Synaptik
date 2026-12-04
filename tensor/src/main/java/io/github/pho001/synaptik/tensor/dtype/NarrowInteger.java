package io.github.pho001.synaptik.tensor.dtype;

/** A logical narrow integer format carried in a canonical {@link DataType#INT32} lane. */
public enum NarrowInteger {
    /** Signed two-bit integer. */
    INT2(2, true),
    /** Unsigned two-bit integer. */
    UINT2(2, false),
    /** Signed four-bit integer. */
    INT4(4, true),
    /** Unsigned four-bit integer. */
    UINT4(4, false),
    /** Signed eight-bit integer. */
    INT8(8, true),
    /** Unsigned eight-bit integer. */
    UINT8(8, false),
    /** Signed sixteen-bit integer. */
    INT16(16, true),
    /** Unsigned sixteen-bit integer. */
    UINT16(16, false);

    private final int bitWidth;
    private final boolean signed;

    NarrowInteger(int bitWidth, boolean signed) {
        this.bitWidth = bitWidth;
        this.signed = signed;
    }

    /** {@return the logical width in bits, not the storage width} */
    public int bitWidth() { return bitWidth; }

    /** {@return whether the format is signed two's complement} */
    public boolean signed() { return signed; }

    /** {@return the smallest representable value} */
    public int minValue() { return signed ? -(1 << (bitWidth - 1)) : 0; }

    /** {@return the largest representable value} */
    public int maxValue() { return (1 << (signed ? bitWidth - 1 : bitWidth)) - 1; }
}
