package io.github.pho001.synaptik.tensor.dtype;

/**
 * Converts Java floating-point values to and from raw BFLOAT16 bit patterns.
 *
 * <p>BFLOAT16 preserves the sign and eight-bit exponent of IEEE-754 binary32 while retaining its
 * most significant seven fraction bits. Conversion from {@code float} or {@code double} uses
 * round-to-nearest with ties to even. This stateless utility does not own tensor storage.</p>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBFloat16Bits"}
 *
 */
public final class BFloat16Bits {
    private static final short CANONICAL_NAN = (short) 0x7FC0;

    /** Prevents instantiation of this stateless bit-conversion utility. */
    private BFloat16Bits() {
    }

    /**
     * Expands a raw BFLOAT16 bit pattern into an IEEE-754 binary32 value.
     *
     * <p>The conversion places the unsigned 16-bit input in the most significant half of the
     * binary32 representation and fills the remaining fraction bits with zero. Signed zero,
     * infinities, and NaN classifications are preserved.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBFloat16Bits"}
     *
     * @param bits raw BFLOAT16 bits; every 16-bit pattern is accepted
     * @return binary32 value represented by the expanded bits; BFLOAT16 NaN patterns produce a
     *     Java NaN
     */
    public static float toFloat(short bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << Short.SIZE);
    }

    /**
     * Rounds an IEEE-754 binary32 value to a raw BFLOAT16 bit pattern.
     *
     * <p>Finite values use round-to-nearest with ties to even. Signed zero and infinities retain
     * their sign and classification. Every Java NaN is normalized to the canonical quiet BFLOAT16
     * NaN pattern {@code 0x7FC0}.</p>
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBFloat16Bits"}
     *
     * @param value binary32 value to convert; finite values, infinities, and NaNs are accepted
     * @return raw BFLOAT16 bits stored in a Java {@code short}
     */
    public static short fromFloat(float value) {
        if (Float.isNaN(value)) {
            return CANONICAL_NAN;
        }

        int floatBits = Float.floatToRawIntBits(value);
        int upper = floatBits >>> Short.SIZE;
        int discarded = floatBits & 0xFFFF;
        if (discarded > 0x8000 || (discarded == 0x8000 && (upper & 1) != 0)) {
            upper++;
        }
        return (short) upper;
    }

    /**
     * Rounds an IEEE-754 binary64 value directly to raw BFLOAT16 bits.
     *
     * <p>Finite values round to nearest with ties to even, without first rounding to binary32.
     * Underflow is gradual; overflow produces signed infinity. Signed zero and infinity are
     * preserved, and all NaNs become the canonical quiet BFLOAT16 NaN ({@code 0x7FC0}).</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBFloat16Bits"}
     * @param value binary64 value to convert
     * @return raw BFLOAT16 bits
     */
    public static short fromDouble(double value) {
        long bits = Double.doubleToRawLongBits(value);
        int sign = (int) ((bits >>> 48) & 0x8000);
        int exponent = (int) ((bits >>> 52) & 0x7FF);
        long fraction = bits & 0x000F_FFFF_FFFF_FFFFL;
        if (exponent == 0x7FF) return (short) (fraction == 0 ? sign | 0x7F80 : CANONICAL_NAN);
        int unbiased = exponent - 1023;
        if (unbiased < -134) return (short) sign;
        if (unbiased > 127) return (short) (sign | 0x7F80);

        long significand = (1L << 52) | fraction;
        // A BFLOAT16 subnormal lane counts units of 2^-133. Rounding can carry into the first normal.
        if (unbiased < -126) return (short) (sign | BinaryRounding.right(significand, 52 - unbiased - 133));
        long rounded = BinaryRounding.right(significand, 52 - 7);
        // Keep the leading bit in the addition so a rounding carry also increments the exponent.
        return (short) (sign | (((unbiased + 126) << 7) + rounded));
    }
}
