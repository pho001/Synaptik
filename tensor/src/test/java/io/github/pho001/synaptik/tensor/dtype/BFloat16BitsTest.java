package io.github.pho001.synaptik.tensor.dtype;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BFloat16BitsTest {
    @Test
    void convertsExactlyRepresentableFiniteValues() {
        assertBFloat16Bits(0x0000, 0.0f);
        assertBFloat16Bits(0x8000, -0.0f);
        assertBFloat16Bits(0x3F80, 1.0f);
        assertBFloat16Bits(0xC020, -2.5f);
        assertEquals(
                Float.floatToRawIntBits(-0.0f),
                Float.floatToRawIntBits(BFloat16Bits.toFloat((short) 0x8000)));
    }

    @Test
    void preservesInfinityClassificationAndSign() {
        assertBFloat16Bits(0x7F80, Float.POSITIVE_INFINITY);
        assertBFloat16Bits(0xFF80, Float.NEGATIVE_INFINITY);
        assertEquals(
                Float.floatToRawIntBits(Float.POSITIVE_INFINITY),
                Float.floatToRawIntBits(BFloat16Bits.toFloat((short) 0x7F80)));
        assertEquals(
                Float.floatToRawIntBits(Float.NEGATIVE_INFINITY),
                Float.floatToRawIntBits(BFloat16Bits.toFloat((short) 0xFF80)));
    }

    @Test
    void roundsFiniteValuesToNearestWithTiesToEven() {
        assertConversion(0x3F80, 0x3F80_7FFF);
        assertConversion(0x3F80, 0x3F80_8000);
        assertConversion(0x3F81, 0x3F80_8001);
        assertConversion(0x3F82, 0x3F81_8000);
    }

    @Test
    void roundsBinary64AtBothEvenMidpointsWithoutAnIntermediateFloat() {
        double midpoint = 0.998046875;
        assertDoubleBits(0x3F7F, Math.nextDown(midpoint));
        assertDoubleBits(0x3F80, midpoint);
        assertDoubleBits(0x3F80, Math.nextUp(midpoint));
        double evenLower = 0x1.01p0;
        assertDoubleBits(0x3F80, Math.nextDown(evenLower));
        assertDoubleBits(0x3F80, evenLower);
        assertDoubleBits(0x3F81, Math.nextUp(evenLower));
    }

    @Test
    void roundsGradualUnderflowAndOverflowIncludingSignedZeroAndNan() {
        double halfSubnormal = 0x1p-134;
        assertDoubleBits(0x0000, Math.nextDown(halfSubnormal));
        assertDoubleBits(0x0000, halfSubnormal);
        assertDoubleBits(0x0001, Math.nextUp(halfSubnormal));
        assertDoubleBits(0x8000, -halfSubnormal);
        assertDoubleBits(0x8001, -Math.nextUp(halfSubnormal));
        double firstNormalMidpoint = 0x1.fep-127;
        assertDoubleBits(0x007F, Math.nextDown(firstNormalMidpoint));
        assertDoubleBits(0x0080, firstNormalMidpoint);
        double overflowMidpoint = 0x1.ffp127;
        assertDoubleBits(0x7F7F, Math.nextDown(overflowMidpoint));
        assertDoubleBits(0x7F80, overflowMidpoint);
        assertDoubleBits(0xFF80, -Math.nextUp(overflowMidpoint));
        assertDoubleBits(0xFF80, Double.NEGATIVE_INFINITY);
        assertDoubleBits(0x7FC0, Double.longBitsToDouble(0xFFF0_0000_0000_0001L));
    }

    @Test
    void canonicalizesEveryFloatNan() {
        assertEquals(0x7FC0, unsigned(BFloat16Bits.fromFloat(Float.NaN)));
        assertEquals(
                0x7FC0,
                unsigned(BFloat16Bits.fromFloat(Float.intBitsToFloat(0xFFC0_0001))));
    }

    @Test
    void expandsBFloat16NanPatternsToJavaNan() {
        assertTrue(Float.isNaN(BFloat16Bits.toFloat((short) 0x7FC0)));
        assertTrue(Float.isNaN(BFloat16Bits.toFloat((short) 0x7F81)));
        assertTrue(Float.isNaN(BFloat16Bits.toFloat((short) 0xFFC1)));
    }

    @Test
    void roundTripsEverySelectedNonNanBFloat16Pattern() {
        short[] patterns = {
            (short) 0x0000,
            (short) 0x8000,
            (short) 0x0001,
            (short) 0x3F80,
            (short) 0xBF80,
            (short) 0x7F7F,
            (short) 0xFF7F,
            (short) 0x7F80,
            (short) 0xFF80
        };

        for (short pattern : patterns) {
            assertEquals(
                    unsigned(pattern),
                    unsigned(BFloat16Bits.fromFloat(BFloat16Bits.toFloat(pattern))));
        }
    }

    private static void assertDoubleBits(int expectedBits, double value) {
        assertEquals(expectedBits, unsigned(BFloat16Bits.fromDouble(value)));
    }

    private static void assertBFloat16Bits(int expectedBits, float value) {
        assertEquals(expectedBits, unsigned(BFloat16Bits.fromFloat(value)));
    }

    private static void assertConversion(int expectedBits, int floatBits) {
        assertEquals(
                expectedBits,
                unsigned(BFloat16Bits.fromFloat(Float.intBitsToFloat(floatBits))));
    }

    private static int unsigned(short bits) {
        return Short.toUnsignedInt(bits);
    }
}
