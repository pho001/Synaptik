package io.github.pho001.synaptik.tensor.dtype;

import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ScalarValueTest {

    @ParameterizedTest
    @MethodSource("typedUnits")
    void createsExactZerosAndOnes(DataType type, ScalarValue zero, ScalarValue one) {
        assertEquals(zero, ScalarValue.zero(type));
        assertEquals(one, ScalarValue.one(type));
    }

    static Stream<Arguments> typedUnits() {
        return Stream.of(
                Arguments.of(DataType.FLOAT64, ScalarValue.float64(0), ScalarValue.float64(1)),
                Arguments.of(DataType.FLOAT32, ScalarValue.float32(0), ScalarValue.float32(1)),
                Arguments.of(DataType.BFLOAT16,
                        ScalarValue.bfloat16Bits((short) 0), ScalarValue.bfloat16Bits((short) 0x3F80)),
                Arguments.of(DataType.FLOAT16,
                        ScalarValue.float16Bits((short) 0), ScalarValue.float16Bits((short) 0x3C00)),
                Arguments.of(DataType.FLOAT8_E4M3,
                        ScalarValue.float8E4m3Bits((byte) 0), ScalarValue.float8E4m3Bits((byte) 0x38)),
                Arguments.of(DataType.FLOAT8_E5M2,
                        ScalarValue.float8E5m2Bits((byte) 0), ScalarValue.float8E5m2Bits((byte) 0x3C)),
                Arguments.of(DataType.INT32, ScalarValue.int32(0), ScalarValue.int32(1)),
                Arguments.of(DataType.INT64, ScalarValue.int64(0), ScalarValue.int64(1)),
                Arguments.of(DataType.BOOL, ScalarValue.bool(false), ScalarValue.bool(true)));
    }

    @Test
    void rejectsMissingUnitTypes() {
        assertThrows(NullPointerException.class, () -> ScalarValue.zero(null));
        assertThrows(NullPointerException.class, () -> ScalarValue.one(null));
    }

    @Test
    void preservesEveryCurrentRepresentationExactly() {
        double float64NaN = Double.longBitsToDouble(0xFFF8_0000_0000_0042L);
        float float32NaN = Float.intBitsToFloat(0xFFC0_0042);
        long large = 9_007_199_254_740_993L;

        assertAll(
                () -> assertEquals(0x8000_0000_0000_0000L,
                        Double.doubleToRawLongBits(ScalarValue.float64(-0.0d).float64Value())),
                () -> assertEquals(0xFFF8_0000_0000_0042L,
                        Double.doubleToRawLongBits(ScalarValue.float64(float64NaN).float64Value())),
                () -> assertEquals(0x8000_0000,
                        Float.floatToRawIntBits(ScalarValue.float32(-0.0f).float32Value())),
                () -> assertEquals(0xFFC0_0042,
                        Float.floatToRawIntBits(ScalarValue.float32(float32NaN).float32Value())),
                () -> assertEquals((short) 0xFFC1,
                        ScalarValue.bfloat16Bits((short) 0xFFC1).bfloat16Bits()),
                () -> assertEquals(BFloat16Bits.fromFloat(1.00390625f),
                        ScalarValue.bfloat16(1.00390625f).bfloat16Bits()),
                () -> assertEquals((short) 0xFE01,
                        ScalarValue.float16Bits((short) 0xFE01).float16Bits()),
                () -> assertEquals(Float16Bits.fromFloat(1.0009766f),
                        ScalarValue.float16(1.0009766f).float16Bits()),
                () -> assertEquals(Integer.MIN_VALUE,
                        ScalarValue.int32(Integer.MIN_VALUE).int32Value()),
                () -> assertEquals(large, ScalarValue.int64(large).int64Value()),
                () -> assertFalse(ScalarValue.bool(false).booleanValue()),
                () -> assertTrue(ScalarValue.bool(true).booleanValue()));
    }

    @Test
    void strictInspectorsRejectEveryMismatchedTypeWithExactMessage() {
        ScalarValue value = ScalarValue.int64(1L);

        IllegalStateException failure = assertThrows(
                IllegalStateException.class, value::float64Value);

        assertEquals("scalar value has data type INT64, not FLOAT64", failure.getMessage());
    }

    @Test
    void usesExactTypedBitsForEqualityHashingAndDiagnosticText() {
        ScalarValue nanOne = ScalarValue.float32(Float.intBitsToFloat(0x7FC0_0001));
        ScalarValue nanTwo = ScalarValue.float32(Float.intBitsToFloat(0x7FC0_0002));

        assertAll(
                () -> assertEquals(ScalarValue.int64(Long.MIN_VALUE),
                        ScalarValue.int64(Long.MIN_VALUE)),
                () -> assertEquals(ScalarValue.int64(Long.MIN_VALUE).hashCode(),
                        ScalarValue.int64(Long.MIN_VALUE).hashCode()),
                () -> assertNotEquals(ScalarValue.float64(1.0d), ScalarValue.float32(1.0f)),
                () -> assertNotEquals(ScalarValue.float64(0.0d), ScalarValue.float64(-0.0d)),
                () -> assertNotEquals(ScalarValue.float32(0.0f), ScalarValue.float32(-0.0f)),
                () -> assertNotEquals(nanOne, nanTwo),
                () -> assertNotEquals(ScalarValue.bfloat16Bits((short) 0x7FC1),
                        ScalarValue.bfloat16Bits((short) 0x7FC2)),
                () -> assertNotEquals(ScalarValue.float16Bits((short) 0x7E01),
                        ScalarValue.float16Bits((short) 0x7E02)),
                () -> assertEquals(
                        "ScalarValue[dataType=FLOAT64, bits=0x8000000000000000]",
                        ScalarValue.float64(-0.0d).toString()),
                () -> assertEquals("ScalarValue[dataType=FLOAT32, bits=0x80000000]",
                        ScalarValue.float32(-0.0f).toString()),
                () -> assertEquals("ScalarValue[dataType=BFLOAT16, bits=0xFFC1]",
                        ScalarValue.bfloat16Bits((short) 0xFFC1).toString()),
                () -> assertEquals("ScalarValue[dataType=FLOAT16, bits=0xFE01]",
                        ScalarValue.float16Bits((short) 0xFE01).toString()),
                () -> assertEquals("ScalarValue[dataType=INT32, bits=0xFFFFFFFF]",
                        ScalarValue.int32(-1).toString()),
                () -> assertEquals("ScalarValue[dataType=INT64, bits=0xFFFFFFFFFFFFFFFF]",
                        ScalarValue.int64(-1L).toString()),
                () -> assertEquals("ScalarValue[dataType=BOOL, bits=0x01]",
                        ScalarValue.bool(true).toString()));
    }

}
