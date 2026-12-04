package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Consumer-edge tests require no graph, compiler, runtime, native library or external RNG. */
class HostValueFactoryTest {
    @Test
    void nestedInferencePreservesRowMajorWideIntegersAndOwnsEveryLeaf() {
        long wide = 9_007_199_254_740_993L;
        long[][][] source = {{{Long.MIN_VALUE, wide}, {Long.MAX_VALUE, -wide}}, {{3, 4}, {5, 6}}};
        HostValue value = HostValue.fromNestedArray(source);
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 2, 2)), value.descriptor());
        long[] expected = {Long.MIN_VALUE, wide, Long.MAX_VALUE, -wide, 3, 4, 5, 6};
        source[0][0][1] = 0;
        source[1][1] = new long[]{0, 0};
        value.toByteArray()[0] = 0;
        value.toLongArray()[2] = 0;
        assertArrayEquals(expected, value.toLongArray());
        assertTrue(value.data().isReadOnly());
    }

    @Test
    void inferenceKeepsReferenceRawBfloatAndTruthByteCarriersAndAddsBooleanArrays() {
        short[][] raw = {{(short) 0x8000, (short) 0x7FA5}, {(short) 0x3F80, (short) 0xFF80}};
        HostValue bfloat = HostValue.fromNestedArray(raw);
        assertEquals(new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 2)), bfloat.descriptor());
        assertArrayEquals(new short[]{(short) 0x8000, (short) 0x7FA5, (short) 0x3F80, (short) 0xFF80},
                bfloat.data().toArray(ValueLayout.JAVA_SHORT_UNALIGNED));
        raw[0][0] = 0;
        assertEquals((short) 0x8000, bfloat.data().get(ValueLayout.JAVA_SHORT_UNALIGNED, 0));
        HostValue truthBytes = HostValue.fromNestedArray(new byte[][]{{0, -1}, {127, 1}});
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(2, 2)), truthBytes.descriptor());
        assertArrayEquals(new byte[]{0, 1, 1, 1}, truthBytes.toByteArray());
        assertArrayEquals(new byte[]{1, 0, 0, 1},
                HostValue.fromNestedArray(new boolean[][]{{true, false}, {false, true}}).toByteArray());
    }

    @Test
    void primitiveInferencePreservesFloatingRawBitsAndAcceptsRankOne() {
        float fNaN = Float.intBitsToFloat(0xFFC12345);
        double dNaN = Double.longBitsToDouble(0xFFF8123456789ABCL);
        HostValue floats = HostValue.fromNestedArray(new float[][]{{-0.0f, fNaN}});
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2)), floats.descriptor());
        assertLanes(floats, ScalarValue.float32(-0.0f), ScalarValue.float32(fNaN));
        HostValue doubles = HostValue.fromNestedArray(new double[]{-0.0, dNaN});
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2)), doubles.descriptor());
        assertLanes(doubles, ScalarValue.float64(-0.0), ScalarValue.float64(dNaN));
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(1, 2)),
                HostValue.fromNestedArray(new int[][]{{Integer.MIN_VALUE, Integer.MAX_VALUE}}).descriptor());
        assertArrayEquals(new int[]{Integer.MIN_VALUE, Integer.MAX_VALUE},
                HostValue.fromNestedArray(new int[]{Integer.MIN_VALUE, Integer.MAX_VALUE}).toIntArray());
    }

    @Test
    void explicitConversionMatchesExactScalarRulesForEverySupportedSourceAndTarget() {
        long bfloatTiePlusOne = (1L << 54) + (1L << 46) + 1;
        assertConversions(new long[][]{{Long.MIN_VALUE, 9_007_199_254_740_993L, bfloatTiePlusOne, Long.MAX_VALUE}},
                ScalarValue.int64(Long.MIN_VALUE), ScalarValue.int64(9_007_199_254_740_993L),
                ScalarValue.int64(bfloatTiePlusOne), ScalarValue.int64(Long.MAX_VALUE));
        assertConversions(new int[][]{{Integer.MIN_VALUE, -1, 0, Integer.MAX_VALUE}},
                ScalarValue.int32(Integer.MIN_VALUE), ScalarValue.int32(-1), ScalarValue.int32(0),
                ScalarValue.int32(Integer.MAX_VALUE));
        double dNaN = Double.longBitsToDouble(0xFFF8123456789ABCL);
        assertConversions(new double[][]{{-0.0, Double.NEGATIVE_INFINITY, -1.75, Double.MAX_VALUE, dNaN}},
                ScalarValue.float64(-0.0), ScalarValue.float64(Double.NEGATIVE_INFINITY),
                ScalarValue.float64(-1.75), ScalarValue.float64(Double.MAX_VALUE), ScalarValue.float64(dNaN));
        float fNaN = Float.intBitsToFloat(0xFFC12345);
        assertConversions(new float[][]{{-0.0f, Float.POSITIVE_INFINITY, -1.75f, fNaN}},
                ScalarValue.float32(-0.0f), ScalarValue.float32(Float.POSITIVE_INFINITY),
                ScalarValue.float32(-1.75f), ScalarValue.float32(fNaN));
        assertConversions(new short[][]{{(short) 0x8000, (short) 0x7FC5, (short) 0xFF80, (short) 0x3F80}},
                ScalarValue.bfloat16Bits((short) 0x8000), ScalarValue.bfloat16Bits((short) 0x7FC5),
                ScalarValue.bfloat16Bits((short) 0xFF80), ScalarValue.bfloat16Bits((short) 0x3F80));
        assertConversions(new byte[][]{{0, -1, 127}},
                ScalarValue.bool(false), ScalarValue.bool(true), ScalarValue.bool(true));
        assertConversions(new boolean[][]{{false, true}}, ScalarValue.bool(false), ScalarValue.bool(true));
    }

    @Test
    void conversionDoesNotDoubleRoundLongsOrTreatRawBfloatShortsAsSignedNumbers() {
        long value = (1L << 54) + (1L << 46) + 1;
        HostValue converted = HostValue.fromNestedArray(DataType.BFLOAT16, new long[]{value});
        assertLanes(converted, CastValueConversions.convert(ScalarValue.int64(value), DataType.BFLOAT16));
        assertNotEquals(BFloat16Bits.fromFloat((float) value),
                converted.data().get(ValueLayout.JAVA_SHORT_UNALIGNED, 0));
        assertArrayEquals(new long[]{1, -2}, HostValue.fromNestedArray(DataType.INT64,
                new short[][]{{(short) 0x3F80, (short) 0xC000}}).toLongArray());
        assertArrayEquals(new int[]{1, -1}, HostValue.fromNestedArray(DataType.INT32,
                new long[][]{{9_007_199_254_740_993L, Long.MAX_VALUE}}).toIntArray());
    }

    @Test
    void emptyAxesRetainDeclaredRankAndUnobservableExtentsBecomeZero() {
        HostValue outerEmpty = HostValue.fromNestedArray(new double[0][7]);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(0, 0)), outerEmpty.descriptor());
        assertArrayEquals(new double[0], outerEmpty.toDoubleArray());
        HostValue innerEmpty = HostValue.fromNestedArray(new long[][]{{}, {}});
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 0)), innerEmpty.descriptor());
        assertArrayEquals(new long[0], innerEmpty.toLongArray());
        HostValue middleEmpty = HostValue.fromNestedArray(DataType.FLOAT16, new boolean[2][0][4]);
        assertEquals(new TensorDescriptor(DataType.FLOAT16, Shape.of(2, 0, 0)), middleEmpty.descriptor());
        assertArrayEquals(new byte[0], middleEmpty.toByteArray());
    }

    @Test
    void malformedNestedArraysRejectWithoutAcceptingMixedOrBoxedCarriers() {
        Object[] invalid = {1, new Object[0], new Integer[][]{{1}}, new char[][]{{'a'}},
                new Object[]{new int[]{1}, new long[]{2}}, new int[][]{{1}, {2, 3}},
                new int[][]{null}, new int[][][]{{{1}}, {{1}, {2}}}, new long[][]{{}, {1}}};
        for (Object source : invalid) {
            assertThrows(IllegalArgumentException.class, () -> HostValue.fromNestedArray(source),
                    source.getClass().getTypeName());
            assertThrows(IllegalArgumentException.class, () -> HostValue.fromNestedArray(DataType.FLOAT16, source));
        }
        assertThrows(NullPointerException.class, () -> HostValue.fromNestedArray(null));
        assertThrows(NullPointerException.class, () -> HostValue.fromNestedArray(DataType.INT32, null));
        assertThrows(NullPointerException.class, () -> HostValue.fromNestedArray(null, new int[]{1}));
    }

    @Test
    void validatesEveryBranchBeforeSizingAndNeverAllocatesAnOversizedPayload() {
        int[] shared = new int[32_768];
        int[][] huge = new int[32_768][];
        Arrays.fill(huge, shared); // Small source graph, over four gigabytes if flattened.
        huge[huge.length - 1] = new int[]{1};
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> HostValue.fromNestedArray(huge)).getMessage().contains("Ragged"));
        huge[huge.length - 1] = shared;
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> HostValue.fromNestedArray(huge)).getMessage().contains("ceiling"));
    }

    @Test
    void factoryValuesReachExistingStackAndRawTransferConsumersWithoutLosingLanes() throws Exception {
        long wide = 9_007_199_254_740_993L;
        HostValue sample = HostValue.fromNestedArray(new long[][]{{Long.MIN_VALUE, wide, Long.MAX_VALUE}});
        HostValue batch = HostValue.stack(List.of(sample, sample));
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 1, 3)), batch.descriptor());
        assertArrayEquals(new long[]{Long.MIN_VALUE, wide, Long.MAX_VALUE, Long.MIN_VALUE, wide, Long.MAX_VALUE},
                batch.toLongArray());
        HostValue transferred = HostValue.readFrom(batch.descriptor(),
                new ByteArrayInputStream(batch.toByteArray()), ByteOrder.nativeOrder());
        assertArrayEquals(batch.toLongArray(), transferred.toLongArray());
        assertArrayEquals(new byte[]{0, 1}, HostValue.fromNestedArray(new byte[]{0, -7}).toByteArray());
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(2)), new byte[]{0, -7}));
    }

    @Test
    void longRangesPreserveLargeValuesAndBothExtremeStepDirectionsExactly() {
        assertArrayEquals(new long[]{9_007_199_254_740_993L, 9_007_199_254_740_994L, 9_007_199_254_740_995L},
                HostValue.range(DataType.INT64, 9_007_199_254_740_993L, 9_007_199_254_740_996L, 1L).toLongArray());
        assertArrayEquals(new long[]{Long.MIN_VALUE, -1, Long.MAX_VALUE - 1},
                HostValue.range(DataType.INT64, Long.MIN_VALUE, Long.MAX_VALUE, Long.MAX_VALUE).toLongArray());
        assertArrayEquals(new long[]{Long.MAX_VALUE, -1},
                HostValue.range(DataType.INT64, Long.MAX_VALUE, Long.MIN_VALUE, Long.MIN_VALUE).toLongArray());
        assertArrayEquals(new long[]{Long.MAX_VALUE - 1},
                HostValue.range(DataType.INT64, Long.MAX_VALUE - 1, Long.MAX_VALUE, 10L).toLongArray());
        assertArrayEquals(new int[]{5, 2, -1}, HostValue.range(DataType.INT32, 5L, -2L, -3L).toIntArray());
        assertArrayEquals(new int[]{Integer.MAX_VALUE},
                HostValue.range(DataType.INT32, (long) Integer.MAX_VALUE, (long) Integer.MAX_VALUE + 1, 1L).toIntArray());
    }

    @Test
    void integerGridConvertsOnlyAfterExactGenerationForEveryFloatingTarget() {
        long start = (1L << 54) + (1L << 46) + 1;
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            HostValue value = HostValue.range(type, start, start + 3, 1L);
            assertEquals(new TensorDescriptor(type, Shape.of(3)), value.descriptor());
            for (int index = 0; index < 3; index++) {
                assertEquals(CastValueConversions.convert(ScalarValue.int64(start + index), type), lane(value, index));
            }
        }
    }

    @Test
    void integerRangesRejectEmptyWrongDirectionInvalidTypeAndOversizedDomains() {
        long[][] invalid = {{0, 1, 0}, {2, 2, 1}, {2, 0, 1}, {0, 2, -1},
                {Long.MIN_VALUE, Long.MAX_VALUE, 1}, {Long.MAX_VALUE, Long.MIN_VALUE, -1}};
        for (long[] range : invalid) {
            assertThrows(IllegalArgumentException.class,
                    () -> HostValue.range(DataType.INT64, range[0], range[1], range[2]));
        }
        assertThrows(IllegalArgumentException.class, () -> HostValue.range(DataType.BOOL, 0L, 2L, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> HostValue.range(DataType.INT32, (long) Integer.MAX_VALUE + 1, (long) Integer.MAX_VALUE + 2, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> HostValue.range(DataType.INT32, 0L, 2L * Integer.MAX_VALUE + 1, Integer.MAX_VALUE));
        assertThrows(IllegalArgumentException.class,
                () -> HostValue.range(DataType.FLOAT64, 0L, Integer.MAX_VALUE, 1L));
        assertThrows(NullPointerException.class, () -> HostValue.range(null, 0L, 1L, 1L));
    }

    @Test
    void floatingRangesUseFusedGridEvaluationAndExcludeRoundedEndpoints() {
        assertArrayEquals(new double[]{0, 0.1, 0.2}, HostValue.range(DataType.FLOAT64, 0.0, 0.3, 0.1).toDoubleArray());
        assertArrayEquals(new double[]{1, 0.75, 0.5, 0.25, 0},
                HostValue.range(DataType.FLOAT64, 1.0, -0.1, -0.25).toDoubleArray());
        assertArrayEquals(new double[]{-Double.MAX_VALUE, 0},
                HostValue.range(DataType.FLOAT64, -Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE).toDoubleArray());
        assertArrayEquals(new double[]{0, Double.MIN_VALUE, 2 * Double.MIN_VALUE, 3 * Double.MIN_VALUE},
                HostValue.range(DataType.FLOAT64, 0.0, 4 * Double.MIN_VALUE, Double.MIN_VALUE).toDoubleArray());
        assertArrayEquals(new double[]{1}, HostValue.range(DataType.FLOAT64,
                1.0, Math.nextUp(1.0), Math.ulp(1.0) * 0.75).toDoubleArray());
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(
                HostValue.range(DataType.FLOAT64, -0.0, -1.0, -0.5).toDoubleArray()[0]));
    }

    @Test
    void floatingRangeSupportsAllLowTypesAndRejectsInvalidDomainsEvenWithTinySteps() {
        for (DataType type : DataType.values()) {
            if (type.isFloating()) {
                HostValue value = HostValue.range(type, -0.5, 1.0, 0.5);
                assertEquals(new TensorDescriptor(type, Shape.of(3)), value.descriptor());
                assertLanes(value, CastValueConversions.convert(ScalarValue.float64(-0.5), type),
                        ScalarValue.zero(type), CastValueConversions.convert(ScalarValue.float64(0.5), type));
            } else assertThrows(IllegalArgumentException.class, () -> HostValue.range(type, 0.0, 1.0, 0.5));
        }
        double[][] invalid = {{0, 1, 0}, {0, 1, -0.0}, {0, 0, 1}, {-0.0, 0.0, 1},
                {1, 0, 1}, {0, 1, -1}, {0, Double.POSITIVE_INFINITY, 1}, {Double.NaN, 1, 1},
                {0, 1, Double.NaN}, {0, 1, Double.MIN_VALUE}};
        for (double[] range : invalid) {
            assertThrows(IllegalArgumentException.class,
                    () -> HostValue.range(DataType.FLOAT64, range[0], range[1], range[2]));
        }
    }

    @Test
    void normalSeedsMatchSpecifiedGeneratorAndReferenceLowTypeRounding() {
        long seed = 0x123456789ABCDEFL;
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            HostValue value = HostValue.randomNormal(type, Shape.of(2, 3), seed, -0.75, 1.25);
            assertEquals(new TensorDescriptor(type, Shape.of(2, 3)), value.descriptor());
            Random expected = new Random(seed);
            for (int index = 0; index < 6; index++) {
                double sample = -0.75 + expected.nextGaussian() * 1.25;
                assertEquals(sampleConversion(type, sample), lane(value, index));
            }
            assertArrayEquals(value.toByteArray(), HostValue.randomNormal(type, Shape.of(2, 3), seed, -0.75, 1.25).toByteArray());
            assertFalse(Arrays.equals(value.toByteArray(),
                    HostValue.randomNormal(type, Shape.of(2, 3), seed + 1, -0.75, 1.25).toByteArray()));
        }
    }

    @Test
    void normalZeroDeviationStillUsesReferenceRoundingAndRetainsOverflow() {
        double aboveBfloatMidpoint = Math.nextUp(1.00390625);
        assertLanes(HostValue.randomNormal(DataType.BFLOAT16, Shape.scalar(), 42, aboveBfloatMidpoint, 0),
                ScalarValue.bfloat16Bits((short) 0x3F80));
        assertLanes(HostValue.fromNestedArray(DataType.BFLOAT16, new double[]{aboveBfloatMidpoint}),
                ScalarValue.bfloat16Bits((short) 0x3F81));
        assertArrayEquals(new double[]{2.5, 2.5},
                HostValue.randomNormal(DataType.FLOAT64, Shape.of(2), 1, 2.5, -0.0).toDoubleArray());
        double sample = Double.MAX_VALUE + new Random(0).nextGaussian() * Double.MAX_VALUE;
        assertEquals(Double.POSITIVE_INFINITY, sample);
        assertArrayEquals(new double[]{sample},
                HostValue.randomNormal(DataType.FLOAT64, Shape.scalar(), 0, Double.MAX_VALUE, Double.MAX_VALUE).toDoubleArray());
    }

    @Test
    void uniformSeedsAndAllFloatingValuesMatchBoundedGeneratorBeforeNarrowing() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            HostValue value = HostValue.randomUniform(type, Shape.of(8), 87, -2.25, 3.75);
            Random expected = new Random(87);
            for (int index = 0; index < 8; index++) {
                double sample = expected.nextDouble(-2.25, 3.75);
                assertTrue(sample >= -2.25 && sample < 3.75);
                assertEquals(sampleConversion(type, sample), lane(value, index));
            }
            assertArrayEquals(value.toByteArray(), HostValue.randomUniform(type, Shape.of(8), 87, -2.25, 3.75).toByteArray());
        }
        assertLanes(HostValue.randomUniform(DataType.FLOAT16, Shape.scalar(), 4,
                Math.nextDown(1.0), 1.0), ScalarValue.float16(1));
    }

    @Test
    void boundedIntegersMatchCarrierSpecificDrawsWithoutLosingLongPrecision() {
        HostValue ints = HostValue.randomInt(DataType.INT32, Shape.of(16), 31415, Integer.MIN_VALUE, Integer.MAX_VALUE);
        HostValue longs = HostValue.randomInt(DataType.INT64, Shape.of(16), 31415, Long.MIN_VALUE, Long.MAX_VALUE);
        Random intExpected = new Random(31415);
        Random longExpected = new Random(31415);
        for (int index = 0; index < 16; index++) {
            assertEquals(ScalarValue.int32(intExpected.nextInt(Integer.MIN_VALUE, Integer.MAX_VALUE)), lane(ints, index));
            assertEquals(ScalarValue.int64(longExpected.nextLong(Long.MIN_VALUE, Long.MAX_VALUE)), lane(longs, index));
        }
        long wide = 9_007_199_254_740_993L;
        assertArrayEquals(new long[]{wide, wide, wide},
                HostValue.randomInt(DataType.INT64, Shape.of(3), 5, wide, wide + 1).toLongArray());
        assertArrayEquals(new long[]{Long.MAX_VALUE - 1},
                HostValue.randomInt(DataType.INT64, Shape.scalar(), 5, Long.MAX_VALUE - 1, Long.MAX_VALUE).toLongArray());
        assertArrayEquals(longs.toByteArray(),
                HostValue.randomInt(DataType.INT64, Shape.of(16), 31415, Long.MIN_VALUE, Long.MAX_VALUE).toByteArray());
    }

    @Test
    void bernoulliUsesSeededStrictProbabilityAndTypedZeroOneForEveryDtype() {
        for (DataType type : DataType.values()) {
            HostValue value = HostValue.randomBernoulli(type, Shape.of(2, 8), 123, 0.375);
            assertEquals(new TensorDescriptor(type, Shape.of(2, 8)), value.descriptor());
            Random expected = new Random(123);
            for (int index = 0; index < 16; index++) {
                assertEquals(expected.nextDouble() < 0.375 ? ScalarValue.one(type) : ScalarValue.zero(type), lane(value, index));
            }
            assertArrayEquals(value.toByteArray(), HostValue.randomBernoulli(type, Shape.of(2, 8), 123, 0.375).toByteArray());
            assertLanes(HostValue.randomBernoulli(type, Shape.scalar(), 123, -0.0), ScalarValue.zero(type));
            assertLanes(HostValue.randomBernoulli(type, Shape.scalar(), 123, 1), ScalarValue.one(type));
        }
        double firstDraw = new Random(77).nextDouble();
        assertLanes(HostValue.randomBernoulli(DataType.BOOL, Shape.scalar(), 77, firstDraw), ScalarValue.bool(false));
        assertLanes(HostValue.randomBernoulli(DataType.BOOL, Shape.scalar(), 77, Math.nextUp(firstDraw)), ScalarValue.bool(true));
    }

    @Test
    void randomDomainsRejectWrongTypesNonfiniteAndDegenerateBoundsEvenForEmptyShapes() {
        Shape empty = Shape.of(0);
        for (DataType type : List.of(DataType.INT32, DataType.INT64, DataType.BOOL)) {
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomNormal(type, empty, 1, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(type, empty, 1, 0, 1));
        }
        for (DataType type : DataType.values()) {
            if (!type.isIntegral()) {
                assertThrows(IllegalArgumentException.class, () -> HostValue.randomInt(type, empty, 1, 0, 1));
            }
        }
        for (double bad : new double[]{Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomNormal(DataType.FLOAT32, empty, 1, bad, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomNormal(DataType.FLOAT32, empty, 1, 0, bad));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(DataType.FLOAT32, empty, 1, bad, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(DataType.FLOAT32, empty, 1, 0, bad));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomBernoulli(DataType.BOOL, empty, 1, bad));
        }
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomNormal(DataType.FLOAT32, empty, 1, 0, -1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(DataType.FLOAT32, empty, 1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(DataType.FLOAT32, empty, 1, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomInt(DataType.INT64, empty, 1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomInt(DataType.INT64, empty, 1, 2, 1));
        assertThrows(IllegalArgumentException.class,
                () -> HostValue.randomInt(DataType.INT32, empty, 1, (long) Integer.MIN_VALUE - 1, 0));
        assertThrows(IllegalArgumentException.class,
                () -> HostValue.randomInt(DataType.INT32, empty, 1, 0, (long) Integer.MAX_VALUE + 1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomBernoulli(DataType.FLOAT32, empty, 1, -0.1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.randomBernoulli(DataType.BOOL, empty, 1, 1.1));
    }

    @Test
    void randomShapesSupportEmptyAndScalarButRejectDynamicOverflowAndByteCeilings() {
        Shape empty = Shape.of(Long.MAX_VALUE, 0);
        List<HostValue> values = List.of(HostValue.randomNormal(DataType.FLOAT16, empty, 0, 0, 1),
                HostValue.randomUniform(DataType.FLOAT64, empty, 0, 0, 1),
                HostValue.randomInt(DataType.INT64, empty, 0, 0, 1),
                HostValue.randomBernoulli(DataType.BOOL, empty, 0, 0.5));
        for (HostValue value : values) {
            assertEquals(empty, value.descriptor().shape());
            assertArrayEquals(new byte[0], value.toByteArray());
        }
        List<Shape> invalid = List.of(Shape.ofDimensions(new DynamicDimension("n")), Shape.of(Integer.MAX_VALUE));
        for (Shape shape : invalid) {
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomNormal(DataType.FLOAT32, shape, 1, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomUniform(DataType.FLOAT16, shape, 1, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomInt(DataType.INT64, shape, 1, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> HostValue.randomBernoulli(DataType.BOOL, shape, 1, 0.5));
        }
        assertThrows(ArithmeticException.class,
                () -> HostValue.randomNormal(DataType.FLOAT64, Shape.of(Long.MAX_VALUE), 1, 0, 1));
        assertThrows(ArithmeticException.class,
                () -> HostValue.randomInt(DataType.INT64, Shape.of(Long.MAX_VALUE, 2), 1, 0, 1));
        assertThrows(NullPointerException.class, () -> HostValue.randomNormal(null, Shape.scalar(), 1, 0, 1));
        assertThrows(NullPointerException.class, () -> HostValue.randomUniform(DataType.FLOAT32, null, 1, 0, 1));
        assertThrows(NullPointerException.class, () -> HostValue.randomInt(null, Shape.scalar(), 1, 0, 1));
        assertThrows(NullPointerException.class, () -> HostValue.randomBernoulli(null, Shape.scalar(), 1, 0.5));
    }

    private static ScalarValue sampleConversion(DataType type, double sample) {
        return type == DataType.BFLOAT16 ? ScalarValue.bfloat16((float) sample)
                : CastValueConversions.convert(ScalarValue.float64(sample), type);
    }

    private static void assertConversions(Object source, ScalarValue... expected) {
        for (DataType target : DataType.values()) {
            HostValue value = HostValue.fromNestedArray(target, source);
            assertEquals(target, value.descriptor().dataType());
            assertEquals(Shape.of(1, expected.length), value.descriptor().shape());
            for (int index = 0; index < expected.length; index++) {
                assertEquals(CastValueConversions.convert(expected[index], target), lane(value, index),
                        source.getClass().getTypeName() + " -> " + target + " lane " + index);
            }
        }
    }

    private static void assertLanes(HostValue value, ScalarValue... expected) {
        assertEquals(expected.length, value.descriptor().shape().elementCount());
        for (int index = 0; index < expected.length; index++) assertEquals(expected[index], lane(value, index), "lane " + index);
    }

    private static ScalarValue lane(HostValue value, int index) {
        var data = value.data();
        return switch (value.descriptor().dataType()) {
            case FLOAT64 -> ScalarValue.float64(data.get(ValueLayout.JAVA_DOUBLE_UNALIGNED, (long) index * Double.BYTES));
            case FLOAT32 -> ScalarValue.float32(data.get(ValueLayout.JAVA_FLOAT_UNALIGNED, (long) index * Float.BYTES));
            case BFLOAT16 -> ScalarValue.bfloat16Bits(data.get(ValueLayout.JAVA_SHORT_UNALIGNED, (long) index * Short.BYTES));
            case FLOAT16 -> ScalarValue.float16Bits(data.get(ValueLayout.JAVA_SHORT_UNALIGNED, (long) index * Short.BYTES));
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits(data.get(ValueLayout.JAVA_BYTE, index));
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits(data.get(ValueLayout.JAVA_BYTE, index));
            case INT64 -> ScalarValue.int64(data.get(ValueLayout.JAVA_LONG_UNALIGNED, (long) index * Long.BYTES));
            case INT32 -> ScalarValue.int32(data.get(ValueLayout.JAVA_INT_UNALIGNED, (long) index * Integer.BYTES));
            case BOOL -> {
                byte raw = data.get(ValueLayout.JAVA_BYTE, index);
                assertTrue(raw == 0 || raw == 1, "Canonical BOOL lane");
                yield ScalarValue.bool(raw != 0);
            }
        };
    }
}
