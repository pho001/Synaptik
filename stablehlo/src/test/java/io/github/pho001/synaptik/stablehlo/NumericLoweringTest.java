package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.operation.Operation.ReduceKind;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import static org.junit.jupiter.api.Assertions.*;

class NumericLoweringTest {
    @Test
    void everyCastPairUsesNumericalValuesAndBackendFloatingUnderflow() {
        for (DataType source : DataType.values()) {
            List<ScalarValue> values = samples(source);
            Tensor x = Tensor.input(source, Shape.of(values.size()));
            List<Tensor> results = Arrays.stream(DataType.values()).map(x::cast).toList();
            List<byte[]> actual = execute(List.of(x), results, List.of(pack(values)));
            for (int i = 0; i < DataType.values().length; i++) {
                DataType target = DataType.values()[i];
                if (!target.isFloating() || source == target) {
                    byte[] expected = pack(values.stream().map(value -> CastValueConversions.convert(value, target)).toList());
                    assertArrayEquals(expected, actual.get(i), source + " -> " + target);
                } else {
                    var buffer = ByteBuffer.wrap(actual.get(i)).order(ByteOrder.nativeOrder());
                    for (ScalarValue value : values) assertFloatingCast(value, target, floatingValue(buffer, target));
                }
            }
        }
    }

    @Test
    void fullPreservesStoredBitsWhileNegAndAbsUseNumericalSemantics() {
        List<ScalarValue> values = List.of(ScalarValue.float32(-0.0f), ScalarValue.float32(Float.intBitsToFloat(1)),
                ScalarValue.float32(Float.intBitsToFloat(0xff812345)), ScalarValue.float32(Float.NEGATIVE_INFINITY));
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(values.size()));
        Tensor full = Tensor.full(Shape.of(3), ScalarValue.float64(Double.longBitsToDouble(0xfff0000000012345L)));
        List<byte[]> actual = execute(List.of(x), List.of(x.neg(), x.abs(), full), List.of(pack(values)));
        var negative = ByteBuffer.wrap(actual.get(0)).order(ByteOrder.nativeOrder());
        var magnitude = ByteBuffer.wrap(actual.get(1)).order(ByteOrder.nativeOrder());
        for (ScalarValue value : values) {
            float n = negative.getFloat(), a = magnitude.getFloat();
            if (Float.isNaN(value.float32Value())) {
                assertTrue(Float.isNaN(n));
                assertTrue(Float.isNaN(a));
            } else {
                assertEquals(-value.float32Value(), n);
                assertEquals(Math.abs(value.float32Value()), a);
            }
        }
        assertArrayEquals(pack(List.of(ScalarValue.float64(Double.longBitsToDouble(0xfff0000000012345L)),
                ScalarValue.float64(Double.longBitsToDouble(0xfff0000000012345L)),
                ScalarValue.float64(Double.longBitsToDouble(0xfff0000000012345L)))), actual.get(2));
    }

    @Test
    void lowFloatingArithmeticUsesCorrectNativeNumericalValues() {
        double[][] expected = {{1, 4, 16}, {1, 4, 16}, {-2, -8, -32}, {0, 0, 0},
                {1, 16, 256}, {1, 1, 1}, {-1, -.25, -.0625}, {1, 2, 4}};
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            Tensor x = Tensor.input(type, Shape.of(3));
            List<Tensor> outputs = List.of(x.neg(), x.abs(), x.add(x), x.sub(x), x.mul(x),
                    x.div(x), x.reciprocal(), x.abs().sqrt());
            var inputs = List.of(-1.0, -4.0, -16.0).stream()
                    .map(v -> CastValueConversions.convert(ScalarValue.float64(v), type)).toList();
            var result = execute(List.of(x), outputs, List.of(pack(inputs)));
            for (int output = 0; output < outputs.size(); output++) {
                var buffer = ByteBuffer.wrap(result.get(output)).order(ByteOrder.nativeOrder());
                for (double value : expected[output]) assertEquals(value, floatingValue(buffer, type), 0,
                        type + " output " + output);
            }
        }
    }

    @Test
    void halfMeanAndErfBasedFunctionsKeepFiniteRepresentableResults() {
        Tensor vector = Tensor.input(DataType.FLOAT16, Shape.of(128));
        Tensor points = Tensor.input(DataType.FLOAT16, Shape.of(2));
        var thousand = ScalarValue.float16(1000);
        var result = execute(List.of(vector, points), List.of(vector.mean(), points.erf(), points.gelu()),
                List.of(pack(java.util.Collections.nCopies(128, thousand)),
                        pack(List.of(ScalarValue.float16(-1000), thousand))));
        assertEquals(1000, floatingValue(ByteBuffer.wrap(result.get(0)).order(ByteOrder.nativeOrder()), DataType.FLOAT16));
        var erf = ByteBuffer.wrap(result.get(1)).order(ByteOrder.nativeOrder());
        assertEquals(-1, floatingValue(erf, DataType.FLOAT16));
        assertEquals(1, floatingValue(erf, DataType.FLOAT16));
        var gelu = ByteBuffer.wrap(result.get(2)).order(ByteOrder.nativeOrder());
        assertEquals(0, floatingValue(gelu, DataType.FLOAT16), 0);
        assertEquals(1000, floatingValue(gelu, DataType.FLOAT16));
    }

    @Test void integerMeanAvoidsOverflowAndTruncatesMixedSignsTowardZero() {
        Tensor x = Tensor.input(DataType.INT64, Shape.of(7, 3));
        var mean = new TensorProducer(new ReductionOperation.Reduce(List.of(1), ReduceKind.MEAN, false), List.of(x)).output(0);
        long min = Long.MIN_VALUE, max = Long.MAX_VALUE;
        var result = execute(List.of(x), List.of(mean), List.of(longs(
                max, max, max, min, min, min, -3, 1, 0, 3, -1, 0, -6, 1, 0, 6, -1, 0, max, min, 6)));
        assertEquals(DataType.INT64, mean.descriptor().dataType());
        assertArrayEquals(longs(max, min, 0, 0, -1, 1, 1), result.getFirst());
    }

    @Test void generalizedReductionsPreserveIntegralDtypeAndStillApplyPointwiseFormulasWithNoAxes() {
        Tensor x = Tensor.input(DataType.INT64, Shape.of(3));
        var kinds = List.of(ReduceKind.L1, ReduceKind.L2, ReduceKind.LOG_SUM, ReduceKind.LOG_SUM_EXP, ReduceKind.SUM_SQUARE);
        var outputs = new ArrayList<Tensor>();
        for (var kind : kinds)
            outputs.add(new TensorProducer(new ReductionOperation.Reduce(List.of(0), kind, false), List.of(x)).output(0));
        outputs.add(new TensorProducer(new ReductionOperation.Reduce(List.of(), ReduceKind.SUM_SQUARE, false), List.of(x)).output(0));
        var result = execute(List.of(x), outputs, List.of(longs(3, 4, 5)));
        for (var output : outputs) assertEquals(DataType.INT64, output.descriptor().dataType());
        assertArrayEquals(longs(12), result.get(0));
        assertArrayEquals(longs(7), result.get(1));
        assertArrayEquals(longs(2), result.get(2));
        assertArrayEquals(longs(5), result.get(3));
        assertArrayEquals(longs(50), result.get(4));
        assertArrayEquals(longs(9, 16, 25), result.get(5));
    }

    @Test void concreteLogSumAndSumSquareDifferentiateAcrossTheSelectedAxes() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
        var log = new TensorProducer(new ReductionOperation.Reduce(List.of(1), ReduceKind.LOG_SUM, false), List.of(x)).output(0);
        var square = new TensorProducer(new ReductionOperation.Reduce(List.of(1), ReduceKind.SUM_SQUARE, true), List.of(x)).output(0);
        var logGradient = log.sum().backward().get(x);
        var squareGradient = square.sum().backward().get(x);
        var result = execute(List.of(x), List.of(logGradient, squareGradient), List.of(doubles(2, 4, 3, 5)));
        assertArrayEquals(doubles(4, 8, 6, 10), result.get(1));
        for (int i = 0; i < 4; i++)
            assertEquals(i < 2 ? 1.0 / 6 : 1.0 / 8, unpackDouble(result.getFirst(), i), 1e-12);
    }

    @Test
    void reluKeepsFloatingValuesAndExplicitFirstAndHigherDerivativeConventions() {
        double[] values = {-4, -.5, -0.0, 0.0, .5, 1, 2, 4};
        double[][] expected = {{0, 0, 0, 0, .5, 1, 2, 4}, {0, 0, 0, 0, 1, 1, 1, 1},
                {0, 0, 0, 0, 1, 2, 4, 8}, {0, 0, 0, 0, 2, 2, 2, 2}};
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor x = Tensor.input(type, Shape.of(2, 4));
            Tensor y = x.relu();
            Tensor first = y.sum().backward().get(x);
            Tensor quadraticFirst = y.mul(y).sum().backward().get(x);
            Tensor quadraticSecond = quadraticFirst.sum().backward().get(x);
            List<Tensor> outputs = List.of(y, first, quadraticFirst, quadraticSecond);
            List<ScalarValue> input = Arrays.stream(values)
                    .mapToObj(value -> CastValueConversions.convert(ScalarValue.float64(value), type)).toList();
            List<byte[]> result = execute(List.of(x), outputs, List.of(pack(input)));
            for (int output = 0; output < outputs.size(); output++) {
                assertEquals(x.descriptor(), outputs.get(output).descriptor());
                var buffer = ByteBuffer.wrap(result.get(output)).order(ByteOrder.nativeOrder());
                for (double value : expected[output]) {
                    assertEquals(value, floatingValue(buffer, type), 0, type + " output " + output);
                }
            }
        }
    }

    @Test
    void reluPropagatesNaNAndKeepsZeroAndInfinitySubgradientsWithoutPinningBits() {
        double[] values = {Double.NEGATIVE_INFINITY, -4, -0.0, 0.0, .25, 4,
                Double.POSITIVE_INFINITY, Double.NaN};
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor x = Tensor.input(type, Shape.of(values.length));
            Tensor y = x.relu();
            List<ScalarValue> input = Arrays.stream(values)
                    .mapToObj(value -> CastValueConversions.convert(ScalarValue.float64(value), type)).toList();
            List<byte[]> result = execute(List.of(x), List.of(y, y.sum().backward().get(x)), List.of(pack(input)));
            var output = ByteBuffer.wrap(result.get(0)).order(ByteOrder.nativeOrder());
            var derivative = ByteBuffer.wrap(result.get(1)).order(ByteOrder.nativeOrder());
            for (ScalarValue value : input) {
                double represented = CastValueConversions.convert(value, DataType.FLOAT64).float64Value();
                double actual = floatingValue(output, type);
                if (Double.isNaN(represented)) assertTrue(Double.isNaN(actual), type.toString());
                else if (represented == 0) assertTrue(actual == 0, type.toString());
                else assertEquals(Math.max(represented, 0), actual, 0, type.toString());
                assertEquals(represented > 0 ? 1 : 0, floatingValue(derivative, type), 0, type.toString());
            }
        }
    }

    @Test
    void sigmoidAndSiluKeepBothTailsAndPropagateNaN() {
        double[] values = {Double.NEGATIVE_INFINITY, -80, -2, -0.0, 0, 2, 80,
                Double.POSITIVE_INFINITY, Double.NaN};
        for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT64)) {
            Tensor x = Tensor.input(type, Shape.of(values.length));
            List<ScalarValue> input = Arrays.stream(values)
                    .mapToObj(value -> CastValueConversions.convert(ScalarValue.float64(value), type)).toList();
            var actual = execute(List.of(x), List.of(x.sigmoid(), x.silu()), List.of(pack(input)));
            var sigmoid = ByteBuffer.wrap(actual.get(0)).order(ByteOrder.nativeOrder());
            var silu = ByteBuffer.wrap(actual.get(1)).order(ByteOrder.nativeOrder());
            for (double value : values) {
                double expected = 1 / (1 + Math.exp(-value));
                double relative = type == DataType.FLOAT32 ? 3e-6 : 1e-14;
                double s = floatingValue(sigmoid, type), swish = floatingValue(silu, type);
                if (Double.isFinite(value)) {
                    assertEquals(expected, s, Math.abs(expected) * relative);
                    assertEquals(value * expected, swish, Math.abs(value * expected) * relative);
                } else {
                    assertEquals(expected, s);
                    assertEquals(value * expected, swish);
                }
            }
        }
    }

    @Test
    void orderingIsStableWithNanSignedZeroAndSubnormalTies() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(8));
        List<ScalarValue> values = List.of(ScalarValue.float64(Double.NaN), ScalarValue.float64(0.0),
                ScalarValue.float64(-0.0), ScalarValue.float64(Double.MIN_VALUE), ScalarValue.float64(-Double.MIN_VALUE),
                ScalarValue.float64(Double.NaN), ScalarValue.float64(2), ScalarValue.float64(2));
        var top = x.topK(3, 0, true, false);
        List<byte[]> actual = execute(List.of(x), List.of(x.argsort(0), x.argsort(0, true),
                x.argMin(0), x.argMin(0, false, ArgExtremaTiePolicy.LAST_INDEX),
                x.argMax(0), top.values(), top.indices()), List.of(pack(values)));
        assertArrayEquals(longs(4, 2, 1, 3, 6, 7, 0, 5), actual.get(0));
        assertArrayEquals(longs(0, 5, 6, 7, 3, 1, 2, 4), actual.get(1));
        assertArrayEquals(longs(0), actual.get(2));
        assertArrayEquals(longs(5), actual.get(3));
        assertArrayEquals(longs(0), actual.get(4));
        assertArrayEquals(pack(List.of(values.get(0), values.get(5), values.get(6))), actual.get(5));
        assertArrayEquals(longs(0, 5, 6), actual.get(6));
    }

    @Test
    void emptyMaskedAndPointReductionsRetainTheirDefinedIdentities() {
        Tensor empty = Tensor.input(DataType.FLOAT64, Shape.of(2, 0));
        Tensor point = Tensor.input(DataType.FLOAT64, Shape.of(2, 1));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, 1));
        List<byte[]> actual = execute(List.of(empty, point, mask),
                List.of(empty.sum(1), empty.prod(1), empty.mean(1), empty.min(1), empty.max(1),
                        point.sum(1), point.mean(1), point.mean(1, mask), point.cumSum(1)),
                List.of(new byte[0], pack(List.of(ScalarValue.float64(-0.0), ScalarValue.float64(Double.NaN))), new byte[]{1, 0}));
        assertArrayEquals(doubles(0, 0), actual.get(0));
        assertArrayEquals(doubles(1, 1), actual.get(1));
        assertTrue(Double.isNaN(unpackDouble(actual.get(2), 0)));
        assertTrue(Double.isNaN(unpackDouble(actual.get(2), 1)));
        assertArrayEquals(doubles(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY), actual.get(3));
        assertArrayEquals(doubles(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY), actual.get(4));
        assertEquals(Long.MIN_VALUE, ByteBuffer.wrap(actual.get(5)).order(ByteOrder.nativeOrder()).getLong());
        assertEquals(Long.MIN_VALUE, ByteBuffer.wrap(actual.get(6)).order(ByteOrder.nativeOrder()).getLong());
        assertTrue(Double.isNaN(unpackDouble(actual.get(7), 1)));
        assertEquals(Long.MIN_VALUE, ByteBuffer.wrap(actual.get(8)).order(ByteOrder.nativeOrder()).getLong());
    }

    @Test
    void tinyLog1pAndExpm1DoNotBecomeRoundedCompositions() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(3));
        double tiny = 0x1.0p-54;
        List<byte[]> actual = execute(List.of(x), List.of(x.log1p(), x.expm1()), List.of(doubles(tiny, -tiny, -0.0)));
        assertArrayEquals(doubles(Math.log1p(tiny), Math.log1p(-tiny), -0.0), actual.get(0));
        assertArrayEquals(doubles(Math.expm1(tiny), Math.expm1(-tiny), -0.0), actual.get(1));
    }

    @Test
    void correctionsAndReverseExclusiveScansUseTheirCanonicalAxes() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
        List<byte[]> actual = execute(List.of(x),
                List.of(x.variance(new int[]{1}, false, 1), x.standardDeviation(new int[]{1}, true, 1),
                        x.cumSum(1, true, true), x.cumProd(1, true, true)),
                List.of(doubles(1, 3, 2, 6)));
        assertArrayEquals(doubles(2, 8), actual.get(0));
        assertArrayEquals(doubles(Math.sqrt(2), Math.sqrt(8)), actual.get(1));
        assertArrayEquals(doubles(3, 0, 6, 0), actual.get(2));
        assertArrayEquals(doubles(3, 1, 6, 1), actual.get(3));
    }

    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> arguments) {
        StableHloModule module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
        List<byte[]> physical = NativeExecution.execute(module, arguments);
        return module.forwardResults().stream().map(physical::get).toList();
    }

    private static void assertFloatingCast(ScalarValue source, DataType target, double actual) {
        String message = source + " -> " + target;
        double value = CastValueConversions.convert(source, DataType.FLOAT64).float64Value();
        if (Double.isNaN(value)) {
            assertTrue(Double.isNaN(actual), message);
            return;
        }
        if (Double.isInfinite(value)) {
            if (target == DataType.FLOAT8_E4M3) assertTrue(Double.isNaN(actual), message);
            else assertEquals(value, actual, message);
            return;
        }
        double nearest = CastValueConversions.convert(
                CastValueConversions.convert(source, target), DataType.FLOAT64).float64Value();
        // Upstream workers may flush a source subnormal even when widening would
        // represent it normally; result subnormals may also flush to zero.
        if (actual == 0 && (isSubnormal(source.dataType(), value) || isSubnormal(target, nearest))) return;
        BigDecimal exactSource = switch (source.dataType()) {
            case INT64 -> BigDecimal.valueOf(source.int64Value());
            case INT32 -> BigDecimal.valueOf(source.int32Value());
            case BOOL -> source.booleanValue() ? BigDecimal.ONE : BigDecimal.ZERO;
            default -> new BigDecimal(value);
        };
        if (Double.isFinite(nearest) && exactSource.compareTo(new BigDecimal(nearest)) == 0) {
            assertEquals(nearest, actual, message);
        } else if (!Double.isFinite(actual)) {
            double maxFinite = switch (target) {
                case FLOAT64 -> Double.MAX_VALUE;
                case FLOAT32 -> Float.MAX_VALUE;
                case BFLOAT16 -> BFloat16Bits.toFloat((short) 0x7f7f);
                case FLOAT16 -> 65504;
                case FLOAT8_E4M3 -> 448;
                case FLOAT8_E5M2 -> 57344;
                default -> throw new AssertionError(target);
            };
            assertTrue(Math.abs(value) > maxFinite, message);
            if (target == DataType.FLOAT8_E4M3) assertTrue(Double.isNaN(actual), message);
            else assertEquals(Math.copySign(Double.POSITIVE_INFINITY, value), actual, message);
        } else {
            // Inexact conversion is backend-defined. Check numerical proximity, not a raw-bit oracle.
            double quantum = switch (target) {
                case FLOAT64 -> Math.ulp(actual);
                case FLOAT32 -> Math.ulp((float) actual);
                case BFLOAT16 -> Math.scalb(1.0, Math.max(-126, Math.getExponent(actual)) - 7);
                case FLOAT16 -> Math.scalb(1.0, Math.max(-14, Math.getExponent(actual)) - 10);
                case FLOAT8_E4M3 -> Math.scalb(1.0, Math.max(-6, Math.getExponent(actual)) - 3);
                case FLOAT8_E5M2 -> Math.scalb(1.0, Math.max(-14, Math.getExponent(actual)) - 2);
                default -> throw new AssertionError(target);
            };
            assertEquals(value, actual, quantum, message);
        }
    }

    private static boolean isSubnormal(DataType type, double value) {
        double minimumNormal = switch (type) {
            case FLOAT64 -> Double.MIN_NORMAL;
            case FLOAT32, BFLOAT16 -> Float.MIN_NORMAL;
            case FLOAT16, FLOAT8_E5M2 -> Math.scalb(1.0, -14);
            case FLOAT8_E4M3 -> Math.scalb(1.0, -6);
            default -> 0;
        };
        return value != 0 && Math.abs(value) < minimumNormal;
    }

    private static double floatingValue(ByteBuffer buffer, DataType type) {
        return switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(buffer.get());
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(buffer.get());
            default -> throw new AssertionError(type);
        };
    }

    private static List<ScalarValue> samples(DataType type) {
        return switch (type) {
            case FLOAT64 -> List.of(ScalarValue.float64(0), ScalarValue.float64(-0.0), ScalarValue.float64(Double.MIN_VALUE),
                    ScalarValue.float64(-Double.MIN_VALUE), ScalarValue.float64(Double.longBitsToDouble(0xfff0000000000123L)),
                    ScalarValue.float64(Double.POSITIVE_INFINITY), ScalarValue.float64(Double.NEGATIVE_INFINITY),
                    ScalarValue.float64(2147483647.75), ScalarValue.float64(-2147483648.75),
                    ScalarValue.float64(0x1.fffffffffffffp62), ScalarValue.float64(0x1.0p63),
                    ScalarValue.float64(464), ScalarValue.float64(Math.nextUp(464.0)),
                    ScalarValue.float64(1.00390625 + 0x1.0p-40));
            case FLOAT32 -> List.of(ScalarValue.float32(-0.0f), ScalarValue.float32(Float.MIN_VALUE),
                    ScalarValue.float32(Float.intBitsToFloat(0xff812345)), ScalarValue.float32(Float.POSITIVE_INFINITY),
                    ScalarValue.float32(-0x1p63f), ScalarValue.float32(0x1p63f), ScalarValue.float32(61440));
            case BFLOAT16 -> List.of(ScalarValue.bfloat16Bits((short) 0x8000), ScalarValue.bfloat16Bits((short) 1),
                    ScalarValue.bfloat16Bits((short) 0xff81), ScalarValue.bfloat16Bits((short) 0x7f80), ScalarValue.bfloat16Bits((short) 0x3f81));
            case FLOAT16 -> List.of(ScalarValue.float16Bits((short) 0x8000), ScalarValue.float16Bits((short) 1),
                    ScalarValue.float16Bits((short) 0xfc01), ScalarValue.float16Bits((short) 0x7c00), ScalarValue.float16Bits((short) 0x3c01));
            case FLOAT8_E4M3 -> byteSamples(true);
            case FLOAT8_E5M2 -> byteSamples(false);
            case INT32 -> List.of(ScalarValue.int32(0), ScalarValue.int32(-1), ScalarValue.int32(Integer.MIN_VALUE),
                    ScalarValue.int32(Integer.MAX_VALUE), ScalarValue.int32(16777217), ScalarValue.int32(464), ScalarValue.int32(465));
            case INT64 -> List.of(ScalarValue.int64(0), ScalarValue.int64(-1), ScalarValue.int64(Long.MIN_VALUE),
                    ScalarValue.int64(Long.MAX_VALUE), ScalarValue.int64((1L << 62) + (1L << 54) + 1), ScalarValue.int64(61439));
            case BOOL -> List.of(ScalarValue.bool(false), ScalarValue.bool(true));
        };
    }
    private static List<ScalarValue> byteSamples(boolean e4m3) {
        List<ScalarValue> values = new ArrayList<>();
        for (int i = 0; i < 256; i++) values.add(e4m3 ? ScalarValue.float8E4m3Bits((byte) i) : ScalarValue.float8E5m2Bits((byte) i));
        return values;
    }
    private static byte[] pack(List<ScalarValue> values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.size() * (values.getFirst().dataType().bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (ScalarValue value : values) switch (value.dataType()) {
            case FLOAT64 -> buffer.putLong(Double.doubleToRawLongBits(value.float64Value()));
            case FLOAT32 -> buffer.putInt(Float.floatToRawIntBits(value.float32Value()));
            case BFLOAT16 -> buffer.putShort(value.bfloat16Bits());
            case FLOAT16 -> buffer.putShort(value.float16Bits());
            case FLOAT8_E4M3 -> buffer.put(value.float8E4m3Bits());
            case FLOAT8_E5M2 -> buffer.put(value.float8E5m2Bits());
            case INT32 -> buffer.putInt(value.int32Value());
            case INT64 -> buffer.putLong(value.int64Value());
            case BOOL -> buffer.put((byte) (value.booleanValue() ? 1 : 0));
        }
        return buffer.array();
    }
    private static byte[] longs(long... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value);
        return buffer.array();
    }
    private static byte[] doubles(double... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
    private static double unpackDouble(byte[] bytes, int index) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getDouble(index * 8);
    }
}
