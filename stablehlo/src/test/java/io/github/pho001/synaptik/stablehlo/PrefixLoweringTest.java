package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class PrefixLoweringTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = "BOOL", mode = EnumSource.Mode.EXCLUDE)
    void everyAxisDirectionAndExclusivityPreservesPrefixValues(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2, 3, 2));
        double[] values = {1, -1, 2, 1, -1, 2, 2, 1, 1, -1, 2, 1};
        var outputs = new ArrayList<Tensor>();
        var expected = new ArrayList<double[]>();
        for (int axis : new int[]{0, 1, -1}) {
            int canonical = axis < 0 ? axis + 3 : axis;
            for (boolean product : new boolean[]{false, true}) {
                for (boolean exclusive : new boolean[]{false, true}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        outputs.add(scan(input, axis, exclusive, reverse, product));
                        expected.add(reference(values, new int[]{2, 3, 2}, canonical, exclusive, reverse, product));
                    }
                }
            }
        }
        StableHloModule module = lower(List.of(input), outputs);
        List<byte[]> actual = execute(module, List.of(pack(type, values)));
        for (int i = 0; i < outputs.size(); i++) {
            assertEquals(input.descriptor(), outputs.get(i).descriptor());
            assertArrayEquals(pack(type, expected.get(i)), actual.get(i), type + " output " + i);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64"})
    void integerPrefixesKeepModularArithmeticBeyondFloatingPrecision(DataType type) {
        long[] values = type == DataType.INT32
                ? new long[]{Integer.MAX_VALUE, 2, Integer.MIN_VALUE, -3, 16777217}
                : new long[]{Long.MAX_VALUE, 2, Long.MIN_VALUE, -3, 9007199254740993L};
        Tensor input = Tensor.input(type, Shape.of(values.length));
        var outputs = new ArrayList<Tensor>();
        var expected = new ArrayList<byte[]>();
        for (boolean product : new boolean[]{false, true}) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    outputs.add(scan(input, 0, exclusive, reverse, product));
                    long[] result = new long[values.length];
                    long accumulator = product ? 1 : 0;
                    for (int step = 0; step < values.length; step++) {
                        int index = reverse ? values.length - 1 - step : step;
                        if (exclusive) result[index] = accumulator;
                        accumulator = product ? accumulator * values[index] : accumulator + values[index];
                        if (type == DataType.INT32) accumulator = (int) accumulator;
                        if (!exclusive) result[index] = accumulator;
                    }
                    expected.add(packIntegers(type, result));
                }
            }
        }
        List<byte[]> actual = execute(lower(List.of(input), outputs), List.of(packIntegers(type, values)));
        for (int i = 0; i < outputs.size(); i++) assertArrayEquals(expected.get(i), actual.get(i));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void singletonAndOneContributorPrefixesCopySignedZeroAndTinyValues(DataType type) {
        double tiny = switch (type) {
            case FLOAT64 -> Double.MIN_VALUE;
            case FLOAT32 -> Float.MIN_VALUE;
            case BFLOAT16 -> BFloat16Bits.toFloat((short) 1);
            case FLOAT16 -> Float16Bits.toFloat((short) 1);
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat((byte) 1);
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat((byte) 1);
            default -> throw new AssertionError(type);
        };
        Tensor singleton = Tensor.input(type, Shape.of(2, 1));
        Tensor input = Tensor.input(type, Shape.of(2, 3));
        var outputs = new ArrayList<Tensor>();
        for (boolean product : new boolean[]{false, true}) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    outputs.add(scan(singleton, 1, exclusive, reverse, product));
                    outputs.add(scan(input, 1, exclusive, reverse, product));
                }
            }
        }
        List<byte[]> actual = execute(lower(List.of(singleton, input), outputs),
                List.of(pack(type, -0.0, tiny), pack(type, -0.0, 2, -0.0, tiny, 2, tiny)));
        int result = 0;
        int width = type.bitWidth() / 8;
        for (boolean product : new boolean[]{false, true}) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    double identity = product ? 1 : 0;
                    assertArrayEquals(exclusive ? pack(type, identity, identity) : pack(type, -0.0, tiny), actual.get(result++));
                    byte[] prefix = actual.get(result++);
                    int first = reverse ? 2 : 0;
                    if (exclusive) {
                        assertElement(pack(type, identity), prefix, first * width);
                        assertElement(pack(type, identity), prefix, (3 + first) * width);
                        first += reverse ? -1 : 1;
                    }
                    assertElement(pack(type, -0.0), prefix, first * width);
                    assertElement(pack(type, tiny), prefix, (3 + first) * width);
                }
            }
        }
    }

    @Test
    void emptyAxisAndEmptyOuterDomainsHaveEmptyOutputsAndCotangents() {
        Tensor emptyAxis = Tensor.input(DataType.FLOAT64, Shape.of(2, 0, 3));
        Tensor emptyOuter = Tensor.input(DataType.FLOAT64, Shape.of(0, 3, 2));
        var outputs = new ArrayList<Tensor>();
        for (Tensor input : List.of(emptyAxis, emptyOuter)) {
            for (boolean product : new boolean[]{false, true}) {
                for (boolean exclusive : new boolean[]{false, true}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        Tensor prefix = scan(input, 1, exclusive, reverse, product);
                        outputs.add(prefix);
                        outputs.add(prefix.sum().backward().get(input));
                    }
                }
            }
        }
        for (byte[] result : execute(lower(List.of(emptyAxis, emptyOuter), outputs), List.of(new byte[0], new byte[0]))) {
            assertEquals(0, result.length);
        }
    }

    @Test
    void nonfiniteValuesAffectOnlyPrefixesThatContainThemAndFloat64StaysWide() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(2, 4));
        Tensor wide = Tensor.input(DataType.FLOAT64, Shape.of(3));
        double[] values = {2, Double.NaN, 3, 4, Double.POSITIVE_INFINITY, 2, 0, -1};
        var outputs = new ArrayList<Tensor>();
        var expected = new ArrayList<double[]>();
        for (boolean product : new boolean[]{false, true}) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    outputs.add(scan(input, 1, exclusive, reverse, product));
                    expected.add(reference(values, new int[]{2, 4}, 1, exclusive, reverse, product));
                }
            }
        }
        outputs.add(wide.cumSum(0));
        outputs.add(wide.cumProd(0));
        List<byte[]> actual = execute(lower(List.of(input, wide), outputs),
                List.of(pack(DataType.FLOAT64, values), pack(DataType.FLOAT64, 1e100, 2, 3)));
        for (int i = 0; i < expected.size(); i++) assertNumbers(DataType.FLOAT64, expected.get(i), actual.get(i));
        assertNumbers(DataType.FLOAT64, new double[]{1e100, 1e100, 1e100}, actual.get(expected.size()));
        assertNumbers(DataType.FLOAT64, new double[]{1e100, 2e100, 6e100}, actual.get(expected.size() + 1));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void weightedPullbacksStayFiniteWithNoZerosOneZeroAndRepeatedZerosInEveryMode(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(3, 4));
        Tensor weights = Tensor.input(type, Shape.of(3, 4));
        double[] values = {1, 2, 3, 4, 0, 2, 3, 4, 1, 0, 3, 0};
        double[] coefficients = {2, -1, 3, .5, 2, -1, 3, .5, 2, -1, 3, .5};
        var outputs = new ArrayList<Tensor>();
        var expected = new ArrayList<double[]>();
        for (boolean product : new boolean[]{false, true}) {
            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {
                    outputs.add(scan(input, 1, exclusive, reverse, product).mul(weights).sum().backward().get(input));
                    double[] gradient = new double[values.length];
                    for (int row = 0; row < 3; row++) {
                        for (int output = 0; output < 4; output++) {
                            for (int differentiated = 0; differentiated < 4; differentiated++) {
                                if (!member(differentiated, output, exclusive, reverse)) continue;
                                double contribution = coefficients[row * 4 + output];
                                if (product) {
                                    for (int factor = 0; factor < 4; factor++) {
                                        if (factor != differentiated && member(factor, output, exclusive, reverse)) {
                                            contribution *= values[row * 4 + factor];
                                        }
                                    }
                                }
                                gradient[row * 4 + differentiated] += contribution;
                            }
                        }
                    }
                    expected.add(gradient);
                }
            }
        }
        StableHloModule module = lower(List.of(input, weights), outputs);
        assertFalse(module.text().contains("\"stablehlo.while\""));
        List<byte[]> actual = execute(module, List.of(pack(type, values), pack(type, coefficients)));
        for (int i = 0; i < outputs.size(); i++) assertNumbers(type, expected.get(i), actual.get(i));
    }

    private static Tensor scan(Tensor input, int axis, boolean exclusive, boolean reverse, boolean product) {
        return product ? input.cumProd(axis, exclusive, reverse) : input.cumSum(axis, exclusive, reverse);
    }

    private static boolean member(int input, int output, boolean exclusive, boolean reverse) {
        return reverse ? (exclusive ? input > output : input >= output)
                : (exclusive ? input < output : input <= output);
    }

    private static double[] reference(double[] values, int[] shape, int axis, boolean exclusive, boolean reverse, boolean product) {
        int stride = 1;
        for (int i = axis + 1; i < shape.length; i++) stride *= shape[i];
        double[] result = new double[values.length];
        for (int output = 0; output < values.length; output++) {
            int position = output / stride % shape[axis];
            int base = output - position * stride;
            double accumulator = product ? 1 : 0;
            for (int factor = 0; factor < shape[axis]; factor++) {
                if (member(factor, position, exclusive, reverse)) {
                    accumulator = product ? accumulator * values[base + factor * stride]
                            : accumulator + values[base + factor * stride];
                }
            }
            result[output] = accumulator;
        }
        return result;
    }

    private static StableHloModule lower(List<Tensor> inputs, List<Tensor> outputs) {
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
    }

    private static List<byte[]> execute(StableHloModule module, List<byte[]> arguments) {
        List<byte[]> physical = NativeExecution.execute(module, arguments);
        return module.forwardResults().stream().map(physical::get).toList();
    }

    private static byte[] packIntegers(DataType type, long[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (long value : values) {
            if (type == DataType.INT32) buffer.putInt((int) value);
            else buffer.putLong(value);
        }
        return buffer.array();
    }

    private static byte[] pack(DataType type, double... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) switch (type) {
            case FLOAT64 -> buffer.putDouble(value);
            case FLOAT32 -> buffer.putFloat((float) value);
            case BFLOAT16 -> buffer.putShort(ScalarValue.bfloat16((float) value).bfloat16Bits());
            case FLOAT16 -> buffer.putShort(ScalarValue.float16((float) value).float16Bits());
            case FLOAT8_E4M3 -> buffer.put(ScalarValue.float8E4m3((float) value).float8E4m3Bits());
            case FLOAT8_E5M2 -> buffer.put(ScalarValue.float8E5m2((float) value).float8E5m2Bits());
            case INT32 -> buffer.putInt((int) value);
            case INT64 -> buffer.putLong((long) value);
            default -> throw new AssertionError(type);
        }
        return buffer.array();
    }

    private static void assertElement(byte[] expected, byte[] actual, int offset) {
        assertArrayEquals(expected, java.util.Arrays.copyOfRange(actual, offset, offset + expected.length));
    }

    private static void assertNumbers(DataType type, double[] expected, byte[] actual) {
        ByteBuffer buffer = ByteBuffer.wrap(actual).order(ByteOrder.nativeOrder());
        assertEquals(expected.length * type.bitWidth() / 8, actual.length);
        for (double value : expected) {
            double number = type == DataType.FLOAT64 ? buffer.getDouble() : buffer.getFloat();
            if (Double.isNaN(value)) assertTrue(Double.isNaN(number));
            else if (Double.isInfinite(value)) assertEquals(value, number);
            else assertEquals(value, number, Math.max(1e-12, Math.abs(value) * 1e-6));
        }
    }
}
