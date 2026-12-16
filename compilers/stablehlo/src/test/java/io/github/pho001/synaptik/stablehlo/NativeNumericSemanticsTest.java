package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.*;

class NativeNumericSemanticsTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void extremaPreserveFiniteValuesShapesAndNanPropagation(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(3, 4));
        Tensor y = Tensor.input(type, Shape.of(1, 4));
        ScalarValue lower = scalar(type, -1), upper = scalar(type, 1), nan = scalar(type, Double.NaN);
        List<Tensor> outputs = List.of(x.minimum(y), x.maximum(y), x.minimum(upper), x.maximum(lower),
                x.clamp(lower, upper), x.min(1), x.max(1, true), x.min(), x.max(),
                x.clamp(nan, upper), x.clamp(lower, nan));
        List<byte[]> actual = execute(List.of(x, y), outputs, List.of(
                pack(type, -4, -1, -0.0, 0.0, .5, 1, 2, 4, Double.NaN, -2, Double.NaN, 2),
                pack(type, 1, -1, 0, Double.NaN)));
        double n = Double.NaN;
        double[][] expected = {
                {-4, -1, 0, n, .5, -1, 0, n, n, -2, n, n},
                {1, -1, 0, n, 1, 1, 2, n, n, -1, n, n},
                {-4, -1, 0, 0, .5, 1, 1, 1, n, -2, n, 1},
                {-1, -1, 0, 0, .5, 1, 2, 4, n, -1, n, 2},
                {-1, -1, 0, 0, .5, 1, 1, 1, n, -1, n, 1},
                {-4, .5, n}, {0, 4, n}, {n}, {n},
                {n, n, n, n, n, n, n, n, n, n, n, n},
                {n, n, n, n, n, n, n, n, n, n, n, n}
        };
        for (int i = 0; i < outputs.size(); i++) {
            Shape shape = switch (i) {
                case 5 -> Shape.of(3);
                case 6 -> Shape.of(3, 1);
                case 7, 8 -> Shape.scalar();
                default -> Shape.of(3, 4);
            };
            assertDescriptor(outputs.get(i), type, shape);
            assertNumbers(type, actual.get(i), expected[i]);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void comparisonsProduceBroadcastBoolResultsForSameAndPromotedInputs(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(6, 1));
        Tensor y = Tensor.input(type, Shape.of(1, 6));
        DataType mixedType = type == DataType.FLOAT64 ? DataType.FLOAT32 : DataType.FLOAT64;
        Tensor mixed = Tensor.input(mixedType, Shape.of(1, 6));
        double[] left = {Double.NEGATIVE_INFINITY, -1, -0.0, 0.0, Double.POSITIVE_INFINITY, Double.NaN};
        double[] right = {Double.NEGATIVE_INFINITY, -0.0, 0.0, 1, Double.POSITIVE_INFINITY, Double.NaN};
        List<Tensor> outputs = new ArrayList<>(comparisons(x, y));
        outputs.addAll(comparisons(x, mixed));
        outputs.add(x.minimum(mixed));
        outputs.add(x.maximum(mixed));
        List<byte[]> actual = execute(List.of(x, y, mixed), outputs,
                List.of(pack(type, left), pack(type, right), pack(mixedType, right)));
        // E4M3 has no infinity encoding: its infinity inputs become NaNs, not large finite numbers.
        double[] representedLeft = left.clone();
        double[] representedRight = right.clone();
        if (type == DataType.FLOAT8_E4M3) {
            representedLeft[0] = representedLeft[4] = Double.NaN;
            representedRight[0] = representedRight[4] = Double.NaN;
        }
        for (int i = 0; i < 12; i++) {
            assertDescriptor(outputs.get(i), DataType.BOOL, Shape.of(6, 6));
            double[] rhs = i < 6 ? representedRight : right;
            byte[] expected = new byte[36];
            for (int row = 0; row < 6; row++) {
                for (int column = 0; column < 6; column++) {
                    expected[row * 6 + column] = (byte) (compare(i % 6, representedLeft[row], rhs[column]) ? 1 : 0);
                }
            }
            assertArrayEquals(expected, actual.get(i), type + " comparison " + i);
        }
        for (int i = 12; i < 14; i++) {
            assertDescriptor(outputs.get(i), DataType.FLOAT64, Shape.of(6, 6));
            double[] expected = new double[36];
            for (int row = 0; row < 6; row++) {
                for (int column = 0; column < 6; column++) {
                    expected[row * 6 + column] = i == 12
                            ? Math.min(representedLeft[row], right[column])
                            : Math.max(representedLeft[row], right[column]);
                }
            }
            assertNumbers(DataType.FLOAT64, actual.get(i), expected);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void classificationRecognizesStoredSubnormalsAndEveryFp8Encoding(DataType type) {
        List<ScalarValue> values = new ArrayList<>();
        if (type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2) {
            for (int bits = 0; bits < 256; bits++) values.add(raw(type, bits));
        } else {
            values.addAll(List.of(nan(type, false), nan(type, true), subnormal(type, false), subnormal(type, true)));
            for (double value : new double[]{Double.NEGATIVE_INFINITY, -2, -0.0, 0.0, 2, Double.POSITIVE_INFINITY}) {
                values.add(scalar(type, value));
            }
        }
        Tensor x = Tensor.input(type, Shape.of(2, values.size() / 2));
        List<Tensor> outputs = List.of(x.isFinite(), x.isNaN(), x.isInf());
        byte[] input = pack(values);
        List<byte[]> actual = execute(List.of(x), outputs, List.of(input));
        ByteBuffer represented = ByteBuffer.wrap(input).order(ByteOrder.nativeOrder());
        byte[][] expected = new byte[3][values.size()];
        for (int i = 0; i < values.size(); i++) {
            double value = floatingValue(represented, type);
            expected[0][i] = (byte) (Double.isFinite(value) ? 1 : 0);
            expected[1][i] = (byte) (Double.isNaN(value) ? 1 : 0);
            expected[2][i] = (byte) (Double.isInfinite(value) ? 1 : 0);
        }
        for (int i = 0; i < outputs.size(); i++) {
            assertDescriptor(outputs.get(i), DataType.BOOL, Shape.of(2, values.size() / 2));
            assertArrayEquals(expected[i], actual.get(i), type + " classification " + i);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void weightedVjpsSplitTiesAndClampBoundariesWithoutNanContributions(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(8));
        Tensor y = Tensor.input(type, Shape.of(8));
        Tensor upstream = Tensor.input(type, Shape.of(8));
        var minimum = x.minimum(y).mul(upstream).sum().backward();
        var maximum = x.maximum(y).mul(upstream).sum().backward();
        ScalarValue zero = scalar(type, 0), lower = scalar(type, -1), upper = scalar(type, 1);
        ScalarValue nan = scalar(type, Double.NaN);
        List<Tensor> outputs = List.of(minimum.get(x), minimum.get(y), maximum.get(x), maximum.get(y),
                x.minimum(zero).mul(upstream).sum().backward().get(x),
                x.maximum(zero).mul(upstream).sum().backward().get(x),
                x.clamp(lower, upper).mul(upstream).sum().backward().get(x),
                x.clamp(zero, zero).mul(upstream).sum().backward().get(x),
                x.clamp(nan, upper).mul(upstream).sum().backward().get(x),
                x.clamp(lower, nan).mul(upstream).sum().backward().get(x));
        List<byte[]> actual = execute(List.of(x, y, upstream), outputs, List.of(
                pack(type, -2, -1, -0.0, 0.0, 1, 2, Double.NaN, 2),
                pack(type, 0, -1, 0.0, -0.0, 0, 2, 2, Double.NaN),
                pack(type, 2, 4, 6, 8, 2, 4, 6, 8)));
        double[][] expected = {
                {2, 2, 3, 4, 0, 2, 0, 0}, {0, 2, 3, 4, 2, 2, 0, 0},
                {0, 2, 3, 4, 2, 2, 0, 0}, {2, 2, 3, 4, 0, 2, 0, 0},
                {2, 4, 3, 4, 0, 0, 0, 0}, {0, 0, 3, 4, 2, 4, 0, 8},
                {0, 2, 6, 8, 1, 0, 0, 0}, {0, 0, 1.5, 2, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}
        };
        for (int i = 0; i < outputs.size(); i++) {
            assertDescriptor(outputs.get(i), type, Shape.of(8));
            assertNumbers(type, actual.get(i), expected[i]);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void quadraticExtremaAndClampKeepNonzeroSmoothHigherDerivatives(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(4));
        Tensor upstream = Tensor.input(type, Shape.of(4));
        Tensor zero = Tensor.scalar(scalar(type, 0));
        List<Tensor> outputs = new ArrayList<>();
        for (Tensor value : List.of(x.minimum(zero), x.maximum(zero), x.clamp(scalar(type, -1), scalar(type, 1)))) {
            Tensor first = value.mul(value).mul(upstream).sum().backward().get(x);
            outputs.add(first);
            outputs.add(first.sum().backward().get(x));
        }
        List<byte[]> actual = execute(List.of(x, upstream), outputs,
                List.of(pack(type, -2, -.5, .5, 2), pack(type, 2, 4, 6, 8)));
        double[][] expected = {{-8, -4, 0, 0}, {4, 8, 0, 0},
                {0, 0, 6, 32}, {0, 0, 12, 16}, {0, -4, 6, 0}, {0, 8, 12, 0}};
        for (int i = 0; i < outputs.size(); i++) {
            assertDescriptor(outputs.get(i), type, Shape.of(4));
            assertNumbers(type, actual.get(i), expected[i]);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void discreteOrderingPreservesSubnormalZeroNanKeysAndStableTies(DataType type) {
        ScalarValue positiveZero = scalar(type, 0.0);
        ScalarValue negativeZero = scalar(type, -0.0);
        ScalarValue positiveTiny = subnormal(type, false);
        ScalarValue negativeTiny = subnormal(type, true);
        ScalarValue two = scalar(type, 2);
        List<ScalarValue> values = List.of(
                nan(type, false), positiveZero, negativeZero, positiveTiny, negativeTiny, nan(type, true), two, two,
                negativeTiny, positiveTiny, negativeZero, positiveZero, negativeTiny, positiveTiny, negativeZero, positiveZero,
                two, scalar(type, -2), two, scalar(type, -2), positiveZero, negativeZero, scalar(type, 1), scalar(type, -1),
                positiveZero, negativeZero, positiveZero, negativeZero, positiveZero, negativeZero, positiveZero, negativeZero);
        Tensor x = Tensor.input(type, Shape.of(4, 8));
        var top = x.topK(3, 1, true, false);
        List<Tensor> outputs = List.of(x.sort(1), x.sort(1, true), x.argsort(1), x.argsort(1, true),
                top.values(), top.indices(), x.argMin(1), x.argMin(1, false, ArgExtremaTiePolicy.LAST_INDEX),
                x.argMax(1), x.argMax(1, false, ArgExtremaTiePolicy.LAST_INDEX));
        List<byte[]> actual = execute(List.of(x), outputs, List.of(pack(values)));
        long[] ascending = {4, 2, 1, 3, 6, 7, 0, 5, 0, 4, 2, 6, 3, 7, 1, 5, 1, 3, 7, 5, 4, 6, 0, 2,
                1, 3, 5, 7, 0, 2, 4, 6};
        long[] descending = {0, 5, 6, 7, 3, 1, 2, 4, 1, 5, 3, 7, 2, 6, 0, 4, 0, 2, 6, 4, 5, 7, 1, 3,
                0, 2, 4, 6, 1, 3, 5, 7};
        long[] topIndices = {0, 5, 6, 1, 3, 5, 0, 2, 6, 0, 2, 4};
        assertReordered(type, values, ascending, 8, actual.get(0));
        assertReordered(type, values, descending, 8, actual.get(1));
        assertArrayEquals(longs(ascending), actual.get(2), type + " ascending indices");
        assertArrayEquals(longs(descending), actual.get(3), type + " descending indices");
        assertReordered(type, values, topIndices, 3, actual.get(4));
        assertArrayEquals(longs(topIndices), actual.get(5), type + " top indices");
        assertArrayEquals(longs(0, 0, 1, 1), actual.get(6), type + " first argmin");
        assertArrayEquals(longs(5, 4, 3, 7), actual.get(7), type + " last argmin");
        assertArrayEquals(longs(0, 1, 0, 0), actual.get(8), type + " first argmax");
        assertArrayEquals(longs(5, 5, 2, 6), actual.get(9), type + " last argmax");
        for (int i = 0; i < outputs.size(); i++) {
            DataType outputType = i == 0 || i == 1 || i == 4 ? type : DataType.INT64;
            Shape shape = i < 4 ? Shape.of(4, 8) : i < 6 ? Shape.of(4, 3) : Shape.of(4);
            assertDescriptor(outputs.get(i), outputType, shape);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void topKPreservesNonLastAxisOrderingOriginalNanBitsAndEmptySelections(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(3, 2));
        List<ScalarValue> input = List.of(nan(type, true), scalar(type, 2), scalar(type, 0),
                scalar(type, -0.0), scalar(type, -0.0), nan(type, false));
        var largest = x.topK(2, 0, true, true);
        var smallest = x.topK(2, 0, false, true);
        var unsorted = x.topK(2, 0, true, false);
        var empty = x.topK(0, 0);
        Tensor noStorage = Tensor.input(type, Shape.of(0, 2));
        var noValues = noStorage.topK(0, 0, false, false);
        List<byte[]> actual = execute(List.of(x, noStorage), List.of(
                largest.values(), largest.indices(), smallest.values(), smallest.indices(),
                unsorted.values(), unsorted.indices(), empty.values(), empty.indices(),
                noValues.values(), noValues.indices()), List.of(pack(input), new byte[0]));
        assertArrayEquals(pack(List.of(input.get(0), input.get(5), input.get(2), input.get(1))), actual.get(0));
        assertArrayEquals(longs(0, 2, 1, 0), actual.get(1));
        assertArrayEquals(pack(List.of(input.get(4), input.get(3), input.get(2), input.get(1))), actual.get(2));
        assertArrayEquals(longs(2, 1, 1, 0), actual.get(3));
        assertArrayEquals(pack(List.of(input.get(0), input.get(1), input.get(2), input.get(5))), actual.get(4));
        assertArrayEquals(longs(0, 0, 1, 2), actual.get(5));
        for (int i = 6; i < actual.size(); i++) assertArrayEquals(new byte[0], actual.get(i));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32"})
    void sortAndTopKRouteWeightedFirstAndHigherDerivativesThroughStableTies(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(4));
        Tensor weights = Tensor.input(type, Shape.of(4));
        Tensor topWeights = Tensor.input(type, Shape.of(2));
        var outputs = new ArrayList<Tensor>();
        for (boolean descending : List.of(false, true)) {
            Tensor sorted = x.sort(0, descending);
            Tensor first = sorted.mul(sorted).mul(weights).sum().backward().get(x);
            outputs.add(first);
            outputs.add(first.sum().backward().get(x));
        }
        for (boolean sorted : List.of(false, true)) {
            Tensor selected = x.topK(2, 0, true, sorted).values();
            Tensor first = selected.mul(selected).mul(topWeights).sum().backward().get(x);
            outputs.add(first);
            outputs.add(first.sum().backward().get(x));
        }
        List<byte[]> actual = execute(List.of(x, weights, topWeights), outputs,
                List.of(pack(type, 3, 1, 3, 2), pack(type, 1, 2, 4, 8), pack(type, 2, 4)));
        double[][] expected = {
                {24, 2, 48, 8}, {8, 2, 16, 4},
                {6, 16, 12, 16}, {2, 16, 4, 8},
                {12, 0, 24, 0}, {4, 0, 8, 0},
                {12, 0, 24, 0}, {4, 0, 8, 0}
        };
        for (int i = 0; i < expected.length; i++) assertNumbers(type, actual.get(i), expected[i]);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32"})
    void orderingIndicesStillRejectDuplicateScatterTargetsOnOtherAxesOrAfterArithmetic(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2, 2));
        Tensor indices = x.argsort(1);
        List<byte[]> arguments = List.of(pack(type, 1, 2, 3, 4));
        assertNumbers(type, execute(List.of(x), List.of(x.scatterElements(indices, x, -1)), arguments).getFirst(),
                new double[]{1, 2, 3, 4});
        assertThrows(RuntimeException.class, () -> execute(List.of(x),
                List.of(x.scatterElements(indices, x, 0)), arguments));
        assertThrows(RuntimeException.class, () -> execute(List.of(x),
                List.of(x.scatterElements(indices.mul(ScalarValue.int64(0)), x, 1)), arguments));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void argExtremaKeepOriginalIndicesAcrossWideNonLastAxes(DataType type) {
        int width = 513;
        var values = new ArrayList<ScalarValue>(2 * width * 3);
        for (int batch = 0; batch < 2; batch++) {
            for (int i = 0; i < width; i++) {
                values.add(scalar(type, batch == 0 && (i == 37 || i == 400) ? 1 : 2));
                values.add(scalar(type, batch == 0 && (i == 33 || i == 499) ? -1 : -2));
                values.add(batch == 1 || i == 11 || i == 500 ? nan(type, i % 2 == 0) : scalar(type, 0));
            }
        }
        Tensor x = Tensor.input(type, Shape.of(2, width, 3));
        var outputs = new ArrayList<Tensor>();
        for (boolean keep : List.of(false, true)) {
            outputs.add(x.argMin(-2, keep, ArgExtremaTiePolicy.FIRST_INDEX));
            outputs.add(x.argMin(-2, keep, ArgExtremaTiePolicy.LAST_INDEX));
            outputs.add(x.argMax(-2, keep, ArgExtremaTiePolicy.FIRST_INDEX));
            outputs.add(x.argMax(-2, keep, ArgExtremaTiePolicy.LAST_INDEX));
        }
        var actual = execute(List.of(x), outputs, List.of(pack(values)));
        long[][] expected = {
                {37, 0, 11, 0, 0, 0},
                {400, 512, 500, 512, 512, 512},
                {0, 33, 11, 0, 0, 0},
                {512, 499, 500, 512, 512, 512}
        };
        for (int i = 0; i < outputs.size(); i++) {
            assertArrayEquals(longs(expected[i % 4]), actual.get(i), type + " output " + i);
            assertDescriptor(outputs.get(i), DataType.INT64, i < 4 ? Shape.of(2, 3) : Shape.of(2, 1, 3));
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64"})
    void argExtremaCompareIntegerLimitsWithoutFloatingConversion(DataType type) {
        long low = type == DataType.INT64 ? Long.MIN_VALUE : Integer.MIN_VALUE;
        long high = type == DataType.INT64 ? Long.MAX_VALUE : Integer.MAX_VALUE;
        long[] values = {high - 1, high, high, high - 1, low + 1, low, low, low + 1};
        var bytes = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (long value : values) {
            if (type == DataType.INT64) bytes.putLong(value);
            else bytes.putInt(Math.toIntExact(value));
        }
        Tensor x = Tensor.input(type, Shape.of(2, 4));
        var actual = execute(List.of(x), List.of(x.argMin(1),
                x.argMin(1, false, ArgExtremaTiePolicy.LAST_INDEX), x.argMax(1),
                x.argMax(1, false, ArgExtremaTiePolicy.LAST_INDEX)), List.of(bytes.array()));
        assertArrayEquals(longs(0, 1), actual.get(0));
        assertArrayEquals(longs(3, 2), actual.get(1));
        assertArrayEquals(longs(1, 0), actual.get(2));
        assertArrayEquals(longs(2, 3), actual.get(3));
    }

    @ParameterizedTest
    @EnumSource(NarrowInteger.class)
    void narrowIntegerCastsKeepLowBitsAndCanonicalInt32Carriers(NarrowInteger format) {
        var integers = Tensor.input(DataType.INT64, Shape.of(4));
        var floating = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var flags = Tensor.input(DataType.BOOL, Shape.of(4));
        var op = new IndexOperation.NarrowIntegerCast(format);
        var outputs = List.of(integers, floating, flags).stream()
                .map(value -> new TensorProducer(op, List.of(value)).output(0)).toList();
        var expected = new TensorDescriptor(format, Shape.of(4));
        outputs.forEach(output -> assertEquals(expected, output.descriptor()));
        long upper = format.maxValue(), lower = format.minValue();
        var actual = execute(List.of(integers, floating, flags), outputs, List.of(
                longs((1L << 48) + 1, upper + 1, lower - 1, -1),
                pack(DataType.FLOAT32, upper + .75, lower - .75, .75, -.75),
                new byte[]{0, 1, 1, 0}));
        assertArrayEquals(ints(1, (int) lower, (int) upper, format.signed() ? -1 : (int) upper), actual.get(0));
        assertArrayEquals(ints((int) upper, (int) lower, 0, 0), actual.get(1));
        assertArrayEquals(ints(0, 1, 1, 0), actual.get(2));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void argExtremaHandleSingletonAxesAndEmptyOuterDimensions(DataType type) {
        Tensor point = Tensor.input(type, Shape.of(2, 1, 3));
        Tensor empty = Tensor.input(type, Shape.of(0, 9, 3));
        var actual = execute(List.of(point, empty), List.of(point.argMin(1), point.argMax(1),
                empty.argMin(1), empty.argMax(1)), List.of(pack(List.of(nan(type, false),
                        scalar(type, -0.0), scalar(type, 0.0), scalar(type, -2), scalar(type, 2),
                        subnormal(type, true))), new byte[0]));
        assertArrayEquals(longs(0, 0, 0, 0, 0, 0), actual.get(0));
        assertArrayEquals(longs(0, 0, 0, 0, 0, 0), actual.get(1));
        assertArrayEquals(new byte[0], actual.get(2));
        assertArrayEquals(new byte[0], actual.get(3));
    }

    private static List<Tensor> comparisons(Tensor left, Tensor right) {
        return List.of(left.lessThan(right), left.lessOrEqual(right), left.equalTo(right),
                left.notEqualTo(right), left.greaterOrEqual(right), left.greaterThan(right));
    }

    private static boolean compare(int direction, double left, double right) {
        return switch (direction) {
            case 0 -> left < right;
            case 1 -> left <= right;
            case 2 -> left == right;
            case 3 -> left != right;
            case 4 -> left >= right;
            case 5 -> left > right;
            default -> throw new AssertionError(direction);
        };
    }

    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> arguments) {
        StableHloModule module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
        List<byte[]> physical = NativeExecution.execute(module, arguments);
        return module.forwardResults().stream().map(physical::get).toList();
    }

    private static void assertDescriptor(Tensor output, DataType type, Shape shape) {
        assertEquals(Tensor.input(type, shape).descriptor(), output.descriptor());
    }

    private static void assertNumbers(DataType type, byte[] bytes, double... expected) {
        assertEquals(expected.length * (type.bitWidth() / 8), bytes.length);
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        for (int i = 0; i < expected.length; i++) {
            double actual = floatingValue(buffer, type);
            if (Double.isNaN(expected[i])) assertTrue(Double.isNaN(actual), type + " NaN at " + i);
            else assertEquals(expected[i], actual, 0, type + " value at " + i);
        }
    }

    private static ScalarValue scalar(DataType type, double value) {
        return CastValueConversions.convert(ScalarValue.float64(value), type);
    }

    private static ScalarValue subnormal(DataType type, boolean negative) {
        long sign = negative ? 1L << (type.bitWidth() - 1) : 0;
        return raw(type, sign | 1);
    }

    private static ScalarValue nan(DataType type, boolean negative) {
        long bits = switch (type) {
            case FLOAT64 -> negative ? 0xfff8000000000002L : 0x7ff8000000000001L;
            case FLOAT32 -> negative ? 0xffc00002L : 0x7fc00001L;
            case BFLOAT16 -> negative ? 0xffc2 : 0x7fc1;
            case FLOAT16 -> negative ? 0xfe02 : 0x7e01;
            case FLOAT8_E4M3 -> negative ? 0xff : 0x7f;
            case FLOAT8_E5M2 -> negative ? 0xff : 0x7d;
            default -> throw new AssertionError(type);
        };
        return raw(type, bits);
    }

    private static ScalarValue raw(DataType type, long bits) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(Double.longBitsToDouble(bits));
            case FLOAT32 -> ScalarValue.float32(Float.intBitsToFloat((int) bits));
            case BFLOAT16 -> ScalarValue.bfloat16Bits((short) bits);
            case FLOAT16 -> ScalarValue.float16Bits((short) bits);
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits((byte) bits);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits((byte) bits);
            default -> throw new AssertionError(type);
        };
    }

    private static void assertReordered(DataType type, List<ScalarValue> values, long[] indices,
                                        int rowWidth, byte[] actual) {
        byte[] expected = reorder(values, indices, rowWidth);
        assertEquals(expected.length, actual.length);
        var reference = ByteBuffer.wrap(expected).order(ByteOrder.nativeOrder());
        var result = ByteBuffer.wrap(actual).order(ByteOrder.nativeOrder());
        for (int i = 0; i < indices.length; i++) {
            double value = floatingValue(reference, type), observed = floatingValue(result, type);
            if (Double.isNaN(value)) assertTrue(Double.isNaN(observed), type + " NaN at " + i);
            else assertEquals(Double.doubleToRawLongBits(value), Double.doubleToRawLongBits(observed),
                    type + " stored value at " + i);
        }
    }

    private static byte[] reorder(List<ScalarValue> values, long[] indices, int rowWidth) {
        List<ScalarValue> ordered = new ArrayList<>();
        for (int i = 0; i < indices.length; i++) ordered.add(values.get(i / rowWidth * 8 + (int) indices[i]));
        return pack(ordered);
    }

    private static byte[] pack(DataType type, double... values) {
        return pack(Arrays.stream(values).mapToObj(value -> scalar(type, value)).toList());
    }

    private static byte[] pack(List<ScalarValue> values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.size() * (values.getFirst().dataType().bitWidth() / 8))
                .order(ByteOrder.nativeOrder());
        for (ScalarValue value : values) switch (value.dataType()) {
            case FLOAT64 -> buffer.putLong(Double.doubleToRawLongBits(value.float64Value()));
            case FLOAT32 -> buffer.putInt(Float.floatToRawIntBits(value.float32Value()));
            case BFLOAT16 -> buffer.putShort(value.bfloat16Bits());
            case FLOAT16 -> buffer.putShort(value.float16Bits());
            case FLOAT8_E4M3 -> buffer.put(value.float8E4m3Bits());
            case FLOAT8_E5M2 -> buffer.put(value.float8E5m2Bits());
            default -> throw new AssertionError(value.dataType());
        }
        return buffer.array();
    }

    private static byte[] longs(long... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value);
        return buffer.array();
    }

    private static byte[] ints(int... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        buffer.asIntBuffer().put(values);
        return buffer.array();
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
}
