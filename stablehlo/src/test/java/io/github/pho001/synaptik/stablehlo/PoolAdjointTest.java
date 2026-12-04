package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class PoolAdjointTest {
    @Test
    void overlapDilationPaddingAndCeilKeepTheirHigherOrderAdjoints() {
        checkGeometry(Shape.of(2, 2, 4, 5), new int[]{2, 3}, new int[]{1, 2}, new int[]{1, 1}, new int[]{1, 1});
        checkGeometry(Shape.of(2, 2, 4, 5), new int[]{2, 2}, new int[]{1, 2}, new int[]{1, 1}, new int[]{2, 2});
        checkGeometry(Shape.of(1, 2, 1, 7), new int[]{1, 3}, new int[]{1, 2}, new int[]{0, 1}, new int[]{1, 2});
        checkGeometry(Shape.of(1, 2, 3, 4, 5), new int[]{2, 2, 3}, new int[]{1, 2, 2}, new int[]{1, 1, 1}, new int[]{1, 1, 1});
        checkGeometry(Shape.of(1, 2, 3, 4, 5), new int[]{2, 2, 2}, new int[]{1, 2, 2}, new int[]{1, 1, 1}, new int[]{2, 2, 2});
    }

    private static void checkGeometry(Shape shape, int[] kernel, int[] stride, int[] padding, int[] dilation) {
        Tensor input = Tensor.input(DataType.FLOAT64, shape);
        Tensor pooled = kernel.length == 2
                ? input.maxPool2d(new MaxPool2dAttrs(kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1], true))
                : input.maxPool3d(new MaxPool3dAttrs(kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], dilation[0], dilation[1], dilation[2], true));
        Tensor seed = Tensor.input(DataType.FLOAT64, pooled.descriptor().shape());
        Tensor tangent = Tensor.input(DataType.FLOAT64, shape);
        Tensor first = pooled.mul(seed).sum().backward().get(input);
        Tensor gathered = first.mul(tangent).sum().backward().get(seed);
        Tensor transposedAgain = gathered.mul(seed).sum().backward().get(tangent);
        Tensor quadraticFirst = pooled.mul(pooled).mul(seed).sum().backward().get(input);
        Tensor second = quadraticFirst.sum().backward().get(input);
        Tensor maskDerivative = gathered.sum().backward().get(input);
        int n = Math.toIntExact(shape.elementCount()), m = Math.toIntExact(pooled.descriptor().shape().elementCount());
        double[] values = new double[n], tangents = new double[n], seeds = new double[m];
        for (int i = 0; i < n; i++) {
            values[i] = (i * 7 % 13) - 6; // Repeated finite maxima exercise first-winner ties.
            tangents[i] = i % 5 - 2;
        }
        for (int i = 0; i < m; i++) seeds[i] = i % 3 + 1;
        double[] maxima = new double[m], expectedFirst = new double[n], expectedGather = new double[m];
        double[] expectedQuadratic = new double[n], expectedSecond = new double[n];
        long[] dimensions = shape.toLongArray(), positions = pooled.descriptor().shape().toLongArray();
        int kernelCount = Arrays.stream(kernel).reduce(1, Math::multiplyExact);
        for (int p = 0; p < m; p++) {
            long[] position = coordinates(p, positions);
            int winner = -1;
            double maximum = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < kernelCount; k++) {
                int remainder = k;
                long[] sample = position.clone();
                boolean valid = true;
                for (int axis = kernel.length - 1; axis >= 0; axis--) {
                    sample[axis + 2] = position[axis + 2] * stride[axis] - padding[axis] + remainder % kernel[axis] * dilation[axis];
                    remainder /= kernel[axis];
                    valid &= sample[axis + 2] >= 0 && sample[axis + 2] < dimensions[axis + 2];
                }
                if (!valid) continue;
                int index = 0;
                for (int axis = 0; axis < dimensions.length; axis++) index = Math.toIntExact(index * dimensions[axis] + sample[axis]);
                if (winner < 0 || values[index] > maximum) {
                    winner = index;
                    maximum = values[index];
                }
            }
            maxima[p] = maximum;
            if (winner < 0) continue;
            expectedFirst[winner] += seeds[p];
            expectedGather[p] = tangents[winner];
            expectedQuadratic[winner] += 2 * maximum * seeds[p];
            expectedSecond[winner] += 2 * seeds[p];
        }
        byte[] inputBytes = doubles(values), seedBytes = doubles(seeds), tangentBytes = doubles(tangents);
        var actual = execute(List.of(input, seed, tangent),
                List.of(pooled, first, gathered, transposedAgain, quadraticFirst, second, maskDerivative, input),
                List.of(inputBytes, seedBytes, tangentBytes));
        double[][] expected = {maxima, expectedFirst, expectedGather, expectedFirst, expectedQuadratic, expectedSecond, new double[n], values};
        for (int i = 0; i < expected.length; i++) assertArrayEquals(expected[i], numbers(actual.get(i)), 0.0, "output " + i);
        assertArrayEquals(doubles(values), inputBytes);
        assertArrayEquals(doubles(seeds), seedBytes);
        assertArrayEquals(doubles(tangents), tangentBytes);
    }

    @Test
    void averageWindowsRetainOverlapSumsAndHigherAdjointsAcrossSpatialRanks() {
        checkAverage(Shape.of(2, 2, 7), new int[]{3}, new int[]{2}, new int[]{1}, new int[]{2}, true, false);
        checkAverage(Shape.of(2, 2, 4, 5), new int[]{2, 2}, new int[]{1, 2}, new int[]{1, 1}, new int[]{2, 2}, true, true);
        checkAverage(Shape.of(1, 2, 3, 4, 5), new int[]{2, 2, 2}, new int[]{1, 2, 2}, new int[]{1, 1, 1}, new int[]{2, 2, 2}, true, true);
        checkAverage(Shape.of(1, 1, 2, 2), new int[]{1, 1}, new int[]{3, 3}, new int[]{0, 0}, new int[]{1, 1}, true, false);
        checkAverage(Shape.of(1, 1, 2, 2), new int[]{1, 1}, new int[]{2, 2}, new int[]{3, 3}, new int[]{1, 1}, false, false);
        checkAverage(Shape.of(0, 2, 4, 5), new int[]{2, 2}, new int[]{1, 2}, new int[]{1, 1}, new int[]{1, 1}, false, false);
        checkAverage(Shape.of(1, 1, 0, 2), new int[]{1, 1}, new int[]{1, 1}, new int[]{1, 0}, new int[]{1, 1}, false, false);
        checkAverage(Shape.of(1, 0, 3, 4, 5), new int[]{2, 2, 2}, new int[]{1, 2, 2}, new int[]{1, 1, 1}, new int[]{1, 1, 1}, false, false);
    }

    private static void checkAverage(Shape shape, int[] kernel, int[] stride, int[] padding,
            int[] dilation, boolean ceil, boolean symbolic) {
        Map<Dimension, Long> bindings = new HashMap<>();
        Dimension[] symbolicDimensions = new Dimension[shape.rank()];
        for (int axis = 0; axis < shape.rank(); axis++) {
            symbolicDimensions[axis] = new DynamicDimension("averageAxis" + axis);
            bindings.put(symbolicDimensions[axis], shape.toLongArray()[axis]);
        }
        Shape domain = symbolic ? Shape.ofDimensions(symbolicDimensions) : shape;
        Tensor input = Tensor.input(DataType.FLOAT64, domain);
        Tensor pooled = switch (kernel.length) {
            case 1 -> input.averagePool1d(new AveragePool1dAttrs(kernel[0], stride[0], padding[0], dilation[0], ceil));
            case 2 -> input.averagePool2d(new AveragePool2dAttrs(kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1], ceil));
            case 3 -> input.averagePool3d(new AveragePool3dAttrs(kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], dilation[0], dilation[1], dilation[2], ceil));
            default -> throw new AssertionError(kernel.length);
        };
        Tensor seed = Tensor.input(DataType.FLOAT64, pooled.descriptor().shape());
        Tensor tangent = Tensor.input(DataType.FLOAT64, domain);
        Tensor first = pooled.mul(seed).sum().backward().get(input);
        Tensor gathered = first.mul(tangent).sum().backward().get(seed);
        Tensor transposedAgain = gathered.mul(seed).sum().backward().get(tangent);
        Tensor second = pooled.mul(pooled).mul(seed).sum().backward().get(input).sum().backward().get(input);
        long[] dimensions = shape.toLongArray(), positions = dimensions.clone();
        for (int axis = 0; axis < kernel.length; axis++) {
            long numerator = dimensions[axis + 2] + 2L * padding[axis] - dilation[axis] * (kernel[axis] - 1L) - 1;
            positions[axis + 2] = numerator / stride[axis] + 1 + (ceil && numerator % stride[axis] != 0 ? 1 : 0);
        }
        int n = Math.toIntExact(shape.elementCount()), m = Math.toIntExact(Shape.of(positions).elementCount());
        int count = Arrays.stream(kernel).reduce(1, Math::multiplyExact);
        double[] values = new double[n], tangents = new double[n], seeds = new double[m];
        for (int i = 0; i < n; i++) { values[i] = i % 7 - 3; tangents[i] = i % 5 - 2; }
        for (int i = 0; i < m; i++) seeds[i] = i % 3 + 1;
        double[] expectedFirst = new double[n], expectedGather = new double[m], expectedSecond = new double[n];
        for (int p = 0; p < m; p++) {
            long[] position = coordinates(p, positions);
            int[] contributors = new int[count];
            int validCount = 0;
            for (int k = 0; k < count; k++) {
                long[] sample = position.clone();
                int remainder = k;
                boolean valid = true;
                for (int axis = kernel.length - 1; axis >= 0; axis--) {
                    sample[axis + 2] = position[axis + 2] * stride[axis] - padding[axis] + remainder % kernel[axis] * dilation[axis];
                    remainder /= kernel[axis];
                    valid &= sample[axis + 2] >= 0 && sample[axis + 2] < dimensions[axis + 2];
                }
                if (!valid) continue;
                int index = 0;
                for (int axis = 0; axis < dimensions.length; axis++) index = Math.toIntExact(index * dimensions[axis] + sample[axis]);
                contributors[validCount++] = index;
                expectedFirst[index] += seeds[p] / count;
                expectedGather[p] += tangents[index] / count;
            }
            for (int k = 0; k < validCount; k++)
                expectedSecond[contributors[k]] += 2 * seeds[p] * validCount / ((double) count * count);
        }
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(first, gathered, transposedAgain, second))
                .withInputs(List.of(input, seed, tangent)));
        var actual = NativeExecution.execute(StableHloLowering.lower(graph, symbolic ? new ShapeBindings(bindings) : ShapeBindings.empty()), List.of(doubles(values), doubles(seeds), doubles(tangents)));
        double[][] expected = {expectedFirst, expectedGather, expectedFirst, expectedSecond};
        for (int i = 0; i < expected.length; i++) assertArrayEquals(expected[i], numbers(actual.get(i)), 1e-12, "average output " + i);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT64", "FLOAT32", "BFLOAT16", "FLOAT16", "FLOAT8_E4M3", "FLOAT8_E5M2"})
    void geTiesTreatSignedZerosEquallyAndSupportPromotedAdjoints(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(1, 1, 1, 4));
        MaxPool2dAttrs g = new MaxPool2dAttrs(1, 2, 1, 2, 0, 0, 1, 1, false);
        Tensor pooled = input.maxPool2d(g);
        Tensor seed = Tensor.input(DataType.FLOAT64, pooled.descriptor().shape());
        Tensor tangent = Tensor.input(DataType.FLOAT64, input.descriptor().shape());
        Tensor grad = new TensorProducer(new SpatialOperation.MaxPool2dGrad(g), List.of(input, seed)).output(0);
        Tensor gather = new TensorProducer(new SpatialOperation.MaxPool2dGather(g), List.of(input, tangent)).output(0);
        assertEquals(DataType.FLOAT64, grad.descriptor().dataType());
        assertEquals(DataType.FLOAT64, gather.descriptor().dataType());
        byte[] argument = zerosAndOnes(type);
        var actual = execute(List.of(input, seed, tangent),
                List.of(pooled.cast(DataType.FLOAT64), grad, gather, input),
                List.of(argument, doubles(2, 3), doubles(4, 5, 6, 7)));
        assertArrayEquals(new double[]{0, 1}, numbers(actual.get(0)), 0.0);
        assertArrayEquals(new double[]{2, 0, 3, 0}, numbers(actual.get(1)), 0.0);
        assertArrayEquals(new double[]{4, 6}, numbers(actual.get(2)), 0.0);
        assertArrayEquals(zerosAndOnes(type), actual.get(3));
        assertArrayEquals(zerosAndOnes(type), argument);
    }

    @Test
    void terminalEmptyWindowsDoNotRouteOrGatherContributions() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 2, 2));
        MaxPool2dAttrs g = new MaxPool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true);
        Tensor pooled = input.maxPool2d(g);
        Tensor seed = Tensor.input(DataType.FLOAT64, pooled.descriptor().shape());
        Tensor grad = pooled.mul(seed).sum().backward().get(input);
        Tensor gather = grad.mul(input).sum().backward().get(seed);
        var actual = execute(List.of(input, seed), List.of(grad, gather), List.of(doubles(1, 2, 3, 4), doubles(2, 3, 4, 5)));
        assertArrayEquals(new double[]{2, 0, 0, 0}, numbers(actual.get(0)), 0.0);
        assertArrayEquals(new double[]{1, 0, 0, 0}, numbers(actual.get(1)), 0.0);
    }

    @Test
    void emptyDomainsHaveTypedZeroAdjointsInBothSpatialRanks() {
        Tensor image = Tensor.input(DataType.FLOAT32, Shape.of(0, 2, 3, 4));
        Tensor volume = Tensor.input(DataType.FLOAT64, Shape.of(1, 0, 3, 4, 5));
        Tensor imagePool = image.maxPool2d(new MaxPool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false));
        Tensor volumePool = volume.maxPool3d(new MaxPool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        var actual = execute(List.of(image, volume), List.of(imagePool, volumePool,
                imagePool.sum().backward().get(image), volumePool.sum().backward().get(volume)), List.of(new byte[0], new byte[0]));
        for (byte[] result : actual) assertArrayEquals(new byte[0], result);
    }

    @Test
    void entirelyPaddedWindowsHaveZeroGatherEvenWithNoInputStorage() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 0, 2));
        MaxPool2dAttrs g = new MaxPool2dAttrs(1, 1, 1, 1, 1, 0, 1, 1, false);
        Tensor pooled = input.maxPool2d(g);
        Tensor seed = Tensor.input(DataType.FLOAT64, pooled.descriptor().shape());
        Tensor tangent = Tensor.input(DataType.FLOAT64, input.descriptor().shape());
        Tensor grad = new TensorProducer(new SpatialOperation.MaxPool2dGrad(g), List.of(input, seed)).output(0);
        Tensor gather = new TensorProducer(new SpatialOperation.MaxPool2dGather(g), List.of(input, tangent)).output(0);
        var actual = execute(List.of(input, seed, tangent), List.of(pooled, grad, gather),
                List.of(new byte[0], doubles(1, 2, 3, 4), new byte[0]));
        assertArrayEquals(new double[]{Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY}, numbers(actual.get(0)), 0.0);
        assertArrayEquals(new byte[0], actual.get(1));
        assertArrayEquals(new double[4], numbers(actual.get(2)), 0.0);
    }

    private static long[] coordinates(long index, long[] shape) {
        long[] result = new long[shape.length];
        for (int axis = shape.length - 1; axis >= 0; axis--) {
            result[axis] = index % shape[axis];
            index /= shape[axis];
        }
        return result;
    }

    private static byte[] zerosAndOnes(DataType type) {
        ByteBuffer bytes = ByteBuffer.allocate(switch (type) {
            case FLOAT64 -> 32;
            case FLOAT32 -> 16;
            case BFLOAT16, FLOAT16 -> 8;
            case FLOAT8_E4M3, FLOAT8_E5M2 -> 4;
            default -> throw new IllegalArgumentException();
        }).order(ByteOrder.nativeOrder());
        for (double value : new double[]{-0.0, 0.0, 1, 1}) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case BFLOAT16 -> bytes.putShort(ScalarValue.bfloat16((float) value).bfloat16Bits());
                case FLOAT16 -> bytes.putShort(ScalarValue.float16((float) value).float16Bits());
                case FLOAT8_E4M3 -> bytes.put(ScalarValue.float8E4m3((float) value).float8E4m3Bits());
                case FLOAT8_E5M2 -> bytes.put(ScalarValue.float8E5m2((float) value).float8E5m2Bits());
                default -> throw new IllegalArgumentException();
            }
        }
        return bytes.array();
    }

    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> arguments) {
        return NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs))), arguments);
    }

    private static byte[] doubles(double... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }

    private static double[] numbers(byte[] bytes) {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] values = new double[bytes.length / Double.BYTES];
        for (int i = 0; i < values.length; i++) values[i] = buffer.getDouble();
        return values;
    }
}
