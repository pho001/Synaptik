package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.DescriptorPool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolReduction;
import io.github.pho001.synaptik.tensor.operation.Window2dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SpatialWindowLoweringTest {
    @Test
    void dilatedCeilColumnsKeepBatchChannelKernelAndPositionOrder() {
        Tensor image = Tensor.input(DataType.FLOAT64, Shape.of(2, 2, 3, 4));
        Window2dAttrs window = new Window2dAttrs(2, 2, 2, 3, 1, 1, 2, 1, true);
        Tensor columns = image.unfold2d(window, ScalarValue.float64(-7));
        double[] input = new double[48], expectedColumns = new double[96], expectedFold = new double[48];
        for (int i = 0; i < input.length; i++) input[i] = i + 1;
        int column = 0;
        for (int batch = 0; batch < 2; batch++) {
            for (int channel = 0; channel < 2; channel++) {
                for (int ky = 0; ky < 2; ky++) {
                    for (int kx = 0; kx < 2; kx++) {
                        for (int py = 0; py < 2; py++) {
                            for (int px = 0; px < 3; px++) {
                                int y = py * 2 + ky * 2 - 1, x = px * 3 + kx - 1;
                                if (y < 0 || y >= 3 || x < 0 || x >= 4) expectedColumns[column++] = -7;
                                else {
                                    int source = ((batch * 2 + channel) * 3 + y) * 4 + x;
                                    expectedColumns[column++] = input[source];
                                    expectedFold[source] += input[source];
                                }
                            }
                        }
                    }
                }
            }
        }
        List<byte[]> result = execute(image, List.of(columns, columns.fold2d(image.descriptor().shape(), window)), doubles(input));
        assertArrayEquals(doubles(expectedColumns), result.get(0));
        assertArrayEquals(doubles(expectedFold), result.get(1));
    }

    @Test
    void axisOverlapAddsInSourceWindowOrderRatherThanOffsetOrder() {
        Tensor columns = Tensor.input(DataType.FLOAT64, Shape.of(3, 3));
        assertArrayEquals(doubles(0, 0, 1, 0, 0), execute(columns, List.of(columns.foldAxis(0, 5, 1)),
                doubles(0, 0, 1e16, 0, -1e16, 0, 1, 0, 0)).getFirst());
    }

    @Test
    void maximaUseNativeNanClassificationWithoutPayloadPromises() {
        Tensor volume = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 1, 1, 4));
        Tensor maximum = volume.maxPool3d(new MaxPool3dAttrs(1, 1, 4, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
        byte[] result = execute(volume, List.of(maximum), ints(0x80000000, 0x7fc00123, 0xffc00456, 0)).getFirst();
        assertTrue(Float.isNaN(ByteBuffer.wrap(result).order(ByteOrder.nativeOrder()).getFloat()));
        Tensor low = Tensor.input(DataType.FLOAT8_E4M3, Shape.of(1, 1, 1, 2));
        byte[] lowResult = execute(low, List.of(low.maxPool2d(
                new MaxPool2dAttrs(1, 2, 1, 1, 0, 0, 1, 1, false))), new byte[]{(byte) 0xff, 0x7f}).getFirst();
        assertTrue((lowResult[0] & 0x7f) == 0x7f);
    }

    @Test
    void volumeAverageCountsPositivePaddingButMaximumIgnoresIt() {
        Tensor volume = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 1, 1, 2));
        Tensor average = volume.averagePool3d(new AveragePool3dAttrs(1, 1, 2, 1, 1, 1, 0, 0, 1, 1, 1, 1, false));
        Tensor maximum = volume.maxPool3d(new MaxPool3dAttrs(1, 1, 2, 1, 1, 1, 0, 0, 1, 1, 1, 1, false));
        List<byte[]> result = execute(volume, List.of(average, maximum), doubles(-0.0, -0.0));
        assertArrayEquals(doubles(0.0, -0.0, 0.0), result.get(0));
        assertArrayEquals(doubles(-0.0, -0.0, -0.0), result.get(1));
    }

    @Test
    void descriptorCeilAverageCountsDeclaredPaddingButNotItsTrailingExtension() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 2, 6));
        var axes = List.of(new PoolAxis(6, 4, 1, 1, 1));
        Tensor include = descriptorPool(input, axes, PoolPadding.EXPLICIT, true, PoolReduction.AVERAGE_INCLUDE_PADDING);
        Tensor exclude = descriptorPool(input, axes, PoolPadding.EXPLICIT, true, PoolReduction.AVERAGE_EXCLUDE_PADDING);
        double extra = 0x1p-30;
        List<byte[]> output = execute(input, List.of(include, exclude),
                doubles(1, 2, 3, 4, 5, 6 + extra, -1, -2, -3, -4, -5, -6));
        assertArrayEquals(doubles(2.5, (15 + extra) / 4, -2.5, -3.75), output.get(0));
        assertArrayEquals(doubles(3, (15 + extra) / 3, -3, -5), output.get(1));
    }

    @Test
    void descriptorSamePoolingSplitsOddDilatedPaddingAndCountsBothAxes() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 2, 4));
        var axes = List.of(new PoolAxis(2, 1, 1, 0, 0), new PoolAxis(2, 2, 2, 0, 0));
        Tensor upperMax = descriptorPool(input, axes, PoolPadding.SAME_UPPER, false, PoolReduction.MAX);
        Tensor lowerMax = descriptorPool(input, axes, PoolPadding.SAME_LOWER, false, PoolReduction.MAX);
        Tensor include = descriptorPool(input, axes, PoolPadding.SAME_UPPER, false, PoolReduction.AVERAGE_INCLUDE_PADDING);
        Tensor exclude = descriptorPool(input, axes, PoolPadding.SAME_LOWER, false, PoolReduction.AVERAGE_EXCLUDE_PADDING);
        List<byte[]> output = execute(input, List.of(upperMax, lowerMax, include, exclude),
                doubles(-1, -2, -3, -4, -5, -6, -7, -8));
        assertArrayEquals(doubles(-1, -3, -5, -7), output.get(0));
        assertArrayEquals(doubles(-2, -2, -2, -2), output.get(1));
        assertArrayEquals(doubles(-4, -2.5, -3, -1.75), output.get(2));
        assertArrayEquals(doubles(-2, -3, -4, -5), output.get(3));
    }

    @Test
    void descriptorValidMaximumPropagatesNanAndAllowsAnEmptyOutput() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 2));
        Tensor maximum = descriptorPool(input, List.of(new PoolAxis(2, 1, 1, 0, 0)),
                PoolPadding.VALID, false, PoolReduction.MAX);
        Tensor empty = descriptorPool(input, List.of(new PoolAxis(2, 1, 2, 0, 0)),
                PoolPadding.VALID, false, PoolReduction.MAX);
        List<byte[]> output = execute(input, List.of(maximum, empty), doubles(-0.0, Double.NaN));
        assertTrue(Double.isNaN(ByteBuffer.wrap(output.get(0)).order(ByteOrder.nativeOrder()).getDouble()));
        assertArrayEquals(new byte[0], output.get(1));
    }

    @Test
    void descriptorStridedMaximumKeepsDilatedOffsetsAndDropsTrailingCells() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 3, 7));
        Tensor maximum = descriptorPool(input, List.of(new PoolAxis(2, 1, 2, 0, 0), new PoolAxis(2, 2, 1, 0, 0)),
                PoolPadding.VALID, false, PoolReduction.MAX);
        List<byte[]> output = execute(input, List.of(maximum), doubles(
                -7, -4, -9, -2, -5, -6, 100,
                40, 41, 42, 43, 44, 45, 100,
                -3, -8, -1, -5, -7, -9, 100));
        assertArrayEquals(doubles(-3, -1, -5), output.getFirst());
    }

    private static Tensor descriptorPool(Tensor input, List<PoolAxis> axes, PoolPadding padding,
            boolean ceil, PoolReduction reduction) {
        return new TensorProducer(new DescriptorPool(axes, padding, ceil, reduction), List.of(input)).output(0);
    }

    private static List<byte[]> execute(Tensor input, List<Tensor> outputs, byte[] argument) {
        return NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(input)))), List.of(argument));
    }

    private static byte[] doubles(double... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }

    private static byte[] ints(int... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int value : values) bytes.putInt(value);
        return bytes.array();
    }
}
