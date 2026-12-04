package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SpatialConvolutionLoweringTest {
    @Test
    void batchedGroupedConvolutionsCombineAsymmetricStridePaddingAndDilation() {
        long[] image2 = {2, 2, 3, 5}, kernel2 = {2, 1, 2, 2};
        Tensor x2 = input(image2), w2 = input(kernel2), b2 = input(2);
        double[] values2 = sequence(60), weights2 = {1, 2, 3, 4, -1, 0, 1, 2}, bias2 = {3, -2};
        Tensor y2 = x2.conv2d(w2, b2, new Conv2dAttrs(2, 2, 1, 1, 2, 2, 2));
        assertArrayEquals(reference(values2, image2, weights2, kernel2, bias2,
                        y2.descriptor().shape().toLongArray(), new long[]{2, 2}, new long[]{1, 1}, new long[]{2, 2}, 2),
                execute(List.of(x2, w2, b2), y2, List.of(bytes(values2), bytes(weights2), bytes(bias2))));

        long[] image3 = {2, 2, 3, 2, 4}, kernel3 = {4, 1, 2, 1, 2};
        Tensor x3 = input(image3), w3 = input(kernel3), b3 = input(4);
        double[] values3 = sequence(96), weights3 = sequence(16), bias3 = {1, -1, 2, -2};
        Tensor y3 = x3.conv3d(w3, b3, new Conv3dAttrs(2, 1, 2, 1, 0, 1, 2, 1, 2, 2));
        assertArrayEquals(reference(values3, image3, weights3, kernel3, bias3,
                        y3.descriptor().shape().toLongArray(), new long[]{2, 1, 2}, new long[]{1, 0, 1}, new long[]{2, 1, 2}, 2),
                execute(List.of(x3, w3, b3), y3, List.of(bytes(values3), bytes(weights3), bytes(bias3))));
    }

    @Test
    void emptyContractionsAndEmptyImagesPreserveBiasAndLiteralPadding() {
        Tensor noChannels = input(1, 0, 2, 2), noWeights = input(2, 0, 1, 1), bias = input(2);
        assertArrayEquals(new double[]{3, 3, 3, 3, -2, -2, -2, -2},
                execute(List.of(noChannels, noWeights, bias), noChannels.conv2d(noWeights, bias, Conv2dAttrs.defaults()),
                        List.of(new byte[0], new byte[0], bytes(3, -2))));
        Tensor emptyImage = input(1, 1, 0, 1), pointWeight = input(1, 1, 1, 1);
        double[] result = execute(List.of(emptyImage, pointWeight),
                emptyImage.conv2d(pointWeight, new Conv2dAttrs(1, 1, 1, 0, 1, 1, 1)),
                List.of(new byte[0], bytes(Double.POSITIVE_INFINITY)));
        assertEquals(2, result.length);
        for (double value : result) assertTrue(Double.isNaN(value));
        Tensor noBatch = input(0, 1, 2, 2);
        assertEquals(0, execute(List.of(noBatch, pointWeight), noBatch.conv2d(pointWeight, Conv2dAttrs.defaults()),
                List.of(new byte[0], bytes(1))).length);
    }

    @Test
    void allFloatingFormatsAndPromotedBiasUseTheOutputWorkType() {
        Tensor x = input(1, 1, 2, 2), w = input(1, 1, 2, 2), bias = input(1);
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor y = x.cast(type).conv2d(w.cast(type), Conv2dAttrs.defaults());
            assertEquals(type, y.descriptor().dataType());
            assertArrayEquals(new double[]{5}, execute(List.of(x, w), y.cast(DataType.FLOAT64),
                    List.of(bytes(1, 2, 3, 4), bytes(1, 0, 0, 1))), type.name());
        }
        Tensor promoted = x.cast(DataType.FLOAT16).conv2d(w.cast(DataType.BFLOAT16), bias, Conv2dAttrs.defaults());
        assertEquals(DataType.FLOAT64, promoted.descriptor().dataType());
        assertArrayEquals(new double[]{30.25}, execute(List.of(x, w, bias), promoted,
                List.of(bytes(1, 2, 3, 4), bytes(1, 2, 3, 4), bytes(0.25))));
    }

    private static double[] reference(double[] image, long[] imageShape, double[] weights, long[] weightShape,
            double[] bias, long[] outputShape, long[] strides, long[] padding, long[] dilation, long groups) {
        int outputCount = 1, kernelCount = 1;
        for (long size : outputShape) outputCount = Math.multiplyExact(outputCount, Math.toIntExact(size));
        for (int axis = 2; axis < weightShape.length; axis++) kernelCount *= Math.toIntExact(weightShape[axis]);
        double[] result = new double[outputCount];
        for (int index = 0; index < result.length; index++) {
            long[] at = coordinates(index, outputShape);
            long group = at[1] / (weightShape[0] / groups);
            double sum = 0;
            boolean first = true;
            for (long channel = 0; channel < weightShape[1]; channel++) {
                for (int kernel = 0; kernel < kernelCount; kernel++) {
                    long[] sample = coordinates(kernel, java.util.Arrays.copyOfRange(weightShape, 2, weightShape.length));
                    long imageIndex = at[0] * imageShape[1] + group * weightShape[1] + channel;
                    boolean valid = true;
                    for (int axis = 0; axis < sample.length; axis++) {
                        long position = at[axis + 2] * strides[axis] - padding[axis] + sample[axis] * dilation[axis];
                        valid &= position >= 0 && position < imageShape[axis + 2];
                        imageIndex = imageIndex * imageShape[axis + 2] + position;
                    }
                    double product = (valid ? image[Math.toIntExact(imageIndex)] : 0)
                            * weights[Math.toIntExact((at[1] * weightShape[1] + channel) * kernelCount + kernel)];
                    sum = first ? product : sum + product;
                    first = false;
                }
            }
            result[index] = sum + bias[Math.toIntExact(at[1])];
        }
        return result;
    }

    private static long[] coordinates(long index, long[] shape) {
        long[] result = new long[shape.length];
        for (int axis = shape.length - 1; axis >= 0; axis--) {
            result[axis] = index % shape[axis];
            index /= shape[axis];
        }
        return result;
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }

    private static double[] sequence(int count) {
        double[] result = new double[count];
        for (int index = 0; index < count; index++) result[index] = index + 1;
        return result;
    }

    private static double[] execute(List<Tensor> inputs, Tensor output, List<byte[]> arguments) {
        byte[] bytes = NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(inputs))), arguments).getFirst();
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] result = new double[bytes.length / Double.BYTES];
        for (int index = 0; index < result.length; index++) result[index] = buffer.getDouble();
        return result;
    }

    private static byte[] bytes(double... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
}
