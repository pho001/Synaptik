package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class ConvolutionAdjointTest {
    @Test
    void grouped2dAdjointsAndMixedHessiansRespectStrideRemaindersAndDilation() {
        verify(new Geometry(new long[]{2, 4, 4, 5}, new long[]{6, 2, 2, 2},
                new long[]{2, 3}, new long[]{1, 2}, new long[]{2, 1}, 2));
    }

    @Test
    void ungroupedWeightAdjointContractsTheWholeOriginalBatch() {
        verify(new Geometry(new long[]{3, 2, 3, 4}, new long[]{3, 2, 2, 2},
                new long[]{2, 1}, new long[]{0, 1}, new long[]{1, 2}, 1));
    }

    @Test
    void grouped3dAdjointsAndHigherDerivativesUseOriginalSpatialTargets() {
        verify(new Geometry(new long[]{2, 4, 3, 3, 4}, new long[]{4, 2, 2, 2, 2},
                new long[]{2, 1, 3}, new long[]{1, 0, 2}, new long[]{2, 1, 2}, 2));
    }

    @Test
    void emptyBatchFeaturesSpatialInputsAndOutputProduceEmptySums() {
        verify(new Geometry(new long[]{0, 2, 3, 3}, new long[]{4, 2, 2, 2},
                new long[]{1, 1}, new long[]{0, 0}, new long[]{1, 1}, 1));
        verify(new Geometry(new long[]{1, 0, 2, 2}, new long[]{2, 0, 1, 1},
                new long[]{1, 1}, new long[]{0, 0}, new long[]{1, 1}, 1));
        verify(new Geometry(new long[]{1, 1, 0, 2}, new long[]{1, 1, 1, 1},
                new long[]{1, 1}, new long[]{1, 1}, new long[]{1, 1}, 1));
        verify(new Geometry(new long[]{1, 2, 2, 2}, new long[]{0, 2, 1, 1},
                new long[]{1, 1}, new long[]{0, 0}, new long[]{1, 1}, 1));
    }

    @Test
    void oneDimensionalCompositionKeepsUnvisitedInputCoordinatesZero() {
        Tensor x = input(1, 1, 5), w = input(1, 1, 2), g = input(1, 1, 3);
        Tensor y = x.conv1d(w, new Conv1dAttrs(2, 1, 2, 1));
        var first = y.mul(g).sum().backward();
        Tensor dx = first.get(x), dw = first.get(w);
        var actual = execute(List.of(x, w, g), List.of(y, dx, dw, dx.sum().backward().get(w)),
                List.of(new double[]{1, 2, 3, 4, 5}, new double[]{2, 3}, new double[]{1, 2, 4}));
        assertArrayEquals(new double[]{6, 16, 8}, actual.get(0), 0);
        assertArrayEquals(new double[]{0, 7, 0, 14, 0}, actual.get(1), 0);
        assertArrayEquals(new double[]{20, 10}, actual.get(2), 0);
        assertArrayEquals(new double[]{6, 3}, actual.get(3), 0);
    }

    @Test
    void allFloatingAdjointsAndMixedDtypesRetainTheirTypedPrimalDomains() {
        Tensor source = input(1, 1, 2, 2), kernel = input(1, 1, 2, 2), bias = input(1);
        var outputs = new ArrayList<Tensor>();
        var expected = new ArrayList<double[]>();
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor x = source.cast(type), w = kernel.cast(type);
            Tensor y = x.conv2d(w, Conv2dAttrs.defaults());
            Tensor half = Tensor.scalar(ScalarValue.float64(.5)).cast(y.descriptor().dataType());
            var first = y.mul(y).sum().mul(half).backward();
            Tensor dx = first.get(x), dw = first.get(w);
            assertEquals(type, dx.descriptor().dataType());
            assertEquals(type, dw.descriptor().dataType());
            outputs.add(dx.cast(DataType.FLOAT64));
            outputs.add(dw.cast(DataType.FLOAT64));
            outputs.add(dx.sum().backward().get(x).cast(DataType.FLOAT64));
            outputs.add(dx.sum().backward().get(w).cast(DataType.FLOAT64));
            expected.add(new double[]{2, 0, 0, 2});
            expected.add(new double[]{2, 2, 2, 2});
            expected.add(new double[]{2, 0, 0, 2});
            expected.add(new double[]{4, 4, 4, 4});
        }
        Tensor lowX = source.cast(DataType.FLOAT16), lowW = kernel.cast(DataType.BFLOAT16);
        Tensor promoted = lowX.conv2d(lowW, bias, Conv2dAttrs.defaults());
        var mixed = promoted.sum().backward();
        assertEquals(DataType.FLOAT64, promoted.descriptor().dataType());
        assertEquals(DataType.FLOAT16, mixed.get(lowX).descriptor().dataType());
        assertEquals(DataType.BFLOAT16, mixed.get(lowW).descriptor().dataType());
        outputs.add(mixed.get(lowX).cast(DataType.FLOAT64));
        outputs.add(mixed.get(lowW).cast(DataType.FLOAT64));
        outputs.add(mixed.get(bias));
        expected.add(new double[]{1, 0, 0, 1});
        expected.add(new double[]{1, 1, 1, 1});
        expected.add(new double[]{1});
        var actual = execute(List.of(source, kernel, bias), outputs,
                List.of(new double[]{1, 1, 1, 1}, new double[]{1, 0, 0, 1}, new double[]{0.25}));
        for (int index = 0; index < expected.size(); index++) {
            assertArrayEquals(expected.get(index), actual.get(index), 0, "typed output " + index);
        }
    }

    private static void verify(Geometry geometry) {
        Tensor x = input(geometry.image()), w = input(geometry.kernel());
        Tensor bias = input(geometry.kernel()[0]), g = input(geometry.output());
        Tensor h = input(geometry.image()), k = input(geometry.kernel());
        Tensor y = geometry.apply(x, w, bias);
        var first = y.mul(g).sum().backward();
        Tensor dx = first.get(x), dw = first.get(w);
        var inputAdjointVjp = dx.mul(h).sum().backward();
        var weightAdjointVjp = dw.mul(k).sum().backward();
        Tensor quadraticDx = y.mul(y).sum().mul(0.5).backward().get(x);
        var hessian = quadraticDx.mul(h).sum().backward();
        List<Tensor> outputs = List.of(y, dx, dw, first.get(bias),
                inputAdjointVjp.get(g), inputAdjointVjp.get(w),
                weightAdjointVjp.get(x), weightAdjointVjp.get(g), hessian.get(x), hessian.get(w));
        double[] xv = values(count(geometry.image()), 1), wv = values(count(geometry.kernel()), 2);
        double[] bv = values(Math.toIntExact(geometry.kernel()[0]), 3), gv = values(count(geometry.output()), 4);
        double[] hv = values(xv.length, 5), kv = values(wv.length, 6);
        Reference primal = reference(geometry, xv, wv, bv, gv);
        double[] noBias = new double[bv.length];
        Reference hForward = reference(geometry, hv, wv, noBias, gv);
        Reference kForward = reference(geometry, xv, kv, noBias, gv);
        Reference hessianInput = reference(geometry, xv, wv, noBias, hForward.output());
        Reference mixedFirst = reference(geometry, hv, wv, noBias, primal.output());
        Reference mixedSecond = reference(geometry, xv, wv, noBias, hForward.output());
        double[] mixed = mixedFirst.weightGradient().clone();
        for (int index = 0; index < mixed.length; index++) mixed[index] += mixedSecond.weightGradient()[index];
        List<double[]> expected = List.of(primal.output(), primal.inputGradient(), primal.weightGradient(), primal.biasGradient(),
                hForward.output(), hForward.weightGradient(), kForward.inputGradient(), kForward.output(),
                hessianInput.inputGradient(), mixed);
        var actual = execute(List.of(x, w, bias, g, h, k), outputs, List.of(xv, wv, bv, gv, hv, kv));
        for (int index = 0; index < expected.size(); index++) {
            assertArrayEquals(expected.get(index), actual.get(index), 1e-9, "output " + index);
        }
    }

    /** Independent scalar loops visit only real primal contributions, never padded products. */
    private static Reference reference(Geometry geometry, double[] image, double[] weights, double[] bias, double[] gradient) {
        long[] imageShape = geometry.image(), kernelShape = geometry.kernel(), outputShape = geometry.output();
        long[] kernelSpatial = Arrays.copyOfRange(kernelShape, 2, kernelShape.length);
        int kernelCount = count(kernelSpatial);
        double[] output = new double[count(outputShape)], dx = new double[image.length], dw = new double[weights.length];
        double[] db = new double[bias.length];
        for (int index = 0; index < output.length; index++) {
            long[] at = coordinates(index, outputShape);
            long group = at[1] / (kernelShape[0] / geometry.groups());
            output[index] = bias[Math.toIntExact(at[1])];
            db[Math.toIntExact(at[1])] += gradient[index];
            for (long channel = 0; channel < kernelShape[1]; channel++) {
                for (int kernel = 0; kernel < kernelCount; kernel++) {
                    long[] sample = coordinates(kernel, kernelSpatial);
                    long imageIndex = at[0] * imageShape[1] + group * kernelShape[1] + channel;
                    boolean valid = true;
                    for (int axis = 0; axis < sample.length; axis++) {
                        long position = at[axis + 2] * geometry.strides()[axis] - geometry.padding()[axis]
                                + sample[axis] * geometry.dilation()[axis];
                        valid &= position >= 0 && position < imageShape[axis + 2];
                        imageIndex = imageIndex * imageShape[axis + 2] + position;
                    }
                    if (!valid) continue;
                    int xi = Math.toIntExact(imageIndex);
                    int wi = Math.toIntExact((at[1] * kernelShape[1] + channel) * kernelCount + kernel);
                    output[index] += image[xi] * weights[wi];
                    dx[xi] += gradient[index] * weights[wi];
                    dw[wi] += image[xi] * gradient[index];
                }
            }
        }
        return new Reference(output, dx, dw, db);
    }

    private record Reference(double[] output, double[] inputGradient, double[] weightGradient, double[] biasGradient) {}

    private record Geometry(long[] image, long[] kernel, long[] strides, long[] padding, long[] dilation, long groups) {
        long[] output() {
            long[] shape = image.clone();
            shape[1] = kernel[0];
            for (int axis = 0; axis < strides.length; axis++) {
                long effective = (kernel[axis + 2] - 1) * dilation[axis] + 1;
                shape[axis + 2] = Math.max(0, Math.floorDiv(image[axis + 2] + 2 * padding[axis] - effective, strides[axis]) + 1);
            }
            return shape;
        }

        Tensor apply(Tensor x, Tensor w, Tensor bias) {
            if (strides.length == 2) {
                return x.conv2d(w, bias, new Conv2dAttrs(strides[0], strides[1], padding[0], padding[1],
                        dilation[0], dilation[1], groups));
            }
            return x.conv3d(w, bias, new Conv3dAttrs(strides[0], strides[1], strides[2], padding[0], padding[1], padding[2],
                    dilation[0], dilation[1], dilation[2], groups));
        }
    }

    private static long[] coordinates(long index, long[] shape) {
        long[] coordinates = new long[shape.length];
        for (int axis = shape.length - 1; axis >= 0; axis--) {
            coordinates[axis] = index % shape[axis];
            index /= shape[axis];
        }
        return coordinates;
    }

    private static int count(long[] shape) {
        int count = 1;
        for (long size : shape) count = Math.multiplyExact(count, Math.toIntExact(size));
        return count;
    }

    private static double[] values(int count, int salt) {
        double[] values = new double[count];
        for (int index = 0; index < count; index++) values[index] = ((index * (salt * 2 + 1) + salt) % 17 - 8) / 4.0;
        return values;
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }

    private static List<double[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<double[]> arguments) {
        var captured = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        List<byte[]> result = NativeExecution.execute(StableHloLowering.lower(captured), arguments.stream().map(ConvolutionAdjointTest::bytes).toList());
        var decoded = new ArrayList<double[]>(result.size());
        for (byte[] bytes : result) {
            ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
            double[] values = new double[bytes.length / Double.BYTES];
            for (int index = 0; index < values.length; index++) values[index] = buffer.getDouble();
            decoded.add(values);
        }
        return decoded;
    }

    private static byte[] bytes(double[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
}
