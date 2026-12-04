package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ReductionPrecisionRegressionTest {
    @Test void statisticsKeepCenteredInformationThroughCorrectionAndHigherDerivatives() {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
            Tensor x = Tensor.input(type, Shape.of(2));
            double offset = type == DataType.FLOAT16 ? 2048 : 256;
            Tensor variance = x.variance(0), std = x.standardDeviation(0);
            Tensor correctedVariance = x.variance(new int[]{0}, false, 1);
            Tensor correctedStd = x.standardDeviation(new int[]{0}, false, 1);
            Tensor gradient = variance.backward().get(x);
            Tensor hessianRow = gradient.select(0, 0).backward().get(x);
            var actual = execute(List.of(x), List.of(variance, gradient, std, std.backward().get(x),
                    correctedVariance, correctedVariance.backward().get(x), correctedStd,
                    correctedStd.backward().get(x), hessianRow), List.of(pack(type, offset, offset + 2)));
            assertArrayEquals(new double[]{1}, doubles(actual.get(0)), 0, type.toString());
            assertArrayEquals(new double[]{-1, 1}, doubles(actual.get(1)), 0, type.toString());
            assertArrayEquals(new double[]{1}, doubles(actual.get(2)), 0, type.toString());
            assertArrayEquals(new double[]{-.5, .5}, doubles(actual.get(3)), 0, type.toString());
            assertArrayEquals(new double[]{2}, doubles(actual.get(4)), 0, type.toString());
            assertArrayEquals(new double[]{-2, 2}, doubles(actual.get(5)), 0, type.toString());
            double tolerance = switch (type) {
                case FLOAT64 -> 1e-12;
                case FLOAT32 -> 2e-6;
                case FLOAT16 -> .002;
                case BFLOAT16 -> .01;
                default -> throw new AssertionError(type);
            };
            assertArrayEquals(new double[]{Math.sqrt(2)}, doubles(actual.get(6)), tolerance, type.toString());
            assertArrayEquals(new double[]{-1 / Math.sqrt(2), 1 / Math.sqrt(2)}, doubles(actual.get(7)), tolerance, type.toString());
            assertArrayEquals(new double[]{.5, -.5}, doubles(actual.get(8)), 0, type.toString());
        }
    }

    @Test void halfMeanCountsDoNotOverflowAfterSymbolicSpecialization() {
        var n = new DynamicDimension("N");
        Tensor x = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(n));
        Tensor loss = x.mean().mul(ScalarValue.float16(64));
        Tensor gradient = loss.backward().get(x);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(loss.cast(DataType.FLOAT64),
                gradient.cast(DataType.FLOAT64).min(), gradient.cast(DataType.FLOAT64).max())).withInputs(List.of(x)));
        var module = StableHloLowering.lower(captured, new ShapeBindings(Map.of(n, 65536L)));
        double[] values = new double[65536];
        Arrays.fill(values, 1);
        var actual = NativeExecution.execute(module, List.of(pack(DataType.FLOAT16, values)));
        assertArrayEquals(new double[]{64}, doubles(actual.get(0)), 0);
        assertArrayEquals(new double[]{1.0 / 1024}, doubles(actual.get(1)), 0);
        assertArrayEquals(new double[]{1.0 / 1024}, doubles(actual.get(2)), 0);
    }

    @Test void largeHalfMaskedMeanPreservesEveryActiveGradientAndExcludesNanPadding() {
        int extent = 65536;
        Tensor x = Tensor.input(DataType.FLOAT16, Shape.of(2, extent));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, extent));
        double[] values = new double[2 * extent];
        Arrays.fill(values, 1);
        Arrays.fill(values, extent + extent / 2, values.length, Double.NaN);
        byte[] valid = new byte[values.length];
        Arrays.fill(valid, 0, extent + extent / 2, (byte) 1);
        Tensor loss = x.mean(1, mask).sum().mul(ScalarValue.float16(64));
        var actual = execute(List.of(x, mask), List.of(loss, loss.backward().get(x)),
                List.of(pack(DataType.FLOAT16, values), valid));
        assertArrayEquals(new double[]{128}, doubles(actual.get(0)), 0);
        double[] gradient = doubles(actual.get(1));
        for (int i = 0; i < gradient.length; i++) {
            double expected = i < extent ? 1.0 / 1024 : i < extent + extent / 2 ? 1.0 / 512 : 0;
            assertEquals(expected, gradient[i], 0);
        }
    }

    @Test void broadcastMaskSupportsHigherDerivativesWithoutReadingInactiveNanValues() {
        Tensor x = Tensor.input(DataType.FLOAT16, Shape.of(2, 3));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(3));
        Tensor means = x.mean(1, mask), loss = means.mul(means).sum();
        Tensor gradient = loss.backward().get(x);
        Tensor hessianRow = gradient.select(0, 0).select(0, 0).backward().get(x);
        var actual = execute(List.of(x, mask), List.of(means, gradient, hessianRow),
                List.of(pack(DataType.FLOAT16, 1, Double.NaN, 3, 2, Double.NaN, 4), new byte[]{1, 0, 1}));
        assertArrayEquals(new double[]{2, 3}, doubles(actual.get(0)), 0);
        assertArrayEquals(new double[]{2, 0, 2, 3, 0, 3}, doubles(actual.get(1)), 0);
        assertArrayEquals(new double[]{.5, 0, .5, 0, 0, 0}, doubles(actual.get(2)), 0);
    }

    @Test void allMaskedAndEmptyDomainsRetainTheirExistingMeanConventions() {
        Tensor x = Tensor.input(DataType.FLOAT16, Shape.of(2, 3));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, 3));
        Tensor means = x.mean(1, mask);
        var masked = execute(List.of(x, mask), List.of(means, means.sum().backward().get(x)),
                List.of(pack(DataType.FLOAT16, 1, Double.NaN, 3, Double.NaN, Double.NaN, Double.NaN),
                        new byte[]{1, 0, 1, 0, 0, 0}));
        double[] forward = doubles(masked.get(0));
        assertEquals(2, forward[0], 0);
        assertTrue(Double.isNaN(forward[1]));
        assertArrayEquals(new double[]{.5, 0, .5, 0, 0, 0}, doubles(masked.get(1)), 0);
        Tensor empty = Tensor.input(DataType.FLOAT16, Shape.of(2, 0));
        Tensor emptyMeans = empty.mean(1);
        var result = execute(List.of(empty), List.of(emptyMeans, emptyMeans.sum().backward().get(empty)), List.of(new byte[0]));
        assertArrayEquals(new double[]{Double.NaN, Double.NaN}, doubles(result.get(0)));
        assertArrayEquals(new double[0], doubles(result.get(1)));
    }

    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> values) {
        List<Tensor> published = outputs.stream().map(value -> value.cast(DataType.FLOAT64)).toList();
        var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(published).withInputs(inputs)));
        return NativeExecution.execute(module, values);
    }

    private static byte[] pack(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(Math.multiplyExact(values.length, type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            ScalarValue scalar = CastValueConversions.convert(ScalarValue.float64(value), type);
            switch (type) {
                case FLOAT16 -> bytes.putShort(scalar.float16Bits());
                case BFLOAT16 -> bytes.putShort(scalar.bfloat16Bits());
                case FLOAT32 -> bytes.putFloat(scalar.float32Value());
                case FLOAT64 -> bytes.putDouble(scalar.float64Value());
                default -> throw new AssertionError(type);
            }
        }
        return bytes.array();
    }

    private static double[] doubles(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        double[] values = new double[buffer.remaining()];
        buffer.get(values);
        return values;
    }
}
