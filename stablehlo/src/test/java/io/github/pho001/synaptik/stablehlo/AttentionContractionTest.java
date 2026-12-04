package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class AttentionContractionTest {
    @Test
    void attentionPreservesMixedAndSecondDerivativesThroughFiniteContractions() {
        Tensor q = input(1, 1), k = input(2, 1), v = input(2, 1);
        Tensor y = q.scaledDotProductAttention(k, v);
        Tensor loss = y.mul(y).sum();
        var first = loss.backward();
        var second = first.get(q).sum().backward();
        var result = execute(List.of(q, k, v),
                List.of(loss, first.get(q), first.get(k), first.get(v), second.get(k), second.get(q)),
                List.of(doubles(0), doubles(-1, 1), doubles(2, 4)));
        assertArrayEquals(new double[]{9}, readDoubles(result.get(0)), 1e-12);
        assertArrayEquals(new double[]{6}, readDoubles(result.get(1)), 1e-12);
        assertArrayEquals(new double[]{0, 0}, readDoubles(result.get(2)), 1e-12);
        assertArrayEquals(new double[]{3, 3}, readDoubles(result.get(3)), 1e-12);
        assertArrayEquals(new double[]{-3, 3}, readDoubles(result.get(4)), 1e-12);
        assertArrayEquals(new double[]{2}, readDoubles(result.get(5)), 1e-12);
    }

    @Test
    void attentionAppliesScoreScaleBeforeGradientContractionsToAvoidOverflow() {
        Tensor q = input(1, 1), k = input(2, 1), v = input(2, 1);
        var parameters = new ScaledDotProductAttentionParameters(Optional.of(ScalarValue.float64(1e-100)), false);
        var gradients = q.scaledDotProductAttention(k, v, parameters).mul(1e10).sum().backward();
        var result = execute(List.of(q, k, v),
                List.of(gradients.get(q), gradients.get(k), gradients.get(v)),
                List.of(doubles(0), doubles(-1e300, 1e300), doubles(-1, 1)));
        assertArrayEquals(new double[]{1e210}, readDoubles(result.get(0)), 1e196);
        assertArrayEquals(new double[]{0, 0}, readDoubles(result.get(1)), 0);
        assertArrayEquals(new double[]{5e9, 5e9}, readDoubles(result.get(2)), 0);
    }

    @Test
    void attentionBackwardDistinguishesUnderflowedWeightsFromFalseMaskWithSpecialValues() {
        Tensor q = input(1, 1), k = input(2, 1), v = input(2, 1);
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(1, 2));
        for (boolean masked : List.of(false, true)) {
            Tensor y = masked ? q.scaledDotProductAttention(k, v, mask) : q.scaledDotProductAttention(k, v);
            for (double cotangent : new double[]{0, 1}) {
                var gradients = y.mul(cotangent).sum().backward();
                var inputs = masked ? List.of(q, k, v, mask) : List.of(q, k, v);
                var values = masked
                        ? List.of(doubles(1), doubles(0, -1000), doubles(2, Double.POSITIVE_INFINITY), new byte[]{1, 0})
                        : List.of(doubles(1), doubles(0, -1000), doubles(2, Double.POSITIVE_INFINITY));
                var actual = execute(inputs, List.of(gradients.get(q), gradients.get(k), gradients.get(v)), values);
                if (masked) {
                    assertArrayEquals(new double[]{0}, readDoubles(actual.get(0)), 0);
                    assertArrayEquals(new double[]{0, 0}, readDoubles(actual.get(1)), 0);
                } else {
                    for (int index : new int[]{0, 1})
                        for (double value : readDoubles(actual.get(index))) assertTrue(Double.isNaN(value));
                }
                assertArrayEquals(new double[]{cotangent, 0}, readDoubles(actual.get(2)), 0);
            }
        }
    }

    @Test
    void symbolicSharedWeightGradientsSpecializeAndNormalizeMixedDtypes() {
        var batch = new DynamicDimension("batch");
        Tensor x = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(batch, new StaticDimension(2), new StaticDimension(2)));
        Tensor w = input(2, 1);
        var gradients = x.matmul(w).sum().backward();
        Tensor mixed = gradients.get(w).sum().backward().get(x);
        var graph = GraphCapture.capture(CaptureRequest.forward(
                List.of(gradients.get(x), gradients.get(w), mixed)).withInputs(List.of(x, w)));
        for (long size : new long[]{2, 3}) {
            float[] values = new float[Math.toIntExact(size * 4)];
            float[] expectedInput = new float[values.length], expectedMixed = new float[values.length];
            double[] expectedWeight = new double[2];
            for (int i = 0; i < values.length; i++) {
                values[i] = i + 1;
                expectedInput[i] = i % 2 == 0 ? 2 : 3;
                expectedMixed[i] = 1;
                expectedWeight[i % 2] += values[i];
            }
            var result = NativeExecution.execute(StableHloLowering.lower(graph, new ShapeBindings(Map.of(batch, size))), List.of(floats(values), doubles(2, 3)));
            assertArrayEquals(expectedInput, readFloats(result.get(0)), 0);
            assertArrayEquals(expectedWeight, readDoubles(result.get(1)), 0);
            assertArrayEquals(expectedMixed, readFloats(result.get(2)), 0);
        }
    }

    @Test
    void lengthAwareAttentionAndSharedWeightsKeepInactiveNanRowsOutOfGradients() {
        Tensor step = input(2, 1, 1), formalWeight = input(1, 1);
        Tensor projected = step.matmul(formalWeight);
        Tensor attended = projected.scaledDotProductAttention(projected, projected);
        var body = new ScanBody(List.of(), List.of(step), List.of(formalWeight), List.of(), List.of(attended));
        Tensor sequence = input(2, 2, 1, 1), weight = input(1, 1);
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor output = Scan.apply(List.of(), List.of(sequence), List.of(weight), lengths, 0,
                List.of(OptionalInt.of(0)), body, false).outputs().getFirst();
        Tensor loss = output.sum();
        var gradients = loss.backward();
        var result = execute(List.of(sequence, weight, lengths),
                List.of(output, loss, gradients.get(sequence), gradients.get(weight)),
                List.of(doubles(1, Double.NaN, 2, Double.NaN), doubles(3), longs(2, 0)));
        assertArrayEquals(new double[]{3, 0, 6, 0}, readDoubles(result.get(0)), 0);
        assertArrayEquals(new double[]{9}, readDoubles(result.get(1)), 0);
        assertArrayEquals(new double[]{3, 0, 3, 0}, readDoubles(result.get(2)), 0);
        assertArrayEquals(new double[]{3}, readDoubles(result.get(3)), 0);
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }
    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> values) {
        return NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs))), values);
    }
    private static byte[] doubles(double... values) {
        var buffer = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
    private static byte[] floats(float... values) {
        var buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) buffer.putFloat(value);
        return buffer.array();
    }
    private static byte[] longs(long... values) {
        var buffer = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value);
        return buffer.array();
    }
    private static double[] readDoubles(byte[] values) {
        var view = ByteBuffer.wrap(values).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        double[] result = new double[view.remaining()]; view.get(result); return result;
    }
    private static float[] readFloats(byte[] values) {
        var view = ByteBuffer.wrap(values).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] result = new float[view.remaining()]; view.get(result); return result;
    }
}
