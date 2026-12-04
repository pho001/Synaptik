package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Numerical contracts exercised through the real CPU compiler and executable ABI. */
class NeuralStateLoweringTest {
    @Test
    void softmaxAndLogSoftmaxPreserveExceptionalSliceBranches() {
        var x = input(4, 3);
        var args = doubles(0, 0, 0, Double.POSITIVE_INFINITY, 1, Double.NEGATIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
                Double.NaN, 0, 1);
        for (boolean logarithm : List.of(false, true)) {
            var result = run(logarithm ? new NeuralOperation.LogSoftmax(1) : new NeuralOperation.Softmax(1), List.of(x), List.of(args));
            double[] y = readDoubles(result.getFirst());
            double ordinary = logarithm ? -Math.log(3) : 1.0 / 3;
            for (int i = 0; i < 3; i++) assertEquals(ordinary, y[i], 1e-14);
            assertTrue(Double.isNaN(y[3]));
            assertEquals(logarithm ? Double.NEGATIVE_INFINITY : 0, y[4]);
            assertEquals(logarithm ? Double.NEGATIVE_INFINITY : 0, y[5]);
            for (int i = 6; i < 12; i++) assertTrue(Double.isNaN(y[i]));
        }
    }

    @Test
    void softmaxAndLogSoftmaxStayNormalizedForHugeFiniteAndNegativeInfinityLogits() {
        for (double offset : new double[]{1000, -1000, 1e300, -1e300}) {
            for (boolean logarithm : List.of(false, true)) {
                NeuralOperation operation = logarithm ? new NeuralOperation.LogSoftmax(1) : new NeuralOperation.Softmax(1);
                var result = run(operation, List.of(input(2, 3)),
                        List.of(doubles(offset, offset, offset, offset, Double.NEGATIVE_INFINITY, offset)));
                double[] expected = logarithm
                        ? new double[]{-Math.log(3), -Math.log(3), -Math.log(3), -Math.log(2), Double.NEGATIVE_INFINITY, -Math.log(2)}
                        : new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3, .5, 0, .5};
                assertArrayEquals(expected, readDoubles(result.getFirst()), 1e-14);
            }
        }
    }

    @Test
    void stableSoftmaxPullbacksRemainFiniteBesideNegativeInfinity() {
        var x = input(3);
        var upstream = input(3);
        for (boolean logarithm : List.of(false, true)) {
            Tensor output = logarithm ? x.logSoftmax(0) : x.softmax(0);
            Tensor loss = output.mul(upstream).sum();
            Tensor dx = loss.backward().get(x);
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(dx)).withInputs(List.of(x, upstream))));
            double[] actual = readDoubles(NativeExecution.execute(module, List.of(doubles(1000, Double.NEGATIVE_INFINITY, 1000), doubles(1, 7, 3))).getFirst());
            assertArrayEquals(logarithm ? new double[]{-4.5, 7, -2.5} : new double[]{-.5, 0, .5}, actual, 1e-14);
        }
    }

    @Test
    void lowPrecisionLogSoftmaxPullbackAvoidsOverflowInUpstreamNormalization() {
        var x = Tensor.input(DataType.FLOAT16, Shape.of(2));
        var upstream = Tensor.input(x.descriptor());
        Tensor dx = x.logSoftmax(0).mul(upstream).sum().backward().get(x);
        var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(dx)).withInputs(List.of(x, upstream))));
        byte[] logits = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putShort((short) 0).putShort((short) 0xfc00).array();
        byte[] cotangent = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putShort((short) 0x7bff).putShort((short) 0x7bff).array();
        var actual = ByteBuffer.wrap(NativeExecution.execute(module, List.of(logits, cotangent)).getFirst()).order(ByteOrder.nativeOrder());
        assertEquals((short) 0xfbff, actual.getShort());
        assertEquals((short) 0x7bff, actual.getShort());
    }

    @Test
    void normsUseCenteredOrUncenteredDomainsAndAffineParameters() {
        var x = input(1, 2); var scale = input(2); var bias = input(2);
        ScalarValue eps = ScalarValue.float64(1);
        var operations = List.<Operation>of(new NeuralOperation.LayerNorm(Shape.of(2), eps),
                new NeuralOperation.RmsNorm(Shape.of(2), eps),
                new NeuralOperation.AffineLayerNorm(Shape.of(2), eps),
                new NeuralOperation.AffineRmsNorm(Shape.of(2), eps));
        for (int i = 0; i < operations.size(); i++) {
            boolean rms = i % 2 == 1, affine = i >= 2;
            var inputs = !affine ? List.of(x) : rms ? List.of(x, scale) : List.of(x, scale, bias);
            var args = !affine ? List.of(doubles(1, 3)) : rms
                    ? List.of(doubles(1, 3), doubles(2, 4))
                    : List.of(doubles(1, 3), doubles(2, 4), doubles(5, 6));
            double a = rms ? 1 / Math.sqrt(6) : -1 / Math.sqrt(2);
            double b = rms ? 3 / Math.sqrt(6) : 1 / Math.sqrt(2);
            if (affine) { a = a * 2 + (rms ? 0 : 5); b = b * 4 + (rms ? 0 : 6); }
            assertArrayEquals(new double[]{a, b}, readDoubles(run(operations.get(i), inputs, args).getFirst()), 1e-14);
        }
        double[] exceptional = readDoubles(run(new NeuralOperation.RmsNorm(Shape.of(2), eps),
                List.of(x), List.of(doubles(Double.POSITIVE_INFINITY, 1))).getFirst());
        assertTrue(Double.isNaN(exceptional[0])); assertEquals(0, exceptional[1]);
    }

    @Test
    void batchTrainingPublishesPopulationAndUnbiasedStatisticsInCanonicalOrder() {
        var inputs = List.of(input(2, 1), input(1), input(1), input(1), input(1));
        var args = List.of(doubles(1, 3), doubles(1), doubles(0), doubles(10), doubles(4));
        var result = run(new NeuralOperation.BatchNormTraining(1, ScalarValue.float64(.25), ScalarValue.float64(1)), inputs, args);
        double inverse = 1 / Math.sqrt(2);
        assertArrayEquals(new double[]{-inverse, inverse}, readDoubles(result.get(0)), 1e-14);
        assertArrayEquals(new double[]{8}, readDoubles(result.get(1)), 0);
        assertArrayEquals(new double[]{3.5}, readDoubles(result.get(2)), 0);
        assertArrayEquals(new double[]{2}, readDoubles(result.get(3)), 0);
        assertArrayEquals(new double[]{inverse}, readDoubles(result.get(4)), 1e-14);
        assertArrayEquals(new double[]{-9 / Math.sqrt(5), -7 / Math.sqrt(5)}, readDoubles(run(
                new NeuralOperation.BatchNormInference(1, ScalarValue.float64(1)), inputs, args).getFirst()), 1e-14);
    }

    @Test
    void categoricalZeroTargetsAndIgnoredIndicesSuppressExceptionalLogits() {
        var logits = input(2, 2); var dense = input(2, 2);
        double[] denseLoss = readDoubles(run(new NeuralOperation.DenseCategoricalCrossEntropyWithLogits(1, LossReduction.NONE),
                List.of(logits, dense), List.of(doubles(Double.NaN, Double.POSITIVE_INFINITY, 0, 0), doubles(0, 0, 1, 0))).getFirst());
        assertEquals(0L, Double.doubleToRawLongBits(denseLoss[0]));
        assertEquals(Math.log(2), denseLoss[1], 1e-14);
        var indices = Tensor.input(DataType.INT64, Shape.of(2));
        var op = new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(1, LossReduction.MEAN, Optional.of(ScalarValue.int64(Long.MIN_VALUE)));
        var result = run(op, List.of(logits, indices), List.of(doubles(Double.NaN, Double.NaN, 0, 0), longs(Long.MIN_VALUE, 1)));
        assertEquals(Math.log(2), readDoubles(result.getFirst())[0], 1e-14);
        assertTrue(Double.isNaN(readDoubles(run(op, List.of(logits, indices),
                List.of(doubles(Double.NaN, Double.NaN, 0, 0), longs(Long.MIN_VALUE, Long.MIN_VALUE))).getFirst())[0]));
        // Empty class domains are valid when every target is ignored, without any gather.
        var zeroClasses = input(2, 0);
        assertArrayEquals(new double[]{0, 0}, readDoubles(run(new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(
                1, LossReduction.NONE, Optional.of(ScalarValue.int64(-1))), List.of(zeroClasses, indices),
                List.of(doubles(), longs(-1, -1))).getFirst()), 0);
    }

    @Test
    void emptyLossSumIsPositiveZeroAndMeanIsNan() {
        var x = input(0); var target = input(0);
        for (LossReduction reduction : List.of(LossReduction.SUM, LossReduction.MEAN)) {
            double value = readDoubles(run(new NeuralOperation.MeanSquaredError(reduction), List.of(x, target),
                    List.of(doubles(), doubles())).getFirst())[0];
            if (reduction == LossReduction.SUM) assertEquals(0L, Double.doubleToRawLongBits(value));
            else assertTrue(Double.isNaN(value));
        }
    }

    @Test
    void attentionMasksExceptionalOperandsAndStablyNormalizesScores() {
        var q = input(1, 1); var k = input(3, 1); var v = input(3, 1);
        var mask = Tensor.input(DataType.BOOL, Shape.of(1, 3));
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        var result = run(op, List.of(q, k, v, mask), List.of(doubles(1), doubles(0, Double.NaN, 0),
                doubles(2, Double.POSITIVE_INFINITY, 4), new byte[]{1, 0, 1}));
        assertArrayEquals(new double[]{3}, readDoubles(result.get(0)), 0);
        assertArrayEquals(new double[]{.5, 0, .5}, readDoubles(result.get(1)), 0);
        result = run(op, List.of(q, k, v, mask), List.of(doubles(Double.NaN), doubles(0, 0, 0),
                doubles(Double.NaN, Double.NaN, Double.NaN), new byte[]{0, 0, 0}));
        assertArrayEquals(new double[]{0}, readDoubles(result.get(0)), 0);
        assertArrayEquals(new double[]{0, 0, 0}, readDoubles(result.get(1)), 0);
        result = run(op, List.of(q, k, v), List.of(doubles(1), doubles(1000, 999, 998), doubles(2, 3, 4)));
        double denominator = 1 + Math.exp(-1) + Math.exp(-2);
        double[] weights = new double[]{1 / denominator, Math.exp(-1) / denominator, Math.exp(-2) / denominator};
        assertArrayEquals(weights, readDoubles(result.get(1)), 1e-14);
        assertEquals(2 * weights[0] + 3 * weights[1] + 4 * weights[2], readDoubles(result.get(0))[0], 1e-14);
        result = run(op, List.of(q, k, v), List.of(doubles(1), doubles(Double.POSITIVE_INFINITY, 0, Double.POSITIVE_INFINITY), doubles(2, 3, 4)));
        assertTrue(Double.isNaN(readDoubles(result.get(0))[0]));
        for (double weight : readDoubles(result.get(1))) assertTrue(Double.isNaN(weight));
        result = run(op, List.of(q, k, v), List.of(doubles(1), doubles(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY),
                doubles(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)));
        assertTrue(Double.isNaN(readDoubles(result.get(0))[0]));
        for (double weight : readDoubles(result.get(1))) assertTrue(Double.isNaN(weight));
    }

    @Test
    void attentionShiftsOnlyEligibleScoresAndPreservesExceptionalRows() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        var inputs = List.of(input(1, 1), input(3, 1), input(3, 1), Tensor.input(DataType.BOOL, Shape.of(1, 3)));
        for (double score : new double[]{1000, -1000, 1e300, -1e300}) {
            var result = run(op, inputs, List.of(doubles(1), doubles(score, Double.NEGATIVE_INFINITY, Double.NaN),
                    doubles(2, 4, Double.POSITIVE_INFINITY), new byte[]{1, 1, 0}));
            assertArrayEquals(new double[]{2}, readDoubles(result.get(0)), 0);
            assertArrayEquals(new double[]{1, 0, 0}, readDoubles(result.get(1)), 0);
        }
        var result = run(op, inputs, List.of(doubles(1), doubles(-1000, -1000, 0),
                doubles(2, 4, Double.NaN), new byte[]{1, 1, 0}));
        assertArrayEquals(new double[]{3}, readDoubles(result.get(0)), 0);
        assertArrayEquals(new double[]{.5, .5, 0}, readDoubles(result.get(1)), 0);
        result = run(op, inputs, List.of(doubles(1), doubles(0, Double.NaN, 0),
                doubles(2, 3, 4), new byte[]{1, 1, 0}));
        assertTrue(Double.isNaN(readDoubles(result.get(0))[0]));
        double[] weights = readDoubles(result.get(1));
        assertTrue(Double.isNaN(weights[0]));
        assertTrue(Double.isNaN(weights[1]));
        assertEquals(0, weights[2]);
    }

    @Test
    void attentionPullbacksUseStableWeightsAndExcludeMaskedSpecials() {
        var query = input(1, 1); var key = input(3, 1); var value = input(3, 1);
        var mask = Tensor.input(DataType.BOOL, Shape.of(1, 3));
        var attention = query.scaledDotProductAttentionWithWeights(key, value, mask);
        var gradients = attention.output().sum().backward();
        var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                List.of(gradients.get(query), gradients.get(key), gradients.get(value))).withInputs(List.of(query, key, value, mask))));
        double weight = 1 / (1 + Math.exp(-1));
        double sensitivity = weight * (1 - weight);
        for (double score : new double[]{1000, -1000}) {
            var result = NativeExecution.execute(module, List.of(doubles(1), doubles(score, score - 1, Double.NaN),
                    doubles(2, 3, Double.POSITIVE_INFINITY), new byte[]{1, 1, 0}));
            assertArrayEquals(new double[]{-sensitivity}, readDoubles(result.get(0)), 1e-12);
            assertArrayEquals(new double[]{-sensitivity, sensitivity, 0}, readDoubles(result.get(1)), 1e-14);
            assertArrayEquals(new double[]{weight, 1 - weight, 0}, readDoubles(result.get(2)), 1e-14);
        }
        var result = NativeExecution.execute(module, List.of(doubles(1), doubles(1000, Double.NEGATIVE_INFINITY, Double.NaN),
                doubles(2, 3, Double.POSITIVE_INFINITY), new byte[]{1, 1, 0}));
        // An eligible zero score derivative still participates in 0 * -Inf.
        assertTrue(Double.isNaN(readDoubles(result.get(0))[0]));
        assertArrayEquals(new double[]{0, 0, 0}, readDoubles(result.get(1)), 0);
        assertArrayEquals(new double[]{1, 0, 0}, readDoubles(result.get(2)), 0);
    }

    @Test
    void onlyStructurallyInactiveAttentionRowsPublishPositiveZerosDespiteSpecialValues() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        var inputs = List.of(input(1, 1), input(2, 1), input(2, 1), Tensor.input(DataType.BOOL, Shape.of(1, 2)));
        for (boolean eligible : List.of(false, true)) {
            var result = run(op, inputs, List.of(doubles(1), doubles(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY),
                    doubles(Double.NaN, Double.POSITIVE_INFINITY), new byte[]{(byte) (eligible ? 1 : 0), (byte) (eligible ? 1 : 0)}));
            for (byte[] slot : result) for (double value : readDoubles(slot)) {
                if (eligible) assertTrue(Double.isNaN(value));
                else assertEquals(0L, Double.doubleToRawLongBits(value));
            }
        }
    }

    @Test
    void causalAttentionExcludesFutureSpecialsBeforeScoreArithmetic() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), true), true);
        var result = run(op, List.of(input(2, 1), input(2, 1), input(2, 1)),
                List.of(doubles(1, 1), doubles(1000, Double.NaN), doubles(2, Double.POSITIVE_INFINITY)));
        double[] output = readDoubles(result.get(0)), weights = readDoubles(result.get(1));
        assertEquals(2, output[0]);
        assertTrue(Double.isNaN(output[1]));
        assertEquals(1, weights[0]);
        assertEquals(0, weights[1]);
        assertTrue(Double.isNaN(weights[2]));
        assertTrue(Double.isNaN(weights[3]));
    }

    @Test
    void causalAttentionAndEmptyKeysHaveCanonicalWeights() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), true), true);
        var result = run(op, List.of(input(2, 1), input(2, 1), input(2, 1)),
                List.of(doubles(0, 0), doubles(1, 1), doubles(2, 4)));
        assertArrayEquals(new double[]{2, 3}, readDoubles(result.get(0)), 0);
        assertArrayEquals(new double[]{1, 0, .5, .5}, readDoubles(result.get(1)), 0);
        result = run(op, List.of(input(2, 1), input(0, 1), input(0, 1)), List.of(doubles(1, 2), doubles(), doubles()));
        assertArrayEquals(new double[]{0, 0}, readDoubles(result.get(0)), 0);
        assertEquals(0, result.get(1).length);
    }

    @Test
    void floatAttentionBroadcastsBatchesAndRematerializesMaskedGradients() {
        var query = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 2));
        var key = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 2));
        var value = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        var mask = Tensor.input(DataType.BOOL, Shape.of(2, 1, 3));
        var inputs = List.of(query, key, value, mask);
        float logThree = (float) Math.log(3);
        var arguments = List.of(floats(1, 0),
                floats(0, 1, logThree, 0, Float.NaN, Float.NaN,
                        0, 1, Float.NaN, Float.NaN, Float.NaN, Float.NaN),
                floats(2, 4, 6, 8, Float.POSITIVE_INFINITY, Float.NaN), new byte[]{1, 1, 0, 1, 0, 0});
        for (boolean includeWeights : List.of(false, true)) {
            var producer = new TensorProducer(new NeuralOperation.ScaledDotProductAttention(
                    new ScaledDotProductAttentionParameters(Optional.of(ScalarValue.float32(1)), false),
                    includeWeights), inputs);
            var output = producer.output(0);
            var gradients = output.sum().backward();
            var results = new ArrayList<>(List.of(output, gradients.get(query), gradients.get(key), gradients.get(value)));
            if (includeWeights) results.add(producer.output(1));
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(results).withInputs(inputs)));
            var actual = NativeExecution.execute(module, arguments);
            assertArrayEquals(new float[]{5, 7, 2, 4}, readFloats(actual.get(0)), 1e-6f);
            assertArrayEquals(new float[]{1.5f * logThree, -1.5f}, readFloats(actual.get(1)), 1e-6f);
            assertArrayEquals(new float[]{-1.5f, 0, 1.5f, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                    readFloats(actual.get(2)), 1e-6f);
            assertArrayEquals(new float[]{1.25f, 1.25f, .75f, .75f, 0, 0}, readFloats(actual.get(3)), 1e-6f);
            if (includeWeights) assertArrayEquals(new float[]{.25f, .75f, 0, 1, 0, 0}, readFloats(actual.get(4)), 1e-6f);
        }
    }

    @Test
    void floatAndLowPrecisionAttentionPropagateInfiniteScoresAndIsolateInactiveRows() {
        var query = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        var key = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        var value = Tensor.input(DataType.FLOAT32, Shape.of(3, 1));
        var mask = Tensor.input(DataType.BOOL, Shape.of(2, 3));
        var inputs = List.of(query, key, value, mask);
        var arguments = List.of(floats(1, 1, Float.NaN, Float.NaN),
                floats(Float.POSITIVE_INFINITY, 1, Float.NaN, Float.NaN, Float.POSITIVE_INFINITY, 2),
                floats(2, Float.NaN, 4), new byte[]{1, 0, 1, 0, 0, 0});
        for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
            var attention = query.cast(type).scaledDotProductAttentionWithWeights(key.cast(type), value.cast(type), mask);
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                    List.of(attention.output().cast(DataType.FLOAT32), attention.weights().cast(DataType.FLOAT32)))
                    .withInputs(inputs)));
            var actual = NativeExecution.execute(module, arguments);
            var output = readFloats(actual.get(0));
            assertTrue(Float.isNaN(output[0]));
            assertEquals(0, Float.floatToRawIntBits(output[1]));
            assertArrayEquals(new float[]{Float.NaN, 0, Float.NaN, 0, 0, 0}, readFloats(actual.get(1)), 0);
        }
    }

    @Test
    void attentionDistinguishesExcludedValuesFromEligibleZeroWeightSpecials() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        var inputs = List.of(input(1, 1), input(2, 1), input(2, 1), Tensor.input(DataType.BOOL, Shape.of(1, 2)));
        var result = run(op, inputs, List.of(doubles(1), doubles(0, Double.NEGATIVE_INFINITY),
                doubles(2, Double.POSITIVE_INFINITY), new byte[]{1, 1}));
        assertTrue(Double.isNaN(readDoubles(result.get(0))[0]));
        assertArrayEquals(new double[]{1, 0}, readDoubles(result.get(1)), 0);
        result = run(op, inputs, List.of(doubles(1), doubles(0, Double.NEGATIVE_INFINITY),
                doubles(2, Double.POSITIVE_INFINITY), new byte[]{1, 0}));
        assertArrayEquals(new double[]{2}, readDoubles(result.get(0)), 0);
    }

    @Test
    void unmaskedAttentionUsesOrdinarySoftmaxForEligibleSpecialsAcrossDtypes() {
        var query = Tensor.input(DataType.FLOAT32, Shape.of(7, 1, 1));
        var key = Tensor.input(DataType.FLOAT32, Shape.of(7, 2, 1));
        var value = Tensor.input(DataType.FLOAT32, Shape.of(7, 2, 1));
        var inputs = List.of(query, key, value);
        var arguments = List.of(floats(1, 1, 1, 1, 1, 1, 1),
                floats(0, Float.NEGATIVE_INFINITY, 0, -1000,
                        Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY,
                        Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN, 0,
                        Float.NaN, Float.POSITIVE_INFINITY, Float.NaN, Float.NEGATIVE_INFINITY),
                floats(2, Float.POSITIVE_INFINITY, 2, Float.NaN,
                        Float.NaN, Float.POSITIVE_INFINITY, 2, 4, 2, 4, 2, 4, 2, 4));
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
            var attention = query.cast(type).scaledDotProductAttentionWithWeights(key.cast(type), value.cast(type));
            for (boolean includeWeights : List.of(false, true)) {
                var requested = includeWeights
                        ? List.of(attention.output().cast(DataType.FLOAT32), attention.weights().cast(DataType.FLOAT32))
                        : List.of(attention.output().cast(DataType.FLOAT32));
                var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(requested).withInputs(inputs)));
                var actual = NativeExecution.execute(module, arguments);
                var output = readFloats(actual.get(0));
                assertTrue(Float.isNaN(output[0]));
                assertTrue(Float.isNaN(output[1]));
                assertTrue(Float.isNaN(output[2]));
                assertTrue(Float.isNaN(output[3]));
                assertTrue(Float.isNaN(output[4]));
                assertTrue(Float.isNaN(output[5]));
                assertTrue(Float.isNaN(output[6]));
                if (includeWeights) {
                    var weights = readFloats(actual.get(1));
                    assertArrayEquals(new float[]{1, 0, 1, 0},
                            java.util.Arrays.copyOf(weights, 4), 0);
                    for (int i = 4; i < weights.length; i++) assertTrue(Float.isNaN(weights[i]));
                }
            }
        }
    }

    @Test
    void attentionSupportsEmptyQueriesAndValueFeatures() {
        var op = new NeuralOperation.ScaledDotProductAttention(new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        var result = run(op, List.of(input(0, 2), input(2, 2), input(2, 3)),
                List.of(doubles(), doubles(0, 0, 0, 0), doubles(1, 2, 3, 4, 5, 6)));
        assertEquals(0, result.get(0).length);
        assertEquals(0, result.get(1).length);
        result = run(op, List.of(input(1, 2), input(2, 2), input(2, 0)),
                List.of(doubles(0, 0), doubles(0, 0, 0, 0), doubles()));
        assertEquals(0, result.get(0).length);
        assertArrayEquals(new double[]{.5, .5}, readDoubles(result.get(1)), 0);
    }

    @Test
    void rngStateAndDropoutUseFixedCounterMappingAndExplicitTransition() {
        assertArrayEquals(longs(123, -2), run(new StructuredOperation.RngState(123, -2), List.of(), List.of()).getFirst());
        var x = input(8); var state = Tensor.input(DataType.INT64, Shape.of(2));
        var args = List.of(doubles(1, 2, 3, 4, 5, 6, 7, 8), longs(123, -2));
        var result = run(new StructuredOperation.Dropout(.5), List.of(x, state), args);
        byte[] expectedMask = new byte[8]; double[] expected = new double[8];
        for (int i = 0; i < 8; i++) {
            long z = 123 + 0x9e3779b97f4a7c15L * (-2L + i + 1);
            z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
            z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
            z ^= z >>> 31;
            boolean keep = (z >>> 11) * 0x1.0p-53 >= .5;
            expectedMask[i] = (byte) (keep ? 1 : 0); expected[i] = keep ? 2 * (i + 1) : 0;
        }
        assertArrayEquals(expectedMask, result.get(1));
        assertArrayEquals(expected, readDoubles(result.get(0)), 0);
        assertArrayEquals(longs(123, 6), result.get(2));
        var repeated = run(new StructuredOperation.Dropout(.5), List.of(x, state), args);
        for (int i = 0; i < 3; i++) assertArrayEquals(result.get(i), repeated.get(i));
        var empty = run(new StructuredOperation.Dropout(.5), List.of(input(0), state), List.of(doubles(), longs(123, -2)));
        assertEquals(0, empty.get(0).length); assertArrayEquals(longs(123, -2), empty.get(2));
    }

    @Test
    void samplersUseDeterministicSplitMixWordsPairedNormalsAndWrappingCounters() {
        var state = Tensor.input(DataType.INT64, Shape.of(2));
        long key = Long.MIN_VALUE, counter = Long.MAX_VALUE - 1;
        var arguments = List.of(longs(key, counter));
        var uniform = run(new StructuredOperation.RandomUniform(Shape.of(5), DataType.FLOAT64), List.of(state), arguments);
        double[] expectedUniform = new double[5];
        for (int i = 0; i < 5; i++) expectedUniform[i] = (randomWord(key, counter + i) >>> 11) * 0x1.0p-53;
        assertArrayEquals(expectedUniform, readDoubles(uniform.getFirst()), 0);
        assertArrayEquals(longs(key, counter + 5), uniform.get(1));
        var normal = run(new StructuredOperation.RandomNormal(Shape.of(5), DataType.FLOAT64), List.of(state), arguments);
        double[] expectedNormal = new double[5];
        for (int i = 0; i < 5; i += 2) {
            double u = ((randomWord(key, counter + i) >>> 11) + 1.0) * 0x1.0p-53;
            double v = (randomWord(key, counter + i + 1) >>> 11) * 0x1.0p-53;
            double radius = Math.sqrt(-2 * Math.log(u)), angle = 2 * Math.PI * v;
            expectedNormal[i] = radius * Math.cos(angle);
            if (i + 1 < 5) expectedNormal[i + 1] = radius * Math.sin(angle);
        }
        assertArrayEquals(expectedNormal, readDoubles(normal.getFirst()), 1e-12);
        assertArrayEquals(longs(key, counter + 6), normal.get(1));
        var repeated = run(new StructuredOperation.RandomNormal(Shape.of(5), DataType.FLOAT64), List.of(state), arguments);
        assertArrayEquals(normal.getFirst(), repeated.getFirst());
        var changed = run(new StructuredOperation.RandomUniform(Shape.of(5), DataType.FLOAT64), List.of(state),
                List.of(longs(key + 1, counter)));
        assertFalse(java.util.Arrays.equals(uniform.getFirst(), changed.getFirst()));
    }

    @Test
    void parameterizedDrawUsesSeedAndCounterIndependentlyAndClampsNarrowUniforms() {
        var state = GraphRngState.initial(7, -1);
        var alternate = GraphRngState.initial(9, -1);
        var seed = Optional.of(-0.25f);
        var shape = Shape.of(5);
        var template = Tensor.full(shape, ScalarValue.int32(17));
        var normal = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(shape, DataType.FLOAT64,
                true, 3, 2, seed, template, state);
        var replay = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(shape, DataType.FLOAT64,
                true, 3, 2, seed, null, alternate);
        assertThrows(IllegalArgumentException.class, () -> io.github.pho001.synaptik.tensor.ops.RandomOps.draw(
                Shape.scalar(), DataType.FLOAT64, true, 3, 2, seed, template, state));
        var half = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(shape, DataType.FLOAT16,
                false, 1, 1.0009f, seed, null, normal.nextState());
        var empty = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(Shape.of(0), DataType.FLOAT32,
                false, -1, 1, seed, null, half.nextState());
        var constant = io.github.pho001.synaptik.tensor.ops.RandomOps.draw(Shape.scalar(), DataType.FLOAT64,
                true, 42, 0, seed, null, empty.nextState());
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(normal.output(), replay.output(),
                normal.nextState().tensor(), replay.nextState().tensor(), half.output().cast(DataType.FLOAT64),
                half.nextState().tensor(), empty.output(), empty.nextState().tensor(), constant.output(),
                constant.nextState().tensor())));
        var result = NativeExecution.execute(StableHloLowering.lower(captured), List.of());
        assertArrayEquals(result.get(0), result.get(1));
        var expected = new double[5];
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(seed.orElseThrow()));
        for (int i = 0; i < expected.length; i += 2) {
            double u = ((randomWord(key, -1 + i) >>> 11) + 1.0) * 0x1.0p-53;
            double angle = 2 * Math.PI * ((randomWord(key, i) >>> 11) * 0x1.0p-53);
            double radius = 2 * Math.sqrt(-2 * Math.log(u));
            expected[i] = 3 + radius * Math.cos(angle);
            if (i + 1 < expected.length) expected[i + 1] = 3 + radius * Math.sin(angle);
        }
        assertArrayEquals(expected, readDoubles(result.get(0)), 1e-12);
        assertArrayEquals(longs(7, 5), result.get(2));
        assertArrayEquals(longs(9, 5), result.get(3));
        assertArrayEquals(new double[]{1, 1, 1, 1, 1}, readDoubles(result.get(4)), 0);
        assertArrayEquals(longs(7, 10), result.get(5));
        assertEquals(0, result.get(6).length);
        assertArrayEquals(longs(7, 10), result.get(7));
        assertArrayEquals(new double[]{42}, readDoubles(result.get(8)), 0);
        assertArrayEquals(longs(7, 12), result.get(9));
    }

    @Test
    void immutableSamplerStatesSupportIndependentAndChainedStreams() {
        var initial = GraphRngState.initial(123, -1);
        var first = initial.uniform(Shape.of(2), DataType.FLOAT32);
        var independent = initial.uniform(Shape.of(2), DataType.FLOAT32);
        var chained = first.nextState().normal(Shape.of(3), DataType.FLOAT64);
        var explicit = GraphRngState.initial(123, 1).normal(Shape.of(3), DataType.FLOAT64);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(first.output(), independent.output(),
                chained.output(), explicit.output(), chained.nextState().tensor())));
        var result = NativeExecution.execute(StableHloLowering.lower(captured), List.of());
        assertArrayEquals(result.get(0), result.get(1));
        assertArrayEquals(result.get(2), result.get(3));
        assertArrayEquals(longs(123, 5), result.get(4));
    }

    @Test
    void samplerEmptyAndScalarShapesHonorEveryFloatingDestination() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            for (boolean normal : List.of(false, true)) {
                var initial = GraphRngState.initial(17, -1);
                var empty = normal ? initial.normal(Shape.of(2, 0, 3), type)
                        : initial.uniform(Shape.of(2, 0, 3), type);
                var scalar = normal ? empty.nextState().normal(Shape.scalar(), type)
                        : empty.nextState().uniform(Shape.scalar(), type);
                DataType workType = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
                var working = normal ? initial.normal(Shape.scalar(), workType)
                        : initial.uniform(Shape.scalar(), workType);
                var captured = GraphCapture.capture(CaptureRequest.forward(List.of(empty.output(),
                        empty.nextState().tensor(), scalar.output(), scalar.output().cast(DataType.FLOAT64),
                        scalar.nextState().tensor(), working.output().cast(type))));
                var result = NativeExecution.execute(StableHloLowering.lower(captured), List.of());
                assertEquals(0, result.get(0).length, type + " empty");
                assertArrayEquals(longs(17, -1), result.get(1));
                assertEquals(type.bitWidth() / Byte.SIZE, result.get(2).length);
                double value = readDoubles(result.get(3))[0];
                assertTrue(Double.isFinite(value), type + " finite");
                if (!normal) assertTrue(value >= 0 && value <= 1, type + " uniform range");
                assertArrayEquals(longs(17, normal ? 1 : 0), result.get(4));
                assertArrayEquals(result.get(5), result.get(2), type + " final destination conversion");
            }
        }
    }

    @Test
    void samplerSymbolicShapesSpecializeIntoNativeProgramsIncludingZeroElements() {
        var n = new DynamicDimension("sampleCount");
        Shape symbolic = Shape.ofDimensions(n);
        for (boolean normal : List.of(false, true)) {
            var initial = GraphRngState.initial(42, 7);
            var sampled = normal ? initial.normal(symbolic, DataType.FLOAT32) : initial.uniform(symbolic, DataType.FLOAT32);
            var captured = GraphCapture.capture(CaptureRequest.forward(List.of(sampled.output(), sampled.nextState().tensor())));
            for (long count : new long[]{0, 1, 5}) {
                var result = NativeExecution.execute(StableHloLowering.lower(captured, new ShapeBindings(Map.of(n, count))), List.of());
                assertEquals(count * Float.BYTES, result.getFirst().length);
                assertArrayEquals(longs(42, 7 + count + (normal ? count % 2 : 0)), result.get(1));
                var concrete = normal ? initial.normal(Shape.of(count), DataType.FLOAT32)
                        : initial.uniform(Shape.of(count), DataType.FLOAT32);
                var reference = NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(concrete.output())))), List.of());
                assertArrayEquals(reference.getFirst(), result.getFirst());
            }
        }
    }

    private static long randomWord(long key, long counter) {
        long z = key + 0x9e3779b97f4a7c15L * (counter + 1);
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        return z ^ (z >>> 31);
    }

    @Test
    void recurrentFamiliesHonorPackingDirectionMaskingAndEveryFinalState() {
        for (RecurrentDirection direction : RecurrentDirection.values()) for (int gates : List.of(1, 3, 4)) {
            boolean lstm = gates == 4;
            var x = input(3, 2, 1); var lengths = Tensor.input(DataType.INT64, Shape.of(2)); var h = input(2, 1);
            var inputs = new ArrayList<>(List.of(x, lengths, h));
            var args = new ArrayList<>(List.of(doubles(1, Double.NaN, 2, Double.NaN, Double.NaN, Double.NaN), longs(2, 0), doubles(.25, -.0)));
            if (lstm) { inputs.add(input(2, 1)); args.add(doubles(.5, Double.POSITIVE_INFINITY)); }
            inputs.add(input(gates, 1)); inputs.add(input(gates, 1)); inputs.add(input(gates));
            double[] w = new double[gates], u = new double[gates], bias = new double[gates];
            for (int j = 0; j < gates; j++) { w[j] = .1 * (j + 1); u[j] = .2 * (j + 1); bias[j] = -.05 * j; }
            args.add(doubles(w)); args.add(doubles(u)); args.add(doubles(bias));
            Operation op = switch (gates) { case 1 -> new StructuredOperation.Rnn(direction); case 3 -> new StructuredOperation.Gru(direction); default -> new StructuredOperation.Lstm(direction); };
            var result = run(op, inputs, args);
            double[] expected = new double[6]; double hidden = .25, cell = .5;
            for (int n = 0; n < 2; n++) {
                int t = direction == RecurrentDirection.FORWARD ? n : 1 - n;
                double[] a = new double[gates], b = new double[gates];
                for (int j = 0; j < gates; j++) { a[j] = (t + 1) * w[j] + bias[j]; b[j] = hidden * u[j]; }
                if (gates == 1) hidden = Math.tanh(a[0] + b[0]);
                else if (gates == 3) {
                    double reset = sigmoid(a[0] + b[0]), update = sigmoid(a[1] + b[1]);
                    double candidate = Math.tanh(a[2] + reset * b[2]); hidden = candidate + update * (hidden - candidate);
                } else {
                    cell = sigmoid(a[1] + b[1]) * cell + sigmoid(a[0] + b[0]) * Math.tanh(a[2] + b[2]);
                    hidden = sigmoid(a[3] + b[3]) * Math.tanh(cell);
                }
                expected[t * 2] = hidden;
            }
            assertArrayEquals(expected, readDoubles(result.get(0)), 1e-14);
            double[] finalHidden = readDoubles(result.get(1)); assertEquals(hidden, finalHidden[0], 1e-14);
            assertEquals(Double.doubleToRawLongBits(-.0), Double.doubleToRawLongBits(finalHidden[1]));
            if (lstm) assertArrayEquals(new double[]{cell, Double.POSITIVE_INFINITY}, readDoubles(result.get(2)), 1e-14);
        }
    }

    @Test
    void emptyRecurrentTimePreservesInitialStatesWithoutEvaluatingWeights() {
        var inputs = List.of(input(0, 1, 1), Tensor.input(DataType.INT64, Shape.of(1)), input(1, 1), input(1, 1), input(4, 1), input(4, 1));
        var result = run(new StructuredOperation.Lstm(RecurrentDirection.REVERSE), inputs,
                List.of(doubles(), longs(0), doubles(-.0), doubles(Double.POSITIVE_INFINITY),
                        doubles(Double.NaN, Double.NaN, Double.NaN, Double.NaN), doubles(Double.NaN, Double.NaN, Double.NaN, Double.NaN)));
        assertEquals(0, result.get(0).length); assertArrayEquals(doubles(-.0), result.get(1));
        assertArrayEquals(doubles(Double.POSITIVE_INFINITY), result.get(2));
    }

    @Test
    void invalidRuntimeIndicesAndLengthsAreReportedByTheCheckedModuleAbi() {
        var logits = input(1, 2);
        var indices = Tensor.input(DataType.INT64, Shape.of(1));
        var loss = new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(1, LossReduction.NONE,
                Optional.of(ScalarValue.int64(-1)));
        var indexError = assertThrows(RuntimeException.class,
                () -> run(loss, List.of(logits, indices), List.of(doubles(0, 0), longs(Long.MAX_VALUE))));
        assertTrue(indexError.getMessage().contains("target index"));
        var recurrentInputs = List.of(input(1, 1, 1), indices, input(1, 1), input(1, 1), input(1, 1));
        for (long length : new long[]{-1, 2}) {
            var lengthError = assertThrows(RuntimeException.class, () -> run(
                    new StructuredOperation.Rnn(RecurrentDirection.FORWARD), recurrentInputs,
                    List.of(doubles(Double.NaN), longs(length), doubles(0), doubles(1), doubles(1))));
            assertTrue(lengthError.getMessage().contains("validLengths"));
        }
    }

    @Test
    void dropoutZeroProbabilityRetainsSpecialValuesAndStillConsumesCounters() {
        var state = Tensor.input(DataType.INT64, Shape.of(2));
        var result = run(new StructuredOperation.Dropout(0), List.of(input(3), state),
                List.of(doubles(-.0, Double.POSITIVE_INFINITY, Double.NaN), longs(5, Long.MAX_VALUE)));
        assertEquals(Double.doubleToRawLongBits(-.0), Double.doubleToRawLongBits(readDoubles(result.get(0))[0]));
        assertEquals(Double.POSITIVE_INFINITY, readDoubles(result.get(0))[1]);
        assertTrue(Double.isNaN(readDoubles(result.get(0))[2]));
        assertArrayEquals(new byte[]{1, 1, 1}, result.get(1));
        assertArrayEquals(longs(5, Long.MIN_VALUE + 2), result.get(2));
    }

    @Test
    void lowPrecisionNeuralArithmeticWidensBeforeExponentiation() {
        var x = Tensor.input(DataType.FLOAT16, Shape.of(2));
        var bytes = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putShort((short) 0x3c00).putShort((short) 0x3c00).array();
        var result = run(new NeuralOperation.Softmax(0), List.of(x), List.of(bytes));
        var actual = ByteBuffer.wrap(result.getFirst()).order(ByteOrder.nativeOrder());
        assertEquals((short) 0x3800, actual.getShort());
        assertEquals((short) 0x3800, actual.getShort());
        var large = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putShort((short) 0x63d0).putShort((short) 0x63d0).array();
        result = run(new NeuralOperation.RmsNorm(Shape.of(2), ScalarValue.float32(1)), List.of(x), List.of(large));
        actual = ByteBuffer.wrap(result.getFirst()).order(ByteOrder.nativeOrder());
        assertEquals((short) 0x3c00, actual.getShort());
        assertEquals((short) 0x3c00, actual.getShort());
    }

    @Test
    void eligibleInfiniteRecurrentGatesUseLiteralSignGuardedActivationBranches() {
        for (int gates : List.of(1, 3, 4)) {
            var inputs = new ArrayList<>(List.of(input(1, 1, 1),
                    Tensor.input(DataType.INT64, Shape.of(1)), input(1, 1)));
            var args = new ArrayList<>(List.of(doubles(1), longs(1), doubles(0)));
            if (gates == 4) { inputs.add(input(1, 1)); args.add(doubles(0)); }
            inputs.add(input(gates, 1)); inputs.add(input(gates, 1));
            double[] w = new double[gates], u = new double[gates];
            for (int i = 0; i < gates; i++) { w[i] = Double.POSITIVE_INFINITY; u[i] = 1; }
            args.add(doubles(w)); args.add(doubles(u));
            Operation op = switch (gates) {
                case 1 -> new StructuredOperation.Rnn(RecurrentDirection.FORWARD);
                case 3 -> new StructuredOperation.Gru(RecurrentDirection.FORWARD);
                default -> new StructuredOperation.Lstm(RecurrentDirection.FORWARD);
            };
            var result = run(op, inputs, args);
            double expected = gates == 1 ? 1 : gates == 3 ? 0 : Math.tanh(1);
            assertEquals(expected, readDoubles(result.get(0))[0], 1e-14);
            assertEquals(expected, readDoubles(result.get(1))[0], 1e-14);
            if (gates == 4) assertEquals(1, readDoubles(result.get(2))[0], 0);
        }
    }

    private static List<byte[]> run(Operation op, List<Tensor> inputs, List<byte[]> arguments) {
        var producer = new TensorProducer(op, inputs);
        var captured = GraphCapture.capture(CaptureRequest.forward(producer.outputs()).withInputs(inputs));
        var module = StableHloLowering.lower(captured);
        return NativeExecution.execute(module, arguments);
    }
    private static Tensor input(long... dimensions) { return Tensor.input(DataType.FLOAT64, Shape.of(dimensions)); }
    private static double sigmoid(double x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); }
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
    private static double[] readDoubles(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        double[] result = new double[buffer.remaining()]; buffer.get(result); return result;
    }
    private static float[] readFloats(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] result = new float[buffer.remaining()]; buffer.get(result); return result;
    }
}
