package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NeuralVjpRulesTest {
    private static final ScalarValue EPSILON = ScalarValue.float32(1e-5f);

    @Test
    void softmaxAndLogSoftmaxUseSavedPrimalsAndRestoreInputDescriptors() {
        Tensor x = input(DataType.FLOAT32, 2, 3);
        for (Tensor output : List.of(x.softmax(-1), x.logSoftmax(-1))) {
            Tensor contribution = apply(output).getFirst();
            assertEquals(x.descriptor(), contribution.descriptor());
            assertTrue(dependsOn(contribution, output));
            assertEquals(x.descriptor(), output.sum().backward().get(x).descriptor());
        }
    }

    @Test
    void normalizationPullbacksUseCanonicalProbabilitiesBesideNegativeInfinity() {
        Tensor logits = input(DataType.FLOAT64, 3);
        Tensor saved = input(DataType.FLOAT64, 3), upstream = input(DataType.FLOAT64, 3);
        Tensor softmax = NeuralVjpRules.apply(new NeuralOperation.Softmax(0), List.of(logits), List.of(saved), 0, upstream).getFirst();
        assertArrayEquals(new double[]{-.5, 0, .5}, TensorEvaluator.evaluate(softmax,
                Map.of(saved, new double[]{.5, 0, .5}, upstream, new double[]{1, 7, 3})), 1e-14);
        Tensor logSoftmax = NeuralVjpRules.apply(new NeuralOperation.LogSoftmax(0), List.of(logits), List.of(saved), 0, upstream).getFirst();
        assertArrayEquals(new double[]{-4.5, 7, -2.5}, TensorEvaluator.evaluate(logSoftmax,
                Map.of(saved, new double[]{-Math.log(2), Double.NEGATIVE_INFINITY, -Math.log(2)}, upstream, new double[]{1, 7, 3})), 1e-14);
    }

    @Test
    void affineNormalizationContributionsRestoreInputTypesAndParameterShapes() {
        Tensor x = input(DataType.FLOAT16, 2, 3, 4);
        Tensor scale = input(DataType.FLOAT32, 3, 4), bias = input(DataType.FLOAT32, 3, 4);
        List<Tensor> layer = apply(x.layerNorm(Shape.of(3, 4), scale, bias, EPSILON));
        assertEquals(List.of(x.descriptor(), scale.descriptor(), bias.descriptor()), layer.stream().map(Tensor::descriptor).toList());
        List<Tensor> rms = apply(x.rmsNorm(Shape.of(3, 4), scale, EPSILON));
        assertEquals(List.of(x.descriptor(), scale.descriptor()), rms.stream().map(Tensor::descriptor).toList());
        assertEquals(x.descriptor(), apply(x.layerNorm(Shape.of(4), EPSILON)).getFirst().descriptor());
        assertEquals(x.descriptor(), apply(x.rmsNorm(Shape.of(4), EPSILON)).getFirst().descriptor());
    }

    @Test
    void inferenceBatchNormDifferentiatesEveryFloatingRoleAndAlignsNonTrailingChannelAxes() {
        Tensor x = input(DataType.FLOAT32, 2, 3, 4);
        Tensor scale = input(DataType.FLOAT32, 3), bias = input(DataType.FLOAT32, 3);
        Tensor mean = input(DataType.FLOAT32, 3), variance = input(DataType.FLOAT32, 3);
        Tensor output = x.batchNormInference(1, scale, bias, mean, variance, EPSILON);
        List<Tensor> contributions = apply(output);
        assertEquals(List.of(x.descriptor(), scale.descriptor(), bias.descriptor(), mean.descriptor(), variance.descriptor()), contributions.stream().map(Tensor::descriptor).toList());
        assertTrue(dependsOn(contributions.get(0), variance));
        assertTrue(dependsOn(contributions.get(4), mean));
    }

    @Test
    void trainingUsesCanonicalSavedStatisticsAndSupportsUpstreamNextStatisticGradients() {
        Tensor x = input(DataType.FLOAT32, 2, 3, 4);
        Tensor scale = input(DataType.FLOAT32, 3), bias = input(DataType.FLOAT32, 3);
        Tensor mean = input(DataType.FLOAT32, 3), variance = input(DataType.FLOAT32, 3);
        var result = x.batchNormTraining(1, scale, bias, mean, variance, ScalarValue.float32(0.1f), EPSILON);
        var producer = result.output().provenance().orElseThrow().producer();
        List<Tensor> outputContributions = apply(result.output());
        assertTrue(dependsOn(outputContributions.get(0), producer.output(3)));
        assertTrue(dependsOn(outputContributions.get(0), producer.output(4)));
        assertNull(outputContributions.get(3));
        assertNull(outputContributions.get(4));
        List<Tensor> meanContributions = apply(result.nextRunningMean());
        assertEquals(x.descriptor(), meanContributions.get(0).descriptor());
        assertEquals(mean.descriptor(), meanContributions.get(3).descriptor());
        assertNull(meanContributions.get(1));
        assertNull(meanContributions.get(2));
        assertNull(meanContributions.get(4));
        List<Tensor> varianceContributions = apply(result.nextRunningVariance());
        assertEquals(x.descriptor(), varianceContributions.get(0).descriptor());
        assertTrue(dependsOn(varianceContributions.get(0), producer.output(3)));
        assertEquals(variance.descriptor(), varianceContributions.get(4).descriptor());
        assertNull(varianceContributions.get(3));
        assertThrows(UnsupportedOperationException.class, () -> apply(producer.output(3)));
        assertThrows(UnsupportedOperationException.class, () -> apply(producer.output(4)));
    }

    @Test
    void squaredErrorBuildsBothContributionsAndMeanUsesTheWholeDomain() {
        Tensor prediction = input(DataType.FLOAT64, 2, 2), target = input(DataType.FLOAT64, 2, 2);
        Tensor loss = prediction.meanSquaredError(target, LossReduction.MEAN);
        List<Tensor> contributions = apply(loss);
        Map<Tensor, double[]> values = Map.of(prediction, new double[] {1, 3, 5, 7}, target, new double[] {0, 1, 2, 3});
        assertArrayEquals(new double[] {0.5, 1, 1.5, 2}, TensorEvaluator.evaluate(contributions.get(0), values), 0);
        assertArrayEquals(new double[] {-0.5, -1, -1.5, -2}, TensorEvaluator.evaluate(contributions.get(1), values), 0);
        assertEquals(prediction.descriptor(), loss.backward().get(prediction).descriptor());
    }

    @Test
    void categoricalRulesKeepDenseTargetDerivativesAndOmitSparseTargetCotangents() {
        Tensor logits = input(DataType.FLOAT16, 2, 3, 4), dense = input(DataType.FLOAT32, 2, 3, 4);
        List<Tensor> denseContributions = apply(logits.categoricalCrossEntropyWithLogits(dense, 1, LossReduction.MEAN));
        assertEquals(logits.descriptor(), denseContributions.get(0).descriptor());
        assertEquals(dense.descriptor(), denseContributions.get(1).descriptor());
        assertTrue(dependsOn(denseContributions.get(1), logits));
        Tensor indices = input(DataType.INT64, 2, 4);
        List<Tensor> indexContributions = apply(logits.categoricalCrossEntropyWithLogits(indices, 1, LossReduction.MEAN, ScalarValue.int64(-1)));
        assertEquals(logits.descriptor(), indexContributions.get(0).descriptor());
        assertNull(indexContributions.get(1));
        assertTrue(dependsOn(indexContributions.get(0), indices));
    }

    @Test
    void attentionOutputAndWeightPullbacksMatchOperandShapesAndDifferentiability() {
        Tensor query = input(DataType.FLOAT32, 2, 3, 4);
        Tensor key = input(DataType.FLOAT32, 1, 5, 4);
        Tensor value = input(DataType.FLOAT32, 2, 5, 6);
        Tensor mask = input(DataType.BOOL, 3, 5);
        var result = query.scaledDotProductAttentionWithWeights(key, value, mask);
        List<Tensor> outputContributions = apply(result.output());
        assertEquals(query.descriptor(), outputContributions.get(0).descriptor());
        assertEquals(key.descriptor(), outputContributions.get(1).descriptor());
        assertEquals(value.descriptor(), outputContributions.get(2).descriptor());
        assertNull(outputContributions.get(3));
        List<Tensor> weightContributions = apply(result.weights());
        assertEquals(query.descriptor(), weightContributions.get(0).descriptor());
        assertEquals(key.descriptor(), weightContributions.get(1).descriptor());
        assertNull(weightContributions.get(2));
        assertNull(weightContributions.get(3));
    }

    @Test
    void attentionPullbacksDistinguishNumericZerosFromFalseMaskEntries() {
        Tensor query = input(DataType.FLOAT64, 1, 1), key = input(DataType.FLOAT64, 3, 1), value = input(DataType.FLOAT64, 3, 1);
        Tensor output = input(DataType.FLOAT64, 1, 1), weights = input(DataType.FLOAT64, 1, 3), upstream = input(DataType.FLOAT64, 1, 1);
        Tensor mask = input(DataType.BOOL, 1, 3), weightUpstream = input(DataType.FLOAT64, 1, 3);
        var operation = new NeuralOperation.ScaledDotProductAttention(
                new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        Map<Tensor, double[]> values = Map.of(query, new double[]{1}, key, new double[]{1000, Double.NaN, 1000},
                value, new double[]{2, Double.POSITIVE_INFINITY, 4}, weights, new double[]{.5, 0, .5},
                upstream, new double[]{1}, mask, new double[]{1, 0, 1}, weightUpstream, new double[]{1, Double.NaN, 3});
        for (boolean masked : List.of(false, true)) {
            List<Tensor> inputs = masked ? List.of(query, key, value, mask) : List.of(query, key, value);
            List<Tensor> contributions = VjpDispatcher.apply(operation, inputs, List.of(output, weights), 0, upstream);
            if (masked) {
                assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(contributions.get(0), values), 0);
                assertArrayEquals(new double[]{-.5, 0, .5}, TensorEvaluator.evaluate(contributions.get(1), values), 0);
                assertNull(contributions.get(3));
            } else {
                for (int index : new int[]{0, 1})
                    for (double actual : TensorEvaluator.evaluate(contributions.get(index), values)) assertTrue(Double.isNaN(actual));
            }
            assertArrayEquals(new double[]{.5, 0, .5}, TensorEvaluator.evaluate(contributions.get(2), values), 0);
            contributions = VjpDispatcher.apply(operation, inputs, List.of(output, weights), 1, weightUpstream);
            if (masked) {
                assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(contributions.get(0), values), 0);
                assertArrayEquals(new double[]{-.5, 0, .5}, TensorEvaluator.evaluate(contributions.get(1), values), 0);
            } else {
                for (int index : new int[]{0, 1})
                    for (double actual : TensorEvaluator.evaluate(contributions.get(index), values)) assertTrue(Double.isNaN(actual));
            }
            assertNull(contributions.get(2));
            contributions = VjpDispatcher.applyJoint(operation, inputs, List.of(output, weights),
                    List.of(upstream, weightUpstream), new VjpContext());
            if (masked) {
                assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(contributions.get(0), values), 0);
                assertArrayEquals(new double[]{-1, 0, 1}, TensorEvaluator.evaluate(contributions.get(1), values), 0);
            } else {
                for (int index : new int[]{0, 1})
                    for (double actual : TensorEvaluator.evaluate(contributions.get(index), values)) assertTrue(Double.isNaN(actual));
            }
            assertArrayEquals(new double[]{.5, 0, .5}, TensorEvaluator.evaluate(contributions.get(2), values), 0);
        }
    }

    @Test
    void attentionValuePullbackKeepsSecondAndMixedDerivativesAtNumericZero() {
        Tensor query = input(DataType.FLOAT64, 1, 1), key = input(DataType.FLOAT64, 1, 1), value = input(DataType.FLOAT64, 1, 1);
        Tensor output = input(DataType.FLOAT64, 1, 1), weights = input(DataType.FLOAT64, 1, 1), upstream = input(DataType.FLOAT64, 1, 1);
        Tensor mask = input(DataType.BOOL, 1, 1);
        var operation = new NeuralOperation.ScaledDotProductAttention(
                new ScaledDotProductAttentionParameters(Optional.empty(), false), true);
        for (boolean masked : List.of(false, true)) {
            List<Tensor> inputs = masked ? List.of(query, key, value, mask) : List.of(query, key, value);
            Tensor valueGradient = VjpDispatcher.apply(operation, inputs, List.of(output, weights), 0, upstream).get(2);
            Tensor first = valueGradient.mul(valueGradient).sum().backward().get(weights);
            Tensor second = first.sum().backward().get(weights);
            Tensor mixed = valueGradient.sum().backward().get(weights).sum().backward().get(upstream);
            Map<Tensor, double[]> values = Map.of(weights, new double[]{0}, upstream, new double[]{3}, mask, new double[]{1});
            assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(first, values), 0);
            assertArrayEquals(new double[]{18}, TensorEvaluator.evaluate(second, values), 0);
            assertArrayEquals(new double[]{1}, TensorEvaluator.evaluate(mixed, values), 0);
            if (masked) {
                values = Map.of(weights, new double[]{0}, upstream, new double[]{Double.POSITIVE_INFINITY}, mask, new double[]{0});
                assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(second, values), 0);
                assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(mixed, values), 0);
            }
        }
    }

    private static List<Tensor> apply(Tensor output) {
        var provenance = output.provenance().orElseThrow();
        var producer = provenance.producer();
        return VjpDispatcher.apply(producer.operation(), producer.inputs(), producer.outputs(), provenance.outputIndex(), CreationOps.onesLike(output));
    }
    private static Tensor input(DataType type, long... dimensions) { return Tensor.input(new TensorDescriptor(type, Shape.of(dimensions))); }
    private static boolean dependsOn(Tensor root, Tensor target) {
        return dependsOn(root, target, Collections.newSetFromMap(new IdentityHashMap<>()));
    }
    private static boolean dependsOn(Tensor root, Tensor target, Set<Tensor> visited) {
        if (root == target) return true;
        if (!visited.add(root) || root.provenance().isEmpty()) return false;
        for (Tensor input : root.provenance().orElseThrow().producer().inputs()) if (dependsOn(input, target, visited)) return true;
        return false;
    }
}
