package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NeuralInferenceTest {
    private static final ScalarValue EPSILON = ScalarValue.float32(1e-5f);

    @Test
    void rotaryPreservesEveryFloatingDtypeAndRejectsInvalidGeometry() {
        Tensor positions = Tensor.input(DataType.INT32, Shape.of(2, 3));
        for (DataType type : DataType.values()) if (type.isFloating()) {
            Tensor x = Tensor.input(type, Shape.of(2, 5, 3, 6));
            assertEquals(x.descriptor(), TransformerOps.rotary(x, positions, 10000).descriptor());
        }
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2, 5, 3, 6));
        for (double base : new double[]{0, -1, Double.NaN, Double.POSITIVE_INFINITY})
            assertThrows(IllegalArgumentException.class, () -> TransformerOps.rotary(x, positions, base));
        for (long width : new long[]{0, 3})
            assertThrows(IllegalArgumentException.class, () -> TransformerOps.rotary(
                    Tensor.input(DataType.FLOAT32, Shape.of(2, 1, 3, width)), positions, 10000));
        assertThrows(IllegalArgumentException.class, () -> TransformerOps.rotary(x,
                Tensor.input(DataType.FLOAT32, Shape.of(2, 3)), 10000));
        assertThrows(IllegalArgumentException.class, () -> TransformerOps.rotary(x,
                Tensor.input(DataType.INT64, Shape.of(2, 4)), 10000));
    }

    @Test
    void softmaxIsNamedAndNormalizesAxesWithoutChangingSymbolicShape() {
        Shape shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(0));
        Tensor input = input(DataType.FLOAT32, shape);
        Tensor softmax = input.softmax(-1), logSoftmax = input.logSoftmax(-1);
        assertEquals(new NeuralOperation.Softmax(1), softmax.provenance().orElseThrow().producer().operation());
        assertEquals(new NeuralOperation.LogSoftmax(1), logSoftmax.provenance().orElseThrow().producer().operation());
        assertSame(shape, softmax.descriptor().shape());
        assertEquals(List.of(input.descriptor()), NeuralInference.infer(new NeuralOperation.Softmax(1), List.of(input.descriptor())));
        assertThrows(UnsupportedOperationException.class, () -> NeuralInference.infer(new NeuralOperation.Softmax(1), List.of(input.descriptor())).clear());
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class, () -> input(DataType.INT32, Shape.scalar()).softmax(100));
        assertTrue(error.getMessage().startsWith("input must have a floating data type"));
    }

    @Test
    void normsPreserveLowTypesAndRequireExactAffineShapesButDeferUnknownTrailingEquality() {
        Tensor low = input(DataType.FLOAT16, Shape.of(2, 3));
        assertEquals(low.descriptor(), low.layerNorm(Shape.of(3), EPSILON).descriptor());
        assertEquals(low.descriptor(), low.rmsNorm(Shape.of(3), EPSILON).descriptor());
        assertThrows(IllegalArgumentException.class, () -> low.layerNorm(Shape.of(3), ScalarValue.float64(1e-5)));
        assertThrows(IllegalArgumentException.class, () -> low.rmsNorm(Shape.of(3), ScalarValue.float32(0)));
        assertThrows(IllegalArgumentException.class, () -> low.layerNorm(Shape.of(3), input(DataType.FLOAT16, Shape.of(1, 3)), input(DataType.FLOAT16, Shape.of(3)), EPSILON));
        Tensor symbolic = input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("width")));
        assertEquals(symbolic.descriptor(), symbolic.layerNorm(Shape.of(7), EPSILON).descriptor());
    }

    @Test
    void batchTrainingKeepsFiveCanonicalOutputsAndRejectsKnownDegenerateSampleCounts() {
        Tensor x = input(DataType.FLOAT32, Shape.of(2, 3, 4));
        Tensor vector = input(DataType.FLOAT32, Shape.of(3));
        var result = x.batchNormTraining(-2, vector, vector, vector, vector, ScalarValue.float32(0.1f), EPSILON);
        var producer = result.output().provenance().orElseThrow().producer();
        assertEquals(5, producer.outputs().size());
        assertSame(producer.output(1), result.nextRunningMean());
        assertSame(producer.output(2), result.nextRunningVariance());
        assertSame(producer, result.nextRunningMean().provenance().orElseThrow().producer());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3)), producer.output(4).descriptor());
        assertThrows(IllegalArgumentException.class, () -> input(DataType.FLOAT32, Shape.of(1, 3)).batchNormTraining(1, vector, vector, vector, vector, ScalarValue.float32(0.1f), EPSILON));
        Tensor empty = input(DataType.FLOAT32, Shape.of(1, 0));
        Tensor emptyVector = input(DataType.FLOAT32, Shape.of(0));
        assertEquals(empty.descriptor(), empty.batchNormTraining(1, emptyVector, emptyVector, emptyVector, emptyVector, ScalarValue.float32(0), EPSILON).output().descriptor());
        assertThrows(IllegalArgumentException.class, () -> x.batchNormTraining(1, vector, vector, vector, vector, ScalarValue.float32(Float.NaN), EPSILON));
    }

    @Test
    void lossesRetainNamedDenseAndSparseSitesAndSampleReductionShapes() {
        Tensor logits = input(DataType.FLOAT32, Shape.of(2, 3, 4));
        Tensor dense = input(DataType.FLOAT64, Shape.of(2, 3, 4));
        Tensor sparse = input(DataType.INT64, Shape.of(2, 4));
        Tensor loss = logits.categoricalCrossEntropyWithLogits(dense, 1, LossReduction.NONE);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 4)), loss.descriptor());
        assertInstanceOf(NeuralOperation.DenseCategoricalCrossEntropyWithLogits.class, loss.provenance().orElseThrow().producer().operation());
        Tensor indexed = logits.categoricalCrossEntropyWithLogits(sparse, -2, LossReduction.MEAN, ScalarValue.int64(-1));
        assertEquals(Shape.scalar(), indexed.descriptor().shape());
        assertEquals(new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(1, LossReduction.MEAN, Optional.of(ScalarValue.int64(-1))), indexed.provenance().orElseThrow().producer().operation());
        assertEquals(logits.descriptor(), logits.meanSquaredError(logits, LossReduction.NONE).descriptor());
        assertThrows(IllegalArgumentException.class, () -> logits.meanSquaredError(input(DataType.FLOAT32, Shape.of(3, 4)), LossReduction.MEAN));
        assertThrows(IllegalArgumentException.class, () -> logits.categoricalCrossEntropyWithLogits(sparse, 1, LossReduction.SUM, ScalarValue.int32(-1)));
    }

    @Test
    void emptyClassExtentAllowsEmptySamplesOrSparseIgnoreButNotKnownActiveSamples() {
        Tensor emptyClass = input(DataType.FLOAT32, Shape.of(2, 0));
        Tensor target = input(DataType.INT32, Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> emptyClass.categoricalCrossEntropyWithLogits(target, 1, LossReduction.NONE));
        assertEquals(Shape.of(2), emptyClass.categoricalCrossEntropyWithLogits(target, 1, LossReduction.NONE, ScalarValue.int32(-1)).descriptor().shape());
        Tensor noSamples = input(DataType.FLOAT32, Shape.of(0, 0));
        assertEquals(Shape.of(0), noSamples.categoricalCrossEntropyWithLogits(noSamples, 1, LossReduction.NONE).descriptor().shape());
    }

    @Test
    void attentionBroadcastsThreeBatchShapesAndValidatesMaskDescriptors() {
        Tensor query = input(DataType.FLOAT32, Shape.of(2, 1, 3, 4));
        Tensor key = input(DataType.FLOAT32, Shape.of(1, 5, 6, 4));
        Tensor value = input(DataType.FLOAT32, Shape.of(2, 5, 6, 7));
        Tensor mask = input(DataType.BOOL, Shape.of(3, 6));
        var result = query.scaledDotProductAttentionWithWeights(key, value, mask);
        assertEquals(Shape.of(2, 5, 3, 7), result.output().descriptor().shape());
        assertEquals(Shape.of(2, 5, 3, 6), result.weights().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> query.scaledDotProductAttention(key, value, input(DataType.FLOAT32, Shape.of(3, 6))));
        assertThrows(IllegalArgumentException.class, () -> query.scaledDotProductAttention(key, value, input(DataType.BOOL, Shape.of(4, 6))));
    }

    @Test
    void attentionRetainsIndependentlySymbolicBatchExtents() {
        var q = new DynamicDimension("queryBatch");
        var k = new DynamicDimension("keyBatch");
        var v = new DynamicDimension("valueBatch");
        var batch = DimensionExpressions.broadcast(DimensionExpressions.broadcast(q, k), v);
        var query = input(DataType.FLOAT32, Shape.ofDimensions(q, new StaticDimension(2), new StaticDimension(3)));
        var key = input(DataType.FLOAT32, Shape.ofDimensions(k, new StaticDimension(4), new StaticDimension(3)));
        var value = input(DataType.FLOAT32, Shape.ofDimensions(v, new StaticDimension(4), new StaticDimension(5)));
        var mask = input(DataType.BOOL, Shape.ofDimensions(q, new StaticDimension(2), new StaticDimension(4)));
        var result = query.scaledDotProductAttentionWithWeights(key, value, mask);
        assertEquals(Shape.ofDimensions(batch, new StaticDimension(2), new StaticDimension(5)),
                result.output().descriptor().shape());
        assertEquals(Shape.ofDimensions(batch, new StaticDimension(2), new StaticDimension(4)),
                result.weights().descriptor().shape());
    }

    private static Tensor input(DataType type, Shape shape) { return Tensor.input(new TensorDescriptor(type, shape)); }
}
