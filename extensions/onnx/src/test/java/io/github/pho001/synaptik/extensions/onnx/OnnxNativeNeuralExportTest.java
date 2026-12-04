package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.ClassificationLossOps;
import io.github.pho001.synaptik.tensor.ops.LossOps;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeSliceWindow;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.tensor.dtype.DataType.*;
import static io.github.pho001.synaptik.tensor.operation.LossReduction.*;
import static java.lang.Double.NaN;
import static java.lang.Double.NEGATIVE_INFINITY;
import static java.lang.Double.POSITIVE_INFINITY;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeNeuralExportTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final ScaledDotProductAttentionParameters CAUSAL =
            new ScaledDotProductAttentionParameters(Optional.empty(), true);

    @TempDir Path directory;

    @Test void lossesKeepDenseMassAndCheckedExactIndexSemantics() throws Exception {
        var p = input(FLOAT64, 2);
        var t = input(FLOAT64, 2);
        var logits = input(FLOAT64, 2, 3);
        var dense = input(FLOAT64, 2, 3);
        var labels = input(INT64, 2);
        var ignore = ScalarValue.int64(Long.MIN_VALUE);
        var outputs = List.of(p.meanSquaredError(t, MEAN),
                LossOps.categoricalCrossEntropyWithLogits(logits, dense, -1, NONE),
                LossOps.categoricalCrossEntropyWithLogits(logits, dense, -1, MEAN),
                LossOps.categoricalCrossEntropyWithLogits(logits, labels, -1, NONE, ignore),
                LossOps.categoricalCrossEntropyWithLogits(logits, labels, -1, MEAN, ignore));
        var data = List.of(HostValue.doubles(Shape.of(2), 3, -2), HostValue.doubles(Shape.of(2), 1, 1),
                HostValue.doubles(Shape.of(2, 3), NaN, POSITIVE_INFINITY, NEGATIVE_INFINITY, 0, 0, 0),
                HostValue.doubles(Shape.of(2, 3), 0, -0.0, 0, 2, 1, 0));
        double log3 = Math.log(3);
        var valid = new Example(withLabels(data, Long.MIN_VALUE, 2), List.of(doubles(SCALAR, 6.5),
                doubles(Shape.of(2), 0, 3 * log3), doubles(SCALAR, 1.5 * log3),
                doubles(Shape.of(2), 0, log3), doubles(SCALAR, log3)));
        var ignored = new Example(withLabels(data, Long.MIN_VALUE, Long.MIN_VALUE), List.of(doubles(SCALAR, 6.5),
                doubles(Shape.of(2), 0, 3 * log3), doubles(SCALAR, 1.5 * log3),
                doubles(Shape.of(2), 0, 0), doubles(SCALAR, NaN)));
        compare("losses", "neural-losses", false, List.of(p, t, logits, dense, labels), outputs,
                List.of("p", "t", "logits", "dense", "labels"), List.of("mse", "dense_loss", "dense_mean", "index_loss", "index_mean"),
                List.of(valid, ignored), List.of(withLabels(data, Long.MIN_VALUE, -1),
                        withLabels(data, Long.MIN_VALUE, 3), withLabels(data, Long.MIN_VALUE, Long.MAX_VALUE),
                        withLabels(data, Long.MIN_VALUE + 1, 2)));
    }

    @Test void causalAndBooleanMasksPublishWeightsAndSuppressExcludedSpecialsOnly() throws Exception {
        var q = input(FLOAT64, 2, 1);
        var k = input(FLOAT64, 3, 1);
        var v = input(FLOAT64, 2, 3, 1);
        var mask = input(BOOL, 1, 2, 3);
        var attention = q.scaledDotProductAttentionWithWeights(k, v, mask, CAUSAL);
        var excluded = new Example(List.of(HostValue.doubles(Shape.of(2, 1), 1, NaN),
                HostValue.doubles(Shape.of(3, 1), 0, NaN, 0),
                HostValue.doubles(Shape.of(2, 3, 1), 2, NaN, POSITIVE_INFINITY, 5, NaN, POSITIVE_INFINITY),
                flags(Shape.of(1, 2, 3), (byte) 1, (byte) 1, (byte) 1, (byte) 0, (byte) 0, (byte) 1)),
                List.of(doubles(Shape.of(2, 2, 1), 2, 0, 5, 0), doubles(Shape.of(2, 2, 3), 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)));
        // A numeric zero weight is not an exclusion: the second row reads 0 * +Inf.
        var eligible = new Example(List.of(HostValue.doubles(Shape.of(2, 1), 1, 1),
                HostValue.doubles(Shape.of(3, 1), 0, NEGATIVE_INFINITY, 0),
                HostValue.doubles(Shape.of(2, 3, 1), 2, POSITIVE_INFINITY, NaN, 5, POSITIVE_INFINITY, NaN),
                flags(Shape.of(1, 2, 3), (byte) 1, (byte) 1, (byte) 1, (byte) 1, (byte) 1, (byte) 1)),
                List.of(doubles(Shape.of(2, 2, 1), 2, NaN, 5, NaN), doubles(Shape.of(2, 2, 3), 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0)));
        compare("attention", "neural-attention", false, List.of(q, k, v, mask), List.of(attention.output(), attention.weights()),
                List.of("q", "k", "v", "mask"), List.of("output", "weights"), List.of(excluded, eligible), List.of());
    }

    @Test void lowPrecisionPublishesOnceAfterWorkingArithmetic() throws Exception {
        var fp = input(FLOAT16, 2);
        var ft = input(FLOAT16, 2);
        var bp = input(BFLOAT16, 1);
        var bt = input(BFLOAT16, 1);
        var logits = input(BFLOAT16, 2, 1);
        var target = input(FLOAT16, 2, 1);
        var label = input(INT32, 1);
        var q = input(FLOAT16, 1, 1);
        var k = input(FLOAT16, 3, 1);
        var v = input(FLOAT16, 3, 1);
        var unmasked = new ScaledDotProductAttentionParameters(Optional.of(ScalarValue.float32(.5f)), false);
        var attention = q.scaledDotProductAttentionWithWeights(k, v, unmasked);
        var outputOnly = q.scaledDotProductAttention(k, v, unmasked);
        var outputs = List.of(fp.meanSquaredError(ft, MEAN), bp.meanSquaredError(bt, SUM),
                LossOps.categoricalCrossEntropyWithLogits(logits, target, 0, SUM),
                LossOps.categoricalCrossEntropyWithLogits(logits, label, 0, NONE, ScalarValue.int32(-2)),
                attention.output(), attention.weights(), outputOnly,
                LossOps.categoricalCrossEntropyWithLogits(logits, label, 0, NONE));
        var data = List.of(low(FLOAT16, Shape.of(2), 256, 0), low(FLOAT16, Shape.of(2), 0, 0),
                low(BFLOAT16, Shape.of(1), 256), low(BFLOAT16, Shape.of(1), -1),
                low(BFLOAT16, Shape.of(2, 1), 1000, 1000), low(FLOAT16, Shape.of(2, 1), 2, 1),
                HostValue.ints(Shape.of(1), 1), low(FLOAT16, Shape.of(1, 1), 1),
                low(FLOAT16, Shape.of(3, 1), 0, 0, 0), low(FLOAT16, Shape.of(3, 1), 2047, 2047, 2046));
        // Squaring 256 in FP16 overflows before the mean; BF16 rounds 257 before squaring.
        // Three prematurely rounded 1/3 FP16 weights would give 2046.17 instead of 2046.67 before output rounding.
        var expected = List.of(low(FLOAT16, SCALAR, 32768), low(BFLOAT16, SCALAR, 66049),
                HostValue.floats(SCALAR, 3 * (float) Math.log(2)), low(BFLOAT16, Shape.of(1), (float) Math.log(2)),
                low(FLOAT16, Shape.of(1, 1), 2047), low(FLOAT16, Shape.of(1, 3), 1f / 3, 1f / 3, 1f / 3),
                low(FLOAT16, Shape.of(1, 1), 2047), low(BFLOAT16, Shape.of(1), (float) Math.log(2)));
        var scaledData = new ArrayList<>(data);
        scaledData.set(8, low(FLOAT16, Shape.of(3, 1), 0, 0, 2));
        scaledData.set(9, low(FLOAT16, Shape.of(3, 1), 0, 0, 1));
        float other = (float) (1 / (2 + Math.E)), selected = (float) (Math.E / (2 + Math.E));
        var scaledExpected = new ArrayList<>(expected);
        scaledExpected.set(4, low(FLOAT16, Shape.of(1, 1), selected));
        scaledExpected.set(5, low(FLOAT16, Shape.of(1, 3), other, other, selected));
        scaledExpected.set(6, low(FLOAT16, Shape.of(1, 1), selected));
        var invalid = new ArrayList<>(data);
        invalid.set(6, HostValue.ints(Shape.of(1), -2)); // Ignored by one loss, out of bounds for the other.
        compare("low-precision", null, false, List.of(fp, ft, bp, bt, logits, target, label, q, k, v), outputs,
                List.of("fp", "ft", "bp", "bt", "logits", "target", "label", "q", "k", "v"),
                List.of("mse_fp16", "mse_bf16", "dense_loss", "index_loss", "output", "weights", "output_only", "no_ignore"),
                List.of(new Example(data, expected), new Example(scaledData, scaledExpected)), List.of(invalid));
    }

    @Test void emptyDomainsDoNotInventSamplesClassesOrKeys() throws Exception {
        var p = input(FLOAT64, 0);
        var scalar = input(FLOAT64);
        var logits = input(FLOAT64, 2, 0);
        var labels = input(INT32, 2);
        var q = input(FLOAT64, 2, 1);
        var k = input(FLOAT64, 0, 1);
        var v = input(FLOAT64, 0, 1);
        var mask = input(BOOL, 2, 0);
        var attention = q.scaledDotProductAttentionWithWeights(k, v, mask, CAUSAL);
        var ignore = ScalarValue.int32(-7);
        var outputs = List.of(p.meanSquaredError(p, SUM), p.meanSquaredError(p, MEAN), scalar.meanSquaredError(scalar, MEAN),
                LossOps.categoricalCrossEntropyWithLogits(logits, labels, 1, NONE, ignore),
                LossOps.categoricalCrossEntropyWithLogits(logits, labels, 1, MEAN, ignore), attention.output(), attention.weights());
        var data = List.of(HostValue.doubles(Shape.of(0)), HostValue.doubles(SCALAR, 2),
                HostValue.doubles(Shape.of(2, 0)), HostValue.ints(Shape.of(2), -7, -7),
                HostValue.doubles(Shape.of(2, 1), NaN, POSITIVE_INFINITY),
                HostValue.doubles(Shape.of(0, 1)), HostValue.doubles(Shape.of(0, 1)), flags(Shape.of(2, 0)));
        var expected = List.of(doubles(SCALAR, 0), doubles(SCALAR, NaN), doubles(SCALAR, 0), doubles(Shape.of(2), 0, 0),
                doubles(SCALAR, NaN), doubles(Shape.of(2, 1), 0, 0), doubles(Shape.of(2, 0)));
        compare("empty", null, false, List.of(p, scalar, logits, labels, q, k, v, mask), outputs,
                List.of("empty", "scalar", "logits", "labels", "q", "k", "v", "mask"),
                List.of("sum", "mean", "scalar_loss", "index_loss", "index_mean", "output", "weights"),
                List.of(new Example(data, expected)), List.of());
    }

    @Test void symbolicShapesRetainAttentionAndExactLossContracts() throws Exception {
        var queries = new DynamicDimension("queries");
        var keys = new DynamicDimension("keys");
        var width = new DynamicDimension("width");
        var q = Tensor.input(FLOAT64, Shape.ofDimensions(queries, width));
        var k = Tensor.input(FLOAT64, Shape.ofDimensions(keys, width));
        var v = Tensor.input(FLOAT64, Shape.ofDimensions(keys, new StaticDimension(1)));
        var attention = q.scaledDotProductAttentionWithWeights(k, v, CAUSAL);
        var prediction = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("prediction_length")));
        var target = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("target_length")));
        var first = new Example(List.of(HostValue.doubles(Shape.of(2, 4), 1, 0, 0, 0, 1, 0, 0, 0),
                HostValue.doubles(Shape.of(2, 4), 0, 0, 0, 0, 2 * Math.log(3), 0, 0, 0),
                HostValue.doubles(Shape.of(2, 1), 2, 6), HostValue.doubles(Shape.of(2), 1, 3), HostValue.doubles(Shape.of(2), 1, 1)),
                List.of(doubles(Shape.of(2, 1), 2, 5), doubles(Shape.of(2, 2), 1, 0, .25, .75), doubles(SCALAR, 2)));
        var second = new Example(List.of(HostValue.doubles(Shape.of(1, 1), NaN),
                HostValue.doubles(Shape.of(0, 1)), HostValue.doubles(Shape.of(0, 1)),
                HostValue.doubles(Shape.of(0)), HostValue.doubles(Shape.of(0))),
                List.of(doubles(Shape.of(1, 1), 0), doubles(Shape.of(1, 0)), doubles(SCALAR, NaN)));
        var invalid = new ArrayList<>(first.inputs());
        invalid.set(4, HostValue.doubles(Shape.of(1), 1)); // Broadcastable but invalid for the native exact-shape loss.
        compare("symbolic", null, true, List.of(q, k, v, prediction, target),
                List.of(attention.output(), attention.weights(), prediction.meanSquaredError(target, MEAN)),
                List.of("q", "k", "v", "p", "t"), List.of("output", "weights", "mse"),
                List.of(first, second), List.of(invalid));
    }

    @Test void nativeIndexLossPullbackUsesTheActualClassCountAndRejectsInvalidLabels() throws Exception {
        var classes = new DynamicDimension("classes");
        var logits = Tensor.input(FLOAT64, Shape.ofDimensions(new StaticDimension(2), classes));
        var labels = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("labels")));
        var loss = LossOps.categoricalCrossEntropyWithLogits(logits, labels, 1, MEAN, ScalarValue.int64(-100));
        var gradient = loss.backward().get(logits);
        var two = doubles(Shape.of(2, 2), 0, Math.log(3), NaN, 0);
        var three = doubles(Shape.of(2, 3), 0, 0, 0, Math.log(2), 0, 0);
        var none = doubles(Shape.of(2, 0));
        var labelShape = Shape.of(2);
        var examples = List.of(
                new Example(List.of(two, HostValue.longs(labelShape, 0, -100)),
                        List.of(doubles(Shape.of(2, 2), -.75, .75, 0, 0))),
                new Example(List.of(three, HostValue.longs(labelShape, 2, 1)),
                        List.of(doubles(Shape.of(2, 3), 1.0 / 6, 1.0 / 6, -1.0 / 3, .25, -.375, .125))),
                new Example(List.of(none, HostValue.longs(labelShape, -100, -100)), List.of(none)));
        var invalid = List.of(List.of(two, HostValue.longs(labelShape, -1, -100)),
                List.of(two, HostValue.longs(labelShape, 2, -100)), List.of(none, HostValue.longs(labelShape, 0, -100)),
                List.of(two, HostValue.longs(Shape.of(1), 0)));
        compare("dynamic-index-loss-vjp", null, true, List.of(logits, labels), List.of(gradient),
                List.of("logits", "labels"), List.of("dx"), examples, invalid);
    }

    @Test void nativeIndexLossPullbackComposesWithRuntimeClassTiling() throws Exception {
        var logits = input(FLOAT64, 2, 2);
        var labels = input(DataType.INT64, 2);
        var repeats = input(DataType.INT64, 2);
        var tiled = RuntimeShapeOps.tile(logits, repeats);
        var loss = LossOps.categoricalCrossEntropyWithLogits(tiled, labels, 1, MEAN, ScalarValue.int64(-100));
        var dx = loss.backward().get(logits);
        var scores = doubles(Shape.of(2, 2), 0, Math.log(3), NaN, 0);
        var one = HostValue.longs(Shape.of(2), 1, 1);
        var two = HostValue.longs(Shape.of(2), 1, 2);
        var label = HostValue.longs(Shape.of(2), 3, -100);
        compare("tile-index-loss-vjp", null, true, List.of(logits, labels, repeats), List.of(dx),
                List.of("logits", "labels", "repeats"), List.of("dx"),
                List.of(new Example(List.of(scores, label, two), List.of(doubles(Shape.of(2, 2), .25, -.25, 0, 0)))),
                List.of(List.of(scores, label, one)));
    }

    @Test void zeroAndSingletonValueBatchesJoinAgainstActualQueryBatches() throws Exception {
        var queryBatch = new DynamicDimension("query_batch");
        var valueBatch = new DynamicDimension("value_batch");
        var q = Tensor.input(FLOAT64, Shape.ofDimensions(queryBatch, new StaticDimension(2), new StaticDimension(1)));
        var k = input(FLOAT64, 1, 2, 1);
        var v = Tensor.input(FLOAT64, Shape.ofDimensions(valueBatch, new StaticDimension(2), new StaticDimension(1)));
        var result = q.scaledDotProductAttentionWithWeights(k, v, CAUSAL);
        var one = HostValue.doubles(Shape.of(1, 2, 1), 0, 0);
        var three = HostValue.doubles(Shape.of(3, 2, 1), 2, 6, 4, 8, -4, 0);
        var nonempty = new Example(List.of(one, one, three),
                List.of(doubles(Shape.of(3, 2, 1), 2, 4, 4, 6, -4, -2),
                        doubles(Shape.of(3, 2, 2), 1, 0, .5, .5, 1, 0, .5, .5, 1, 0, .5, .5)));
        var empty = new Example(List.of(doubles(Shape.of(0, 2, 1)), one, doubles(Shape.of(1, 2, 1), NaN, NaN)),
                List.of(doubles(Shape.of(0, 2, 1)), doubles(Shape.of(0, 2, 2))));
        var invalid = List.of(doubles(Shape.of(2, 2, 1), 0, 0, 0, 0), one, three);
        compare("symbolic-attention-batches", "neural-symbolic-attention-batches", true, List.of(q, k, v),
                List.of(result.output(), result.weights()),
                List.of("q", "k", "v"), List.of("output", "weights"), List.of(nonempty, empty), List.of(invalid));
    }

    @Test void rank32MaskedAttentionSuppressesValuesWithoutWideningTheWireRank() throws Exception {
        var dimensions = new long[32];
        Arrays.fill(dimensions, 1);
        dimensions[30] = 2;
        var q = input(FLOAT64, dimensions);
        var k = input(FLOAT64, dimensions);
        var v = input(FLOAT64, dimensions);
        var dataShape = Shape.of(dimensions);
        dimensions[31] = 2;
        var mask = input(BOOL, dimensions);
        var maskShape = Shape.of(dimensions);
        var attention = q.scaledDotProductAttentionWithWeights(k, v, mask, CAUSAL);
        var objective = attention.output().sum().add(attention.weights().sum());
        var gradients = Autograd.vjp(objective, Tensor.scalar(ScalarValue.float64(1)));
        var example = new Example(List.of(doubles(dataShape, 0, 0), doubles(dataShape, 0, 0), doubles(dataShape, 2, NaN),
                flags(maskShape, (byte) 1, (byte) 0, (byte) 0, (byte) 0)),
                List.of(doubles(dataShape, 2, 0), doubles(maskShape, 1, 0, 0, 0),
                        doubles(dataShape, 0, 0), doubles(dataShape, 0, 0), doubles(dataShape, 1, 0)));
        compare("rank-32", "neural-rank32-attention", false, List.of(q, k, v, mask),
                List.of(attention.output(), attention.weights(), gradients.get(q), gradients.get(k), gradients.get(v)),
                List.of("q", "k", "v", "mask"), List.of("output", "weights", "dq", "dk", "dv"), List.of(example), List.of());
    }

    @Test void affineSuffixNormalizationChecksTheActualWidthBeforeBroadcasting() throws Exception {
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("width")));
        var width = Shape.of(2);
        var scale = input(FLOAT32, 2);
        var bias = input(FLOAT64, 2);
        var layer = x.layerNorm(width, scale, bias, ScalarValue.float64(3));
        var rms = x.rmsNorm(width, scale, ScalarValue.float64(4));
        var gains = HostValue.floats(width, 2, 1);
        var offsets = doubles(width, 1, -1);
        var valid = new Example(List.of(doubles(Shape.of(1, 2), 1, 3), gains, offsets),
                List.of(doubles(Shape.of(1, 2), 0, -.5), doubles(Shape.of(1, 2), 2./3, 1)));
        var empty = new Example(List.of(doubles(Shape.of(0, 2)), gains, offsets),
                List.of(doubles(Shape.of(0, 2)), doubles(Shape.of(0, 2))));
        compare("symbolic-suffix-norm", "native-symbolic-suffix-norm", true, List.of(x, scale, bias), List.of(layer, rms),
                List.of("x", "scale", "bias"), List.of("layer", "rms"), List.of(valid, empty),
                List.of(List.of(doubles(Shape.of(1, 1), 2), gains, offsets),
                        List.of(doubles(Shape.of(0, 1)), gains, offsets)));
    }

    @Test void varianceAndStandardDeviationPreserveCorrectionAndWorkingPrecision() throws Exception {
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("groups"), new DynamicDimension("samples")));
        var half = input(FLOAT16, 2);
        var results = List.of(x.variance(new int[]{-1}, true, 1), x.standardDeviation(new int[]{-1}, false, 0),
                x.variance(new int[]{}, false, 0), half.variance(new int[]{0}, true, 0));
        var narrow = HostValue.fromNestedArray(FLOAT16, new float[]{2048, 2050});
        var unit = HostValue.fromNestedArray(FLOAT16, new float[]{1});
        var samples = new Example(List.of(doubles(Shape.of(2, 3), 1, 3, 5, 10, 10, 10), narrow),
                List.of(doubles(Shape.of(2, 1), 4, 0), doubles(Shape.of(2), Math.sqrt(8. / 3), 0),
                        doubles(Shape.of(2, 3), 0, 0, 0, 0, 0, 0), unit));
        var empty = new Example(List.of(doubles(Shape.of(0, 3)), narrow),
                List.of(doubles(Shape.of(0, 1)), doubles(Shape.of(0)), doubles(Shape.of(0, 3)), unit));
        compare("variance", "native-centered-reductions", true, List.of(x, half), results, List.of("x", "half"),
                List.of("variance", "std", "elementwise", "narrow"), List.of(samples, empty),
                List.of(List.of(doubles(Shape.of(2, 1), 2, 3), narrow), List.of(doubles(Shape.of(0, 1)), narrow),
                        List.of(doubles(Shape.of(0, 0)), narrow)));
    }

    @Test void nativeMaskedReductionsSuppressExcludedNonfiniteInputsAndCheckRuntimeBroadcast() throws Exception {
        var lanes = new DynamicDimension("lanes");
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("rows"), lanes));
        var mask = Tensor.input(BOOL, Shape.ofDimensions(lanes));
        var shape = Shape.of(2, 3);
        var one = new Example(List.of(doubles(shape, 1, NaN, 5, 7, Double.POSITIVE_INFINITY, 11),
                flags(Shape.of(3), (byte) 1, (byte) 0, (byte) 1)), List.of(doubles(Shape.of(2), 6, 18), doubles(Shape.of(2), 3, 9)));
        var none = new Example(List.of(doubles(shape, NaN, 2, NaN, 3, Double.POSITIVE_INFINITY, 5),
                flags(Shape.of(3), (byte) 0, (byte) 0, (byte) 0)), List.of(doubles(Shape.of(2), 0, 0), doubles(Shape.of(2), NaN, NaN)));
        var empty = new Example(List.of(doubles(Shape.of(2, 0)), flags(Shape.of(0))),
                List.of(doubles(Shape.of(2), 0, 0), doubles(Shape.of(2), NaN, NaN)));
        var singleton = new Example(List.of(doubles(Shape.of(2, 1), -0.0, 4), flags(Shape.of(1), (byte) 1)),
                List.of(doubles(Shape.of(2), -0.0, 4), doubles(Shape.of(2), -0.0, 4)));
        compare("masked-reductions", "native-masked-reductions", true, List.of(x, mask), List.of(x.sum(-1, mask), x.mean(-1, mask)),
                List.of("x", "mask"), List.of("sum", "mean"), List.of(one, none, empty, singleton),
                List.of(List.of(doubles(Shape.of(0, 1)), flags(Shape.of(3), (byte) 1, (byte) 1, (byte) 1))));
    }

    @Test void nativeWindowReductionsExportTheLogicalReverseSliceWithoutPacking() throws Exception {
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("width")));
        var starts = input(INT64, 1);
        var ends = input(INT64, 1);
        var reverse = Tensor.full(Shape.of(1), ScalarValue.int64(-1));
        var window = new RuntimeSliceWindow(x, starts, ends, new long[]{-1}, new long[]{-1},
                () -> RuntimeShapeOps.slice(x, starts, ends, reverse, reverse));
        var axes = new int[]{1};
        var outputs = List.of(window.shape(0, 2), window.size(),
                window.reduce(Operation.ReduceKind.SUM, axes, false, t -> t.sum(axes, false)),
                window.reduce(Operation.ReduceKind.MEAN, axes, false, t -> t.mean(axes, false)),
                window.reduce(Operation.ReduceKind.LOG_SUM_EXP, axes, false, t -> t.logSumExp(axes, false)));
        var values = doubles(Shape.of(2, 4), 1, 2, 3, NaN, 5, 6, 7, POSITIVE_INFINITY);
        double tail = Math.log(1 + Math.exp(-1) + Math.exp(-2));
        var nonempty = windowExample(values, 2, Long.MIN_VALUE, 3, doubles(Shape.of(2), 6, 18),
                doubles(Shape.of(2), 2, 6), doubles(Shape.of(2), 3 + tail, 7 + tail));
        var nonfinite = doubles(Shape.of(2), NaN, POSITIVE_INFINITY);
        var all = windowExample(values, 3, 2, 1, nonfinite, nonfinite, nonfinite);
        var emptySums = doubles(Shape.of(2), 0, 0);
        var noMean = doubles(Shape.of(2), NaN, NaN);
        var noLogSum = doubles(Shape.of(2), NEGATIVE_INFINITY, NEGATIVE_INFINITY);
        var clipped = windowExample(values, 0, 0, 0, emptySums, noMean, noLogSum);
        var empty = windowExample(doubles(Shape.of(2, 0)), 0, Long.MIN_VALUE, 0, emptySums, noMean, noLogSum);
        compare("unit-slice-window", "native-unit-slice-window", true, List.of(x, starts, ends), outputs,
                List.of("x", "starts", "ends"), List.of("logical_shape", "size", "sum", "mean", "log_sum_exp"),
                List.of(nonempty, all, clipped, empty), List.of());
    }

    private static Example windowExample(HostValue data, long start, long end, long width, HostValue... reductions) {
        var results = new ArrayList<>(List.of(HostValue.longs(Shape.of(2), 2, width), HostValue.longs(Shape.scalar(), 2 * width)));
        results.addAll(List.of(reductions));
        return new Example(List.of(data, HostValue.longs(Shape.of(1), start), HostValue.longs(Shape.of(1), end)), results);
    }

    @Test void accurateUnaryExportPreservesTinyValuesDomainsAndWorkingPrecision() throws Exception {
        var x = input(FLOAT64, 13);
        var small = input(FLOAT64, 2);
        var half = input(FLOAT16, 4);
        var brain = input(BFLOAT16, 4);
        double tiny = 0x1p-58;
        double[] samples = {tiny, -tiny, -0.0, 0.0, -1.0, Math.nextUp(-1d), 0.5, -0.5, 10,
                POSITIVE_INFINITY, NEGATIVE_INFINITY, NaN, -2};
        var halves = new float[]{0x1p-12f, -0x1p-12f, -0.0f, 0.5f};
        var brains = new float[]{0x1p-9f, -0x1p-9f, -0.0f, -0.5f};
        var factor = ScalarValue.float64(0x1p60);
        var outputs = List.of(x.expm1(), x.log1p(), small.expm1().mul(factor), small.log1p().mul(factor),
                half.expm1(), half.log1p(), brain.expm1(), brain.log1p());
        var example = new Example(List.of(doubles(Shape.of(13), samples), doubles(Shape.of(2), tiny, -tiny),
                low(FLOAT16, Shape.of(4), halves), low(BFLOAT16, Shape.of(4), brains)), List.of(
                doubles(Shape.of(13), Arrays.stream(samples).map(Math::expm1).toArray()),
                doubles(Shape.of(13), Arrays.stream(samples).map(Math::log1p).toArray()),
                doubles(Shape.of(2), 4, -4), doubles(Shape.of(2), 4, -4),
                low(FLOAT16, Shape.of(4), 0x1p-12f, -0x1p-12f, -0.0f, (float) Math.expm1(0.5)),
                low(FLOAT16, Shape.of(4), 0x1p-12f, -0x1p-12f, -0.0f, (float) Math.log1p(0.5)),
                low(BFLOAT16, Shape.of(4), 0x1p-9f, -0x1p-9f, -0.0f, (float) Math.expm1(-0.5)),
                low(BFLOAT16, Shape.of(4), 0x1p-9f, -0x1p-9f, -0.0f, (float) Math.log1p(-0.5))));
        compare("accurate-unary", "native-accurate-unary", false, List.of(x, small, half, brain), outputs,
                List.of("x", "tiny", "half", "brain"),
                List.of("expm1", "log1p", "tiny_expm1", "tiny_log1p", "half_expm1", "half_log1p", "brain_expm1", "brain_log1p"),
                List.of(example), List.of());
    }

    @Test void exportsRuntimeSoftmaxAndLogSoftmaxCotangentsWithoutASeedAxisMix() throws Exception {
        var shape = Shape.of(4);
        var input = Tensor.input(FLOAT32, shape);
        var dims = Tensor.input(INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var seed = Tensor.input(FLOAT32, shape);
        var shaped = RuntimeShapeOps.reshape(input, dims, true);
        var soft = shaped.softmax(-1).reshape(shape);
        var logarithm = shaped.logSoftmax(-1).reshape(shape);
        var dSoft = Autograd.vjp(soft, seed).get(input);
        var dLog = Autograd.vjp(logarithm, seed).get(input);
        var values = HostValue.floats(shape, 0, (float) Math.log(3), 0, (float) Math.log(3));
        var weighted = HostValue.floats(shape, 2, 6, 4, 2);
        compare("runtime-softmax-adjoints", "native-runtime-softmax-adjoints", true, List.of(input, dims, seed),
                List.of(soft, dSoft, dLog), List.of("data", "dims", "seed"), List.of("soft", "d_soft", "d_log"), List.of(
                        new Example(List.of(values, HostValue.longs(Shape.of(1), 4), weighted), List.of(
                                HostValue.floats(shape, .125f, .375f, .125f, .375f),
                                HostValue.floats(shape, -.21875f, .84375f, .03125f, -.65625f),
                                HostValue.floats(shape, .25f, .75f, 2.25f, -3.25f))),
                        new Example(List.of(values, HostValue.longs(Shape.of(2), 2, 2), weighted), List.of(
                                HostValue.floats(shape, .25f, .75f, .25f, .75f),
                                HostValue.floats(shape, -.75f, .75f, .375f, -.375f),
                                HostValue.floats(shape, 0, 0, 2.5f, -2.5f)))), List.of());
    }

    @Test void exportsNativeSuffixSoftmaxAndFlattenWithARuntimeSplit() throws Exception {
        var shape = Shape.of(4);
        var input = Tensor.input(FLOAT32, shape);
        var dims = Tensor.input(INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var seed = Tensor.input(FLOAT32, shape);
        var shaped = RuntimeShapeOps.reshape(input, dims, true);
        var collapsed = RuntimeShapeOps.shape(RuntimeShapeOps.flatten(shaped, 1));
        var soft = NormalizationOps.softmaxSuffix(shaped, 1, false).reshape(shape);
        var gradient = Autograd.vjp(soft, seed).get(input);
        var values = HostValue.floats(shape, 0, (float) Math.log(3), 0, (float) Math.log(3));
        var weighted = HostValue.floats(shape, 2, 6, 4, 2);
        compare("runtime-suffix-softmax", "native-runtime-suffix-softmax", true, List.of(input, dims, seed),
                List.of(soft, gradient, collapsed), List.of("data", "dims", "seed"), List.of("soft", "gradient", "matrix_shape"), List.of(
                        new Example(List.of(values, HostValue.longs(Shape.of(3), 1, 2, 2), weighted), List.of(
                                HostValue.floats(shape, .125f, .375f, .125f, .375f),
                                HostValue.floats(shape, -.21875f, .84375f, .03125f, -.65625f),
                                HostValue.longs(Shape.of(2), 1, 4))),
                        new Example(List.of(values, HostValue.longs(Shape.of(2), 2, 2), weighted), List.of(
                                HostValue.floats(shape, .25f, .75f, .25f, .75f),
                                HostValue.floats(shape, -.75f, .75f, .375f, -.375f),
                                HostValue.longs(Shape.of(2), 2, 2)))),
                List.of(List.of(values, HostValue.longs(Shape.of(1), 4), weighted)));
    }

    @Test void exportsWeightedClassificationWithRuntimeRankAndCheckedGeometry() throws Exception {
        var flatScores = Shape.of(8);
        var flatLabels = Shape.of(2);
        var scores = Tensor.input(FLOAT32, flatScores);
        var labels = Tensor.input(INT64, flatLabels);
        var sizes = Tensor.input(INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var labelSizes = Tensor.input(INT64, Shape.ofDimensions(new DynamicDimension("label_rank")));
        var weights = Tensor.input(FLOAT32, Shape.ofDimensions(new DynamicDimension("classes")));
        var logits = RuntimeShapeOps.reshape(scores, sizes, true);
        var indices = RuntimeShapeOps.reshape(labels, labelSizes, true);
        var result = ClassificationLossOps.softmaxCrossEntropy(logits, indices, 1, weights, MEAN, OptionalLong.of(-100));
        var gradient = Autograd.grad(result.loss(), scores);
        var x = HostValue.floats(flatScores, 0, 0, 0, 0, 0, 0, 0, 0);
        var y = HostValue.longs(flatLabels, 1, 3);
        var classWeights = HostValue.floats(Shape.of(4), 2, 3, 5, 7);
        float log = (float) Math.log(4);
        var loss = HostValue.floats(SCALAR, log);
        var probabilities = HostValue.floats(flatScores, -log, -log, -log, -log, -log, -log, -log, -log);
        var first = List.of(x, y, HostValue.longs(Shape.of(2), 2, 4), HostValue.longs(Shape.of(1), 2), classWeights);
        var second = List.of(x, y, HostValue.longs(Shape.of(3), 1, 4, 2), HostValue.longs(Shape.of(2), 1, 2), classWeights);
        float nan = Float.NaN;
        var ignored = List.of(HostValue.floats(flatScores, nan, 0, nan, 0, nan, 0, nan, 0),
                HostValue.longs(flatLabels, -100, 3), second.get(2), second.get(3), classWeights);
        var badShape = List.of(x, y, second.get(2), HostValue.longs(Shape.of(2), 2, 1), classWeights);
        var badWeights = List.of(x, HostValue.longs(flatLabels, 1, 1), first.get(2), first.get(3), HostValue.floats(Shape.of(2), 2, 3));
        compare("runtime-weighted-classification", "native-runtime-weighted-classification", true,
                List.of(scores, labels, sizes, labelSizes, weights),
                List.of(result.loss(), result.logProbabilities().reshape(flatScores), gradient),
                List.of("scores", "labels", "sizes", "label_sizes", "weights"), List.of("loss", "logp", "gradient"), List.of(
                        new Example(first, List.of(loss, probabilities, HostValue.floats(flatScores,
                                .075f, -.225f, .075f, .075f, .175f, .175f, .175f, -.525f))),
                        new Example(second, List.of(loss, probabilities, HostValue.floats(flatScores,
                                .075f, .175f, -.225f, .175f, .075f, .175f, .075f, -.525f))),
                        new Example(ignored, List.of(loss, HostValue.floats(flatScores, nan, -log, nan, -log, nan, -log, nan, -log),
                                HostValue.floats(flatScores, 0, .25f, 0, .25f, 0, .25f, 0, -.75f)))),
                List.of(badShape, badWeights));
    }

    @Test void finitePredicateExportsBothSignsOfInfinityAndLowPrecisionInputs() throws Exception {
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("n")));
        var brain = input(BFLOAT16, 6);
        var shape = Shape.of(6);
        var low = low(BFLOAT16, shape, -0.0f, 0.0f, 0x1.fep127f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY);
        var values = doubles(shape, -0.0, 0.0, Double.MAX_VALUE, NaN, POSITIVE_INFINITY, NEGATIVE_INFINITY);
        var finite = flags(shape, (byte) 1, (byte) 1, (byte) 1, (byte) 0, (byte) 0, (byte) 0);
        compare("is-finite", "native-finite-predicate", true, List.of(x, brain), List.of(x.isFinite(), brain.isFinite()),
                List.of("x", "brain"), List.of("finite", "brain_finite"),
                List.of(new Example(List.of(values, low), List.of(finite, finite)),
                        new Example(List.of(doubles(Shape.of(0)), low), List.of(flags(Shape.of(0)), finite))), List.of());
    }

    @Test void nativeClampExportsTypedBoundsWithEmptyAndNonfiniteOperands() throws Exception {
        var x = Tensor.input(FLOAT64, Shape.ofDimensions(new DynamicDimension("n")));
        var half = input(FLOAT16, 4);
        var brain = input(BFLOAT16, 4);
        var sample = doubles(Shape.of(7), NEGATIVE_INFINITY, -1, -0.0, 0.0, 0.75, POSITIVE_INFINITY, NaN);
        var fp16 = low(FLOAT16, Shape.of(4), -2f, -0.0f, 0.5f, Float.POSITIVE_INFINITY);
        var bf16 = low(BFLOAT16, Shape.of(4), -2f, -0.0f, 0.5f, Float.POSITIVE_INFINITY);
        var halfExpected = low(FLOAT16, Shape.of(4), -0.75f, -0.0f, 0.5f, 1.5f);
        var brainExpected = low(BFLOAT16, Shape.of(4), -0.75f, -0.0f, 0.5f, 1.5f);
        compare("clamp", "native-typed-clamp", true, List.of(x, half, brain),
                List.of(x.clamp(-0.75, 1.5), half.clamp(ScalarValue.float16(-0.75f), ScalarValue.float16(1.5f)),
                        brain.clamp(ScalarValue.bfloat16(-0.75f), ScalarValue.bfloat16(1.5f))),
                List.of("x", "half", "brain"), List.of("bounded", "bounded_half", "bounded_brain"), List.of(
                        new Example(List.of(sample, fp16, bf16), List.of(
                                doubles(Shape.of(7), -0.75, -0.75, -0.0, 0.0, 0.75, 1.5, NaN), halfExpected, brainExpected)),
                        new Example(List.of(doubles(Shape.of(0)), fp16, bf16),
                                List.of(doubles(Shape.of(0)), halfExpected, brainExpected))), List.of());
    }

    @Test void physicalFloat8ClampUsesPortableWorkingPrecision() throws Exception {
        var x = input(FLOAT32, 6);
        var result = x.cast(DataType.FLOAT8_E5M2)
                .clamp(ScalarValue.float8E5m2(-1), ScalarValue.float8E5m2(2)).cast(FLOAT32);
        var nativeModel = artifact(List.of(x), List.of(result), List.of("x"), List.of("bounded"));
        var wire = directory.resolve("f8-clamp.onnx");
        Onnx.write(wire, nativeModel);
        var decoded = Onnx.read(wire);
        var feed = HostValue.floats(Shape.of(6), Float.NEGATIVE_INFINITY, -0.0f, 0.5f, 1, Float.POSITIVE_INFINITY, Float.NaN);
        var expected = new float[]{-1, -0.0f, 0.5f, 1, 2, Float.NaN};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var original = Execution.on(runtime).load(nativeModel).compileInference();
             var imported = Execution.on(runtime).load(decoded).compileInference()) {
            for (var session : List.of(original, imported)) {
                var actual = session.run(List.of(feed)).getFirst().toFloatArray();
                assertArrayEquals(expected, actual, 0f);
                assertEquals(Integer.MIN_VALUE, Float.floatToRawIntBits(actual[1]));
            }
        }
        OnnxConformance.checkReferenceContract(wire, "native-physical-float8-clamp");
    }

    @Test void mixedNumericOperandsKeepNativePromotionAndBroadcastAcrossExport() throws Exception {
        var x = input(FLOAT32, 2, 1);
        var y = input(FLOAT64, 1, 3);
        var a = input(INT32, 2, 1);
        var b = input(INT64, 1, 3);
        var half = input(FLOAT16, 2);
        var brain = input(BFLOAT16, 2);
        var less = x.lessThan(y);
        var outputs = List.of(x.add(y), less, x.notEqualTo(y), Tensor.where(less, x, y),
                a.maximum(b), a.equalTo(b), half.mul(brain));
        var shape = Shape.of(2, 3);
        long high = (1L << 55) + 1;
        var example = new Example(List.of(HostValue.floats(Shape.of(2, 1), 16777216, -1),
                doubles(Shape.of(1, 3), 16777216.5, -1, NaN), HostValue.ints(Shape.of(2, 1), -2, 42),
                HostValue.longs(Shape.of(1, 3), high, -2, Long.MIN_VALUE),
                low(FLOAT16, Shape.of(2), 1.5f, 0.125f), low(BFLOAT16, Shape.of(2), 2, -0.5f)), List.of(
                doubles(shape, 33554432.5, 16777215, NaN, 16777215.5, -2, NaN),
                flags(shape, (byte) 1, (byte) 0, (byte) 0, (byte) 1, (byte) 0, (byte) 0),
                flags(shape, (byte) 1, (byte) 1, (byte) 1, (byte) 1, (byte) 0, (byte) 1),
                doubles(shape, 16777216, -1, NaN, -1, -1, NaN),
                HostValue.longs(shape, high, -2, -2, high, 42, 42),
                flags(shape, (byte) 0, (byte) 1, (byte) 0, (byte) 0, (byte) 0, (byte) 0),
                HostValue.floats(Shape.of(2), 3, -0.0625f)));
        compare("mixed-promotion", "native-mixed-promotion", false, List.of(x, y, a, b, half, brain), outputs,
                List.of("x", "y", "a", "b", "half", "brain"),
                List.of("sum", "less", "not_equal", "select", "maximum", "equal", "product"), List.of(example), List.of());
    }

    private void compare(String name, String oracle, boolean symbolic, List<Tensor> inputs, List<Tensor> outputs,
                         List<String> inputNames, List<String> outputNames, List<Example> examples,
                         List<List<HostValue>> invalid) throws Exception {
        var nativeModel = artifact(inputs, outputs, inputNames, outputNames);
        var saved = directory.resolve(name + ".synmodel");
        Artifacts.save(saved, nativeModel);
        var restored = Artifacts.loadCurrent(saved);
        var exported = directory.resolve(name + ".onnx");
        Onnx.write(exported, restored);
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(proto.getGraph().getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        assertEquals(outputNames, proto.getGraph().getOutputList().stream().map(output -> output.getName()).toList());
        assertEquals(inputNames, proto.getGraph().getInputList().stream().map(input -> input.getName()).toList());
        assertEquals(17, proto.getOpsetImport(0).getVersion());
        var models = List.of(nativeModel, restored, Onnx.read(exported));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (int stage = 0; stage < models.size(); stage++) {
                    var builder = Execution.on(runtime).load(models.get(stage));
                    if (symbolic) builder = builder.polymorphic();
                    try (var session = builder.compileInference()) {
                        var context = name + " " + provider + " stage " + stage;
                        for (var args : invalid) assertThrows(RuntimeException.class, () -> session.run(args), context);
                        for (var example : examples) {
                            var result = session.run(example.inputs());
                            assertEquals(example.outputs().size(), result.size(), context);
                            for (int i = 0; i < result.size(); i++) {
                                check(example.outputs().get(i), result.get(i), context + " " + outputNames.get(i));
                            }
                        }
                    }
                }
            }
        }
        if (oracle != null) OnnxConformance.checkNativeExport(exported, oracle);
    }

    private static ModelArtifact artifact(List<Tensor> inputs, List<Tensor> outputs,
                                          List<String> inputNames, List<String> outputNames) {
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames);
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
    }

    private static void check(HostValue expected, HostValue actual, String description) {
        assertEquals(expected.descriptor(), actual.descriptor(), description);
        switch (expected.descriptor().dataType()) {
            case FLOAT64 -> {
                double[] values = expected.toDoubleArray(), got = actual.toDoubleArray();
                assertArrayEquals(values, got, 1e-12, description);
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == 0) assertEquals(Double.doubleToRawLongBits(values[i]), Double.doubleToRawLongBits(got[i]), description);
                }
            }
            case FLOAT32 -> assertArrayEquals(expected.toFloatArray(), actual.toFloatArray(), 1e-6f, description);
            default -> assertArrayEquals(expected.toByteArray(), actual.toByteArray(), description);
        }
    }

    private static Tensor input(DataType type, long... shape) { return Tensor.input(type, Shape.of(shape)); }
    private static HostValue doubles(Shape shape, double... values) { return HostValue.doubles(shape, values); }
    private static HostValue flags(Shape shape, byte... values) { return HostValue.copyOf(new TensorDescriptor(BOOL, shape), values); }

    private static HostValue low(DataType type, Shape shape, float... values) {
        var bits = new short[values.length];
        for (int i = 0; i < values.length; i++) {
            bits[i] = type == FLOAT16 ? Float16Bits.fromFloat(values[i]) : BFloat16Bits.fromFloat(values[i]);
        }
        return HostValue.copyOf(new TensorDescriptor(type, shape), MemorySegment.ofArray(bits));
    }

    private static List<HostValue> withLabels(List<HostValue> data, long first, long second) {
        return List.of(data.get(0), data.get(1), data.get(2), data.get(3), HostValue.longs(Shape.of(2), first, second));
    }

    private record Example(List<HostValue> inputs, List<HostValue> outputs) {}
}
