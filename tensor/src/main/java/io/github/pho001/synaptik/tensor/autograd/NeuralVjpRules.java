package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.AttentionBatch;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.NeuralInference;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/** Neural pullbacks built from differentiable expression operations. */
final class NeuralVjpRules {
    private NeuralVjpRules() { }

    static List<Tensor> apply(NeuralOperation operation, List<Tensor> inputs, List<Tensor> outputs, int outputIndex, Tensor gradient) {
        Tensor output = outputs.get(outputIndex);
        return switch (operation) {
            case NeuralOperation.Softmax op -> List.of(softmax(output, gradient, op.axis(), false));
            case NeuralOperation.LogSoftmax op -> List.of(softmax(output, gradient, op.axis(), true));
            case NeuralOperation.LayerNorm op -> norm(inputs, output, gradient, op.normalizedShape(), op.epsilon(), false);
            case NeuralOperation.AffineLayerNorm op -> norm(inputs, output, gradient, op.normalizedShape(), op.epsilon(), false);
            case NeuralOperation.RmsNorm op -> norm(inputs, output, gradient, op.normalizedShape(), op.epsilon(), true);
            case NeuralOperation.AffineRmsNorm op -> norm(inputs, output, gradient, op.normalizedShape(), op.epsilon(), true);
            case NeuralOperation.BatchNormInference op -> batchInference(inputs, output, gradient, op);
            case NeuralOperation.BatchNormTraining op -> batchTraining(inputs, outputs, outputIndex, gradient, op);
            case NeuralOperation.MeanSquaredError op -> squaredError(inputs, output, gradient, op.reduction());
            case NeuralOperation.DenseCategoricalCrossEntropyWithLogits op -> denseCategorical(inputs, output, gradient, op);
            case NeuralOperation.IndexCategoricalCrossEntropyWithLogits op -> indexCategorical(inputs, output, gradient, op);
            case NeuralOperation.ScaledDotProductAttention _ -> throw new IllegalStateException("Attention requires joint cotangents");
        };
    }

    private static Tensor softmax(Tensor output, Tensor gradient, int axis, boolean logarithm) {
        return normalize(softmaxCotangent(output, gradient, axis, logarithm), output);
    }

    static Tensor softmaxCotangent(Tensor output, Tensor gradient, int axis, boolean logarithm) {
        DataType type = workingType(output);
        Tensor saved = cast(output, type), upstream = cast(gradient, type);
        if (!logarithm) return saved.mul(upstream.sub(upstream.mul(saved).sum(axis, true)));
        var total = upstream.sum(axis, true);
        var zero = Tensor.scalar(ScalarValue.zero(type));
        // With zero total seed weight the normalization term cancels, even for an unused singular row.
        var correction = Tensor.where(total.equalTo(zero), zero, saved.exp().mul(total));
        return upstream.sub(correction);
    }

    private static List<Tensor> norm(List<Tensor> inputs, Tensor output, Tensor gradient, Shape normalizedShape, ScalarValue epsilon, boolean rms) {
        Tensor input = inputs.getFirst();
        Shape shape = input.descriptor().shape();
        int[] axes = IntStream.range(shape.rank() - normalizedShape.rank(), shape.rank()).toArray();
        int[] prefix = IntStream.range(0, shape.rank() - normalizedShape.rank()).toArray();
        DataType type = workingType(output);
        Tensor x = cast(input, type);
        Tensor g = cast(gradient, type);
        Tensor centered = rms ? x : x.sub(x.mean(axes, true));
        Tensor inverse = addScalar(centered.mul(centered).mean(axes, true), epsilon).rsqrt();
        Tensor h = inputs.size() == 1 ? g : g.mul(align(cast(inputs.get(1), type), shape, axes));
        Tensor dx = rms
                ? inverse.mul(h).sub(x.mul(inverse).mul(inverse).mul(inverse).mul(h.mul(x).mean(axes, true)))
                : inverse.mul(h.sub(h.mean(axes, true)).sub(centered.mul(inverse).mul(inverse).mul(h.mul(centered).mean(axes, true))));
        if (inputs.size() == 1) return List.of(cast(dx, input.descriptor().dataType()));
        Tensor ds = reduceTo(rms ? g.mul(centered).mul(inverse) : g.mul(centered.mul(inverse)), inputs.get(1), prefix);
        if (rms) return List.of(cast(dx, input.descriptor().dataType()), ds);
        return List.of(cast(dx, input.descriptor().dataType()), ds, reduceTo(g, inputs.get(2), prefix));
    }

    private static List<Tensor> batchInference(List<Tensor> inputs, Tensor output, Tensor gradient, NeuralOperation.BatchNormInference operation) {
        Tensor input = inputs.getFirst();
        Shape shape = input.descriptor().shape();
        int[] channel = {operation.channelAxis()};
        int[] axes = excludingAxis(shape, operation.channelAxis());
        DataType type = workingType(output);
        Tensor g = cast(gradient, type), x = cast(input, type);
        Tensor scale = align(cast(inputs.get(1), type), shape, channel);
        Tensor mean = align(cast(inputs.get(3), type), shape, channel);
        Tensor variance = align(cast(inputs.get(4), type), shape, channel);
        Tensor inverse = addScalar(variance, operation.epsilon()).rsqrt();
        Tensor centered = x.sub(mean);
        Tensor dx = g.mul(scale).mul(inverse);
        return List.of(cast(dx, input.descriptor().dataType()),
                reduceTo(g.mul(centered).mul(inverse), inputs.get(1), axes),
                reduceTo(g, inputs.get(2), axes),
                reduceTo(dx.neg(), inputs.get(3), axes),
                reduceTo(g.mul(number(type, -0.5)).mul(scale).mul(centered).mul(inverse).mul(inverse).mul(inverse), inputs.get(4), axes));
    }

    private static List<Tensor> batchTraining(List<Tensor> inputs, List<Tensor> outputs, int outputIndex, Tensor gradient, NeuralOperation.BatchNormTraining operation) {
        if (outputIndex >= 3) throw new UnsupportedOperationException("saved auxiliary output is non-differentiable as an independent cotangent root");
        Tensor input = inputs.getFirst();
        Shape shape = input.descriptor().shape();
        int[] channel = {operation.channelAxis()};
        int[] axes = excludingAxis(shape, operation.channelAxis());
        DataType type = workingType(outputs.get(outputIndex));
        Tensor g = cast(gradient, type), x = cast(input, type);
        Tensor savedMean = align(cast(outputs.get(3), type), shape, channel);
        Tensor[] result = new Tensor[5];
        if (outputIndex == 0) {
            Tensor inverse = align(cast(outputs.get(4), type), shape, channel);
            Tensor scale = align(cast(inputs.get(1), type), shape, channel);
            Tensor centered = x.sub(savedMean), h = g.mul(scale);
            Tensor dx = inverse.mul(h.sub(h.mean(axes, true)).sub(centered.mul(inverse).mul(inverse).mul(h.mul(centered).mean(axes, true))));
            result[0] = cast(dx, input.descriptor().dataType());
            result[1] = reduceTo(g.mul(centered).mul(inverse), inputs.get(1), axes);
            result[2] = reduceTo(g, inputs.get(2), axes);
        } else {
            Tensor count = CreationOps.onesLike(x).sum(axes, true);
            Tensor aligned = align(mulScalar(g, operation.momentum()), shape, channel);
            Tensor oneMinusMomentum = CreationOps.onesLike(g).sub(CreationOps.scalar(operation.momentum()));
            if (outputIndex == 1) {
                result[0] = cast(aligned.div(count.expand(shape)), input.descriptor().dataType());
                result[3] = cast(g.mul(oneMinusMomentum), inputs.get(3).descriptor().dataType());
            } else {
                result[0] = cast(aligned.mul(number(type, 2)).mul(x.sub(savedMean)).div(count.sub(CreationOps.onesLike(count)).expand(shape)), input.descriptor().dataType());
                result[4] = cast(g.mul(oneMinusMomentum), inputs.get(4).descriptor().dataType());
            }
        }
        return Arrays.asList(result);
    }

    private static List<Tensor> squaredError(List<Tensor> inputs, Tensor output, Tensor gradient, LossReduction reduction) {
        Tensor prediction = inputs.get(0), target = inputs.get(1);
        DataType type = output.descriptor().dataType();
        Tensor difference = cast(prediction, type).sub(cast(target, type));
        Tensor restored = restore(gradient, prediction.descriptor().shape(), reduction);
        return List.of(normalize(difference.mul(number(type, 2)).mul(restored), prediction),
                normalize(difference.mul(number(type, -2)).mul(restored), target));
    }

    private static List<Tensor> denseCategorical(List<Tensor> inputs, Tensor output, Tensor gradient, NeuralOperation.DenseCategoricalCrossEntropyWithLogits operation) {
        Tensor logitsInput = inputs.get(0), targetInput = inputs.get(1);
        DataType type = lossWorkingType(output);
        Tensor logits = cast(logitsInput, type), target = cast(targetInput, type);
        int axis = operation.axis();
        Shape sampleShape = NeuralInference.removeAxis(logits.descriptor().shape(), axis);
        Tensor restored = restore(cast(gradient, type), sampleShape, operation.reduction()).expandDims(axis);
        Tensor zeroTarget = target.equalTo(CreationOps.zerosLike(target));
        Tensor membership = Tensor.where(zeroTarget, CreationOps.zerosLike(target), CreationOps.onesLike(target)).sum(axis, true);
        Tensor emptyRow = membership.equalTo(CreationOps.zerosLike(membership));
        Tensor safeLogits = Tensor.where(emptyRow, CreationOps.zerosLike(logits), logits);
        Tensor probabilities = categoricalProbabilities(safeLogits, axis);
        Tensor targetMass = target.sum(axis, true);
        Tensor safeScale = Tensor.where(emptyRow, CreationOps.zerosLike(restored), restored);
        Tensor raw = probabilities.mul(targetMass).sub(target).mul(safeScale);
        Tensor dx = normalize(Tensor.where(emptyRow, CreationOps.zerosLike(raw), raw), logitsInput);
        Tensor maximum = logits.max(axis, true);
        Tensor shifted = logits.sub(maximum);
        Tensor logProbabilities = shifted.sub(shifted.exp().sum(axis, true).log());
        Tensor excluded = zeroTarget.logicalAnd(logProbabilities.isFinite().logicalNot());
        Tensor safeLogProbabilities = Tensor.where(excluded, CreationOps.zerosLike(logProbabilities), logProbabilities);
        safeScale = Tensor.where(excluded, CreationOps.zerosLike(restored), restored);
        raw = safeLogProbabilities.neg().mul(safeScale);
        Tensor dt = normalize(Tensor.where(excluded, CreationOps.zerosLike(raw), raw), targetInput);
        return List.of(dx, dt);
    }

    private static List<Tensor> indexCategorical(List<Tensor> inputs, Tensor output, Tensor gradient, NeuralOperation.IndexCategoricalCrossEntropyWithLogits operation) {
        var logitsInput = inputs.getFirst();
        var type = lossWorkingType(output);
        var logits = cast(logitsInput, type);
        var labels = cast(inputs.get(1), DataType.INT64);
        var shape = logits.descriptor().shape();
        int axis = operation.axis();
        var samples = NeuralInference.removeAxis(shape, axis);
        if (!samples.equals(labels.descriptor().shape())) {
            var expected = Tensor.concat(0, RuntimeShapeOps.shape(logits, 0, axis), RuntimeShapeOps.shape(logits, axis + 1, shape.rank()));
            var checked = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(labels), expected);
            labels = RuntimeShapeOps.reshape(labels, checked, true, samples);
        }
        var depth = RuntimeShapeOps.extent(logits, axis);
        var invalid = labels.lessThan(CreationOps.scalar(ScalarValue.int64(0))).logicalOr(labels.greaterOrEqual(depth));
        Tensor active = null;
        if (operation.ignoreIndex().isPresent()) {
            var sentinel = operation.ignoreIndex().orElseThrow();
            long value = sentinel.dataType() == DataType.INT32 ? sentinel.int32Value() : sentinel.int64Value();
            active = labels.notEqualTo(CreationOps.scalar(ScalarValue.int64(value)));
            invalid = invalid.logicalAnd(active);
        }
        // Tie validation to the class extent, even for a gradient-only or empty output.
        var wanted = depth.expandDims(0);
        var checked = RuntimeShapeOps.requireMatchingExtents(wanted.add(invalid.cast(DataType.INT64).sum()), wanted);
        var classes = RuntimeShapeOps.iota(checked.squeeze(0), Shape.ofDimensions(shape.dimension(axis)));
        var classAxes = new Dimension[shape.rank()];
        Arrays.fill(classAxes, new StaticDimension(1));
        classAxes[axis] = shape.dimension(axis);
        var hot = labels.expandDims(axis).equalTo(classes.reshape(Shape.ofDimensions(classAxes))).cast(type);
        var scale = cast(gradient, type);
        if (operation.reduction() == LossReduction.NONE) {
            if (!scale.descriptor().shape().equals(samples))
                scale = RuntimeShapeOps.reshape(scale, RuntimeShapeOps.shape(labels), true, samples);
        } else {
            scale = scale.expand(samples);
            if (operation.reduction() == LossReduction.MEAN) {
                var count = active == null ? RuntimeShapeOps.shape(labels).prod() : active.cast(DataType.INT64).sum();
                scale = scale.div(count.cast(type));
            }
        }
        scale = scale.expandDims(axis);
        var zero = CreationOps.scalar(ScalarValue.zero(type));
        var activeRow = active == null ? null : active.expandDims(axis);
        var safeLogits = activeRow == null ? logits : Tensor.where(activeRow, logits, zero);
        if (activeRow != null) scale = Tensor.where(activeRow, scale, zero);
        var raw = categoricalProbabilities(safeLogits, axis).sub(hot).mul(scale);
        return Arrays.asList(normalize(activeRow == null ? raw : Tensor.where(activeRow, raw, zero), logitsInput), null);
    }

    private static Tensor categoricalProbabilities(Tensor logits, int axis) {
        Tensor exponentials = logits.sub(logits.max(axis, true)).exp();
        return exponentials.div(exponentials.sum(axis, true));
    }

    private static Tensor restore(Tensor gradient, Shape domain, LossReduction reduction) {
        if (reduction == LossReduction.NONE) return gradient;
        Tensor restored = gradient.expand(domain);
        if (reduction == LossReduction.MEAN) restored = restored.div(CreationOps.full(domain, ScalarValue.one(gradient.descriptor().dataType())).sum());
        return restored;
    }

    static List<Tensor> attention(NeuralOperation.ScaledDotProductAttention operation,
                                  List<Tensor> inputs, List<Tensor> outputs, List<Tensor> gradients, VjpContext context) {
        DataType type = workingType(outputs.getFirst());
        Tensor query = cast(inputs.get(0), type), key = cast(inputs.get(1), type);
        Tensor weights;
        if (operation.includeWeights() && outputs.getFirst().descriptor().dataType() == type) {
            weights = outputs.get(1);
        } else {
            // Keep the forward's working probabilities, not a widened copy of public low weights.
            Tensor value = cast(inputs.get(2), type);
            var working = inputs.size() == 4
                    ? query.scaledDotProductAttentionWithWeights(key, value, inputs.get(3), operation.parameters())
                    : query.scaledDotProductAttentionWithWeights(key, value, operation.parameters());
            weights = working.weights();
            Tensor output = cast(working.output(), outputs.getFirst().descriptor().dataType());
            List<Tensor> publicValues = operation.includeWeights()
                    ? List.of(output, cast(weights, outputs.get(1).descriptor().dataType())) : List.of(output);
            context.primal(outputs, publicValues, List.of(working.output(), weights));
        }
        Tensor eligible = attentionEligibility(inputs, weights.descriptor().shape(), operation.parameters());
        Tensor[] result = new Tensor[inputs.size()];
        Tensor weightGradient = operation.includeWeights() && gradients.get(1) != null ? cast(gradients.get(1), type) : null;
        var batch = eligible != null && weights.descriptor().shape().rank() >= 32 ? new AttentionBatch(weights) : null;
        if (batch != null) {
            eligible = batch.packScores(eligible);
            weights = batch.pack(weights);
            query = batch.pack(query);
            key = batch.pack(key);
            if (weightGradient != null) weightGradient = batch.pack(weightGradient);
        }
        if (gradients.getFirst() != null) {
            Tensor value = cast(inputs.get(2), type), upstream = cast(gradients.getFirst(), type);
            if (batch != null) {
                value = batch.pack(value);
                upstream = batch.pack(upstream);
            }
            Tensor fromOutput = eligible == null ? upstream.matmul(swapLastTwo(value))
                    : maskedProduct(upstream.expandDims(upstream.descriptor().shape().rank() - 1),
                            value.expandDims(value.descriptor().shape().rank() - 2), eligible).sum(-1);
            weightGradient = weightGradient == null ? fromOutput : fromOutput.add(weightGradient);
            // Contract from the value-width side instead of transposing the larger score matrix.
            Tensor valueGradient = eligible == null ? swapLastTwo(swapLastTwo(upstream).matmul(weights))
                    : maskedProduct(weights.expandDims(weights.descriptor().shape().rank()),
                            upstream.expandDims(upstream.descriptor().shape().rank() - 1), eligible).sum(-3);
            result[2] = normalize(batch == null ? valueGradient : batch.restore(valueGradient, inputs.get(2)), inputs.get(2));
        }
        Tensor scoreGradient = applyScale(softmaxPullback(weights, weightGradient, eligible), query, operation.parameters());
        Tensor queryGradient = eligible == null ? scoreGradient.matmul(key)
                : maskedProduct(scoreGradient.expandDims(scoreGradient.descriptor().shape().rank()),
                        key.expandDims(key.descriptor().shape().rank() - 2), eligible).sum(-2);
        Tensor keyGradient = eligible == null ? swapLastTwo(swapLastTwo(query).matmul(scoreGradient))
                : maskedProduct(scoreGradient.expandDims(scoreGradient.descriptor().shape().rank()),
                        query.expandDims(query.descriptor().shape().rank() - 1), eligible).sum(-3);
        result[0] = normalize(batch == null ? queryGradient : batch.restore(queryGradient, inputs.get(0)), inputs.get(0));
        result[1] = normalize(batch == null ? keyGradient : batch.restore(keyGradient, inputs.get(1)), inputs.get(1));
        return Arrays.asList(result);
    }

    private static Tensor attentionEligibility(List<Tensor> inputs, Shape scoreShape, ScaledDotProductAttentionParameters parameters) {
        Tensor eligible = inputs.size() == 4 ? inputs.get(3).expand(scoreShape) : null;
        if (parameters.causal()) {
            int rank = scoreShape.rank();
            Tensor causal = Tensor.iota(scoreShape, rank - 1, DataType.INT64)
                    .lessOrEqual(Tensor.iota(scoreShape, rank - 2, DataType.INT64));
            eligible = eligible == null ? causal : eligible.logicalAnd(causal);
        }
        return eligible;
    }

    private static Tensor softmaxPullback(Tensor weights, Tensor upstream, Tensor eligible) {
        if (eligible != null) {
            weights = keepEligible(weights, eligible);
            upstream = keepEligible(upstream, eligible);
        }
        Tensor centered = upstream.sub(upstream.mul(weights).sum(weights.descriptor().shape().rank() - 1, true));
        if (eligible != null) centered = keepEligible(centered, eligible);
        return weights.mul(centered);
    }

    /** Select both factors before multiplication so excluded edges remain inactive in higher derivatives. */
    private static Tensor maskedProduct(Tensor left, Tensor right, Tensor eligible) {
        Tensor expanded = eligible.expandDims(eligible.descriptor().shape().rank());
        return keepEligible(left, expanded).mul(keepEligible(right, expanded));
    }

    private static Tensor keepEligible(Tensor tensor, Tensor eligible) {
        return Tensor.where(eligible, tensor, CreationOps.zerosLike(tensor));
    }

    private static Tensor applyScale(Tensor value, Tensor query, ScaledDotProductAttentionParameters parameters) {
        if (parameters.scale().isPresent()) {
            ScalarValue scale = parameters.scale().orElseThrow();
            DataType type = value.descriptor().dataType();
            Tensor working = scale.dataType() == DataType.FLOAT32 && type != DataType.FLOAT64 && type != DataType.FLOAT32 ? cast(value, DataType.FLOAT32) : value;
            return mulScalar(working, scale);
        }
        Dimension embedding = query.descriptor().shape().dimension(query.descriptor().shape().rank() - 1);
        DataType type = lossWorkingType(query);
        Tensor scale = CreationOps.full(Shape.ofDimensions(embedding), ScalarValue.one(type)).sum().rsqrt();
        return cast(value, type).mul(scale);
    }

    private static Tensor swapLastTwo(Tensor tensor) {
        int rank = tensor.descriptor().shape().rank();
        int[] axes = IntStream.range(0, rank).toArray();
        axes[rank - 2] = rank - 1;
        axes[rank - 1] = rank - 2;
        return tensor.permute(axes);
    }

    private static Tensor align(Tensor tensor, Shape target, int[] mappedAxes) {
        Dimension[] dimensions = new Dimension[target.rank()];
        Arrays.fill(dimensions, new StaticDimension(1));
        for (int index = 0; index < mappedAxes.length; index++) dimensions[mappedAxes[index]] = tensor.descriptor().shape().dimension(index);
        Shape shape = Shape.ofDimensions(dimensions);
        Tensor aligned = tensor.descriptor().shape().equals(shape) ? tensor : tensor.reshape(shape);
        return aligned.descriptor().shape().equals(target) ? aligned : aligned.expand(target);
    }

    private static Tensor reduceTo(Tensor tensor, Tensor target, int[] axes) {
        Tensor reduced = tensor.sum(axes, false);
        if (!reduced.descriptor().shape().equals(target.descriptor().shape())) reduced = reduced.reshape(target.descriptor().shape());
        return cast(reduced, target.descriptor().dataType());
    }

    private static int[] excludingAxis(Shape shape, int excluded) {
        return IntStream.range(0, shape.rank()).filter(axis -> axis != excluded).toArray();
    }

    private static Tensor normalize(Tensor gradient, Tensor input) {
        Tensor result = gradient.descriptor().shape().equals(input.descriptor().shape()) ? gradient : gradient.sumToShape(input.descriptor().shape());
        return cast(result, input.descriptor().dataType());
    }

    private static DataType workingType(Tensor tensor) {
        DataType type = tensor.descriptor().dataType();
        return type == DataType.FLOAT16 || type == DataType.BFLOAT16 || type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2 ? DataType.FLOAT32 : type;
    }
    private static DataType lossWorkingType(Tensor tensor) { return tensor.descriptor().dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32; }
    private static Tensor cast(Tensor tensor, DataType type) { return tensor.descriptor().dataType() == type ? tensor : tensor.cast(type); }
    private static Tensor addScalar(Tensor tensor, ScalarValue scalar) { return tensor.add(CreationOps.scalar(scalar)); }
    private static Tensor mulScalar(Tensor tensor, ScalarValue scalar) { return tensor.mul(CreationOps.scalar(scalar)); }
    private static Tensor number(DataType type, double value) { return CreationOps.scalar(CastValueConversions.convert(ScalarValue.float64(value), type)); }
}
