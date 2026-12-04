package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.OptionalLong;

/** Sparse, optionally class-weighted losses with exact integer ignore indices. */
public final class ClassificationLossOps {
    private ClassificationLossOps() {}

    /** The reduced loss and the per-class log probabilities of the logits. */
    public record CrossEntropyResult(Tensor loss, Tensor logProbabilities) {}

    /** Computes loss and log-softmax, checking actual non-class extents even when the rank varies. */
    public static CrossEntropyResult softmaxCrossEntropy(Tensor logits, Tensor targets, int classAxis,
                                                         Tensor classWeights, LossReduction reduction,
                                                         OptionalLong ignoreIndex) {
        var layout = layout(logits, targets, classAxis, classWeights);
        var logProbabilities = layout.scores().logSoftmax(layout.axis());
        var loss = loss(logProbabilities, layout.targets(), layout.axis(), layout.weights(), reduction, ignoreIndex);
        return new CrossEntropyResult(restoreLoss(layout, targets, loss, reduction),
                restore(logProbabilities, layout.scoreShape(), logits.descriptor().shape()));
    }

    /** Computes loss from log probabilities, checking actual shapes. Pass null class weights for an unweighted loss. */
    public static Tensor negativeLogLikelihood(Tensor logProbabilities, Tensor targets, int classAxis,
                                               Tensor classWeights, LossReduction reduction,
                                               OptionalLong ignoreIndex) {
        var layout = layout(logProbabilities, targets, classAxis, classWeights);
        var loss = loss(layout.scores(), layout.targets(), layout.axis(), layout.weights(), reduction, ignoreIndex);
        return restoreLoss(layout, targets, loss, reduction);
    }

    private static Tensor loss(Tensor logProbabilities, Tensor targets, int axis, Tensor classWeights,
                               LossReduction reduction, OptionalLong ignoreIndex) {
        var type = logProbabilities.descriptor().dataType();
        var indices = targets.cast(DataType.INT64);
        Tensor keep = null;
        Tensor zero = null;
        if (ignoreIndex.isPresent()) {
            keep = indices.notEqualTo(index(ignoreIndex.getAsLong()));
            var classes = RuntimeShapeOps.extent(logProbabilities, axis);
            var invalid = indices.lessThan(index(0)).logicalOr(indices.greaterOrEqual(classes));
            // The dedicated zero lane also handles ignored targets when there are no classes at all.
            indices = Tensor.where(keep, Tensor.where(invalid, index(Long.MAX_VALUE), indices), classes);
            var fill = ScalarValue.zero(type);
            logProbabilities = padEnd(logProbabilities, axis, fill);
            if (classWeights != null) classWeights = padEnd(classWeights, 0, ScalarValue.zero(classWeights.descriptor().dataType()));
            zero = Tensor.scalar(fill);
        }
        var loss = logProbabilities.gatherElements(indices.expandDims(axis), axis).squeeze(axis).neg();
        var weights = classWeights == null ? null : classWeights.gather(indices, 0);
        if (weights != null) loss = loss.mul(weights);
        if (keep != null) loss = Tensor.where(keep, loss, zero);
        return switch (reduction) {
            case NONE -> loss;
            case SUM -> loss.sum();
            case MEAN -> {
                if (weights == null && keep == null) yield loss.mean();
                if (weights == null) weights = keep.cast(type);
                yield loss.sum().div(weights.sum());
            }
        };
    }

    private static Layout layout(Tensor scores, Tensor targets, int classAxis, Tensor classWeights) {
        var score = scores.descriptor();
        var labels = targets.descriptor();
        if (score.hasLogicalFormat() || !score.dataType().isFloating())
            throw new IllegalArgumentException("Classification scores must be floating point");
        if (labels.hasLogicalFormat() || labels.dataType() != DataType.INT32 && labels.dataType() != DataType.INT64)
            throw new IllegalArgumentException("Classification targets must be INT32 or INT64");
        var scoreShape = score.shape();
        var targetShape = labels.shape();
        int axis = scoreShape.isRanked() ? scoreShape.normalizeAxis(classAxis) : classAxis;
        if (scoreShape.isRanked() && targetShape.isRanked()) {
            if (targetShape.rank() != scoreShape.rank() - 1)
                throw new IllegalArgumentException("Scores must have one more axis than targets");
            boolean check = false;
            for (int i = 0; i < targetShape.rank(); i++) {
                var actual = targetShape.dimension(i);
                var expected = scoreShape.dimension(i < axis ? i : i + 1);
                if (differentStaticExtent(actual, expected))
                    throw new IllegalArgumentException("Targets must match the non-class score extents");
                check |= !actual.equals(expected);
            }
            if (check) targets = checkedShape(targets, Tensor.concat(0, RuntimeShapeOps.shape(scores, 0, axis),
                    RuntimeShapeOps.shape(scores, axis + 1, Integer.MAX_VALUE)));
            return new Layout(scores, targets, checkedWeights(classWeights, scores, axis, null), axis, null, null);
        }

        var layout = RuntimeShapeOps.partition(scores, axis);
        var checked = checkedShape(targets, layout.excludingAxis());
        var outer = layout.outer();
        var inner = layout.inner();
        return new Layout(
                RuntimeShapeOps.reshape(scores, Tensor.stack(0, outer, layout.width(), inner), true),
                RuntimeShapeOps.reshape(checked, Tensor.stack(0, outer, inner), true),
                checkedWeights(classWeights, scores, axis, layout.width()), 1, RuntimeShapeOps.shape(scores), RuntimeShapeOps.shape(checked));
    }

    private static Tensor checkedWeights(Tensor weights, Tensor scores, int axis, Tensor classes) {
        if (weights == null) return null;
        var shape = weights.descriptor().shape();
        var source = scores.descriptor().shape();
        if (!weights.descriptor().hasSameElementType(scores.descriptor()) || shape.isRanked() && shape.rank() != 1)
            throw new IllegalArgumentException("A weight vector must contain one element of the score dtype per class");
        if (source.isRanked() && shape.isRanked()) {
            var actual = shape.dimension(0);
            var expected = source.dimension(axis);
            if (differentStaticExtent(actual, expected))
                throw new IllegalArgumentException("A weight vector must contain one element per class");
            if (actual.equals(expected)) return weights;
        }
        var wanted = (classes == null ? RuntimeShapeOps.extent(scores, axis) : classes).expandDims(0);
        var checked = checkedShape(weights, wanted);
        return shape.isRanked() ? checked : RuntimeShapeOps.reshape(checked, wanted, true);
    }

    private static Tensor checkedShape(Tensor value, Tensor expected) {
        var observed = RuntimeShapeOps.shape(value);
        if (observed.descriptor().equals(expected.descriptor()) && observed.descriptor().shape().isFullyStatic())
            return RuntimeShapeOps.reshape(value, RuntimeShapeOps.requireMatchingExtents(observed, expected), true, value.descriptor().shape());
        // Check rank before comparison so a single extent cannot be broadcast across multiple axes.
        var aligned = RuntimeShapeOps.reshape(observed, RuntimeShapeOps.shape(expected), true, expected.descriptor().shape());
        var invalid = aligned.notEqualTo(expected).cast(DataType.INT64).sum().greaterThan(index(0));
        return RuntimeShapeOps.reshape(value, observed.add(IndexOps.checkedZero(invalid)), true, value.descriptor().shape());
    }

    private static Tensor padEnd(Tensor value, int axis, ScalarValue fill) {
        int rank = value.descriptor().shape().rank();
        var right = new long[rank];
        right[axis] = 1;
        return TransformOps.pad(value, new long[rank], right, fill);
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static Tensor restore(Tensor value, Tensor extents, Shape descriptor) {
        return extents == null ? value : RuntimeShapeOps.reshape(value, extents, true, descriptor);
    }

    private static Tensor restoreLoss(Layout layout, Tensor targets, Tensor value, LossReduction reduction) {
        return reduction != LossReduction.NONE ? value : restore(value, layout.targetShape(), targets.descriptor().shape());
    }

    private record Layout(Tensor scores, Tensor targets, Tensor weights, int axis, Tensor scoreShape, Tensor targetShape) {}

    private static boolean differentStaticExtent(Dimension left, Dimension right) {
        return left.isStatic() && right.isStatic() && !left.equals(right);
    }
}
