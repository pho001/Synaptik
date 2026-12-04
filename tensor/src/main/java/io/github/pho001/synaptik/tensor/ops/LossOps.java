package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.NeuralInference;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Stable named losses, retaining dense-target mass and exact sparse ignore-index metadata.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMeanSquaredError"}
 */
public final class LossOps {
    private LossOps() { }

    /**
     * Computes squared prediction error with the requested loss reduction.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMeanSquaredError"}
     * @param prediction floating predicted values
     * @param target floating dense targets or, for categorical loss, integer class indices
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor meanSquaredError(Tensor prediction, Tensor target, LossReduction reduction) {
        Objects.requireNonNull(prediction, "prediction");
        Objects.requireNonNull(target, "target");
        return AutocastRules.produce(new NeuralOperation.MeanSquaredError(reduction), List.of(prediction, target)).output(0);
    }

    /**
     * Computes stable categorical cross entropy directly from logits. Floating targets are dense class masses; INT32/INT64 targets are sparse class indices with the class axis removed.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     * @param logits unnormalized floating class scores
     * @param target floating dense targets or, for categorical loss, integer class indices
     * @param classAxis class-score axis; negative values count from the end
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor categoricalCrossEntropyWithLogits(Tensor logits, Tensor target, int classAxis, LossReduction reduction) {
        Objects.requireNonNull(logits, "logits");
        Objects.requireNonNull(target, "target");
        Objects.requireNonNull(reduction, "reduction");
        NeuralInference.requireFloating(logits.descriptor(), "categoricalCrossEntropyWithLogits logits");
        DataType type = target.descriptor().dataType();
        boolean index = type == DataType.INT32 || type == DataType.INT64;
        if (!index) NeuralInference.requireFloating(target.descriptor(), "categoricalCrossEntropyWithLogits target");
        int axis = logits.descriptor().shape().normalizeAxis(classAxis);
        NeuralOperation operation = index
                ? new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(axis, reduction, Optional.empty())
                : new NeuralOperation.DenseCategoricalCrossEntropyWithLogits(axis, reduction);
        return AutocastRules.produce(operation, List.of(logits, target)).output(0);
    }

    /**
     * Computes stable categorical cross entropy directly from logits. Floating targets are dense class masses; INT32/INT64 targets are sparse class indices with the class axis removed.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     * @param logits unnormalized floating class scores
     * @param target floating dense targets or, for categorical loss, integer class indices
     * @param classAxis class-score axis; negative values count from the end
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @param ignoreIndex exact typed integer sentinel matching target dtype, excluded from sparse loss
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor categoricalCrossEntropyWithLogits(Tensor logits, Tensor target, int classAxis, LossReduction reduction, ScalarValue ignoreIndex) {
        Objects.requireNonNull(logits, "logits");
        Objects.requireNonNull(target, "target");
        Objects.requireNonNull(reduction, "reduction");
        Objects.requireNonNull(ignoreIndex, "ignoreIndex");
        NeuralInference.requireFloating(logits.descriptor(), "categoricalCrossEntropyWithLogits logits");
        DataType targetType = target.descriptor().dataType();
        if (targetType != DataType.INT32 && targetType != DataType.INT64) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits target must have data type INT32 or INT64 when ignoreIndex is present, but was " + targetType);
        DataType ignoreType = ignoreIndex.dataType();
        if (ignoreType != DataType.INT32 && ignoreType != DataType.INT64) throw new IllegalArgumentException("ignoreIndex must have data type INT32 or INT64, but was " + ignoreType);
        if (targetType != ignoreType) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits ignoreIndex data type must equal target data type: target=" + targetType + ", ignoreIndex=" + ignoreType);
        int axis = logits.descriptor().shape().normalizeAxis(classAxis);
        return AutocastRules.produce(new NeuralOperation.IndexCategoricalCrossEntropyWithLogits(axis, reduction, Optional.of(ignoreIndex)), List.of(logits, target)).output(0);
    }

    /** Expands a named loss into typed tensor arithmetic with its runtime shape and index checks. */
    public static Tensor composition(NeuralOperation operation, Tensor source, Tensor target) {
        var output = NeuralInference.infer(operation, List.of(source.descriptor(), target.descriptor())).getFirst().dataType();
        var work = output == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var input = source.cast(work);
        var zero = Tensor.scalar(ScalarValue.zero(work));
        var result = switch (operation) {
            case NeuralOperation.MeanSquaredError loss -> {
                var delta = input.sub(exactTarget(source, target, -1).cast(work));
                yield aggregate(delta.mul(delta), loss.reduction(), null);
            }
            case NeuralOperation.DenseCategoricalCrossEntropyWithLogits loss -> {
                int axis = loss.axis();
                var weights = exactTarget(source, target, -1).cast(work);
                var extent = input.descriptor().shape().dimension(axis);
                if (extent.staticSize().orElse(0) == 0 && !input.descriptor().shape().isFullyStatic()) {
                    var positive = RuntimeShapeOps.extent(input, axis).greaterThan(index(0));
                    if (input.descriptor().shape().rank() > 1)
                        positive = positive.logicalOr(exceptAxis(input, axis).prod(0).equalTo(index(0)));
                    input = checked(input, positive);
                }
                var nll = negativeLogProbabilities(input, axis);
                yield aggregate(Tensor.where(weights.equalTo(zero), zero, weights.mul(nll)).sum(axis), loss.reduction(), null);
            }
            case NeuralOperation.IndexCategoricalCrossEntropyWithLogits loss -> {
                int axis = loss.axis();
                var ignore = loss.ignoreIndex();
                var reduction = loss.reduction();
                var labels = exactTarget(source, target, axis).cast(DataType.INT64);
                var classes = RuntimeShapeOps.extent(input, axis);
                var negative = labels.lessThan(index(0));
                Tensor indices, nll, used = null;
                if (ignore.isPresent()) {
                    var sentinel = ignore.orElseThrow();
                    var active = labels.notEqualTo(index(sentinel.dataType() == DataType.INT32
                            ? sentinel.int32Value() : sentinel.int64Value()));
                    input = Tensor.where(active.expandDims(axis), input, zero);
                    nll = padEnd(negativeLogProbabilities(input, axis), axis, ScalarValue.zero(work));
                    var invalid = negative.logicalOr(labels.greaterOrEqual(classes));
                    indices = Tensor.where(active, Tensor.where(invalid, index(Long.MAX_VALUE), labels), classes);
                    if (reduction == LossReduction.MEAN) used = sumAll(active.cast(DataType.INT64)).cast(work);
                } else {
                    nll = negativeLogProbabilities(input, axis);
                    // Negative indices are invalid here, even though GatherElements accepts them.
                    indices = Tensor.where(negative, classes, labels);
                }
                yield aggregate(nll.gatherElements(indices.expandDims(axis), axis).squeeze(axis), reduction, used);
            }
            default -> throw new IllegalArgumentException("Operation is not a native loss: " + operation);
        };
        return result.cast(output);
    }

    private static Tensor negativeLogProbabilities(Tensor logits, int axis) {
        var type = logits.descriptor().dataType();
        var shape = logits.descriptor().shape();
        var maxSource = shape.dimension(axis).staticSize().orElse(0) > 0 ? logits : padEnd(logits, axis,
                type == DataType.FLOAT64 ? ScalarValue.float64(Double.NEGATIVE_INFINITY) : ScalarValue.float32(Float.NEGATIVE_INFINITY));
        var shifted = logits.sub(maxSource.max(axis, true));
        return shifted.exp().sum(axis, true).log().sub(shifted);
    }

    private static Tensor padEnd(Tensor value, int axis, ScalarValue fill) {
        int rank = value.descriptor().shape().rank();
        var after = new long[rank];
        after[axis] = 1;
        return TransformOps.pad(value, new long[rank], after, fill);
    }

    private static Tensor aggregate(Tensor values, LossReduction reduction, Tensor count) {
        if (reduction == LossReduction.NONE) return values;
        var total = sumAll(values);
        if (reduction == LossReduction.SUM) return total;
        if (count == null) {
            var shape = values.descriptor().shape();
            count = (shape.isFullyStatic() ? index(shape.elementCount()) : RuntimeShapeOps.shape(values).prod(0))
                    .cast(values.descriptor().dataType());
        }
        return total.div(count);
    }

    private static Tensor sumAll(Tensor values) {
        return values.descriptor().shape().rank() == 0 ? values : values.sum();
    }

    private static Tensor exactTarget(Tensor source, Tensor target, int excludedAxis) {
        var shape = target.descriptor().shape();
        if (shape.rank() == 0 || shape.isFullyStatic() && source.descriptor().shape().isFullyStatic()) return target;
        var desired = excludedAxis < 0 ? RuntimeShapeOps.shape(source) : exceptAxis(source, excludedAxis);
        var actual = RuntimeShapeOps.shape(target);
        var valid = desired.equalTo(actual).cast(DataType.INT64).min(0).equalTo(index(1));
        return checked(target, valid);
    }

    private static Tensor exceptAxis(Tensor input, int axis) {
        return Tensor.concat(0, RuntimeShapeOps.shape(input, 0, axis),
                RuntimeShapeOps.shape(input, axis + 1, input.descriptor().shape().rank()));
    }

    private static Tensor checked(Tensor input, Tensor valid) {
        var zero = index(0);
        var sizes = Tensor.where(valid, index(1), zero).expandDims(0);
        var witness = RuntimeShapeOps.reshape(zero, sizes, true, Shape.of(1)).squeeze(0);
        return RuntimeShapeOps.reshape(input, RuntimeShapeOps.shape(input).add(witness), true, input.descriptor().shape());
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
