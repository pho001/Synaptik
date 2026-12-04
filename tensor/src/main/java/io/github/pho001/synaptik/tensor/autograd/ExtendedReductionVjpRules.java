package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Ordinary-operation VJPs, retaining exact saved ordering outputs and zero-safe products. */
final class ExtendedReductionVjpRules {
    private ExtendedReductionVjpRules() {}

    static List<Tensor> apply(ReductionOperation operation, List<Tensor> inputs,
            List<Tensor> outputs, int outputIndex, Tensor gradient) {
        Tensor input = inputs.getFirst();
        Tensor output = outputs.get(outputIndex);
        return switch (operation) {
            case ReductionOperation.Reduce v -> List.of(reduce(v, input, output, gradient));
            case ReductionOperation.Mean v -> List.of(mean(input, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.Prod v -> List.of(product(input, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.Min v -> List.of(extrema(input, output, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.Max v -> List.of(extrema(input, output, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.All v -> Arrays.asList((Tensor) null);
            case ReductionOperation.Any v -> Arrays.asList((Tensor) null);
            case ReductionOperation.LogSumExp v -> List.of(logSumExp(input, output, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.L1Norm v -> List.of(l1(input, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.L2Norm v -> List.of(l2(input, output, gradient, v.axes(), v.keepDimensions()));
            case ReductionOperation.Variance v -> List.of(variance(input, gradient, v.axes(), v.keepDimensions(), v.correction()));
            case ReductionOperation.StandardDeviation v -> List.of(standardDeviation(input, output, gradient, v.axes(), v.keepDimensions(), v.correction()));
            case ReductionOperation.MaskedSum v -> masked(input, inputs.get(1), gradient, v.axis(), false);
            case ReductionOperation.MaskedMean v -> masked(input, inputs.get(1), gradient, v.axis(), true);
            case ReductionOperation.ArgMin _, ReductionOperation.ArgMax _, ReductionOperation.Argsort _ -> Arrays.asList((Tensor) null);
            case ReductionOperation.CumSum v -> List.of(gradient.cumSum(v.axis(), v.exclusive(), !v.reverse()));
            case ReductionOperation.CumProd v -> List.of(cumulativeProduct(input, gradient, v.axis(), v.exclusive(), v.reverse()));
            case ReductionOperation.Sort v -> outputIndex == 0
                    ? List.of(CreationOps.zerosLike(input).scatterElements(outputs.get(1), gradient, v.axis(), ScatterReduction.NONE))
                    : Arrays.asList((Tensor) null);
            case ReductionOperation.TopK v -> outputIndex == 0
                    ? List.of(CreationOps.zerosLike(input).scatterElements(outputs.get(1), gradient, v.axis(), ScatterReduction.NONE))
                    : Arrays.asList((Tensor) null);
        };
    }

    private static Tensor reduce(ReductionOperation.Reduce op, Tensor input, Tensor output, Tensor gradient) {
        var axes = op.axes();
        boolean keep = op.keepDimensions();
        return switch (op.kind()) {
            case SUM -> restore(input, gradient, axes, keep);
            case MEAN -> axes.isEmpty() ? gradient : mean(input, gradient, axes, keep);
            case MIN, MAX -> extrema(input, output, gradient, axes, keep);
            case PROD -> product(input, gradient, axes, keep);
            case L1 -> l1(input, gradient, axes, keep);
            case L2 -> l2(input, output, gradient, axes, keep);
            case LOG_SUM -> {
                var type = workingType(input);
                var sum = cast(input, type).sum(ints(axes), true).expand(input.descriptor().shape());
                yield cast(compositeCotangent(op.kind(), input, sum, restore(input, cast(gradient, type), axes, keep)),
                        input.descriptor().dataType());
            }
            case LOG_SUM_EXP -> logSumExp(input, output, gradient, axes, keep);
            case SUM_SQUARE -> compositeCotangent(op.kind(), input, null, restore(input, gradient, axes, keep));
        };
    }

    private static Tensor logSumExp(Tensor input, Tensor output, Tensor gradient, List<Integer> axes, boolean keep) {
        if (axes.isEmpty()) return gradient;
        var type = workingType(input);
        var work = cast(input, type);
        var statistic = work == input ? output : work.logSumExp(ints(axes), keep);
        var upstream = restore(input, cast(gradient, type), axes, keep);
        var derivative = compositeCotangent(Operation.ReduceKind.LOG_SUM_EXP, work,
                restore(input, statistic, axes, keep), upstream);
        var one = Tensor.scalar(ScalarValue.int64(1));
        var width = one;
        for (var axis : axes) width = width.mul(RuntimeShapeOps.extent(input, axis));
        return cast(Tensor.where(width.equalTo(one), upstream, derivative), input.descriptor().dataType());
    }

    private static Tensor mean(Tensor input, Tensor gradient, List<Integer> axes, boolean keep) {
        DataType type = workingType(input);
        Tensor upstream = restore(input, cast(gradient, type), axes, keep);
        Tensor denominator = count(input, axes).cast(type).expand(input.descriptor().shape());
        return cast(upstream.div(denominator), input.descriptor().dataType());
    }

    private static Tensor product(Tensor input, Tensor gradient, List<Integer> axes, boolean keep) {
        if (axes.isEmpty()) return gradient;
        List<Tensor> stages = new ArrayList<>(axes.size() + 1);
        stages.add(input);
        Tensor stage = input;
        for (int axis : axes) {
            stage = stage.prod(axis, true);
            stages.add(stage);
        }
        Tensor result = restoreToShape(gradient, axes, keep, stage.descriptor().shape());
        for (int index = axes.size() - 1; index >= 0; index--) {
            Tensor stageInput = stages.get(index);
            int axis = axes.get(index);
            Tensor prefix = stageInput.cumProd(axis, true, false);
            Tensor suffix = stageInput.cumProd(axis, true, true);
            result = result.expand(stageInput.descriptor().shape()).mul(prefix).mul(suffix);
        }
        return result;
    }

    private static Tensor extrema(Tensor input, Tensor output, Tensor gradient, List<Integer> axes, boolean keep) {
        if (axes.isEmpty()) return gradient;
        Tensor restoredGradient = restore(input, gradient, axes, keep);
        Tensor matches = input.equalTo(restore(input, output, axes, keep));
        var countType = countType(input.descriptor().shape(), false);
        Tensor ties = matches.cast(countType).sum(ints(axes), true).expand(input.descriptor().shape());
        return Tensor.where(matches, shareCotangent(restoredGradient, ties), CreationOps.zerosLike(input));
    }

    static DataType countType(Shape lanes, boolean includeBase) {
        var size = lanes.knownElementCount();
        return size.isPresent() && size.getAsLong() <= Integer.MAX_VALUE - (includeBase ? 1 : 0)
                ? DataType.INT32 : DataType.INT64;
    }

    static Tensor shareCotangent(Tensor gradient, Tensor tieCount) {
        var safeTieCount = tieCount.maximum(ScalarValue.one(tieCount.descriptor().dataType()));
        var type = gradient.descriptor().dataType();
        var work = workingType(gradient);
        return gradient.cast(work).div(safeTieCount.cast(work)).cast(type);
    }

    private static List<Tensor> masked(Tensor input, Tensor mask, Tensor gradient, int axis, boolean mean) {
        Tensor restored = restore(input, gradient, List.of(axis), false);
        Tensor zero = CreationOps.zerosLike(input);
        if (mean) {
            DataType type = workingType(input);
            Tensor count = mask.expand(input.descriptor().shape()).cast(DataType.INT64).sum(axis, true).cast(type);
            // Empty groups are excluded by the mask; a safe divisor also protects higher pullbacks.
            Tensor denominator = count.maximum(ScalarValue.one(type)).expand(input.descriptor().shape());
            restored = cast(cast(restored, type).div(denominator), input.descriptor().dataType());
        }
        return Arrays.asList(Tensor.where(mask, restored, zero), null);
    }

    private static Tensor variance(Tensor input, Tensor gradient, List<Integer> axes, boolean keep, long correction) {
        DataType type = workingType(input);
        Tensor work = cast(input, type);
        Tensor mean = work.mean(ints(axes), true);
        Tensor denominator = count(input, axes).sub(ScalarValue.int64(correction)).cast(type).expand(input.descriptor().shape());
        ScalarValue two = type == DataType.FLOAT64 ? ScalarValue.float64(2) : ScalarValue.float32(2);
        Tensor contribution = restore(input, cast(gradient, type), axes, keep)
                .mul(two).mul(work.sub(mean)).div(denominator);
        return cast(contribution, input.descriptor().dataType());
    }

    private static Tensor standardDeviation(Tensor input, Tensor output, Tensor gradient, List<Integer> axes, boolean keep, long correction) {
        DataType type = workingType(input);
        Tensor work = cast(input, type);
        Tensor mean = work.mean(ints(axes), true);
        // A narrowed saved std has already lost information; expose the working statistic to AD.
        Tensor statistic = type == input.descriptor().dataType()
                ? restore(input, output, axes, keep)
                : work.standardDeviation(ints(axes), true, correction).expand(input.descriptor().shape());
        Tensor denominator = count(input, axes).sub(ScalarValue.int64(correction)).cast(type).expand(input.descriptor().shape());
        Tensor zero = CreationOps.zerosLike(work);
        Tensor active = statistic.greaterThan(zero);
        Tensor divisor = Tensor.where(active, denominator.mul(statistic), CreationOps.onesLike(work));
        Tensor regular = restore(input, cast(gradient, type), axes, keep).mul(work.sub(mean)).div(divisor);
        return cast(Tensor.where(active, regular, zero), input.descriptor().dataType());
    }

    private static Tensor l1(Tensor input, Tensor gradient, List<Integer> axes, boolean keep) {
        return compositeCotangent(Operation.ReduceKind.L1, input, null, restore(input, gradient, axes, keep));
    }

    private static Tensor l2(Tensor input, Tensor output, Tensor gradient, List<Integer> axes, boolean keep) {
        var type = workingType(input);
        var work = cast(input, type);
        var statistic = work == input ? output : work.l2Norm(ints(axes), keep);
        return cast(compositeCotangent(Operation.ReduceKind.L2, work, restore(input, statistic, axes, keep),
                restore(input, cast(gradient, type), axes, keep)), input.descriptor().dataType());
    }

    // Shapes are aligned by the caller; in a runtime graph the leading gradient axis holds independent seeds.
    static Tensor compositeCotangent(Operation.ReduceKind kind, Tensor input, Tensor statistic, Tensor gradient) {
        var type = gradient.descriptor().dataType();
        var zero = Tensor.scalar(ScalarValue.zero(type));
        return switch (kind) {
            case L1 -> Tensor.where(input.greaterThan(zero), gradient,
                    Tensor.where(input.lessThan(zero), gradient.neg(), zero));
            case L2 -> {
                var defined = statistic.greaterThan(zero);
                var divisor = Tensor.where(defined, statistic, Tensor.scalar(ScalarValue.one(type)));
                yield Tensor.where(defined, gradient.mul(input.div(divisor)), zero);
            }
            case LOG_SUM -> gradient.div(statistic);
            case LOG_SUM_EXP -> gradient.mul(input.sub(statistic).exp());
            case SUM_SQUARE -> {
                var contribution = gradient.mul(input);
                yield contribution.add(contribution);
            }
            default -> throw new AssertionError("Not a composite reduction: " + kind);
        };
    }

    static Tensor cumulativeProduct(Tensor input, Tensor gradient, int axis, boolean exclusive, boolean reverse) {
        var type = input.descriptor().dataType();
        Tensor zero = Tensor.scalar(ScalarValue.zero(type));
        Tensor one = Tensor.scalar(ScalarValue.one(type));
        Tensor isZero = input.equalTo(zero);
        Tensor safeInput = Tensor.where(isZero, one, input);
        Tensor zeroPrefix = Tensor.where(isZero, one, zero).cumSum(axis, exclusive, reverse);
        Tensor safeProduct = safeInput.cumProd(axis, exclusive, reverse);
        Tensor weighted = gradient.mul(safeProduct);
        Tensor q0 = Tensor.where(zeroPrefix.equalTo(zero), weighted, zero);
        Tensor q1 = Tensor.where(zeroPrefix.equalTo(one), weighted, zero);
        Tensor s0 = q0.cumSum(axis, exclusive, !reverse);
        Tensor s1 = q1.cumSum(axis, exclusive, !reverse);
        return Tensor.where(isZero, s1, s0.div(safeInput));
    }

    private static Tensor count(Tensor input, List<Integer> axes) {
        return Tensor.full(input.descriptor().shape(), ScalarValue.int64(1)).sum(ints(axes), true);
    }

    static DataType workingType(Tensor input) {
        return input.descriptor().dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
    }

    private static Tensor cast(Tensor input, DataType type) {
        return input.descriptor().dataType() == type ? input : input.cast(type);
    }

    private static Tensor restore(Tensor input, Tensor value, List<Integer> axes, boolean keep) {
        return restoreToShape(value, axes, keep, input.descriptor().shape());
    }

    private static Tensor restoreToShape(Tensor value, List<Integer> axes, boolean keep, Shape target) {
        Tensor restored = value;
        if (!keep) {
            for (int axis : axes.stream().sorted().toList()) restored = restored.expandDims(axis);
        }
        return restored.descriptor().shape().equals(target) ? restored : restored.expand(target);
    }

    private static int[] ints(List<Integer> axes) {
        return axes.stream().mapToInt(Integer::intValue).toArray();
    }
}
