package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** Tensor operation and inspection metadata shared by standalone and sequential reductions. */
public enum AxisReduction {
    SUM("sum", Tensor::sum),
    MEAN("mean", Tensor::mean),
    MIN("min", Tensor::min),
    MAX("max", Tensor::max),
    PROD("prod", Tensor::prod),
    LOG_SUM_EXP("logSumExp", Tensor::logSumExp),
    VARIANCE("variance", Tensor::variance),
    STANDARD_DEVIATION("standardDeviation", Tensor::standardDeviation),
    L1_NORM("l1Norm", Tensor::l1Norm),
    L2_NORM("l2Norm", Tensor::l2Norm);

    @FunctionalInterface
    private interface Operation {
        Tensor apply(Tensor input, int[] axes, boolean keepDimensions);
    }

    private final String kind;
    private final Operation operation;

    AxisReduction(String kind, Operation operation) {
        this.kind = kind;
        this.operation = operation;
    }

    public record Step(String kind, UnaryOperator<Tensor> operation, Map<String, String> attributes) {}

    public Step bind(int[] axes, boolean keepDimensions) {
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return new Step(kind, value -> operation.apply(value, selected, keepDimensions),
                Map.of("axes", Arrays.toString(selected), "keepDimensions", Boolean.toString(keepDimensions)));
    }
}
