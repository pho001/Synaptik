package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Arrays;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** Binds a builder reduction's tensor operation and inspection metadata to the same axes. */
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

    private static final Map<String, AxisReduction> BY_KIND = Arrays.stream(values())
            .collect(java.util.stream.Collectors.toUnmodifiableMap(value -> value.kind.toLowerCase(Locale.ROOT), value -> value));

    public static AxisReduction forKind(String kind) {
        return BY_KIND.get(kind.toLowerCase(Locale.ROOT));
    }

    public Bound bind(int[] axes, boolean keepDimensions) {
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return new Bound(kind, value -> operation.apply(value, selected, keepDimensions),
                Arrays.toString(selected), keepDimensions);
    }

    public Bound read(Map<String, String> attributes) {
        var axes = attributes.get("axes");
        if (axes == null || !axes.startsWith("[") || !axes.endsWith("]"))
            throw new IllegalArgumentException("Expected a list of reduction axes");
        var entries = axes.substring(1, axes.length() - 1).strip();
        int[] selected = entries.isEmpty() ? new int[0]
                : Arrays.stream(entries.split(",", -1)).map(String::strip).mapToInt(Integer::parseInt).toArray();
        boolean keep = switch (attributes.getOrDefault("keepDimensions", "false")) {
            case "true" -> true;
            case "false" -> false;
            default -> throw new IllegalArgumentException("keepDimensions must be true or false");
        };
        return new Bound(kind, value -> operation.apply(value, selected, keep), Arrays.toString(selected), keep);
    }

    public void append(ModelBuilder builder, int[] axes, boolean keepDimensions) {
        switch (this) {
            case SUM -> builder.sum(axes, keepDimensions);
            case MEAN -> builder.mean(axes, keepDimensions);
            case MIN -> builder.min(axes, keepDimensions);
            case MAX -> builder.max(axes, keepDimensions);
            case PROD -> builder.prod(axes, keepDimensions);
            case LOG_SUM_EXP -> builder.logSumExp(axes, keepDimensions);
            case VARIANCE -> builder.variance(axes, keepDimensions);
            case STANDARD_DEVIATION -> builder.standardDeviation(axes, keepDimensions);
            case L1_NORM -> builder.l1Norm(axes, keepDimensions);
            case L2_NORM -> builder.l2Norm(axes, keepDimensions);
        }
    }

    public record Bound(String kind, UnaryOperator<Tensor> operation, String axes, boolean keepDimensions) {
        public Map<String, String> attributes() {
            return Map.of("axes", axes, "keepDimensions", Boolean.toString(keepDimensions));
        }
    }
}
