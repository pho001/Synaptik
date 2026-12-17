package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import java.util.Map;
import java.util.function.UnaryOperator;

/** Stable NN activation declarations; tensor operations own the numerical implementation. */
public enum ActivationStep {
    RELU("ReLU"), TANH("Tanh"), SIGMOID("Sigmoid"), IDENTITY("identity"),
    GELU("gelu"), GELU_TANH("geluTanhApproximation"), SILU("silu"), SOFTPLUS("softplus"),
    LEAKY_RELU("leakyRelu", "negativeSlope", "0.01"), ELU("elu", "alpha", "1.0"),
    SOFTMAX("softmax", "axis", "-1"), LOG_SOFTMAX("logSoftmax", "axis", "-1");

    private static final ActivationStep[] KINDS = values();
    private final String kind, option, defaultValue;

    ActivationStep(String kind) { this(kind, null, null); }

    ActivationStep(String kind, String option, String defaultValue) {
        this.kind = kind;
        this.option = option;
        this.defaultValue = defaultValue;
    }

    public static ActivationStep forKind(String kind) {
        for (var activation : KINDS) if (activation.kind.equalsIgnoreCase(kind)) return activation;
        return null;
    }

    public String kind() { return kind; }
    public String option() { return option; }

    public String value(Map<String, String> attributes) {
        return option == null ? null : attributes.getOrDefault(option, defaultValue);
    }

    public boolean hasInlet() {
        return switch (this) {
            case ELU, LEAKY_RELU, SOFTPLUS, SOFTMAX, LOG_SOFTMAX -> true;
            default -> false;
        };
    }

    public UnaryOperator<Tensor> bind(String value) {
        return switch (this) {
            case RELU -> Tensor::relu;
            case TANH -> Tensor::tanh;
            case SIGMOID -> Tensor::sigmoid;
            case IDENTITY -> UnaryOperator.identity();
            case GELU -> Tensor::gelu;
            case GELU_TANH -> Tensor::geluTanhApproximation;
            case SILU -> Tensor::silu;
            case SOFTPLUS -> input -> {
                var type = input.descriptor().dataType();
                if (!type.isFloating()) throw new IllegalArgumentException("Activation requires a floating input, got " + type);
                return ActivationOps.softplus(input);
            };
            case LEAKY_RELU -> {
                double coefficient = Double.parseDouble(value);
                yield input -> ActivationOps.leakyRelu(input, coefficient);
            }
            case ELU -> {
                double coefficient = Double.parseDouble(value);
                yield input -> ActivationOps.elu(input, coefficient);
            }
            case SOFTMAX -> {
                int axis = Integer.parseInt(value);
                yield input -> input.softmax(axis);
            }
            case LOG_SOFTMAX -> {
                int axis = Integer.parseInt(value);
                yield input -> input.logSoftmax(axis);
            }
        };
    }

    public void append(ModelBuilder builder, String value) {
        switch (this) {
            case RELU -> builder.relu();
            case TANH -> builder.tanh();
            case SIGMOID -> builder.sigmoid();
            case IDENTITY -> builder.identity();
            case GELU -> builder.gelu();
            case GELU_TANH -> builder.geluTanhApproximation();
            case SILU -> builder.silu();
            case SOFTPLUS -> builder.softplus();
            case LEAKY_RELU -> builder.leakyRelu(Double.parseDouble(value));
            case ELU -> builder.elu(Double.parseDouble(value));
            case SOFTMAX -> builder.softmax(Integer.parseInt(value));
            case LOG_SOFTMAX -> builder.logSoftmax(Integer.parseInt(value));
        }
    }
}
