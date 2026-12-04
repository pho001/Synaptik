package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;

/** Shared Adam/AdamW moments and per-assigned-optimizer, per-working-type scalar corrections. */
final class AdamWGraph {
    private final TrainingGraph graph;
    private final HashMap<Optimizer, EnumMap<DataType, Coefficients>> cache = new HashMap<>();

    AdamWGraph(TrainingGraph graph) { this.graph = graph; }

    void append(Optimizer optimizer, String root, List<String> parameters) {
        var coefficients = cache.computeIfAbsent(optimizer, ignored -> new EnumMap<>(DataType.class));
        for (String name : parameters) {
            var parameter = graph.parameter(name, root);
            DataType type = parameter.descriptor().dataType();
            Coefficients typed = coefficients.get(type);
            if (typed == null) {
                typed = coefficients(optimizer, type, graph.nextStep().cast(type), graph);
                coefficients.put(type, typed);
            }
            Tensor gradient = typed.coupledDecay() == null ? parameter.gradient()
                    : parameter.gradient().add(parameter.value().mul(typed.coupledDecay()));
            Tensor oldM = graph.slot(root, "first/" + name, parameter.descriptor());
            Tensor oldV = graph.slot(root, "second/" + name, parameter.descriptor());
            Tensor nextM = typed.beta1() == null ? gradient
                    : oldM.mul(typed.beta1()).add(gradient.mul(typed.oneMinusBeta1()));
            // Scale first: g*g can overflow even when (g*(1-beta2))*g is finite.
            Tensor nextV = typed.beta2() == null ? gradient.mul(gradient)
                    : oldV.mul(typed.beta2()).add(gradient.mul(typed.oneMinusBeta2()).mul(gradient));
            graph.publish(root, "first/" + name, nextM);
            graph.publish(root, "second/" + name, nextV);
            Tensor correctedM = nextM.div(typed.correction1());
            Tensor correctedV = nextV.div(typed.correction2());
            Tensor denominator = correctedV.sqrt().add(typed.epsilon());
            Tensor base = typed.decayFactor() == null ? parameter.value()
                    : parameter.value().mul(typed.decayFactor());
            Tensor nextWorking = base.sub(correctedM.mul(typed.learningRate()).div(denominator));
            graph.publishParameter(root, name, parameter, nextWorking);
        }
    }

    private static Coefficients coefficients(Optimizer optimizer, DataType type, Tensor exponent, TrainingGraph graph) {
        double learningRate = narrow(optimizer.learningRate(), type);
        double beta1 = narrow(optimizer instanceof Adam a ? a.beta1() : ((AdamW) optimizer).beta1(), type);
        double beta2 = narrow(optimizer instanceof Adam a ? a.beta2() : ((AdamW) optimizer).beta2(), type);
        double epsilon = narrow(optimizer instanceof Adam a ? a.epsilon() : ((AdamW) optimizer).epsilon(), type);
        double weightDecay = narrow(optimizer.weightDecay(), type);
        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("learningRate is invalid after " + type + " rounding: " + learningRate);
        }
        if (!Double.isFinite(beta1) || beta1 < 0 || beta1 >= 1) {
            throw new IllegalArgumentException("beta1 is invalid after " + type + " rounding: " + beta1);
        }
        if (!Double.isFinite(beta2) || beta2 < 0 || beta2 >= 1) {
            throw new IllegalArgumentException("beta2 is invalid after " + type + " rounding: " + beta2);
        }
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new IllegalArgumentException("epsilon is invalid after " + type + " rounding: " + epsilon);
        }
        if (!Double.isFinite(weightDecay) || weightDecay < 0) {
            throw new IllegalArgumentException("weightDecay is invalid after " + type + " rounding: " + weightDecay);
        }
        Tensor one = scalar(1, type);
        Tensor lr = graph.learningRate(optimizer, scalar(learningRate, type));
        Tensor b1 = beta1 == 0 ? null : scalar(beta1, type);
        Tensor b2 = beta2 == 0 ? null : scalar(beta2, type);
        Tensor decay = weightDecay == 0 ? null : scalar(weightDecay, type);
        Tensor decayFactor = decay == null || optimizer instanceof Adam ? null : one.sub(lr.mul(decay));
        return new Coefficients(lr, b1, b2, scalar(epsilon, type),
                b1 == null ? null : one.sub(b1), b2 == null ? null : one.sub(b2),
                correction(b1, exponent, one), correction(b2, exponent, one), decayFactor,
                optimizer instanceof Adam ? decay : null);
    }

    private static Tensor correction(Tensor beta, Tensor exponent, Tensor one) {
        return beta == null ? one : one.sub(beta.pow(exponent));
    }

    private static double narrow(double value, DataType type) {
        return switch (type) {
            case FLOAT16 -> Float16Bits.toFloat(Float16Bits.fromDouble(value));
            case BFLOAT16 -> BFloat16Bits.toFloat(BFloat16Bits.fromFloat((float) value));
            case FLOAT32 -> (float) value;
            case FLOAT64 -> value;
            default -> throw new IllegalArgumentException("Unsupported optimizer dtype: " + type);
        };
    }

    private static Tensor scalar(double value, DataType type) {
        return Tensor.scalar(switch (type) {
            case FLOAT16 -> ScalarValue.float16((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT64 -> ScalarValue.float64(value);
            default -> throw new IllegalArgumentException("Unsupported optimizer dtype: " + type);
        });
    }

    private record Coefficients(Tensor learningRate, Tensor beta1, Tensor beta2, Tensor epsilon,
                                Tensor oneMinusBeta1, Tensor oneMinusBeta2,
                                Tensor correction1, Tensor correction2, Tensor decayFactor, Tensor coupledDecay) {}
}
