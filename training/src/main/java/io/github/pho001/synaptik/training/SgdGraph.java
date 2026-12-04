package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;

/** SGD arithmetic, kept separate from common named state and capture assembly. */
final class SgdGraph {
    private final TrainingGraph graph;
    private final HashMap<Sgd, EnumMap<DataType, Coefficients>> cache = new HashMap<>();

    SgdGraph(TrainingGraph graph) { this.graph = graph; }

    void append(Sgd optimizer, String root, List<String> parameters) {
        var coefficients = cache.computeIfAbsent(optimizer, ignored -> new EnumMap<>(DataType.class));
        for (String name : parameters) {
            var parameter = graph.parameter(name, root);
            DataType type = parameter.descriptor().dataType();
            Coefficients typed = coefficients.get(type);
            if (typed == null) {
                typed = coefficients(optimizer, type, graph);
                coefficients.put(type, typed);
            }
            Tensor direction = typed.weightDecay() == null
                    ? parameter.gradient() : parameter.gradient().add(parameter.value().mul(typed.weightDecay()));
            if (typed.momentum() != null) {
                Tensor oldBuffer = graph.slot(root, "momentum/" + name, parameter.descriptor());
                Tensor dampened = typed.oneMinusDampening() == null ? direction
                        : direction.mul(typed.oneMinusDampening());
                Tensor nextBuffer = Tensor.where(graph.first(), direction,
                        oldBuffer.mul(typed.momentum()).add(dampened));
                graph.publish(root, "momentum/" + name, nextBuffer);
                direction = optimizer.nesterov() ? direction.add(nextBuffer.mul(typed.momentum())) : nextBuffer;
            }
            graph.publishParameter(root, name, parameter, parameter.value().sub(direction.mul(typed.learningRate())));
        }
    }

    private static Coefficients coefficients(Sgd optimizer, DataType type, TrainingGraph graph) {
        double learningRate = narrow(optimizer.learningRate(), type);
        double momentum = narrow(optimizer.momentum(), type);
        double weightDecay = narrow(optimizer.weightDecay(), type);
        double dampening = narrow(optimizer.dampening(), type);
        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("learningRate is invalid after " + type + " rounding: " + learningRate);
        }
        if (!Double.isFinite(momentum) || momentum < 0 || momentum >= 1) {
            throw new IllegalArgumentException("momentum is invalid after " + type + " rounding: " + momentum);
        }
        if (!Double.isFinite(weightDecay) || weightDecay < 0) {
            throw new IllegalArgumentException("weightDecay is invalid after " + type + " rounding: " + weightDecay);
        }
        if (!Double.isFinite(dampening) || dampening < 0 || dampening > 1) {
            throw new IllegalArgumentException("dampening is invalid after " + type + " rounding: " + dampening);
        }
        if (optimizer.nesterov() && (momentum <= 0 || dampening != 0)) {
            throw new IllegalArgumentException("Nesterov is invalid after " + type + " rounding");
        }
        return new Coefficients(graph.learningRate(optimizer, scalar(learningRate, type)),
                momentum == 0 ? null : scalar(momentum, type),
                weightDecay == 0 ? null : scalar(weightDecay, type),
                dampening == 0 ? null : scalar(1, type).sub(scalar(dampening, type)));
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

    private record Coefficients(Tensor learningRate, Tensor momentum, Tensor weightDecay,
                                Tensor oneMinusDampening) {}
}
