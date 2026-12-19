package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.training.internal.StatePaths;
import io.github.pho001.synaptik.training.optimizer.Sgd;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;

import static io.github.pho001.synaptik.training.OptimizerScalars.MomentumRounding.DIRECT;
import static io.github.pho001.synaptik.training.OptimizerScalars.Range.CLOSED_UNIT;
import static io.github.pho001.synaptik.training.OptimizerScalars.Range.NONNEGATIVE;
import static io.github.pho001.synaptik.training.OptimizerScalars.Range.POSITIVE;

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
                String momentum = StatePaths.optimizerSlot(root, StatePaths.MOMENTUM, name);
                Tensor oldBuffer = graph.slot(momentum);
                Tensor dampened = typed.oneMinusDampening() == null ? direction
                        : direction.mul(typed.oneMinusDampening());
                Tensor nextBuffer = Tensor.where(graph.first(), direction,
                        oldBuffer.mul(typed.momentum()).add(dampened));
                graph.publish(momentum, nextBuffer);
                direction = optimizer.nesterov() ? direction.add(nextBuffer.mul(typed.momentum())) : nextBuffer;
            }
            graph.publishParameter(name, parameter, parameter.value().sub(direction.mul(typed.learningRate())));
        }
    }

    private static Coefficients coefficients(Sgd optimizer, DataType type, TrainingGraph graph) {
        var learningRate = OptimizerScalars.checked(type, "learningRate", optimizer.learningRate(), POSITIVE);
        var momentum = OptimizerScalars.nonzero(OptimizerScalars.momentum(optimizer, type, DIRECT));
        var weightDecay = OptimizerScalars.nonzero(OptimizerScalars.checked(type, "weightDecay", optimizer.weightDecay(), NONNEGATIVE));
        var dampening = OptimizerScalars.nonzero(OptimizerScalars.checked(type, "dampening", optimizer.dampening(), CLOSED_UNIT));
        return new Coefficients(graph.learningRate(optimizer, learningRate), momentum, weightDecay,
                dampening == null ? null : Tensor.scalar(OptimizerScalars.one(type)).sub(dampening));
    }

    private record Coefficients(Tensor learningRate, Tensor momentum, Tensor weightDecay,
                                Tensor oneMinusDampening) {}
}
