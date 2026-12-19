package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.training.internal.StatePaths;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;

import static io.github.pho001.synaptik.training.OptimizerScalars.Range.NONNEGATIVE;
import static io.github.pho001.synaptik.training.OptimizerScalars.Range.POSITIVE;
import static io.github.pho001.synaptik.training.OptimizerScalars.Range.UNIT;

/** Shared Adam/AdamW moments and per-assigned-optimizer, per-working-type scalar corrections. */
final class AdamGraph {
    private final TrainingGraph graph;
    private final HashMap<Optimizer, EnumMap<DataType, Coefficients>> cache = new HashMap<>();

    AdamGraph(TrainingGraph graph) { this.graph = graph; }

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
            String first = StatePaths.optimizerSlot(root, StatePaths.FIRST, name);
            String second = StatePaths.optimizerSlot(root, StatePaths.SECOND, name);
            Tensor oldM = graph.slot(first);
            Tensor oldV = graph.slot(second);
            Tensor nextM = typed.beta1() == null ? gradient
                    : oldM.mul(typed.beta1()).add(gradient.mul(typed.oneMinusBeta1()));
            // Scale first: g*g can overflow even when (g*(1-beta2))*g is finite.
            Tensor nextV = typed.beta2() == null ? gradient.mul(gradient)
                    : oldV.mul(typed.beta2()).add(gradient.mul(typed.oneMinusBeta2()).mul(gradient));
            graph.publish(first, nextM);
            graph.publish(second, nextV);
            Tensor correctedM = nextM.div(typed.correction1());
            Tensor correctedV = nextV.div(typed.correction2());
            Tensor denominator = correctedV.sqrt().add(typed.epsilon());
            Tensor base = typed.decayFactor() == null ? parameter.value()
                    : parameter.value().mul(typed.decayFactor());
            Tensor nextWorking = base.sub(correctedM.mul(typed.learningRate()).div(denominator));
            graph.publishParameter(name, parameter, nextWorking);
        }
    }

    private static Coefficients coefficients(Optimizer optimizer, DataType type, Tensor exponent, TrainingGraph graph) {
        var learningRate = OptimizerScalars.checked(type, "learningRate", optimizer.learningRate(), POSITIVE);
        double beta1 = optimizer instanceof Adam a ? a.beta1() : ((AdamW) optimizer).beta1();
        double beta2 = optimizer instanceof Adam a ? a.beta2() : ((AdamW) optimizer).beta2();
        double epsilon = optimizer instanceof Adam a ? a.epsilon() : ((AdamW) optimizer).epsilon();
        Tensor b1 = OptimizerScalars.nonzero(OptimizerScalars.checked(type, "beta1", beta1, UNIT));
        Tensor b2 = OptimizerScalars.nonzero(OptimizerScalars.checked(type, "beta2", beta2, UNIT));
        Tensor eps = Tensor.scalar(OptimizerScalars.checked(type, "epsilon", epsilon, POSITIVE));
        Tensor decay = OptimizerScalars.nonzero(OptimizerScalars.checked(type, "weightDecay", optimizer.weightDecay(), NONNEGATIVE));
        Tensor one = Tensor.scalar(OptimizerScalars.one(type));
        Tensor lr = graph.learningRate(optimizer, learningRate);
        Tensor decayFactor = decay == null || optimizer instanceof Adam ? null : one.sub(lr.mul(decay));
        return new Coefficients(lr, b1, b2, eps,
                b1 == null ? null : one.sub(b1), b2 == null ? null : one.sub(b2),
                correction(b1, exponent, one), correction(b2, exponent, one), decayFactor,
                optimizer instanceof Adam ? decay : null);
    }

    private static Tensor correction(Tensor beta, Tensor exponent, Tensor one) {
        return beta == null ? one : one.sub(beta.pow(exponent));
    }

    private record Coefficients(Tensor learningRate, Tensor beta1, Tensor beta2, Tensor epsilon,
                                Tensor oneMinusBeta1, Tensor oneMinusBeta2,
                                Tensor correction1, Tensor correction2, Tensor decayFactor, Tensor coupledDecay) {}
}
