package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Trainable normalization parameters and BatchNorm's running statistics. */
public final class NormalizationState {
    private NormalizationState() {}

    public record Parameters(Tensor scale, Tensor bias) {}
    public record RunningStatistics(String meanName, Tensor mean, String varianceName, Tensor variance) {}

    public static Parameters parameters(String name, Shape shape, Initializer biasInitializer,
                                        long seed, StateDeclaration parameter) {
        Tensor scale = parameter.declare(name + "/scale", shape, Initializers.ones(), seed);
        Tensor bias = biasInitializer == null ? null
                : parameter.declare(name + "/bias", shape, biasInitializer, seed + 2);
        return new Parameters(scale, bias);
    }

    public static RunningStatistics runningStatistics(String name, Shape channels, long seed, StateDeclaration buffer) {
        String meanName = name + "/runningMean";
        String varianceName = name + "/runningVariance";
        return new RunningStatistics(meanName, buffer.declare(meanName, channels, Initializers.zeros(), seed),
                varianceName, buffer.declare(varianceName, channels, Initializers.ones(), seed));
    }
}
