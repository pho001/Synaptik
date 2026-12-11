package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.layers.Layers;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Packed parameters for one recurrent direction. */
public record RecurrentWeights(Tensor inputWeight, Tensor hiddenWeight, Tensor bias) {
    @FunctionalInterface
    public interface Parameter {
        Tensor declare(String name, Shape shape, Initializer initializer, long seed);
    }

    public static RecurrentWeights declare(String name, long features, long hiddenSize, int gates,
                                           Layers.Options initialization, Parameter parameter) {
        if (hiddenSize <= 0) throw new IllegalArgumentException("hiddenSize must be positive: " + hiddenSize);
        long packed = Math.multiplyExact(gates, hiddenSize);
        long seed = initialization.seed();
        return new RecurrentWeights(
                parameter.declare(name + "/inputWeight", Shape.of(packed, features),
                        initialization.weights().forFans(features, packed), seed),
                parameter.declare(name + "/hiddenWeight", Shape.of(packed, hiddenSize),
                        initialization.weights().forFans(hiddenSize, packed), seed + 1),
                parameter.declare(name + "/bias", Shape.of(packed), initialization.biases(), seed + 2));
    }
}
