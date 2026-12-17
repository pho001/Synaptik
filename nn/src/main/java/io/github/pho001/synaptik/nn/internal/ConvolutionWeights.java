package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Objects;

/** Parameters for channel-first convolution and transposed convolution. */
public record ConvolutionWeights(Tensor weight, Tensor bias, long fanIn, long fanOut) {
    public static ConvolutionWeights declare(String name, long inChannels, long outChannels, long[] kernel,
                                             long groups, boolean transposed, boolean bias,
                                             InitializationOptions initialization, StateDeclaration parameter) {
        if (inChannels % groups != 0) throw new IllegalArgumentException("input channels must be divisible by groups");
        long inputsPerGroup = inChannels / groups;
        long outputsPerGroup = outChannels / groups;
        long[] shape = new long[kernel.length + 2];
        shape[0] = transposed ? inChannels : outChannels;
        shape[1] = transposed ? outputsPerGroup : inputsPerGroup;
        long volume = 1;
        for (int axis = 0; axis < kernel.length; axis++) {
            shape[axis + 2] = kernel[axis];
            volume = Math.multiplyExact(volume, kernel[axis]);
        }
        long fanIn = Math.multiplyExact(inputsPerGroup, volume);
        long fanOut = Math.multiplyExact(outputsPerGroup, volume);
        var initializer = initialization.weights().forFans(fanIn, fanOut);
        long seed = initialization.seed();
        Tensor weight = parameter.declare(name + "/weight", Shape.of(shape),
                Objects.requireNonNull(initializer, "weight initializer"), seed);
        Tensor offset = bias ? parameter.declare(name + "/bias", Shape.of(outChannels), initialization.biases(), seed + 2) : null;
        return new ConvolutionWeights(weight, offset, fanIn, fanOut);
    }
}
