package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;

@FunctionalInterface
public interface ParameterDeclaration {
    Tensor declare(String name, Shape shape, Initializer initializer, long seed);
}
