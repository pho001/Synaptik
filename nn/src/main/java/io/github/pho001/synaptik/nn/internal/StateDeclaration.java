package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Binds a named tensor with the state role and dtype selected by the caller. */
@FunctionalInterface
public interface StateDeclaration {
    Tensor declare(String name, Shape shape, Initializer initializer, long seed);
}
