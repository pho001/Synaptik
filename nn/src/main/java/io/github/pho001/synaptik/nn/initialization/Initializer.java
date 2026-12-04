package io.github.pho001.synaptik.nn.initialization;

import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;

/**
 * A symbolic tensor recipe with an explicit, cold host initialization route for model state.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializerInterfaces"}
 */
public interface Initializer extends TensorInitializer, StateInitializer {}
