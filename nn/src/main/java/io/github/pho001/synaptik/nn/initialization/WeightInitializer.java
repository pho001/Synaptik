package io.github.pho001.synaptik.nn.initialization;

/**
 * Selects a weight recipe from the applying layer's actual, layout-aware fan values.
 * The selected recipe can build a symbolic initialization graph or detached host state.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializerInterfaces"}
 */
@FunctionalInterface
public interface WeightInitializer {
    /**
     * Selects a concrete weight recipe from the applying layer's actual layout-aware fans.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializerInterfaces"}
     * @param fanIn positive number of incoming contributions per output
     * @param fanOut positive number of outgoing contributions per input
     * @return concrete cold initializer for this geometry, not sampled parameter values
     */
    Initializer forFans(long fanIn, long fanOut);
}
