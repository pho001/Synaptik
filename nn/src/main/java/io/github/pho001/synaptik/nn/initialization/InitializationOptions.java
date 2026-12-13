package io.github.pho001.synaptik.nn.initialization;

import java.util.Objects;

/**
 * Seed and initializer choices for model state. Each layer supplies its weight geometry
 * when selecting a recipe.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializationOptions"}
 * @param seed root seed for deterministic initialization
 * @param weights selects a weight initializer from the layer's fan-in and fan-out
 * @param biases initializer for declared biases
 */
public record InitializationOptions(long seed, WeightInitializer weights, Initializer biases) {
    /** Creates the configuration with the supplied weight and bias initializers. */
    public InitializationOptions {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(biases, "biases");
    }

    /**
     * Uses Glorot-uniform weights and zero biases.
     * @param seed root seed for deterministic initialization
     * @return the default initialization configuration for the seed
     */
    public static InitializationOptions defaults(long seed) {
        return new InitializationOptions(seed, Initializers.glorotUniform(), Initializers.zeros());
    }
}
