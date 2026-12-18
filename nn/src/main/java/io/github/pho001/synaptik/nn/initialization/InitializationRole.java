package io.github.pho001.synaptik.nn.initialization;

/** An editable parameter role, distinct from buffers, RNG and fixed normalization scales. */
public enum InitializationRole {
    /** A parameter whose initializer can use the layer's fan geometry. */
    WEIGHT,
    /** An offset parameter whose initializer cannot use fan geometry. */
    BIAS;

    /** Validates that a recipe is applicable to this role. */
    public void require(InitializationRecipe recipe) {
        if (this == BIAS && recipe.kind().fanAware())
            throw new IllegalArgumentException("Initializer " + recipe.kind().id() + " requires a weight role");
    }
}
