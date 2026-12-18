package io.github.pho001.synaptik.nn.initialization;

import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;

/**
 * Root cold initialization policy. An absent choice retains the authored default;
 * an absent seed leaves existing per-slot seeds unchanged.
 */
public record InitializationSettings(OptionalLong seed, Optional<InitializationRecipe> weights,
                                     Optional<InitializationRecipe> biases) {
    private static final InitializationSettings EMPTY = new InitializationSettings(OptionalLong.empty(), Optional.empty(),
            Optional.empty());

    /** Validates the optional seed and role-specific recipes. */
    public InitializationSettings {
        Objects.requireNonNull(seed, "seed");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(biases, "biases").ifPresent(InitializationRole.BIAS::require);
    }

    /** @return an unset root policy that preserves authored defaults */
    public static InitializationSettings empty() { return EMPTY; }

    /** @return the configured root recipe, or empty to use the authored default */
    public Optional<InitializationRecipe> recipe(InitializationRole role) {
        return switch (role) {
            case WEIGHT -> weights;
            case BIAS -> biases;
        };
    }
}
