package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** A portable initializer bound to the exact fan geometry chosen by an NN layer. */
public final class BoundInitialization implements Initializer {
    public static final String SLOT_PREFIX = "synaptik.state.init.bound.v1/";

    private final InitializationRecipe recipe;
    private final long fanIn;
    private final long fanOut;
    private final Initializer bound;

    public BoundInitialization(InitializationRecipe recipe, long fanIn, long fanOut) {
        this.recipe = recipe;
        this.fanIn = fanIn;
        this.fanOut = fanOut;
        this.bound = recipe.bind(fanIn, fanOut);
    }

    public InitializationRecipe recipe() { return recipe; }

    /** The editable choice is separate from the initializer used when no choice is configured. */
    public Initializer choose(InitializationRecipe chosen) {
        return chosen.equals(recipe) ? bound : chosen.bind(fanIn, fanOut);
    }

    public BoundInitialization withFans(long fanIn, long fanOut) {
        return new BoundInitialization(recipe, fanIn, fanOut);
    }

    public String encode(InitializationRecipe fallback, long seed, Shape shape) {
        return seed + ":" + fanIn + ":" + fanOut + ":" + fallback.encoded() + ":" + (hasFans() ? shape : "");
    }

    private boolean hasFans() { return fanIn > 0 && fanOut > 0; }

    public record Saved(BoundInitialization initializer, long seed, String layout) {
        public boolean matches(Shape shape) {
            return !initializer.hasFans() || layout.equals(shape.toString());
        }
    }

    public static Saved decode(String encoded) {
        var fields = encoded.split(":", 5);
        if (fields.length != 5) throw new IllegalArgumentException("Expected initializer seed, fans, recipe and layout");
        var initializer = new BoundInitialization(InitializationRecipe.parse(fields[3]), Long.parseLong(fields[1]),
                Long.parseLong(fields[2]));
        return new Saved(initializer, Long.parseLong(fields[0]), fields[4]);
    }

    @Override public Tensor initialize(Shape shape, DataType type, long seed) {
        return bound.initialize(shape, type, seed);
    }

    @Override public byte[] initialize(StateEntry entry, long seed) {
        return bound.initialize(entry, seed);
    }
}
