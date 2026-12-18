package io.github.pho001.synaptik.nn.initialization;

import java.util.Objects;

/** A portable initializer choice, independent of a layer's geometry, seed and state values. */
public record InitializationRecipe(Kind kind, double first, double second) {
    /** Validates the numeric arguments of the selected recipe. */
    public InitializationRecipe {
        Objects.requireNonNull(kind, "kind");
        if (!Double.isFinite(first) || !Double.isFinite(second)
                || (kind.arguments < 1 && first != 0) || (kind.arguments < 2 && second != 0)
                || (kind == Kind.NORMAL && second < 0) || (kind == Kind.UNIFORM && second < first))
            throw new IllegalArgumentException("Invalid parameters for initializer " + kind.id());
        if (kind.arguments < 1) first = 0;
        if (kind.arguments < 2) second = 0;
    }

    /** Supported recipe families and their stable descriptive names. */
    public enum Kind {
        GLOROT_UNIFORM("glorot-uniform", true, 0),
        GLOROT_NORMAL("glorot-normal", true, 0),
        KAIMING_UNIFORM("kaiming-uniform", true, 0),
        KAIMING_NORMAL("kaiming-normal", true, 0),
        NORMAL("normal", false, 2),
        UNIFORM("uniform", false, 2),
        ZEROS("zeros", false, 0),
        ONES("ones", false, 0),
        CONSTANT("constant", false, 1);

        private final String id;
        private final boolean fanAware;
        private final int arguments;

        Kind(String id, boolean fanAware, int arguments) {
            this.id = id;
            this.fanAware = fanAware;
            this.arguments = arguments;
        }

        /** @return the stable name used to describe this recipe */
        public String id() { return id; }

        /** @return whether the layer must supply its weight fan geometry */
        public boolean fanAware() { return fanAware; }
    }

    /** @return a recipe that takes no numeric arguments */
    public static InitializationRecipe of(Kind kind) {
        if (kind.arguments != 0) throw new IllegalArgumentException("Expected parameters for initializer " + kind.id());
        return new InitializationRecipe(kind, 0, 0);
    }

    /** @return normal sampling with the given mean and nonnegative standard deviation */
    public static InitializationRecipe normal(double mean, double deviation) {
        return new InitializationRecipe(Kind.NORMAL, mean, deviation);
    }

    /** @return uniform sampling between the given finite ordered bounds */
    public static InitializationRecipe uniform(double lower, double upper) {
        return new InitializationRecipe(Kind.UNIFORM, lower, upper);
    }

    /** @return a fill with the given finite value */
    public static InitializationRecipe constant(double value) {
        return new InitializationRecipe(Kind.CONSTANT, value, 0);
    }

    /** @return the stable recipe name with its numeric arguments in order */
    public String encoded() {
        return switch (kind.arguments) {
            case 0 -> kind.id();
            case 1 -> kind.id() + " " + first;
            case 2 -> kind.id() + " " + first + " " + second;
            default -> throw new AssertionError(kind);
        };
    }

    /**
     * Reads a portable descriptive recipe.
     * @param text recipe name followed by its numeric arguments, if any
     * @return the validated recipe
     */
    public static InitializationRecipe parse(String text) {
        var fields = text.strip().split("\\s+");
        for (var kind : Kind.values()) {
            if (!kind.id().equals(fields[0])) continue;
            if (fields.length != kind.arguments + 1)
                throw new IllegalArgumentException("Invalid parameters for initializer " + kind.id());
            return new InitializationRecipe(kind, kind.arguments >= 1 ? Double.parseDouble(fields[1]) : 0,
                    kind.arguments == 2 ? Double.parseDouble(fields[2]) : 0);
        }
        throw new IllegalArgumentException("Unknown initializer: " + fields[0]);
    }

    /** @return the executable recipe when no fan geometry is required */
    public Initializer bind() {
        if (kind.fanAware()) throw new IllegalArgumentException("Initializer " + kind.id() + " requires weight fans");
        return bind(0, 0);
    }

    /**
     * Binds the recipe to a layer's weight geometry without sampling values.
     * @param fanIn incoming contributions per output
     * @param fanOut outgoing contributions per input
     * @return the executable initializer
     */
    public Initializer bind(long fanIn, long fanOut) {
        return switch (kind) {
            case GLOROT_UNIFORM -> Initializers.glorotUniform(fanIn, fanOut);
            case GLOROT_NORMAL -> Initializers.glorotNormal(fanIn, fanOut);
            case KAIMING_UNIFORM -> Initializers.kaimingReluUniform(fanIn);
            case KAIMING_NORMAL -> Initializers.kaimingReluNormal(fanIn);
            case NORMAL -> Initializers.normal(first, second);
            case UNIFORM -> Initializers.uniform(first, second);
            case ZEROS -> Initializers.zeros();
            case ONES -> Initializers.ones();
            case CONSTANT -> Initializers.constant(first);
        };
    }
}
