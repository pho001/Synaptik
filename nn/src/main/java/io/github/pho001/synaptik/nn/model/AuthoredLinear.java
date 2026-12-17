package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Portable cold initialization for authored Linear uses. */
public final class AuthoredLinear {
    // V22 already carries descriptive string attributes. These recipes only affect explicit cold
    // initialization, not saved values, graph selection, or the validity of existing phases.
    private static final String WEIGHT = "synaptik.init.glorot_uniform.v1";
    private static final String BIAS = "synaptik.init.zeros.v1";

    private AuthoredLinear() {}

    static Map<String, String> recipes(InitializationOptions options, boolean bias) {
        var recipes = new HashMap<String, String>(2);
        if (options.weights() == Initializers.glorotUniform()) recipes.put(WEIGHT, Long.toString(options.seed()));
        if (bias && options.biases() == Initializers.zeros()) recipes.put(BIAS, Long.toString(options.seed() + 2));
        return recipes;
    }

    /**
     * Resolves the supported cold initializer declarations by canonical slot, without sampling any values.
     * @param source authored graph and hierarchy
     * @param needed canonical paths that need initialization, excluding retained slots
     * @return immutable recipes for the requested slots with portable declarations
     */
    public static Map<String, Model.Initialization> initializers(Model.Source source, Set<String> needed) {
        var recipes = new HashMap<String, Model.Initialization>();
        collect(source, source.structure(), needed, recipes);
        return Map.copyOf(recipes);
    }

    private static void collect(Model.Source source, ModelStructure use, Set<String> needed,
                                Map<String, Model.Initialization> result) {
        if (use.layer().kind().equals("Linear")) {
            for (var state : use.stateUses()) {
                String slot = state.slot();
                String key = key(state.role());
                if (!needed.contains(slot) || key == null) continue;
                String seed = use.attributes().get(key);
                if (seed == null) continue;
                var entry = source.computation().schema().entry(slot);
                var shape = entry.descriptor().shape();
                if (entry.role() != StateRole.PARAMETER || !entry.descriptor().dataType().isFloating()
                        || shape.rank() != (key.equals(WEIGHT) ? 2 : 1))
                    throw new IllegalArgumentException("Invalid Linear initializer for state: " + slot);
                long parsed;
                try {
                    parsed = Long.parseLong(seed);
                } catch (NumberFormatException error) {
                    throw new IllegalArgumentException("Invalid Linear initializer seed for state: " + slot, error);
                }
                var initializer = key.equals(WEIGHT) ? Initializers.glorotUniform(extent(shape, 1), extent(shape, 0))
                        : Initializers.zeros();
                var recipe = new Model.Initialization(initializer, parsed);
                var prior = result.putIfAbsent(slot, recipe);
                if (prior != null && !prior.equals(recipe))
                    throw new IllegalArgumentException("Conflicting Linear initializers for state: " + slot);
            }
        }
        for (var child : use.children()) collect(source, child, needed, result);
    }

    private static long extent(Shape shape, int axis) {
        return ((StaticDimension) shape.dimension(axis)).size();
    }

    private static String key(String role) {
        return switch (role) {
            case "weight" -> WEIGHT;
            case "bias" -> BIAS;
            default -> null;
        };
    }

    static ModelStructure withoutRecipe(ModelStructure use, Set<String> supplied) {
        var attributes = withoutRecipes(use.attributes(), use.stateUses(), supplied);
        List<ModelStructure> children = use.children();
        ArrayList<ModelStructure> changed = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = withoutRecipe(child, supplied);
            if (next != child) {
                if (changed == null) changed = new ArrayList<>(children);
                changed.set(i, next);
            }
        }
        return attributes == use.attributes() && changed == null ? use : new ModelStructure(use.layer(),
                changed == null ? children : changed, attributes, use.useId(), use.stateUses(), use.anchor());
    }

    static Map<String, String> withoutRecipes(Map<String, String> attributes, List<ModelStructure.StateUse> uses,
                                              Set<String> supplied) {
        if (supplied.isEmpty() || attributes.isEmpty()) return attributes;
        Map<String, String> result = attributes;
        for (var use : uses) {
            String key = key(use.role());
            if (key != null && supplied.contains(use.slot()) && result.containsKey(key)) {
                if (result == attributes) result = new HashMap<>(attributes);
                result.remove(key);
            }
        }
        return result;
    }
}
