package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.BoundInitialization;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Portable cold initialization for authored parameters and normalization buffers. */
public final class AuthoredLinear {
    // V22 already carries descriptive string attributes. These recipes only affect explicit cold
    // initialization, not saved values, graph selection, or the validity of existing phases.
    private static final String WEIGHT = "synaptik.init.glorot_uniform.v1";
    private static final String BIAS = "synaptik.init.zeros.v1";
    private static final String SLOT_WEIGHT = "synaptik.state.init.glorot_uniform.v1/";
    private static final String SLOT_BIAS = "synaptik.state.init.zeros.v1/";
    private static final String SLOT_ONES = "synaptik.state.init.ones.v1/";

    private AuthoredLinear() {}

    static Map<String, String> recipes(InitializationOptions options, boolean bias) {
        var recipes = new HashMap<String, String>(2);
        if (options.weights() == Initializers.glorotUniform()) recipes.put(WEIGHT, Long.toString(options.seed()));
        if (bias && options.biases() == Initializers.zeros()) recipes.put(BIAS, Long.toString(options.seed() + 2));
        return recipes;
    }

    static Map<String, String> convolutionRecipes(InitializationOptions options, boolean bias, long fanIn, long fanOut) {
        var recipes = recipes(options, bias);
        if (recipes.containsKey(WEIGHT))
            recipes.put(WEIGHT, options.seed() + ":" + fanIn + ":" + fanOut);
        return recipes;
    }

    static Map<String, String> positionRecipes(String name, InitializationOptions options) {
        return options.weights() == Initializers.glorotUniform() ? Map.of(SLOT_WEIGHT + name + "/weight",
                Long.toString(options.seed())) : Map.of();
    }

    static void exportRecurrentRecipes(String name, InitializationOptions options, Map<String, String> attributes) {
        long seed = options.seed();
        if (options.weights() == Initializers.glorotUniform()) {
            attributes.put(SLOT_WEIGHT + name + "/inputWeight", Long.toString(seed));
            attributes.put(SLOT_WEIGHT + name + "/hiddenWeight", Long.toString(seed + 1));
        }
        if (options.biases() == Initializers.zeros()) attributes.put(SLOT_BIAS + name + "/bias", Long.toString(seed + 2));
        if (options.biases() == Initializers.ones()) attributes.put(SLOT_ONES + name + "/bias", Long.toString(seed + 2));
    }

    /**
     * Binds a typed weight recipe using the native family's declared parameter and activation geometry.
     * @param recipe configured recipe
     * @param use authored layer consuming the weight
     * @param entry canonical weight declaration
     * @return the bound initializer, without sampling any values
     */
    public static Initializer bindWeight(InitializationRecipe recipe, ModelStructure use, StateEntry entry) {
        if (!recipe.kind().fanAware()) return recipe.bind();
        var bound = bindGeometry(recipe, use, entry, null);
        if (bound == null) throw new IllegalArgumentException(fanError(recipe, use, entry));
        return bound;
    }

    private static Initializer bindGeometry(InitializationRecipe recipe, ModelStructure use, StateEntry entry,
                                            BoundInitialization saved) {
        var shape = entry.descriptor().shape();
        var kind = use.layer().kind();
        try {
            switch (kind) {
                case "Conv1d", "Conv2d", "Conv3d", "ConvTranspose" -> {
                    var transposed = kind.equals("ConvTranspose");
                    long channels = positiveExtent((transposed ? use.layer().outputs() : use.layer().inputs())
                            .getFirst().shape(), 1);
                    long perGroup = positiveExtent(shape, 1);
                    if (shape.rank() < 3 || channels % perGroup != 0) break;
                    long groups = channels / perGroup;
                    long otherChannels = positiveExtent(shape, 0);
                    if (otherChannels % groups != 0) break;
                    long volume = 1;
                    for (int axis = 2; axis < shape.rank(); axis++)
                        volume = Math.multiplyExact(volume, positiveExtent(shape, axis));
                    long from = Math.multiplyExact(perGroup, volume);
                    long to = Math.multiplyExact(otherChannels / groups, volume);
                    return transposed ? bind(recipe, to, from, saved) : bind(recipe, from, to, saved);
                }
                case "Linear", "Embedding", "LearnedPositions", "RNN", "GRU", "LSTM", "RNNScan", "GRUScan", "LSTMScan",
                     "RNNCell", "GRUCell", "LSTMCell", "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM",
                     "SelfAttention", "CrossAttention", "FeedForward", "TransformerEncoder", "TransformerDecoder" -> {
                    if (shape.isRanked() && shape.rank() == 2)
                        return bind(recipe, positiveExtent(shape, 1), positiveExtent(shape, 0), saved);
                }
                default -> { }
            }
        } catch (IllegalArgumentException | ArithmeticException error) {
            throw new IllegalArgumentException(fanError(recipe, use, entry), error);
        }
        return null;
    }

    private static Initializer bind(InitializationRecipe recipe, long fanIn, long fanOut, BoundInitialization saved) {
        return saved == null ? recipe.bind(fanIn, fanOut) : saved.withFans(fanIn, fanOut);
    }

    private static String fanError(InitializationRecipe recipe, ModelStructure use, StateEntry entry) {
        return "Initializer " + recipe.kind().id() + " requires known weight fans for " + entry.name()
                + " at " + use.layer().name();
    }

    private static long positiveExtent(Shape shape, int axis) {
        long size = shape.isRanked() && axis < shape.rank() ? shape.dimension(axis).staticSize().orElse(0) : 0;
        if (size <= 0) throw new IllegalArgumentException("Expected a positive static weight or channel extent");
        return size;
    }

    static Map<String, String> normalizationRecipes(String prefix, boolean batch, Initializer bias, long seed) {
        var recipes = new HashMap<String, String>();
        recipes.put(SLOT_ONES + prefix + "/scale", Long.toString(seed));
        if (bias == Initializers.zeros()) recipes.put(SLOT_BIAS + prefix + "/bias", Long.toString(seed + 2));
        if (bias == Initializers.ones()) recipes.put(SLOT_ONES + prefix + "/bias", Long.toString(seed + 2));
        if (batch) {
            recipes.put(SLOT_BIAS + prefix + "/runningMean", Long.toString(seed));
            recipes.put(SLOT_ONES + prefix + "/runningVariance", Long.toString(seed));
        }
        return recipes;
    }

    /**
     * Resolves the supported cold initializer declarations by canonical slot, without sampling any values.
     * @param source authored graph and hierarchy
     * @param needed canonical paths that need initialization, excluding retained slots
     * @return immutable recipes for the requested slots with portable declarations
     */
    public static Map<String, Model.Initialization> initializers(Model.Source source, Set<String> needed) {
        var initialized = new HashMap<String, Model.Initialization>();
        recipes(source.structure(), needed).forEach((slot, saved) -> {
            var entry = source.computation().schema().entry(slot);
            if (entry.role() == StateRole.RNG || saved.kind() == Kind.GLOROT && !floatingParameter(entry))
                throw new IllegalArgumentException("Invalid authored initializer for state: " + slot);
            try {
                initialized.put(slot, saved.bind(source, entry));
            } catch (IllegalArgumentException error) {
                throw new IllegalArgumentException("Invalid authored initializer for state: " + slot, error);
            }
        });
        return Map.copyOf(initialized);
    }

    static void exportSlotRecipes(Model.Source child, Map<String, String> mapped, Map<String, String> attributes) {
        recipes(child.structure(), mapped.keySet()).forEach((name, recipe) ->
                attributes.put(recipe.slotKey(mapped.get(name)), recipe.seed()));
    }

    static void exportDirectSlotRecipe(StateEntry entry, Model.Initialization initialization, Map<String, String> attributes) {
        var initializer = initialization.initializer();
        var shape = entry.descriptor().shape();
        Kind kind;
        if (initializer == Initializers.zeros()) kind = Kind.ZEROS;
        else if (initializer == Initializers.ones()) kind = Kind.ONES;
        else if (floatingParameter(entry) && shape.isRanked() && shape.rank() == 2
                && shape.dimension(0) instanceof StaticDimension rows && rows.size() > 0
                && shape.dimension(1) instanceof StaticDimension columns && columns.size() > 0
                && Initializers.glorotUniform(columns.size(), rows.size()).equals(initializer)) kind = Kind.GLOROT;
        else return;
        attributes.put(kind.prefix + entry.name(), Long.toString(initialization.seed()));
    }

    private static boolean floatingParameter(StateEntry entry) {
        return entry.role() == StateRole.PARAMETER && entry.descriptor().dataType().isFloating();
    }

    private enum Kind {
        GLOROT(SLOT_WEIGHT), ZEROS(SLOT_BIAS), ONES(SLOT_ONES), BOUND(BoundInitialization.SLOT_PREFIX);

        final String prefix;

        Kind(String prefix) { this.prefix = prefix; }
    }

    private record Recipe(Kind kind, String seed) {
        String slotKey(String name) { return kind.prefix + name; }

        Model.Initialization bind(Model.Source source, StateEntry entry) {
            var shape = entry.descriptor().shape();
            if (kind == Kind.BOUND) {
                var saved = BoundInitialization.decode(seed);
                var initializer = saved.initializer();
                if (saved.matches(shape)) return new Model.Initialization(initializer, saved.seed());
                var rebound = rebindWeight(initializer, source.structure(), entry);
                if (rebound == null) throw new IllegalArgumentException("Missing initializer geometry for " + entry.name());
                return new Model.Initialization(rebound, saved.seed());
            }
            if (kind == Kind.ONES) return new Model.Initialization(Initializers.ones(), Long.parseLong(seed));
            if (kind == Kind.ZEROS) return new Model.Initialization(Initializers.zeros(), Long.parseLong(seed));
            if (seed.indexOf(':') >= 0) {
                // A detached grouped filter cannot recover the group fans from its weight shape alone.
                var values = seed.split(":", -1);
                if (values.length != 3 || !shape.isRanked() || shape.rank() < 3)
                    throw new IllegalArgumentException("Expected a ranked filter and its two declared fans");
                return new Model.Initialization(Initializers.glorotUniform(Long.parseLong(values[1]),
                        Long.parseLong(values[2])), Long.parseLong(values[0]));
            }
            if (!shape.isRanked() || shape.rank() != 2) throw new IllegalArgumentException("Unexpected parameter rank");
            return new Model.Initialization(Initializers.glorotUniform(extent(shape, 1), extent(shape, 0)), Long.parseLong(seed));
        }
    }

    private static Initializer rebindWeight(BoundInitialization saved, ModelStructure use, StateEntry entry) {
        for (var state : use.stateUses()) {
            if (!state.slot().equals(entry.name())) continue;
            var bound = bindGeometry(saved.recipe(), use, entry, saved);
            if (bound != null) return bound;
            break;
        }
        for (var child : use.children()) {
            var bound = rebindWeight(saved, child, entry);
            if (bound != null) return bound;
        }
        return null;
    }

    private static Map<String, Recipe> recipes(ModelStructure use, Set<String> needed) {
        var result = new HashMap<String, Recipe>();
        collect(use, needed, result);
        return result;
    }

    private static void collect(ModelStructure use, Set<String> needed, Map<String, Recipe> result) {
        var attributes = use.attributes();
        for (var entry : attributes.entrySet()) {
            var prefix = slotPrefix(entry.getKey());
            if (prefix == null) continue;
            var slot = entry.getKey().substring(prefix.length());
            var kind = switch (prefix) {
                case SLOT_WEIGHT -> Kind.GLOROT;
                case SLOT_BIAS -> Kind.ZEROS;
                case SLOT_ONES -> Kind.ONES;
                case BoundInitialization.SLOT_PREFIX -> Kind.BOUND;
                default -> throw new AssertionError(prefix);
            };
            if (needed.contains(slot)) add(result, slot, new Recipe(kind, entry.getValue()));
        }
        if (switch (use.layer().kind()) {
            case "Linear", "Embedding", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose" -> true;
            default -> false;
        }) {
            for (var state : use.stateUses()) {
                var slot = state.slot();
                var key = key(state.role());
                if (key == null || !needed.contains(slot)) continue;
                var seed = attributes.get(key);
                if (seed != null) add(result, slot, new Recipe(key.equals(WEIGHT) ? Kind.GLOROT : Kind.ZEROS, seed));
            }
        }
        for (var child : use.children()) collect(child, needed, result);
    }

    private static void add(Map<String, Recipe> result, String slot, Recipe recipe) {
        var previous = result.putIfAbsent(slot, recipe);
        if (previous != null && !previous.equals(recipe))
            throw new IllegalArgumentException("Conflicting authored initializers for state: " + slot);
    }

    /**
     * Keeps the previous cold recipes (including their absence) for explicitly retained roles in a
     * replacement Linear. All other attributes, including recipes for newly owned roles, come from
     * the replacement.
     * @param previous attributes of the previous Linear
     * @param replacement attributes of the newly authored Linear
     * @param retainedRoles local Linear roles whose canonical state has not changed
     * @return replacement attributes with the previous recipes for the retained roles
     */
    public static Map<String, String> withRetainedRecipes(Map<String, String> previous,
                                                          Map<String, String> replacement, Set<String> retainedRoles) {
        if (retainedRoles.isEmpty()) return replacement;
        var attributes = new HashMap<>(replacement);
        for (String role : retainedRoles) {
            var key = key(role);
            if (key == null) throw new IllegalArgumentException("Unknown Linear role: " + role);
            var seed = previous.get(key);
            if (seed == null) attributes.remove(key);
            else attributes.put(key, seed);
        }
        return Map.copyOf(attributes);
    }

    /**
     * Preserves cold recipes of slots whose identities survive a graph edit. A surviving
     * slot may be consumed by another family or published directly, without a declaring Linear.
     * Only missing recipes move to canonical state metadata; a new owner does not inherit old metadata.
     * @param before original authored source
     * @param after source after the edit, before moving recipes
     * @return revised source with portable recipes for the surviving slots
     */
    public static Model.Source withRetainedSlotRecipes(Model.Source before, Model.Source after) {
        var retained = new HashSet<String>();
        var replaced = new HashSet<String>();
        before.stateSlots().forEach((name, previous) -> {
            var current = after.stateSlots().get(name);
            if (current != null && previous.ownerId().equals(current.ownerId())
                    && previous.localName().equals(current.localName())) retained.add(name);
            else replaced.add(name);
        });
        var tree = filterRecipes(after.structure(), replaced, false);
        var previous = recipes(before.structure(), retained);
        if (!previous.isEmpty()) {
            previous.keySet().removeAll(recipes(tree, previous.keySet()).keySet());
            if (!previous.isEmpty()) {
                var attributes = new HashMap<>(tree.attributes());
                previous.forEach((name, saved) -> attributes.put(saved.slotKey(name), saved.seed()));
                tree = withAttributes(tree, tree.children(), attributes);
            }
        }
        return tree == after.structure() ? after : new Model.Source(after.computation(), tree, after.precision(),
                after.inputs(), after.outputNames(), after.modeInputIndex(), after.stateSlots());
    }

    private static String slotPrefix(String key) {
        if (key.startsWith(SLOT_WEIGHT)) return SLOT_WEIGHT;
        if (key.startsWith(SLOT_BIAS)) return SLOT_BIAS;
        if (key.startsWith(SLOT_ONES)) return SLOT_ONES;
        return key.startsWith(BoundInitialization.SLOT_PREFIX) ? BoundInitialization.SLOT_PREFIX : null;
    }

    static boolean hasSlotRecipes(Map<String, String> attributes) {
        for (var key : attributes.keySet()) if (slotPrefix(key) != null) return true;
        return false;
    }

    static Map<String, String> rebaseSlotRecipes(Map<String, String> attributes, Map<String, String> names) {
        Map<String, String> revised = attributes;
        for (var key : attributes.keySet()) {
            if (slotPrefix(key) == null) continue;
            if (revised == attributes) revised = new HashMap<>(attributes);
            revised.remove(key);
        }
        if (revised == attributes) return attributes;
        for (var entry : attributes.entrySet()) {
            var prefix = slotPrefix(entry.getKey());
            if (prefix == null) continue;
            var slot = entry.getKey().substring(prefix.length());
            var target = names.get(slot);
            if (target == null) throw new IllegalArgumentException("Missing cold initializer state mapping: " + slot);
            revised.put(prefix + target, entry.getValue());
        }
        return revised;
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
        return filterRecipes(use, supplied, true);
    }

    private static ModelStructure filterRecipes(ModelStructure use, Set<String> removed, boolean includeDeclared) {
        if (removed.isEmpty()) return use;
        var attributes = withoutRecipes(use.attributes(), includeDeclared ? use.stateUses() : List.of(), removed);
        List<ModelStructure> children = use.children();
        ArrayList<ModelStructure> changed = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = filterRecipes(child, removed, includeDeclared);
            if (next != child) {
                if (changed == null) changed = new ArrayList<>(children);
                changed.set(i, next);
            }
        }
        return attributes == use.attributes() && changed == null ? use
                : withAttributes(use, changed == null ? children : changed, attributes);
    }

    private static ModelStructure withAttributes(ModelStructure use, List<ModelStructure> children, Map<String, String> attributes) {
        return new ModelStructure(use.layer(), children, attributes, use.useId(), use.stateUses(), use.anchor());
    }

    static Map<String, String> withoutRecipes(Map<String, String> attributes, List<ModelStructure.StateUse> uses,
                                              Set<String> supplied) {
        if (supplied.isEmpty() || attributes.isEmpty()) return attributes;
        Map<String, String> result = attributes;
        for (var use : uses) {
            var key = key(use.role());
            if (key != null && supplied.contains(use.slot()) && result.containsKey(key)) {
                if (result == attributes) result = new HashMap<>(attributes);
                result.remove(key);
            }
        }
        for (var key : attributes.keySet()) {
            var prefix = slotPrefix(key);
            if (prefix == null || !supplied.contains(key.substring(prefix.length()))) continue;
            if (result == attributes) result = new HashMap<>(attributes);
            result.remove(key);
        }
        return result;
    }
}
