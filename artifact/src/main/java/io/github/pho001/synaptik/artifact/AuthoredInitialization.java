package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.BoundInitialization;
import io.github.pho001.synaptik.nn.internal.InitializerAttributes;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.UUID;
import java.util.function.BiConsumer;
import java.util.function.Function;

import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.BIASES;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.DECLARED_SEED;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.MIGRATED_SEED;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.SEED;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.SEED_NAME;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.WEIGHTS;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.overrideKey;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.ownerKey;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.parameterRole;
import static io.github.pho001.synaptik.nn.internal.InitializerAttributes.role;

/** Edits descriptive cold policies without changing graph, state owners, or existing values. */
final class AuthoredInitialization {
    private static final String WEIGHT_OVERRIDE = overrideKey(InitializationRole.WEIGHT);
    private static final String BIAS_OVERRIDE = overrideKey(InitializationRole.BIAS);

    private AuthoredInitialization() {}

    static InitializationSettings settings(Model.Source source) {
        var attributes = source.structure().attributes();
        var seed = attributes.get(SEED);
        var weights = read(attributes, WEIGHTS);
        var biases = read(attributes, BIASES);
        if (seed == null && weights.isEmpty() && biases.isEmpty()) return InitializationSettings.empty();
        return new InitializationSettings(seed == null ? OptionalLong.empty() : OptionalLong.of(Long.parseLong(seed)),
                weights, biases);
    }

    static Model.Source withSettings(Model.Source source, InitializationSettings settings) {
        if (settings.equals(settings(source))) return source;
        var root = source.structure();
        var attributes = new HashMap<>(root.attributes());
        set(attributes, SEED, settings.seed().isPresent() ? Long.toString(settings.seed().getAsLong()) : null);
        setRecipe(attributes, WEIGHTS, settings.weights());
        setRecipe(attributes, BIASES, settings.biases());
        return AuthoredModelEdit.withStructure(source, withAttributes(root, attributes));
    }

    static Set<InitializationRole> roles(Model.Source source, UUID use) {
        var node = AuthoredModelEdit.declaration(source, use);
        var roles = EnumSet.noneOf(InitializationRole.class);
        for (var state : node.stateUses()) {
            var role = role(source, node, state);
            if (role != null) roles.add(role);
        }
        return Set.copyOf(roles);
    }

    static Optional<InitializationRecipe> override(Model.Source source, UUID use, InitializationRole role) {
        return readOverride(AuthoredModelEdit.declaration(source, use), role);
    }

    static Model.Source withOverride(Model.Source source, UUID use, InitializationRole role,
                                     Optional<InitializationRecipe> recipe) {
        var node = AuthoredModelEdit.declaration(source, use);
        Objects.requireNonNull(recipe, "recipe").ifPresent(role::require);
        var affected = new HashSet<String>();
        for (var state : node.stateUses()) {
            if (role(source, node, state) != role) continue;
            affected.add(state.slot());
            if (recipe.isPresent() && recipe.orElseThrow().kind().fanAware())
                AuthoredLinear.bindWeight(recipe.orElseThrow(), node, source.computation().schema().entry(state.slot()));
        }
        if (affected.isEmpty()) throw new IllegalArgumentException("No editable " + role + " initializer at " + node.layer().name());
        if (recipe.equals(readOverride(node, role))) return source;
        var attributes = new HashMap<>(node.attributes());
        setRecipe(attributes, overrideKey(role), recipe);
        var tree = AuthoredModelEdit.editUse(source.structure(), use, current -> withAttributes(current, attributes));
        if (recipe.isPresent()) collect(source, tree, affected, Defaults.EMPTY, 0, new HashMap<>(), null);
        return AuthoredModelEdit.withStructure(source, tree);
    }

    /** Validates that a graph edit which merges state bindings does not merge incompatible choices. */
    static void requireConsistentOverrides(Model.Source source) {
        collect(source, source.structure(), source.stateSlots().keySet(), Defaults.EMPTY, 0, new HashMap<>(), null);
    }

    /** Stores only the original seeds needed by configured cold recipes; no callback is serialized. */
    static Model.Source withDeclaredSeeds(Model.Source source, Map<String, Long> seeds) {
        if (seeds.isEmpty()) return source;
        var root = source.structure();
        var attributes = new HashMap<>(root.attributes());
        seeds.forEach((name, seed) -> attributes.put(ownerKey(DECLARED_SEED, source.stateSlots().get(name)), Long.toString(seed)));
        return AuthoredModelEdit.withStructure(source, withAttributes(root, attributes));
    }

    /** Drops remembered seeds when their owners or roles no longer exist. */
    static Model.Source pruneDeclaredSeeds(Model.Source source) {
        var root = source.structure();
        var attributes = root.attributes();
        HashSet<String> stale = null;
        for (var key : attributes.keySet()) {
            if (!key.startsWith(DECLARED_SEED) && !key.startsWith(MIGRATED_SEED) && !key.startsWith(SEED_NAME)) continue;
            if (stale == null) stale = new HashSet<>();
            stale.add(key);
        }
        if (stale == null) return source;
        for (var slot : source.stateSlots().values()) {
            stale.remove(ownerKey(DECLARED_SEED, slot));
            stale.remove(ownerKey(MIGRATED_SEED, slot));
            stale.remove(ownerKey(SEED_NAME, slot));
            if (stale.isEmpty()) return source;
        }
        var revised = new HashMap<>(attributes);
        revised.keySet().removeAll(stale);
        return AuthoredModelEdit.withStructure(source, withAttributes(root, revised));
    }

    /**
     * Resolves explicit settings only for slots that the caller will initialize. Compatible saved state is
     * excluded before this step. Draft callbacks are consulted without sampling and are never persisted;
     * a built-in replacement can remember the draft's declared seed for future cold builds.
     */
    static Map<String, Model.Initialization> configured(Model.Source source, Set<String> needed,
                                                       Function<String, Model.Initialization> draftInitializer,
                                                       BiConsumer<String, Long> rememberDraftSeed) {
        if (needed.isEmpty()) return Map.of();
        var choices = new HashMap<String, Choice>();
        var seeds = new HashMap<String, ScopedSeed>();
        collect(source, source.structure(), needed, Defaults.EMPTY, 0, choices, seeds);
        if (choices.isEmpty() && seeds.isEmpty()) return Map.of();
        Set<String> requested = choices.keySet();
        Set<String> portableNames = requested;
        if (!seeds.isEmpty()) {
            requested = new HashSet<>(choices.keySet());
            requested.addAll(seeds.keySet());
            portableNames = new HashSet<>();
            for (var name : requested) {
                if (source.stateSlots().get(name).initialization().isEmpty()) portableNames.add(name);
            }
        }
        var portable = portableNames.isEmpty() ? Map.<String, Model.Initialization>of()
                : AuthoredLinear.initializers(source, portableNames);
        var result = new HashMap<String, Model.Initialization>();
        for (var name : requested) {
            var slot = source.stateSlots().get(name);
            var scope = seeds.get(name);
            var choice = choices.get(name);
            boolean reseedSlot = scope != null && !scope.usesMigratedSeed(slot);
            if (slot.initialization().isPresent()) {
                if (reseedSlot) result.put(name, new Model.Initialization(Initializers.rng(), scope.derive(slot, name)));
                continue;
            }
            var declared = portable.get(name);
            if (choice == null) {
                if (!reseedSlot) continue;
                var previous = declared == null ? draftInitializer.apply(name) : declared;
                if (previous != null)
                    result.put(name, new Model.Initialization(previous.initializer(), scope.derive(slot, name)));
            } else {
                var originalSeed = declared == null
                        ? declaredDraftSeed(source, name, slot, draftInitializer, rememberDraftSeed) : Long.valueOf(declared.seed());
                long seed = reseedSlot || originalSeed == null
                        ? scope == null ? NamedSeed.derive(name, 0) : scope.derive(slot, name)
                        : originalSeed;
                var initializer = declared != null && declared.initializer() instanceof BoundInitialization bound
                        ? bound.choose(choice.recipe) : bindChoice(source, name, choice);
                result.put(name, new Model.Initialization(initializer, seed));
            }
        }
        return Map.copyOf(result);
    }

    private static Long declaredDraftSeed(Model.Source source, String name, Model.StateSlot slot,
                                          Function<String, Model.Initialization> draftInitializer,
                                          BiConsumer<String, Long> rememberDraftSeed) {
        var saved = declaredSeed(source.structure(), ownerKey(DECLARED_SEED, slot));
        if (saved != null) return Long.valueOf(saved);
        var draft = draftInitializer.apply(name);
        if (draft == null) return null;
        Long seed = draft.seed();
        rememberDraftSeed.accept(name, seed);
        return seed;
    }

    private static String declaredSeed(ModelStructure use, String key) {
        var seed = use.attributes().get(key);
        if (seed != null) return seed;
        for (var child : use.children()) {
            seed = declaredSeed(child, key);
            if (seed != null) return seed;
        }
        return null;
    }

    private static Initializer bindChoice(Model.Source source, String name, Choice choice) {
        if (!choice.recipe.kind().fanAware()) return choice.recipe.bind();
        if (choice.use == null)
            throw new IllegalArgumentException("Initializer " + choice.recipe.kind().id() + " requires known weight fans for " + name);
        return AuthoredLinear.bindWeight(choice.recipe, choice.use, source.computation().schema().entry(name));
    }

    private record Choice(InitializationRecipe recipe, ModelStructure use, int depth, boolean explicit) {
        Choice at(ModelStructure use) { return new Choice(recipe, use, depth, explicit); }
    }

    private record Defaults(Choice weights, Choice biases) {
        private static final Defaults EMPTY = new Defaults(null, null);
        Choice get(InitializationRole role) { return role == InitializationRole.WEIGHT ? weights : biases; }
    }

    private record ScopedSeed(Map<String, String> attributes, long base, int depth) {
        boolean usesMigratedSeed(Model.StateSlot slot) {
            var migrated = attributes.get(ownerKey(MIGRATED_SEED, slot));
            return migrated != null && Long.parseLong(migrated) == base;
        }

        long derive(Model.StateSlot slot, String name) {
            return NamedSeed.derive(attributes.getOrDefault(ownerKey(SEED_NAME, slot), name), base);
        }
    }

    private static void collect(Model.Source source, ModelStructure use, Set<String> needed, Defaults inherited,
                                int depth, Map<String, Choice> choices, Map<String, ScopedSeed> seeds) {
        var attributes = use.attributes();
        var defaultWeight = attributes.get(WEIGHTS);
        var defaultBias = attributes.get(BIASES);
        var defaults = inherited;
        if (defaultWeight != null || defaultBias != null) {
            defaults = new Defaults(defaultWeight == null ? inherited.weights : defaultChoice(defaultWeight, depth),
                    defaultBias == null ? inherited.biases : defaultChoice(defaultBias, depth));
            // An exported slot can outlive the declaration that originally consumed it.
            for (var name : depth == 0 ? needed : use.layer().stateNames()) {
                if (!needed.contains(name)) continue;
                var role = parameterRole(source, name);
                if (role != null) addChoice(choices, name, defaults.get(role));
            }
        }
        var seed = attributes.get(SEED);
        if (seed != null && seeds != null) {
            var scoped = new ScopedSeed(attributes, Long.parseLong(seed), depth);
            for (var name : depth == 0 ? needed : use.layer().stateNames()) {
                if (!needed.contains(name)) continue;
                var prior = seeds.get(name);
                if (prior == null || depth > prior.depth) seeds.put(name, scoped);
            }
        }
        var weightOverride = attributes.get(WEIGHT_OVERRIDE);
        var biasOverride = attributes.get(BIAS_OVERRIDE);
        if (weightOverride != null || biasOverride != null || defaults != Defaults.EMPTY) {
            for (var state : use.stateUses()) {
                var name = state.slot();
                if (!needed.contains(name)) continue;
                var role = role(source, use, state);
                if (role == null) continue;
                var raw = role == InitializationRole.WEIGHT ? weightOverride : biasOverride;
                if (raw != null) {
                    var recipe = InitializationRecipe.parse(raw);
                    role.require(recipe);
                    addChoice(choices, name, new Choice(recipe, use, depth, true));
                } else {
                    var choice = defaults.get(role);
                    if (choice != null) addChoice(choices, name, choice.at(use));
                }
            }
        }
        for (var child : use.children()) collect(source, child, needed, defaults, depth + 1, choices, seeds);
    }

    private static Choice defaultChoice(String recipe, int depth) {
        return new Choice(InitializationRecipe.parse(recipe), null, depth, false);
    }

    private static void addChoice(Map<String, Choice> choices, String name, Choice choice) {
        if (choice == null) return;
        var prior = choices.get(name);
        if (prior == null || !prior.explicit && (choice.explicit || choice.depth > prior.depth
                || choice.depth == prior.depth && prior.use == null && choice.use != null)) {
            choices.put(name, choice);
        } else if (prior.explicit && choice.explicit && !prior.recipe.equals(choice.recipe)) {
            throw new IllegalArgumentException("Conflicting initialization overrides for shared state: " + name);
        }
    }

    private static Optional<InitializationRecipe> read(Map<String, String> attributes, String key) {
        var value = attributes.get(key);
        return value == null ? Optional.empty() : Optional.of(InitializationRecipe.parse(value));
    }

    private static Optional<InitializationRecipe> readOverride(ModelStructure use, InitializationRole role) {
        return Optional.ofNullable(InitializerAttributes.override(use.attributes(), role));
    }

    private static void setRecipe(Map<String, String> attributes, String key, Optional<InitializationRecipe> recipe) {
        set(attributes, key, recipe.map(InitializationRecipe::encoded).orElse(null));
    }

    private static void set(Map<String, String> attributes, String key, String value) {
        if (value == null) attributes.remove(key);
        else attributes.put(key, value);
    }

    private static ModelStructure withAttributes(ModelStructure node, Map<String, String> attributes) {
        return new ModelStructure(node.layer(), node.children(), attributes, node.useId(), node.stateUses(), node.anchor());
    }
}
