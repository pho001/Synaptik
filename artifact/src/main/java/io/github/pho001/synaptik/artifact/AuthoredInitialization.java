package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateRole;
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

/** Edits descriptive cold policies without changing graph, state owners, or existing values. */
final class AuthoredInitialization {
    private static final String PREFIX = "synaptik.authoring.init.v1.";
    private static final String SEED = PREFIX + "seed";
    private static final String WEIGHTS = PREFIX + "weight";
    private static final String BIASES = PREFIX + "bias";
    private static final String WEIGHT_OVERRIDE = PREFIX + "override.weight";
    private static final String BIAS_OVERRIDE = PREFIX + "override.bias";
    private static final String DECLARED_SEED = PREFIX + "declared-seed/";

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
        if (recipe.isPresent()) collect(source, tree, affected, InitializationSettings.empty(), new HashMap<>());
        return AuthoredModelEdit.withStructure(source, tree);
    }

    /** Validates that a graph edit which merges state bindings does not merge incompatible choices. */
    static void requireConsistentOverrides(Model.Source source) {
        collect(source, source.structure(), source.stateSlots().keySet(), InitializationSettings.empty(), new HashMap<>());
    }

    /** Stores only the original seeds needed by configured cold recipes; no callback is serialized. */
    static Model.Source withDeclaredSeeds(Model.Source source, Map<String, Long> seeds) {
        if (seeds.isEmpty()) return source;
        var root = source.structure();
        var attributes = new HashMap<>(root.attributes());
        seeds.forEach((name, seed) -> attributes.put(declaredSeedKey(source.stateSlots().get(name)), Long.toString(seed)));
        return AuthoredModelEdit.withStructure(source, withAttributes(root, attributes));
    }

    /** Drops remembered seeds when their owners or roles no longer exist. */
    static Model.Source pruneDeclaredSeeds(Model.Source source) {
        var root = source.structure();
        var attributes = root.attributes();
        HashSet<String> stale = null;
        for (var key : attributes.keySet()) {
            if (!key.startsWith(DECLARED_SEED)) continue;
            if (stale == null) stale = new HashSet<>();
            stale.add(key);
        }
        if (stale == null) return source;
        for (var slot : source.stateSlots().values()) {
            stale.remove(declaredSeedKey(slot));
            if (stale.isEmpty()) return source;
        }
        var revised = new HashMap<>(attributes);
        revised.keySet().removeAll(stale);
        return AuthoredModelEdit.withStructure(source, withAttributes(root, revised));
    }

    private static String declaredSeedKey(Model.StateSlot slot) {
        return DECLARED_SEED + slot.ownerId() + "/" + slot.localName();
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
        var settings = settings(source);
        var choices = new HashMap<String, Choice>();
        collect(source, source.structure(), needed, settings, choices);
        if (settings.weights().isPresent() || settings.biases().isPresent()) {
            // The slot can outlive its declaring use, for example when it is published directly.
            for (var name : needed) {
                if (choices.containsKey(name)) continue;
                var role = parameterRole(source, name);
                if (role != null) settings.recipe(role).ifPresent(recipe -> choices.put(name, new Choice(recipe, null, false)));
            }
        }

        boolean reseed = settings.seed().isPresent();
        var requested = reseed ? needed : choices.keySet();
        if (requested.isEmpty()) return Map.of();
        Set<String> portableNames = requested;
        if (reseed) {
            portableNames = new HashSet<>();
            for (var name : needed) {
                if (source.stateSlots().get(name).initialization().isEmpty()) portableNames.add(name);
            }
        }
        var portable = portableNames.isEmpty() ? Map.<String, Model.Initialization>of()
                : AuthoredLinear.initializers(source, portableNames);
        var result = new HashMap<String, Model.Initialization>();
        long base = settings.seed().orElse(0);
        for (var name : requested) {
            var slot = source.stateSlots().get(name);
            if (slot.initialization().isPresent()) {
                result.put(name, new Model.Initialization(Initializers.rng(), NamedSeed.derive(name, base)));
                continue;
            }
            var choice = choices.get(name);
            var declared = portable.get(name);
            if (choice == null) {
                var previous = declared == null ? draftInitializer.apply(name) : declared;
                if (previous != null)
                    result.put(name, new Model.Initialization(previous.initializer(), NamedSeed.derive(name, base)));
            } else {
                var originalSeed = declared == null
                        ? declaredDraftSeed(source, name, slot, draftInitializer, rememberDraftSeed) : Long.valueOf(declared.seed());
                long seed = reseed || originalSeed == null ? NamedSeed.derive(name, base) : originalSeed;
                result.put(name, new Model.Initialization(bindChoice(source, name, choice), seed));
            }
        }
        return Map.copyOf(result);
    }

    private static Long declaredDraftSeed(Model.Source source, String name, Model.StateSlot slot,
                                          Function<String, Model.Initialization> draftInitializer,
                                          BiConsumer<String, Long> rememberDraftSeed) {
        var saved = source.structure().attributes().get(declaredSeedKey(slot));
        if (saved != null) return Long.valueOf(saved);
        var draft = draftInitializer.apply(name);
        if (draft == null) return null;
        Long seed = draft.seed();
        rememberDraftSeed.accept(name, seed);
        return seed;
    }

    private static Initializer bindChoice(Model.Source source, String name, Choice choice) {
        if (!choice.recipe.kind().fanAware()) return choice.recipe.bind();
        if (choice.use == null)
            throw new IllegalArgumentException("Initializer " + choice.recipe.kind().id() + " requires known weight fans for " + name);
        return AuthoredLinear.bindWeight(choice.recipe, choice.use, source.computation().schema().entry(name));
    }

    private record Choice(InitializationRecipe recipe, ModelStructure use, boolean explicit) {}

    private static void collect(Model.Source source, ModelStructure use, Set<String> needed, InitializationSettings settings,
                                Map<String, Choice> choices) {
        if (!use.stateUses().isEmpty()) {
            var attributes = use.attributes();
            var weightOverride = attributes.get(WEIGHT_OVERRIDE);
            var biasOverride = attributes.get(BIAS_OVERRIDE);
            if (weightOverride != null || biasOverride != null || settings.weights().isPresent() || settings.biases().isPresent()) {
                for (var state : use.stateUses()) {
                    var name = state.slot();
                    if (!needed.contains(name)) continue;
                    var role = role(source, use, state);
                    if (role == null) continue;
                    var raw = role == InitializationRole.WEIGHT ? weightOverride : biasOverride;
                    var prior = choices.get(name);
                    if (raw != null) {
                        var recipe = InitializationRecipe.parse(raw);
                        role.require(recipe);
                        if (prior == null || !prior.explicit) choices.put(name, new Choice(recipe, use, true));
                        else if (!prior.recipe.equals(recipe))
                            throw new IllegalArgumentException("Conflicting initialization overrides for shared state: " + name);
                    } else if (prior == null) {
                        settings.recipe(role).ifPresent(recipe -> choices.put(name, new Choice(recipe, use, false)));
                    }
                }
            }
        }
        for (var child : use.children()) collect(source, child, needed, settings, choices);
    }

    private static InitializationRole role(Model.Source source, ModelStructure use, ModelStructure.StateUse state) {
        var declared = localRole(state.role());
        var owner = parameterRole(source, state.slot());
        return declared == owner || declared == null && transformerBlock(use) ? owner : null;
    }

    private static InitializationRole parameterRole(Model.Source source, String name) {
        var role = localRole(source.stateSlots().get(name).localName());
        if (role == null) return null;
        var entry = source.computation().schema().entry(name);
        return entry.role() == StateRole.PARAMETER && entry.descriptor().dataType().isFloating() ? role : null;
    }

    private static boolean transformerBlock(ModelStructure use) {
        return switch (use.layer().kind()) {
            case "SelfAttention", "CrossAttention", "FeedForward", "TransformerEncoder", "TransformerDecoder" -> true;
            default -> false;
        };
    }

    private static InitializationRole localRole(String role) {
        return switch (role) {
            case "weight", "inputWeight", "hiddenWeight", "forward/inputWeight", "forward/hiddenWeight",
                 "reverse/inputWeight", "reverse/hiddenWeight" -> InitializationRole.WEIGHT;
            case "bias", "forward/bias", "reverse/bias" -> InitializationRole.BIAS;
            default -> null;
        };
    }

    private static String overrideKey(InitializationRole role) {
        return switch (role) {
            case WEIGHT -> WEIGHT_OVERRIDE;
            case BIAS -> BIAS_OVERRIDE;
        };
    }

    private static Optional<InitializationRecipe> read(Map<String, String> attributes, String key) {
        var value = attributes.get(key);
        return value == null ? Optional.empty() : Optional.of(InitializationRecipe.parse(value));
    }

    private static Optional<InitializationRecipe> readOverride(ModelStructure use, InitializationRole role) {
        var value = read(use.attributes(), overrideKey(role));
        value.ifPresent(role::require);
        return value;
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
