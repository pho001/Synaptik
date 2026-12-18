package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.WeightInitializer;
import io.github.pho001.synaptik.nn.internal.BoundInitialization;
import io.github.pho001.synaptik.nn.internal.InitializerAttributes;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Portable initializer settings for editable definitions. Numerical recipes come from NN. */
final class RevisionInitialization {
    private static final String WEIGHTS = "initialization.weights";
    private static final String BIASES = "initialization.biases";
    private static final String SEED = "initialization.seed";
    private static final List<String> KEYS = List.of(WEIGHTS, BIASES, SEED);
    private static final InitializationRecipe DEFAULT_WEIGHT = InitializationRecipe.of(InitializationRecipe.Kind.GLOROT_UNIFORM);
    private static final InitializationRecipe DEFAULT_BIAS = InitializationRecipe.of(InitializationRecipe.Kind.ZEROS);

    private RevisionInitialization() {}

    static InitializationOptions options(ModelStructure node, InitializationOptions inherited) {
        var attributes = node.attributes();
        String weights = attributes.get(WEIGHTS);
        String biases = attributes.get(BIASES);
        long seed = RevisionLayers.number(attributes, SEED, inherited.seed());
        return new InitializationOptions(seed, weights == null ? inherited.weights() : weight(node, weights),
                biases == null ? inherited.biases() : value(node, biases));
    }

    static ModelBuilder configure(ModelBuilder builder, InitializationOptions options) {
        return builder.seed(options.seed()).weights(options.weights()).biases(options.biases());
    }

    static void named(ModelBuilder builder, String name, ModelStructure node) {
        String weights = node.attributes().get(WEIGHTS);
        String biases = node.attributes().get(BIASES);
        if (weights != null) builder.weights(name, weight(node, weights));
        if (biases != null && RevisionLayers.flag(node.attributes(), "bias", true)) builder.biases(name, value(node, biases));
    }

    private static WeightInitializer weight(ModelStructure declaration, String text) {
        var recipe = InitializationRecipe.parse(text);
        return (fanIn, fanOut) -> new DeclaredInitializer(declaration, new BoundInitialization(recipe, fanIn, fanOut));
    }

    private static Initializer value(ModelStructure declaration, String text) {
        var recipe = InitializationRecipe.parse(text);
        InitializationRole.BIAS.require(recipe);
        return new DeclaredInitializer(declaration, new BoundInitialization(recipe, 0, 0));
    }

    private record DeclaredInitializer(ModelStructure declaration, BoundInitialization bound) implements Initializer {
        @Override public Tensor initialize(Shape shape, DataType type, long seed) {
            return bound.initialize(shape, type, seed);
        }

        @Override public byte[] initialize(StateEntry entry, long seed) {
            return bound.initialize(entry, seed);
        }
    }

    static ModelStructure promote(Model model, ModelStructure legacy, Model.Source authored) {
        var root = authored.structure();
        var attributes = new LinkedHashMap<String, String>();
        copyRecipe(legacy, WEIGHTS, attributes, InitializerAttributes.WEIGHTS);
        copyRecipe(legacy, BIASES, attributes, InitializerAttributes.BIASES);
        String seed = legacy.attributes().get(SEED);
        if (seed != null) {
            attributes.put(InitializerAttributes.SEED, seed);
            for (var slot : authored.stateSlots().values())
                attributes.put(InitializerAttributes.ownerKey(InitializerAttributes.MIGRATED_SEED, slot), seed);
        }
        var initializations = model.initializations();
        var overrides = new HashSet<String>();
        if (initializations.values().stream().anyMatch(initialization ->
                initialization.initializer() instanceof DeclaredInitializer declared && declared.declaration() != legacy))
            root = promoteOverrides(root, legacy, authored, initializations, overrides);
        for (var entry : model.schema().entries()) {
            String name = entry.name();
            var initialization = initializations.get(name);
            if (initialization == null || !(initialization.initializer() instanceof DeclaredInitializer declared)) continue;
            var bound = declared.bound();
            var fallback = bound.recipe();
            if (declared.declaration() == legacy || overrides.contains(name)) {
                // The effective choice now lives in the editable settings. The baked slot
                // still carries the original seed and fans, but defaults to the NN policy.
                var role = InitializerAttributes.parameterRole(authored, name);
                if (role != null) fallback = role == InitializationRole.WEIGHT ? DEFAULT_WEIGHT : DEFAULT_BIAS;
            }
            attributes.put(BoundInitialization.SLOT_PREFIX + name,
                    bound.encode(fallback, initialization.seed(), entry.descriptor().shape()));
        }
        if (attributes.isEmpty()) return root;
        var merged = new LinkedHashMap<>(root.attributes());
        merged.putAll(attributes);
        return withAttributes(root, root.children(), merged);
    }

    private static void copyRecipe(ModelStructure legacy, String legacyKey, Map<String, String> target, String nativeKey) {
        String text = legacy.attributes().get(legacyKey);
        if (text != null) target.put(nativeKey, InitializationRecipe.parse(text).encoded());
    }

    private static ModelStructure promoteOverrides(ModelStructure use, ModelStructure legacy, Model.Source source,
                                                   Map<String, Model.Initialization> initializations, Set<String> assigned) {
        var attributes = use.attributes();
        for (var state : use.stateUses()) {
            var initialization = initializations.get(state.slot());
            if (initialization == null || !(initialization.initializer() instanceof DeclaredInitializer declared)
                    || declared.declaration() == legacy) continue;
            var role = InitializerAttributes.role(source, use, state);
            // Use and owner IDs are distinct. Follow the canonical binding, and put the
            // override on its first editable declaration rather than every shared consumer.
            if (role == null || !assigned.add(state.slot())) continue;
            String key = InitializerAttributes.overrideKey(role);
            String recipe = declared.bound().recipe().encoded();
            if (attributes == use.attributes()) attributes = new LinkedHashMap<>(attributes);
            var prior = attributes.putIfAbsent(key, recipe);
            if (prior != null && !prior.equals(recipe))
                throw new IllegalArgumentException("Conflicting legacy initializer overrides at " + use.layer().name());
        }
        var children = use.children();
        ArrayList<ModelStructure> revised = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = promoteOverrides(child, legacy, source, initializations, assigned);
            if (next != child) {
                if (revised == null) revised = new ArrayList<>(children);
                revised.set(i, next);
            }
        }
        return attributes == use.attributes() && revised == null ? use
                : withAttributes(use, revised == null ? children : revised, attributes);
    }

    private static ModelStructure withAttributes(ModelStructure use, List<ModelStructure> children, Map<String, String> attributes) {
        return new ModelStructure(use.layer(), children, attributes, use.useId(), use.stateUses(), use.anchor());
    }

    static Model preserve(Model model, ModelStructure source) {
        var before = model.structure();
        var structure = preserve(before, source);
        return before == structure ? model : model.withInspection(model.layers(), structure);
    }

    private static ModelStructure preserve(ModelStructure built, ModelStructure source) {
        var attributes = built.attributes();
        if (KEYS.stream().anyMatch(source.attributes()::containsKey)) {
            attributes = new LinkedHashMap<>(attributes);
            for (String key : KEYS) if (source.attributes().containsKey(key)) attributes.put(key, source.attributes().get(key));
        }
        var children = built.children();
        if (!children.isEmpty() && built.layer().kind().equalsIgnoreCase(source.layer().kind())
                && children.size() == source.children().size()) {
            var revised = new ArrayList<ModelStructure>(children.size());
            for (int i = 0; i < children.size(); i++) revised.add(preserve(children.get(i), source.children().get(i)));
            children = revised;
        }
        return attributes.equals(built.attributes()) && children.equals(built.children()) ? built
                : new ModelStructure(built.layer(), children, attributes);
    }
}
