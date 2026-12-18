package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateRole;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/** Authored initialization metadata shared by native editing and legacy promotion. */
public final class InitializerAttributes {
    private static final String PREFIX = "synaptik.authoring.init.v1.";
    public static final String SEED = PREFIX + "seed";
    public static final String WEIGHTS = PREFIX + "weight";
    public static final String BIASES = PREFIX + "bias";
    public static final String MIGRATED_SEED = PREFIX + "migration.seed/";
    public static final String DECLARED_SEED = PREFIX + "declared-seed/";
    public static final String SEED_NAME = PREFIX + "seed-name/";

    private InitializerAttributes() {}

    public static String overrideKey(InitializationRole role) {
        return switch (role) {
            case WEIGHT -> PREFIX + "override.weight";
            case BIAS -> PREFIX + "override.bias";
        };
    }

    public static boolean hasSettings(Map<String, String> attributes) {
        return attributes.containsKey(SEED) || attributes.containsKey(WEIGHTS) || attributes.containsKey(BIASES);
    }

    public static String ownerKey(String prefix, Model.StateSlot slot) {
        return prefix + slot.ownerId() + "/" + slot.localName();
    }

    private static String ownerPrefix(String key) {
        if (key.startsWith(MIGRATED_SEED)) return MIGRATED_SEED;
        if (key.startsWith(DECLARED_SEED)) return DECLARED_SEED;
        return key.startsWith(SEED_NAME) ? SEED_NAME : null;
    }

    /** Retains authored seed identity when a reusable block receives new owners and canonical paths. */
    public static ModelStructure rebaseSeeds(ModelStructure use, Map<String, Model.StateSlot> slots,
                                             Map<UUID, UUID> owners, Map<String, String> names) {
        var attributes = use.attributes();
        for (var entry : use.attributes().entrySet()) {
            var key = entry.getKey();
            var prefix = ownerPrefix(key);
            if (prefix == null) continue;
            int slash = key.indexOf('/', prefix.length());
            if (slash < 0) continue;
            var owner = owners.get(UUID.fromString(key.substring(prefix.length(), slash)));
            if (attributes == use.attributes()) attributes = new HashMap<>(attributes);
            attributes.remove(key);
            if (owner != null) attributes.put(prefix + owner + key.substring(slash), entry.getValue());
        }
        if (!names.isEmpty() && attributes.containsKey(SEED)) {
            for (var local : use.layer().stateNames()) {
                var target = names.get(local);
                if (target == null || target.equals(local)) continue;
                var slot = slots.get(local);
                var owner = owners.get(slot.ownerId());
                if (owner == null) continue;
                if (attributes == use.attributes()) attributes = new HashMap<>(attributes);
                attributes.putIfAbsent(SEED_NAME + owner + "/" + slot.localName(), local);
            }
        }
        var children = use.children();
        ArrayList<ModelStructure> revised = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = rebaseSeeds(child, slots, owners, names);
            if (next != child) {
                if (revised == null) revised = new ArrayList<>(children);
                revised.set(i, next);
            }
        }
        if (attributes == use.attributes() && revised == null) return use;
        return new ModelStructure(use.layer(), revised == null ? children : revised, attributes,
                use.useId(), use.stateUses(), use.anchor());
    }

    public static InitializationRecipe override(Map<String, String> attributes, InitializationRole role) {
        var raw = attributes.get(overrideKey(role));
        if (raw == null) return null;
        var recipe = InitializationRecipe.parse(raw);
        role.require(recipe);
        return recipe;
    }

    public static InitializationRole role(Model.Source source, ModelStructure use, ModelStructure.StateUse state) {
        var declared = localRole(state.role());
        var owner = parameterRole(source, state.slot());
        return declared == owner || declared == null && transformerBlock(use) ? owner : null;
    }

    public static InitializationRole parameterRole(Model.Source source, String name) {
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
}
