package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import java.util.ArrayList;
import java.util.Map;

/** Captures the same position arithmetic as the standalone and fluent layer factories. */
public final class AuthoredPositions {
    private AuthoredPositions() {}

    /**
     * Captures a position layer using exact graph-backed boundary ports and an optional seeded table.
     * @param model stateless rotary layer or learned layer with the declared weight, before capture
     * @param explicitPositions whether a signed position input follows the activation
     * @param mask whether a valid-row mask follows the other inputs
     * @param options the learned table initializer, or null for a rotary layer
     * @return the same model with its native editable source
     */
    public static Model capture(Model model, boolean explicitPositions, boolean mask, InitializationOptions options) {
        if (LegacyModelTrace.legacyPositions()) return model;
        var names = new ArrayList<String>(model.inputDescriptors().size());
        names.add("data");
        if (explicitPositions) names.add("positions");
        if (mask) names.add("mask");
        var recipes = options == null ? Map.<String, String>of()
                : AuthoredLinear.positionRecipes(model.structure().layer().name(), options);
        return ModelAuthoring.capturePositions(model, names, recipes);
    }
}
