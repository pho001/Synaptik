package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.extensions.catalog.LayerPreset;
import java.io.IOException;
import java.util.List;
import java.util.Locale;

import static io.github.pho001.synaptik.extensions.catalog.LayerPreset.*;

/** Builder palette. Families with a single member appear as a direct action. */
final class BuilderLayerCatalog {
    private record Family(String name, List<LayerPreset> layers) {
        Family(String name, LayerPreset... layers) { this(name, List.of(layers)); }
        boolean grouped() { return layers.size() > 1; }
    }

    private record Item(String label, LayerPreset preset, Family family) {}

    private static final List<LayerPreset> ACTIVATIONS = List.of(RELU, TANH, SIGMOID, GELU, GELU_TANH, SILU,
            LEAKY_RELU, ELU, SOFTPLUS, SOFTMAX, LOG_SOFTMAX);

    private static final List<Family> FAMILIES = List.of(
            new Family("Linear", LINEAR),
            new Family("Activation", ACTIVATIONS),
            new Family("Convolution", CONV_1D, CONV_2D, CONV_3D),
            new Family("Pooling", MAX_POOL_1D, MAX_POOL_2D, MAX_POOL_3D, AVG_POOL_1D, AVG_POOL_2D, AVG_POOL_3D,
                    GLOBAL_MAX_POOL_1D, GLOBAL_MAX_POOL_2D, GLOBAL_MAX_POOL_3D,
                    GLOBAL_AVG_POOL_1D, GLOBAL_AVG_POOL_2D, GLOBAL_AVG_POOL_3D),
            new Family("Recurrent", RNN, GRU, LSTM, RNN_SCAN, GRU_SCAN, LSTM_SCAN,
                    RNN_CELL, GRU_CELL, LSTM_CELL, BIDIRECTIONAL_RNN, BIDIRECTIONAL_GRU, BIDIRECTIONAL_LSTM, LAST_TIME_STEP),
            new Family("Normalization", BATCH_NORM, LAYER_NORM, RMS_NORM),
            new Family("Attention", SELF_ATTENTION, CROSS_ATTENTION),
            new Family("Transformer", TRANSFORMER_ENCODER, TRANSFORMER_DECODER),
            new Family("Position", LEARNED_POSITIONS, ROTARY_POSITIONS),
            new Family("Shape", FLATTEN, RESHAPE, PERMUTE, SQUEEZE, EXPAND_DIMS, EXPAND, TILE, SLICE, PAD, CAST),
            new Family("Arithmetic", ADD, SUBTRACT, MULTIPLY, DIVIDE),
            new Family("Merge", CONCAT, STACK),
            new Family("Reduction", SUM, MEAN, MIN, MAX, PROD, LOG_SUM_EXP, VARIANCE,
                    STD, L1_NORM, L2_NORM),
            new Family("Selection", SELECT, GATHER, GATHER_ELEMENTS, GATHER_ND, ONE_HOT, ARG_MAX, ARG_MIN, TOP_K),
            new Family("Constant", ZEROS_LIKE, ONES_LIKE, FULL, IOTA),
            new Family("Embedding", EMBEDDING),
            new Family("FeedForward", FEED_FORWARD),
            new Family("Dropout", DROPOUT),
            new Family("Identity", IDENTITY));

    private BuilderLayerCatalog() {}

    static LayerPreset chooseActivation(TuiConsole console, String publication) throws IOException {
        return TuiScreens.choose(console, "Insert activation before " + publication, ACTIVATIONS, BuilderLayerCatalog::label);
    }

    static LayerPreset choose(TuiConsole console) throws IOException {
        Family family = null;
        for (;;) {
            Family scope = family;
            String title = scope == null ? "Add a layer" : "Add a layer / " + scope.name();
            var item = TuiScreens.choose(console, title, Item::label, query -> items(scope, query));
            if (item == null) {
                if (scope == null) return null;
                family = null;
            } else if (item.preset() != null) return item.preset();
            else family = item.family();
        }
    }

    private static List<Item> items(Family scope, String query) {
        String match = query.strip().toLowerCase(Locale.ROOT);
        if (!match.isEmpty()) {
            return FAMILIES.stream().flatMap(family -> family.layers().stream().map(kind ->
                            new Item((family.grouped() ? family.name() + " / " : "") + label(kind), kind, null)))
                    .filter(item -> item.label().toLowerCase(Locale.ROOT).contains(match)
                            || item.preset().kind().toLowerCase(Locale.ROOT).contains(match))
                    .toList();
        }
        if (scope != null) return scope.layers().stream().map(kind -> new Item(label(kind), kind, null)).toList();
        return FAMILIES.stream().map(family -> family.grouped() ? new Item(family.name() + " ›", null, family)
                : new Item(label(family.layers().getFirst()), family.layers().getFirst(), null)).toList();
    }

    static List<LayerPreset> entries() {
        return FAMILIES.stream().flatMap(family -> family.layers().stream()).toList();
    }

    private static String label(LayerPreset preset) {
        return switch (preset) {
            case GELU -> "GELU";
            case GELU_TANH -> "GELU (Tanh approximation)";
            case SILU -> "SiLU";
            default -> Character.toUpperCase(preset.kind().charAt(0)) + preset.kind().substring(1);
        };
    }
}
