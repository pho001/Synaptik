package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.ModelBuilder;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;

/** Builder palette. Families with a single member appear as a direct action. */
final class BuilderLayerCatalog {
    private record Family(String name, List<String> layers) {
        Family(String name, String... layers) { this(name, List.of(layers)); }
        boolean grouped() { return layers.size() > 1; }
    }

    private record Item(String label, String kind, Family family) {}

    record Activation(String kind, Consumer<ModelBuilder> append, Map<String, String> legacyOptions) {
        Activation(String kind, Consumer<ModelBuilder> append) { this(kind, append, Map.of()); }
        String label() { return BuilderLayerCatalog.label(kind); }
    }

    private static final double LEAKY_SLOPE = .01;
    private static final int ELU_ALPHA = 1;
    private static final int CLASS_AXIS = -1;
    private static final List<Activation> ACTIVATIONS = List.of(
            new Activation("ReLU", ModelBuilder::relu), new Activation("Tanh", ModelBuilder::tanh),
            new Activation("Sigmoid", ModelBuilder::sigmoid), new Activation("Gelu", ModelBuilder::gelu),
            new Activation("GeluTanhApproximation", ModelBuilder::geluTanhApproximation),
            new Activation("Silu", ModelBuilder::silu),
            new Activation("LeakyReLU", b -> b.leakyRelu(LEAKY_SLOPE), Map.of("negativeSlope", Double.toString(LEAKY_SLOPE))),
            new Activation("ELU", b -> b.elu(ELU_ALPHA), Map.of("alpha", Integer.toString(ELU_ALPHA))),
            new Activation("Softplus", ModelBuilder::softplus),
            new Activation("Softmax", b -> b.softmax(CLASS_AXIS), Map.of("axis", Integer.toString(CLASS_AXIS))),
            new Activation("LogSoftmax", b -> b.logSoftmax(CLASS_AXIS), Map.of("axis", Integer.toString(CLASS_AXIS))));

    private static final List<Family> FAMILIES = List.of(
            new Family("Linear", "Linear"),
            new Family("Activation", ACTIVATIONS.stream().map(Activation::kind).toList()),
            new Family("Convolution", "Conv1d", "Conv2d", "Conv3d"),
            new Family("Pooling", "MaxPool1d", "MaxPool2d", "MaxPool3d", "AveragePool1d", "AveragePool2d", "AveragePool3d",
                    "GlobalMaxPool1d", "GlobalMaxPool2d", "GlobalMaxPool3d",
                    "GlobalAveragePool1d", "GlobalAveragePool2d", "GlobalAveragePool3d"),
            new Family("Recurrent", "RNN", "GRU", "LSTM", "RNNScan", "GRUScan", "LSTMScan",
                    "RNNCell", "GRUCell", "LSTMCell", "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM", "LastTimeStep"),
            new Family("Normalization", "BatchNorm", "LayerNorm", "RMSNorm"),
            new Family("Attention", "SelfAttention", "CrossAttention"),
            new Family("Transformer", "TransformerEncoder", "TransformerDecoder"),
            new Family("Position", "LearnedPositions", "RotaryPositions"),
            new Family("Shape", "Flatten", "Reshape", "Permute", "Squeeze", "ExpandDims", "Expand", "Tile", "SliceAxis", "Pad", "Cast"),
            new Family("Arithmetic", "Add", "Subtract", "Multiply", "Divide"),
            new Family("Merge", "Concat", "Stack"),
            new Family("Reduction", "Sum", "Mean", "Min", "Max", "Prod", "LogSumExp", "Variance",
                    "StandardDeviation", "L1Norm", "L2Norm"),
            new Family("Selection", "Select", "gather", "gatherElements", "gatherNd", "OneHot", "ArgMax", "ArgMin", "topK"),
            new Family("Constant", "ZerosLike", "OnesLike", "Full", "Iota"),
            new Family("Embedding", "Embedding"),
            new Family("FeedForward", "FeedForward"),
            new Family("Dropout", "Dropout"),
            new Family("Identity", "Identity"));

    private BuilderLayerCatalog() {}

    static Activation chooseActivation(TuiConsole console, String publication) throws IOException {
        return TuiScreens.choose(console, "Insert activation before " + publication, ACTIVATIONS, Activation::label);
    }

    static Activation activation(String kind) {
        for (var activation : ACTIVATIONS)
            if (activation.kind().equals(kind)) return activation;
        return null;
    }

    static void addLegacyActivationOptions(String kind, Map<String, String> options) {
        var activation = activation(kind);
        if (activation != null) options.putAll(activation.legacyOptions());
    }

    static String choose(TuiConsole console) throws IOException {
        Family family = null;
        for (;;) {
            Family scope = family;
            String title = scope == null ? "Add a layer" : "Add a layer / " + scope.name();
            var item = TuiScreens.choose(console, title, Item::label, query -> items(scope, query));
            if (item == null) {
                if (scope == null) return null;
                family = null;
            } else if (item.kind() != null) return item.kind();
            else family = item.family();
        }
    }

    private static List<Item> items(Family scope, String query) {
        String match = query.strip().toLowerCase(Locale.ROOT);
        if (!match.isEmpty()) {
            return FAMILIES.stream().flatMap(family -> family.layers().stream().map(kind ->
                            new Item((family.grouped() ? family.name() + " / " : "") + label(kind), kind, null)))
                    .filter(item -> item.label().toLowerCase(Locale.ROOT).contains(match)
                            || item.kind().toLowerCase(Locale.ROOT).contains(match))
                    .toList();
        }
        if (scope != null) return scope.layers().stream().map(kind -> new Item(label(kind), kind, null)).toList();
        return FAMILIES.stream().map(family -> family.grouped() ? new Item(family.name() + " ›", null, family)
                : new Item(label(family.layers().getFirst()), family.layers().getFirst(), null)).toList();
    }

    static List<String> kinds() {
        return FAMILIES.stream().flatMap(family -> family.layers().stream()).toList();
    }

    private static String label(String kind) {
        return switch (kind) {
            case "Gelu" -> "GELU";
            case "GeluTanhApproximation" -> "GELU (Tanh approximation)";
            case "Silu" -> "SiLU";
            default -> Character.toUpperCase(kind.charAt(0)) + kind.substring(1);
        };
    }
}
