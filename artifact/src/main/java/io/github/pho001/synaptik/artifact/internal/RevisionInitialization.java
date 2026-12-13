package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.initialization.WeightInitializer;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;

/** Portable initializer settings for editable definitions. Numerical recipes come from NN. */
final class RevisionInitialization {
    private static final String WEIGHTS = "initialization.weights";
    private static final String BIASES = "initialization.biases";
    private static final String SEED = "initialization.seed";
    private static final List<String> KEYS = List.of(WEIGHTS, BIASES, SEED);

    private RevisionInitialization() {}

    static InitializationOptions options(ModelStructure node, InitializationOptions inherited) {
        var attributes = node.attributes();
        String weights = attributes.get(WEIGHTS);
        String biases = attributes.get(BIASES);
        long seed = RevisionLayers.number(attributes, SEED, inherited.seed());
        return new InitializationOptions(seed, weights == null ? inherited.weights() : weight(weights),
                biases == null ? inherited.biases() : value(biases));
    }

    static ModelBuilder configure(ModelBuilder builder, InitializationOptions options) {
        return builder.seed(options.seed()).weights(options.weights()).biases(options.biases());
    }

    static void named(ModelBuilder builder, String name, ModelStructure node) {
        String weights = node.attributes().get(WEIGHTS);
        String biases = node.attributes().get(BIASES);
        if (weights != null) builder.weights(name, weight(weights));
        if (biases != null && RevisionLayers.flag(node.attributes(), "bias", true)) builder.biases(name, value(biases));
    }

    private static WeightInitializer weight(String text) {
        return switch (text) {
            case "glorot-uniform" -> Initializers.glorotUniform();
            case "glorot-normal" -> Initializers.glorotNormal();
            case "kaiming-uniform" -> Initializers.kaimingReluUniform();
            case "kaiming-normal" -> Initializers.kaimingReluNormal();
            default -> {
                var recipe = value(text);
                yield (in, out) -> recipe;
            }
        };
    }

    private static Initializer value(String text) {
        String[] fields = text.split(" ", -1);
        return switch (fields[0]) {
            case "zeros" -> { require(fields, 1); yield Initializers.zeros(); }
            case "ones" -> { require(fields, 1); yield Initializers.ones(); }
            case "constant" -> {
                require(fields, 2);
                yield Initializers.constant(Double.parseDouble(fields[1]));
            }
            case "normal" -> {
                require(fields, 3);
                yield Initializers.normal(Double.parseDouble(fields[1]), Double.parseDouble(fields[2]));
            }
            case "uniform" -> {
                require(fields, 3);
                yield Initializers.uniform(Double.parseDouble(fields[1]), Double.parseDouble(fields[2]));
            }
            default -> throw new IllegalArgumentException("Unknown initializer " + fields[0]);
        };
    }

    private static void require(String[] fields, int count) {
        if (fields.length != count) throw new IllegalArgumentException("Invalid parameters for initializer " + fields[0]);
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
