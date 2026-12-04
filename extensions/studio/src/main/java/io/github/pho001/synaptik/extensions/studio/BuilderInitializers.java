package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/** Controls for the portable initialization settings of an NN definition. */
final class BuilderInitializers {
    private static final String PREFIX = "initialization.";
    private static final Set<String> EDITABLE_CHILDREN = Set.of("Wired", "Sequential", "Repeat", "Conditional", "While", "Scan");

    private enum Recipe {
        DEFAULT("", ""),
        GLOROT_UNIFORM("glorot-uniform", "Glorot uniform"),
        GLOROT_NORMAL("glorot-normal", "Glorot normal"),
        KAIMING_UNIFORM("kaiming-uniform", "Kaiming uniform (ReLU)"),
        KAIMING_NORMAL("kaiming-normal", "Kaiming normal (ReLU)"),
        NORMAL("normal", "Normal"),
        UNIFORM("uniform", "Uniform"),
        ZEROS("zeros", "Zeros"),
        ONES("ones", "Ones"),
        CONSTANT("constant", "Constant");

        final String id;
        final String label;

        Recipe(String id, String label) {
            this.id = id;
            this.label = label;
        }

        boolean fanAware() {
            return switch (this) {
                case GLOROT_UNIFORM, GLOROT_NORMAL, KAIMING_UNIFORM, KAIMING_NORMAL -> true;
                default -> false;
            };
        }
    }

    private BuilderInitializers() {}

    static boolean attribute(String name) { return name.startsWith(PREFIX); }

    static List<InspectorContent.Item> actions(ModelStructure node, ModelStructure scope, boolean model) {
        var actions = new ArrayList<InspectorContent.Item>();
        if (model || EDITABLE_CHILDREN.contains(scope.layer().kind()) && node != scope) {
            var state = node.layer().stateNames();
            if (model || state.stream().anyMatch(name -> name.endsWith("/weight") || name.endsWith("Weight"))) {
                actions.add(option(node, "weights", "Weight initializer", model ? "Default (Glorot uniform)" : "Inherit"));
            }
            if (model || state.stream().anyMatch(name -> name.endsWith("/bias"))) {
                actions.add(option(node, "biases", "Bias initializer", model ? "Default (Zeros)" : "Inherit"));
            }
        }
        if (model) actions.add(new InspectorContent.Action("initialization/seed",
                "Initialization seed · " + node.attributes().getOrDefault(PREFIX + "seed", "0")));
        return actions;
    }

    private static InspectorContent.Action option(ModelStructure node, String key, String title, String fallback) {
        String value = node.attributes().get(PREFIX + key);
        return new InspectorContent.Action("initialization/" + key, title + " · " + (value == null ? fallback : display(value)));
    }

    private static String display(String value) {
        String id = value.split(" ", 2)[0];
        return Arrays.stream(Recipe.values()).filter(recipe -> recipe.id.equals(id)).findFirst()
                .map(recipe -> recipe.label + value.substring(id.length())).orElse(value);
    }

    static ModelStructure edit(TuiConsole console, ModelStructure node, String field, boolean model) throws IOException {
        String key = PREFIX + field;
        String current = node.attributes().get(key);
        if (field.equals("seed")) {
            Long seed = TuiScreens.prompt(console, "Initialization seed", current == null ? "0" : current,
                    text -> Long.parseLong(text.strip()));
            return seed == null ? node : ModelBuilderDraft.attribute(node, key, Long.toString(seed));
        }

        boolean weights = field.equals("weights");
        var choices = Arrays.stream(Recipe.values()).filter(recipe -> weights || !recipe.fanAware()).toList();
        var recipe = TuiScreens.choose(console, weights ? "Weight initializer" : "Bias initializer", choices,
                choice -> choice == Recipe.DEFAULT ? model ? "Use framework default" : "Inherit" : choice.label);
        if (recipe == null) return node;
        if (recipe == Recipe.DEFAULT) return ModelBuilderDraft.attribute(node, key, null);
        String[] saved = current != null && current.startsWith(recipe.id + " ") ? current.split(" ", -1) : new String[0];
        return switch (recipe) {
            case CONSTANT -> {
                Double value = number(console, "Constant value", saved, 1, "0", Double.NEGATIVE_INFINITY);
                yield value == null ? node : ModelBuilderDraft.attribute(node, key, recipe.id + " " + value);
            }
            case NORMAL, UNIFORM -> {
                boolean normal = recipe == Recipe.NORMAL;
                Double first = number(console, normal ? "Mean" : "Lower bound", saved, 1, normal ? "0" : "-0.05",
                        Double.NEGATIVE_INFINITY);
                if (first == null) yield node;
                Double second = number(console, normal ? "Standard deviation" : "Upper bound", saved, 2, normal ? "0.02" : "0.05",
                        normal ? 0 : first);
                yield second == null ? node : ModelBuilderDraft.attribute(node, key, recipe.id + " " + first + " " + second);
            }
            default -> ModelBuilderDraft.attribute(node, key, recipe.id);
        };
    }

    private static Double number(TuiConsole console, String title, String[] saved, int index, String fallback,
                                 double lower) throws IOException {
        return TuiScreens.prompt(console, title, index < saved.length ? saved[index] : fallback, text -> {
            double value = Double.parseDouble(text.strip());
            if (!Double.isFinite(value)) throw new IllegalArgumentException("Enter a finite number.");
            if (value < lower) throw new IllegalArgumentException("Enter a value of at least " + lower + ".");
            return value;
        });
    }
}
