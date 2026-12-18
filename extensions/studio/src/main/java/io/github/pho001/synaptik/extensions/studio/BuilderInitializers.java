package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe.Kind;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.UUID;

/** Controls for the portable cold initialization settings of an NN definition. */
final class BuilderInitializers {
    private static final String PREFIX = "initialization.";
    private static final Set<String> EDITABLE_CHILDREN = Set.of("Wired", "Sequential", "Repeat", "Conditional", "While", "Scan");
    private record Choice(Kind kind, String title) {}

    private BuilderInitializers() {}

    static boolean attribute(String name) { return name.startsWith(PREFIX); }

    static List<InspectorContent.Item> nativeActions(ModelRevision revision, UUID use, boolean model) {
        var actions = new ArrayList<InspectorContent.Item>();
        if (model) {
            var settings = revision.initializationSettings();
            for (var role : InitializationRole.values())
                actions.add(option(role, settings.recipe(role), "As declared"));
            actions.add(new InspectorContent.Action("initialization/seed", "Initialization seed · "
                    + (settings.seed().isPresent() ? Long.toString(settings.seed().getAsLong()) : "As declared")));
        } else if (use != null) {
            var available = revision.initializationRoles(use);
            for (var role : InitializationRole.values()) if (available.contains(role))
                actions.add(option(role, revision.initializationOverride(use, role), "Inherit"));
        }
        if (!actions.isEmpty()) actions.add(new InspectorContent.Note("Only fresh state is initialized. Saved values stay unchanged."));
        return actions;
    }

    static ModelRevision editNative(TuiConsole console, ModelRevision revision, UUID use, String field, boolean model) throws IOException {
        var settings = revision.initializationSettings();
        if (field.equals("seed")) {
            String initial = settings.seed().isPresent() ? Long.toString(settings.seed().getAsLong()) : "";
            var seed = TuiScreens.prompt(console, "Initialization seed (empty keeps declared seeds)", initial,
                    value -> value.isBlank() ? OptionalLong.empty() : OptionalLong.of(Long.parseLong(value.strip())));
            return seed == null ? revision : revision.withInitializationSettings(new InitializationSettings(seed, settings.weights(), settings.biases()));
        }
        var role = role(field);
        var prior = model ? settings.recipe(role) : revision.initializationOverride(use, role);
        var recipe = choose(console, role, model ? "Use authored default" : "Inherit", prior);
        if (recipe == null || recipe.equals(prior)) return revision;
        if (!model) return revision.withInitializationOverride(use, role, recipe);
        return revision.withInitializationSettings(switch (role) {
            case WEIGHT -> new InitializationSettings(settings.seed(), recipe, settings.biases());
            case BIAS -> new InitializationSettings(settings.seed(), settings.weights(), recipe);
        });
    }

    static List<InspectorContent.Item> actions(ModelStructure node, ModelStructure scope, boolean model) {
        var actions = new ArrayList<InspectorContent.Item>();
        if (model || EDITABLE_CHILDREN.contains(scope.layer().kind()) && node != scope) {
            var state = node.layer().stateNames();
            if (model || state.stream().anyMatch(name -> name.endsWith("/weight") || name.endsWith("Weight")))
                actions.add(option(InitializationRole.WEIGHT, legacyRecipe(node, InitializationRole.WEIGHT), model ? "Default (Glorot uniform)" : "Inherit"));
            if (model || state.stream().anyMatch(name -> name.endsWith("/bias")))
                actions.add(option(InitializationRole.BIAS, legacyRecipe(node, InitializationRole.BIAS), model ? "Default (Zeros)" : "Inherit"));
        }
        if (model) actions.add(new InspectorContent.Action("initialization/seed",
                "Initialization seed · " + node.attributes().getOrDefault(PREFIX + "seed", "0")));
        return actions;
    }

    static ModelStructure edit(TuiConsole console, ModelStructure node, String field, boolean model) throws IOException {
        if (field.equals("seed")) {
            String key = PREFIX + field;
            Long seed = TuiScreens.prompt(console, "Initialization seed", node.attributes().getOrDefault(key, "0"),
                    text -> Long.parseLong(text.strip()));
            return seed == null ? node : ModelBuilderDraft.attribute(node, key, Long.toString(seed));
        }
        var role = role(field);
        var recipe = choose(console, role, model ? "Use framework default" : "Inherit", legacyRecipe(node, role));
        return recipe == null ? node : ModelBuilderDraft.attribute(node, PREFIX + field, recipe.map(InitializationRecipe::encoded).orElse(null));
    }

    private static Optional<InitializationRecipe> legacyRecipe(ModelStructure node, InitializationRole role) {
        return Optional.ofNullable(node.attributes().get(PREFIX + field(role))).map(InitializationRecipe::parse);
    }

    private static InitializationRole role(String field) {
        return switch (field) {
            case "weights" -> InitializationRole.WEIGHT;
            case "biases" -> InitializationRole.BIAS;
            default -> throw new IllegalArgumentException("Unknown initializer field: " + field);
        };
    }

    private static String field(InitializationRole role) { return role == InitializationRole.WEIGHT ? "weights" : "biases"; }
    private static String title(InitializationRole role) { return role == InitializationRole.WEIGHT ? "Weight initializer" : "Bias initializer"; }

    private static InspectorContent.Action option(InitializationRole role, Optional<InitializationRecipe> recipe, String fallback) {
        return new InspectorContent.Action("initialization/" + field(role), title(role) + " · " + recipe.map(value -> {
            var kind = value.kind();
            return label(kind) + value.encoded().substring(kind.id().length());
        }).orElse(fallback));
    }

    private static String label(Kind kind) {
        return switch (kind) {
            case GLOROT_UNIFORM -> "Glorot uniform";
            case GLOROT_NORMAL -> "Glorot normal";
            case KAIMING_UNIFORM -> "Kaiming uniform (ReLU)";
            case KAIMING_NORMAL -> "Kaiming normal (ReLU)";
            case NORMAL -> "Normal";
            case UNIFORM -> "Uniform";
            case ZEROS -> "Zeros";
            case ONES -> "Ones";
            case CONSTANT -> "Constant";
        };
    }

    // The chooser returns null on cancel, and an empty optional to remove an override.
    private static Optional<InitializationRecipe> choose(TuiConsole console, InitializationRole role, String unsetLabel,
                                                         Optional<InitializationRecipe> prior) throws IOException {
        var choices = new ArrayList<Choice>();
        choices.add(new Choice(null, unsetLabel));
        for (var kind : Kind.values()) if (role == InitializationRole.WEIGHT || !kind.fanAware())
            choices.add(new Choice(kind, label(kind)));
        var choice = TuiScreens.choose(console, title(role), choices, Choice::title);
        if (choice == null) return null;
        var kind = choice.kind();
        if (kind == null) return Optional.empty();
        var current = prior.filter(value -> value.kind() == kind).orElse(null);
        if (kind == Kind.CONSTANT) {
            Double value = number(console, "Constant value", current == null ? "0" : Double.toString(current.first()),
                    Double.NEGATIVE_INFINITY);
            return value == null ? null : Optional.of(InitializationRecipe.constant(value));
        }
        if (kind != Kind.NORMAL && kind != Kind.UNIFORM) return Optional.of(InitializationRecipe.of(kind));
        boolean normal = kind == Kind.NORMAL;
        Double first = number(console, normal ? "Mean" : "Lower bound",
                current == null ? (normal ? "0" : "-0.05") : Double.toString(current.first()), Double.NEGATIVE_INFINITY);
        if (first == null) return null;
        Double second = number(console, normal ? "Standard deviation" : "Upper bound",
                current == null ? (normal ? "0.02" : "0.05") : Double.toString(current.second()), normal ? 0 : first);
        if (second == null) return null;
        return Optional.of(normal ? InitializationRecipe.normal(first, second) : InitializationRecipe.uniform(first, second));
    }

    private static Double number(TuiConsole console, String title, String saved, double lower) throws IOException {
        return TuiScreens.prompt(console, title, saved, text -> {
            double value = Double.parseDouble(text.strip());
            if (!Double.isFinite(value)) throw new IllegalArgumentException("Enter a finite number.");
            if (value < lower) throw new IllegalArgumentException("Enter a value of at least " + lower + ".");
            return value;
        });
    }
}
