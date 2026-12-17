package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.AxisReduction;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;

/** Edits reductions by applying the same Tensor operation and policy as their fluent declaration. */
final class AuthoredReduction {
    private AuthoredReduction() {}

    static Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, int[] axes, boolean keepDimensions) {
        var declaration = use.declaration();
        var options = declaration.attributes();
        var kind = AxisReduction.forKind(declaration.layer().kind());
        if (kind == null || !options.containsKey("reductionPrecision"))
            throw new IllegalArgumentException("Expected an authored axis reduction");
        var prior = kind.read(options);
        var next = kind.bind(axes, keepDimensions);
        if (prior.axes().equals(next.axes()) && prior.keepDimensions() == next.keepDimensions()) return source;
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var ports = new AuthoredPorts(local);
        var input = inlet(declaration, ports);
        var boundary = use.node();
        var result = recipeResult(boundary);
        var precision = PrecisionPolicy.valueOf(options.get("reductionPrecision"));
        var oldRecipe = template(prior, precision, local, input);
        var newRecipe = template(next, precision, local, input);
        var matched = AuthoredActivation.match(oldRecipe, local, ports, input, result);
        var attributes = new LinkedHashMap<>(options);
        attributes.putAll(next.attributes());
        var revised = new ModelStructure(declaration.layer(), declaration.children(), attributes, declaration.useId(),
                declaration.stateUses(), declaration.anchor());
        var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), ignored -> revised);
        if (oldRecipe.equals(newRecipe)) return AuthoredModelEdit.withStructure(source, tree);
        // The result alias is the only observed edge out of the recipe, even when it reduces zero axes.
        UnaryFragmentPrivacy.require(source, local, use.region(), matched, input, boundary.outputs().getFirst(), ports, boundary);
        if (direct(oldRecipe) && direct(newRecipe)) {
            var producer = ports.producer(result);
            return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(declaration, producer),
                    newRecipe.nodes().getFirst().operation(), producer.inputs());
        }
        // Keep the result alias through inference so changes reach callers and enclosing regions before compaction.
        var edited = AuthoredModelEdit.replace(source, tree, use, (graph, oldBoundary) -> {
            var appended = UnaryFragmentEdit.append(graph, input, newRecipe);
            return GraphEdit.replace(appended.graph(), oldBoundary.id(), oldBoundary.operation(), List.of(appended.result()));
        });
        var removed = new BitSet();
        for (var value : matched) if (!value.equals(input)) removed.set(value.value());
        return UnaryFragmentEdit.prune(edited, use.region(), removed);
    }

    static void requireCompatibleRetype(ModelStructure use, Graph local, AuthoredPorts ports) {
        var attributes = use.attributes();
        var policy = attributes.get("reductionPrecision");
        if (policy == null) return;
        var kind = AxisReduction.forKind(use.layer().kind());
        if (kind == null) return;
        try {
            var input = inlet(use, ports);
            var expected = template(kind.read(attributes), PrecisionPolicy.valueOf(policy), local, input);
            var result = recipeResult(ports.producer(use.anchor().orElseThrow().result()));
            AuthoredActivation.match(expected, local, ports, input, result);
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared reduction axes or precision", error);
        }
    }

    private static Graph template(AxisReduction.Bound recipe, PrecisionPolicy policy, Graph graph, ValueId input) {
        return AuthoredActivation.template(recipe.operation(), policy, graph.value(input).descriptor());
    }

    private static boolean direct(Graph graph) {
        return graph.nodes().size() == 1 && graph.nodes().getFirst().inputs().equals(graph.inputs());
    }

    private static ValueId inlet(ModelStructure use, AuthoredPorts ports) {
        if (ports.inputs(use).size() != 1) throw new IllegalArgumentException("Missing reduction data boundary");
        return use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow().anchor().orElseThrow().result();
    }

    private static ValueId recipeResult(GraphNode boundary) {
        if (boundary == null || !(boundary.operation() instanceof GraphOperation.Alias))
            throw new IllegalArgumentException("Missing reduction result boundary");
        return boundary.inputs().getFirst();
    }
}
