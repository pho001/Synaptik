package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.BitSet;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;

/** A known Tensor recipe between an exact inlet and a stable, shape-changing result alias. */
record AuthoredUnaryBoundary(Graph graph, AuthoredPorts ports, ValueId input, GraphNode boundary) {
    static AuthoredUnaryBoundary at(Graph graph, AuthoredPorts ports, ModelStructure use) {
        var anchor = use.anchor().orElseThrow();
        var boundary = ports.producer(anchor.result());
        if (boundary == null || !(boundary.operation() instanceof GraphOperation.Alias))
            throw new IllegalArgumentException("Missing native result boundary");
        if (ports.inputs(use).size() != 1) throw new IllegalArgumentException("Missing native data boundary");
        var input = use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow().anchor().orElseThrow().result();
        return new AuthoredUnaryBoundary(graph, ports, input, boundary);
    }

    ValueId result() { return boundary.inputs().getFirst(); }

    Graph template(UnaryOperator<Tensor> operation, PrecisionPolicy precision) {
        return AuthoredActivation.template(operation, precision, graph.value(input).descriptor());
    }

    ValueId[] match(Graph recipe) {
        return AuthoredActivation.match(recipe, graph, ports, input, result());
    }

    Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, Map<String, String> attributes,
                        Graph oldRecipe, Graph newRecipe) {
        var original = use.declaration();
        var revised = new ModelStructure(original.layer(), original.children(), attributes, original.useId(),
                original.stateUses(), original.anchor());
        return revise(source, use, revised, oldRecipe, newRecipe);
    }

    Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, ModelStructure revised,
                        Graph oldRecipe, Graph newRecipe) {
        var matched = match(oldRecipe);
        var original = use.declaration();
        var tree = AuthoredModelEdit.editUse(source.structure(), original.useId().orElseThrow(), ignored -> revised);
        if (oldRecipe.equals(newRecipe)) return AuthoredModelEdit.withStructure(source, tree);
        UnaryFragmentPrivacy.require(source, graph, use.region(), matched, input, boundary.outputs().getFirst(), ports, boundary);
        if (direct(oldRecipe) && direct(newRecipe)) {
            var producer = ports.producer(result());
            return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(original, producer),
                    newRecipe.nodes().getFirst().operation(), producer.inputs());
        }
        // Propagate descriptor changes before removing only the old definitions no longer needed.
        var removed = new BitSet();
        for (var value : matched) if (!value.equals(input)) removed.set(value.value());
        return AuthoredModelEdit.replace(source, tree, use, (local, oldBoundary, rewrite) -> {
            var appended = UnaryFragmentEdit.append(local, input, newRecipe);
            return rewrite.replace(appended.graph(), oldBoundary.id(), oldBoundary.operation(), List.of(appended.result()));
        }, removed);
    }

    private static boolean direct(Graph graph) {
        return graph.nodes().size() == 1 && graph.nodes().getFirst().inputs().equals(graph.inputs());
    }
}
