package io.github.pho001.synaptik.graph.ir;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * A closed, independently indexed graph with ordered semantic result and saved-value roles.
 * Roles may alias: for results {@code [v0, v0]} and residuals {@code [v0, v1]},
 * the physical graph output boundary is exactly {@code [v0, v1]}. Region IDs
 * never refer directly to enclosing values; operation operands bind region formals by position.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param graph closed region graph with its own node/value index spaces
 * @param results nonempty ordered semantic results, including aliases
 * @param residuals ordered saved values used by derivative recipes, including aliases
 */
public record GraphRegion(Graph graph, List<ValueId> results, List<ValueId> residuals) {
    /**
     * Copies role lists and checks their ordered distinct union against graph outputs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param graph independently scoped non-null graph
     * @param results nonempty semantic result roles
     * @param residuals saved-value roles after semantic results
     * @throws IllegalArgumentException if roles are absent, results empty or the boundary differs
     * @throws NullPointerException if a required argument or role is null
     */
    public GraphRegion {
        Objects.requireNonNull(graph, "graph");
        results = List.copyOf(results);
        residuals = List.copyOf(residuals);
        if (results.isEmpty()) throw new IllegalArgumentException("region requires semantic results");
        var boundary = new ArrayList<ValueId>();
        Set<ValueId> seen = new HashSet<>();
        appendBoundary(graph, results, seen, boundary);
        appendBoundary(graph, residuals, seen, boundary);
        if (!graph.outputs().equals(boundary))
            throw new IllegalArgumentException("region outputs must be the ordered distinct result/residual union");
    }

    private static void appendBoundary(Graph graph, List<ValueId> roles, Set<ValueId> seen,
                                       List<ValueId> boundary) {
        for (ValueId id : roles) {
            if (id.value() >= graph.values().size())
                throw new IllegalArgumentException("region role refers to an absent value");
            if (seen.add(id)) boundary.add(id);
        }
    }
}
