package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * Frozen read-only inference-mode total/count publications without callbacks or runtime state.
 * Each metric publishes a floating scalar total followed by an INT64 scalar count, in name order.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenEvaluationProgram"}
 * @param graph read-only stateful graph without gradients or state updates
 * @param metrics ordered nonempty unique nonblank metric names; copied on construction
 */
public record EvaluationProgram(StatefulGraph graph, List<String> metrics) {
    /**
     * Validates read-only semantics and floating-total/INT64-count scalar publications.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenEvaluationProgram"}
     * @param graph already captured evaluation graph without gradient/state-update publications
     * @param metrics nonempty copied ordered unique nonblank names, one per total/count pair
     * @throws IllegalArgumentException if the graph is not read-only or metric ABI/names disagree
     */
    public EvaluationProgram {
        Objects.requireNonNull(graph, "graph");
        metrics = metricNames(metrics);
        if (metrics.isEmpty()) throw new IllegalArgumentException("evaluation requires metrics");
        if (!graph.graph().gradients().isEmpty()
                || graph.bindings().stream().anyMatch(binding -> binding.updateIndex().isPresent())
                || graph.graph().forwardOutputs().size() != graph.forwardOutputCount()) {
            throw new IllegalArgumentException("evaluation must be read-only without gradient publications");
        }
        requirePairs(graph, metrics, 0);
    }

    static List<String> metricNames(List<String> names) {
        names = List.copyOf(names);
        var seen = new HashSet<String>();
        for (String name : names) {
            if (name.isBlank() || !seen.add(name)) {
                throw new IllegalArgumentException("metric names must be unique and nonblank");
            }
        }
        return names;
    }

    static void requirePairs(StatefulGraph graph, List<String> names, int offset) {
        requirePairs(graph, names, offset, 0);
    }

    static void requirePairs(StatefulGraph graph, List<String> names, int offset, int trailing) {
        if (graph.forwardOutputCount() != offset + 2L * names.size() + trailing) {
            throw new IllegalArgumentException("metric publication count differs from names");
        }
        var captured = graph.graph();
        for (int i = 0; i < names.size(); i++) {
            var total = captured.graph().value(captured.forwardOutputs().get(offset + 2 * i)).descriptor();
            var count = captured.graph().value(captured.forwardOutputs().get(offset + 2 * i + 1)).descriptor();
            if (total.shape().rank() != 0 || !total.dataType().isFloating()
                    || count.shape().rank() != 0 || count.dataType() != DataType.INT64) {
                throw new IllegalArgumentException("metrics require floating scalar totals and INT64 scalar counts");
            }
        }
    }
}
