package io.github.pho001.synaptik.training.internal;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.HashSet;
import java.util.List;

/** Ordered total/count publications shared by frozen training and evaluation. */
public final class MetricAbi {
    private MetricAbi() {}

    /** Snapshots the ordered names and rejects duplicates and blanks. */
    public static List<String> names(List<String> names) {
        names = List.copyOf(names);
        if (names.isEmpty()) return names;
        var seen = new HashSet<String>();
        for (String name : names) {
            if (name.isBlank() || !seen.add(name)) {
                throw new IllegalArgumentException("metric names must be unique and nonblank");
            }
        }
        return names;
    }

    /** Checks the metric publication count and the ordered scalar total/count descriptors. */
    public static void requirePairs(StatefulGraph graph, List<String> names, int offset, int trailing) {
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
