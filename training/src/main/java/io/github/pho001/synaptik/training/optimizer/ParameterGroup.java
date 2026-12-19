package io.github.pho001.synaptik.training.optimizer;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * Ordered, immutable assignment of selected parameter paths to a frozen optimizer.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 * @param paths ordered exact paths selected by the operation, not glob patterns
 * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record ParameterGroup(List<String> paths, Optimizer optimizer) {
    /**
     * Validates and snapshots the immutable ParameterGroup components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param paths ordered exact paths selected by the operation, not glob patterns
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public ParameterGroup {
        paths = List.copyOf(paths);
        Objects.requireNonNull(optimizer, "optimizer");
        if (paths.isEmpty()) throw new IllegalArgumentException("parameter group paths must not be empty");
        var distinct = new HashSet<String>();
        for (String path : paths) {
            if (path.isBlank()) throw new IllegalArgumentException("parameter group path must not be blank");
            if (!distinct.add(path)) throw new IllegalArgumentException("duplicate parameter group path: " + path);
        }
    }
}
