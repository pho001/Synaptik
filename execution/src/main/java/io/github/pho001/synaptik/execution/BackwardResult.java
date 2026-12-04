package io.github.pho001.synaptik.execution;

import java.util.List;
import java.util.Objects;

/**
 * Detached scalar objective and gradients in the caller's requested target order.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
 * @param objective detached pre-update scalar objective value
 * @param gradients gradient publications in the same order as the requested differentiation targets
 * @see io.github.pho001.synaptik.execution.Execution
 */
public record BackwardResult(HostValue objective, List<HostValue> gradients) {
    /**
     * Validates and snapshots the immutable BackwardResult components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param objective detached pre-update scalar objective value
     * @param gradients gradient publications in the same order as the requested differentiation targets
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public BackwardResult {
        Objects.requireNonNull(objective, "objective");
        if (objective.descriptor().shape().rank() != 0 || !objective.descriptor().dataType().isFloating()) {
            throw new IllegalArgumentException("Backward objective must be a floating scalar");
        }
        gradients = List.copyOf(gradients);
    }
}
