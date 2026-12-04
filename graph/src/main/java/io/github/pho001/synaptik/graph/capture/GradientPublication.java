package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;

import java.util.Objects;
import java.util.Optional;

/**
 * Stable request/target slot mapped to a graph-local gradient value. A primal ID is
 * recorded only if naturally captured: identifying a disconnected target does not
 * create a computational dependency. Different logical slots may share a physical output.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param requestIndex zero-based derivative request position
 * @param targetIndex zero-based target position within that request
 * @param targetDescriptor floating target dtype and shape, also required of the gradient
 * @param primal optional graph-local target value already present in the captured DAG
 * @param value graph-local derivative publication value
 */
public record GradientPublication(int requestIndex, int targetIndex, TensorDescriptor targetDescriptor,
                                  Optional<ValueId> primal, ValueId value) {
    /**
     * Creates publication metadata; the containing CapturedGraph checks referenced values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param requestIndex nonnegative derivative-request slot
     * @param targetIndex nonnegative target slot
     * @param targetDescriptor floating target descriptor
     * @param primal optional naturally captured primal ID
     * @param value derivative value ID
     * @throws IllegalArgumentException if indices are negative or target dtype is not floating
     * @throws NullPointerException if required metadata is null
     */
    public GradientPublication {
        if (requestIndex < 0 || targetIndex < 0) {
            throw new IllegalArgumentException("gradient publication indices must be nonnegative");
        }
        Objects.requireNonNull(targetDescriptor, "targetDescriptor");
        DataTypeRules.requireFloating(targetDescriptor.dataType(), "gradient target");
        Objects.requireNonNull(primal, "primal");
        Objects.requireNonNull(value, "value");
    }
}
