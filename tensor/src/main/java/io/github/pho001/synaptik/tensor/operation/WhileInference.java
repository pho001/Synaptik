package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.util.List;
import java.util.Objects;

/** Pure descriptor validation for invariant dynamic-loop signatures.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="whileInference"}
 *
 */
public final class WhileInference {
    private WhileInference() {}

    /**
     * Validates ordered input descriptors and infers canonical output slots. Requires condition and body formals to match all actual operands, one scalar BOOL condition, and body outputs exactly matching the leading carry descriptors. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="whileInference"}
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(StructuredOperation.While operation,
                                               List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        inputs = List.copyOf(inputs);
        if (inputs.size() < operation.carryCount()) {
            throw new IllegalArgumentException("while initial carry count exceeds input count");
        }
        if (!operation.condition().inputDescriptors().equals(inputs)
                || !operation.body().inputDescriptors().equals(inputs)) {
            throw new IllegalArgumentException("while condition and body formals must exactly match actual descriptors");
        }
        List<TensorDescriptor> predicates = operation.condition().outputDescriptors();
        if (predicates.size() != 1 || predicates.getFirst().dataType() != DataType.BOOL
                || predicates.getFirst().shape().rank() != 0) {
            throw new IllegalArgumentException("while condition must return one scalar BOOL");
        }
        List<TensorDescriptor> carry = List.copyOf(inputs.subList(0, operation.carryCount()));
        if (!operation.body().outputDescriptors().equals(carry)) {
            throw new IllegalArgumentException("while body outputs must exactly match initial carry descriptors");
        }
        return carry;
    }
}
