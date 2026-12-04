package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Pure, exact descriptor binding and canonical public/residual port layout.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="ifInference"}
 *
 */
public final class IfInference {
    private IfInference() {}

    /**
     * Validates ordered input descriptors and infers canonical output slots. Requires matching branch signatures and one scalar BOOL predicate. Output descriptors include branch residual ports after public outputs. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var f32 = io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
     * var shape = io.github.pho001.synaptik.tensor.shape.Shape.of(2);
     * var yes = io.github.pho001.synaptik.tensor.Tensor.input(f32, shape);
     * var no = io.github.pho001.synaptik.tensor.Tensor.input(f32, shape);
     * var trueBody = new io.github.pho001.synaptik.tensor.FunctionBody(
     *     java.util.List.of(yes), java.util.List.of(yes));
     * var falseBody = new io.github.pho001.synaptik.tensor.FunctionBody(
     *     java.util.List.of(no), java.util.List.of(no));
     * var predicate = new io.github.pho001.synaptik.tensor.TensorDescriptor(
     *     io.github.pho001.synaptik.tensor.dtype.DataType.BOOL,
     *     io.github.pho001.synaptik.tensor.shape.Shape.scalar());
     * var outputs = IfInference.infer(new StructuredOperation.If(trueBody, falseBody),
     *     java.util.List.of(predicate, yes.descriptor()));
     * // One public FLOAT32 [2] output; identity bodies have no local residual values.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(StructuredOperation.If operation,
                                               List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        inputs = List.copyOf(inputs);
        var whenTrue = operation.whenTrue();
        var whenFalse = operation.whenFalse();
        if (!whenTrue.inputDescriptors().equals(whenFalse.inputDescriptors()))
            throw new IllegalArgumentException("if branch formal descriptors must match exactly");
        if (!whenTrue.outputDescriptors().equals(whenFalse.outputDescriptors()))
            throw new IllegalArgumentException("if branch output descriptors must match exactly");
        if (inputs.size() != whenTrue.formals().size() + 1)
            throw new IllegalArgumentException("if operand count mismatch");
        TensorDescriptor predicate = inputs.getFirst();
        if (predicate.dataType() != DataType.BOOL || !predicate.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException("if predicate must be scalar BOOL");
        if (!inputs.subList(1, inputs.size()).equals(whenTrue.inputDescriptors()))
            throw new IllegalArgumentException("if actual descriptors must match formals exactly");
        var outputs = new ArrayList<>(whenTrue.outputDescriptors());
        whenTrue.retainedValues().forEach(value -> outputs.add(value.descriptor()));
        whenFalse.retainedValues().forEach(value -> outputs.add(value.descriptor()));
        return List.copyOf(outputs);
    }
}
