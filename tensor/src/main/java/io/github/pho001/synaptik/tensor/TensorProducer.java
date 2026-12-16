package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * One operation occurrence with ordered inputs and canonical output values.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
 */
public final class TensorProducer {
    private final Operation operation;
    private final List<Tensor> inputs;
    private final List<TensorDescriptor> outputDescriptors;
    private final List<Tensor> outputs;

    /**
     * Creates one occurrence after descriptor inference has accepted all inputs.
     * Construction snapshots the ordered inputs and creates canonical output tensors.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param operation non-null immutable description of the operation
     * @param inputs non-null ordered inputs without null elements; defensively copied
     * @throws NullPointerException if the operation, inputs or an input is null
     * @throws IllegalArgumentException if input count, types or shapes are incompatible
     * @throws IndexOutOfBoundsException if an operation axis exceeds the input's bounds
     * @throws ArithmeticException if a static reshape element count overflows
     */
    public TensorProducer(Operation operation, List<Tensor> inputs) {
        this(operation, inputs, null);
    }

    /**
     * Replays an operation with verified stored descriptors rather than creating new
     * identities for anonymous output dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param operation description of the stored operation
     * @param inputs bound symbolic operands
     * @param outputs stored descriptors in canonical result order
     * @return a producer retaining the stored result descriptors
     * @throws IllegalArgumentException if the signatures differ from operation semantics
     */
    public static TensorProducer replay(Operation operation, List<Tensor> inputs, List<TensorDescriptor> outputs) {
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        if (!OperationInference.matchesResults(operation, inputs.stream().map(Tensor::descriptor).toList(), outputs)) {
            throw new IllegalArgumentException("Stored results differ from operation inference: " + operation);
        }
        return new TensorProducer(operation, inputs, outputs);
    }

    private TensorProducer(Operation operation, List<Tensor> inputs, List<TensorDescriptor> inferred) {
        this.operation = Objects.requireNonNull(operation, "operation");
        this.inputs = List.copyOf(inputs);
        this.outputDescriptors = inferred == null
                ? OperationInference.infer(operation, this.inputs.stream().map(Tensor::descriptor).toList())
                : inferred;

        var outputs = new ArrayList<Tensor>(this.outputDescriptors.size());
        for (int index = 0; index < this.outputDescriptors.size(); index++) {
            outputs.add(new Tensor(
                    this.outputDescriptors.get(index),
                    Optional.of(new TensorProvenance(this, index))));
        }
        this.outputs = List.copyOf(outputs);
    }

    // Descriptor-preserving substitution must retain the same anonymous axes in downstream region signatures.
    TensorProducer rebindSameDescriptors(List<Tensor> inputs) {
        return new TensorProducer(operation, inputs, outputDescriptors);
    }

    /**
     * {@return immutable operation attributes for this occurrence}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     */
    public Operation operation() {
        return operation;
    }

    /**
     * {@return immutable input ports in operation-defined order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     */
    public List<Tensor> inputs() {
        return inputs;
    }

    /**
     * {@return inferred logical descriptors in canonical output order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     */
    public List<TensorDescriptor> outputDescriptors() {
        return outputDescriptors;
    }

    /**
     * {@return immutable canonical output identities shared by all consumers}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     */
    public List<Tensor> outputs() {
        return outputs;
    }

    /**
     * Selects a canonical output without constructing a second expression.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param index zero-based operation output position
     * @return exact output tensor retained by this producer
     * @throws IndexOutOfBoundsException if index is outside the output list
     */
    public Tensor output(int index) {
        return outputs.get(index);
    }
}
