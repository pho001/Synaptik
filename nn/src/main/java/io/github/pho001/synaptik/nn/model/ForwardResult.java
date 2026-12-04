package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;

/**
 * Symbolic outputs and exact named next-state expressions, not stored state values.
 *
 * <p>Copies the nonempty output list and update map; expressions themselves remain immutable symbolic values.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="forwardResultCalls"}
 * @param outputs nonempty ordered symbolic output expressions; copied as an immutable list without evaluating the expressions
 * @param updates canonical state names mapped to exact next-state expressions; inference must publish an empty map
 */
public record ForwardResult(List<Tensor> outputs, Map<String, Tensor> updates) {
    /**
     * Validates and snapshots this immutable declaration and its explicit configuration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="forwardResultCalls"}
     */
    public ForwardResult {
        outputs = List.copyOf(outputs);
        updates = Map.copyOf(updates);
        if (outputs.isEmpty()) throw new IllegalArgumentException("Forward requires at least one output");
    }

    /**
     * Returns the sole output expression, rejecting a tuple rather than silently discarding ports.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="forwardResultCalls"}
     * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
     */
    public Tensor output() {
        if (outputs.size() != 1) throw new IllegalStateException("Forward has multiple outputs");
        return outputs.getFirst();
    }

    /**
     * Wraps one or several symbolic outputs with an empty state-update map.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="forwardResultCalls"}
     * @param output single floating/output expression; wrapping it does not evaluate it or attach stored values
     * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
     */
    public static ForwardResult of(Tensor output) { return of(List.of(output)); }
    /**
     * Wraps one or several symbolic outputs with an empty state-update map.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="forwardResultCalls"}
     * @param outputs nonempty ordered symbolic output expressions to wrap with an empty update map
     * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
     */
    public static ForwardResult of(List<Tensor> outputs) { return new ForwardResult(outputs, Map.of()); }
}
