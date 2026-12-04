package io.github.pho001.synaptik.tensor;

import java.util.Objects;

/**
 * Sampled symbolic values and the next immutable explicit RNG state.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
 *
 * @param output lazy samples with the requested shape and floating dtype
 * @param nextState successor state to use for subsequent sampling
 * @see GraphRngState
 */
public record RandomResult(Tensor output, GraphRngState nextState) {
    /**
     * Pairs samples and state without evaluating either.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param output sample expression
     * @param nextState successor RNG state
     * @throws NullPointerException if either component is null
     */
    public RandomResult {
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(nextState, "nextState");
    }
}
