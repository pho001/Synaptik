package io.github.pho001.synaptik.tensor;
import java.util.Objects;
/**
 * Lazy dropout output paired with the state to pass to the next random operation.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
 * @param output masked and rescaled tensor expression
 * @param nextState explicit successor RNG state; the input state is not mutated
 */
public record DropoutResult(Tensor output, GraphRngState nextState) {
    /**
     * Pairs existing symbolic results without evaluating them.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param output dropout expression
     * @param nextState successor state expression
     * @throws NullPointerException if either component is null
     */
    public DropoutResult { Objects.requireNonNull(output, "output"); Objects.requireNonNull(nextState, "nextState"); }
}
