package io.github.pho001.synaptik.tensor;
import java.util.Objects;
/**
 * Sequence and terminal hidden state of an RNN or GRU occurrence.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRecurrentResults"}
 *
 * @param outputs time-indexed hidden outputs
 * @param finalHidden terminal hidden state
 * @see RecurrentScan
 */
public record RecurrentScanResult(Tensor outputs, Tensor finalHidden) {
    /**
     * Groups symbolic recurrence results without evaluation.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRecurrentResults"}
     *
     * @param outputs sequence expression
     * @param finalHidden terminal state expression
     * @throws NullPointerException if either component is null
     */
    public RecurrentScanResult { Objects.requireNonNull(outputs, "outputs"); Objects.requireNonNull(finalHidden, "finalHidden"); }
}
