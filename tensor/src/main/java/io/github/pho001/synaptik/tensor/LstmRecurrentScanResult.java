package io.github.pho001.synaptik.tensor;
import java.util.Objects;
/**
 * Sequence and terminal states produced by one LSTM occurrence.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRecurrentResults"}
 *
 * @param outputs time-indexed hidden outputs
 * @param finalHidden terminal hidden state
 * @param finalCell terminal cell state
 * @see RecurrentScan
 */
public record LstmRecurrentScanResult(Tensor outputs, Tensor finalHidden, Tensor finalCell) {
    /**
     * Groups symbolic LSTM ports without executing the recurrence.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRecurrentResults"}
     *
     * @param outputs sequence output expression
     * @param finalHidden terminal hidden expression
     * @param finalCell terminal cell expression
     * @throws NullPointerException if a component is null
     */
    public LstmRecurrentScanResult { Objects.requireNonNull(outputs, "outputs"); Objects.requireNonNull(finalHidden, "finalHidden"); Objects.requireNonNull(finalCell, "finalCell"); }
}
