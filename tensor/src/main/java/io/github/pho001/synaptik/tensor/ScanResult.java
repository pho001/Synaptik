package io.github.pho001.synaptik.tensor;
import java.util.List;
/**
 * Canonical final state, original-time emissions and latent pre-step histories.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
 *
 * @param finalCarry terminal values in initial-carry order
 * @param outputs stacked emissions in original time order, including reverse scans
 * @param residuals latent histories retained for differentiation
 * @see Scan
 */
public record ScanResult(List<Tensor> finalCarry, List<Tensor> outputs, List<Tensor> residuals) {
    /**
     * Takes immutable snapshots of the result-port lists.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param finalCarry terminal carry expressions
     * @param outputs stacked emission expressions
     * @param residuals retained pre-step histories
     * @throws NullPointerException if a list or element is null
     */
    public ScanResult { finalCarry = List.copyOf(finalCarry); outputs = List.copyOf(outputs); residuals = List.copyOf(residuals); }
}
