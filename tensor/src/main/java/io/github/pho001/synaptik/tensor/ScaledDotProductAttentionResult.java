package io.github.pho001.synaptik.tensor;

import java.util.Objects;

/**
 * Attention output and normalized weights from one occurrence.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAttentionResult"}
 *
 * @param output weighted value expression
 * @param weights normalized attention weights from the same occurrence
 */
public record ScaledDotProductAttentionResult(Tensor output, Tensor weights) {
    /**
     * Groups existing attention ports without evaluation.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportAttentionResult"}
     *
     * @param output weighted value expression
     * @param weights normalized weight expression
     * @throws NullPointerException if either component is null
     */
    public ScaledDotProductAttentionResult {
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(weights, "weights");
    }
}
