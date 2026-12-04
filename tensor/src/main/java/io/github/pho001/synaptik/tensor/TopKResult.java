package io.github.pho001.synaptik.tensor;

import java.util.Objects;

/**
 * Canonical values and INT64 indices from one top-K occurrence.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportTopKResult"}
 *
 * @param values selected elements in the requested ordering
 * @param indices corresponding coordinates on the selected axis
 */
public record TopKResult(Tensor values, Tensor indices) {
    /**
     * Groups selected values and indices without evaluating them.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportTopKResult"}
     *
     * @param values selected-value expression
     * @param indices selected-index expression
     * @throws NullPointerException if either component is null
     */
    public TopKResult {
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(indices, "indices");
    }
}
