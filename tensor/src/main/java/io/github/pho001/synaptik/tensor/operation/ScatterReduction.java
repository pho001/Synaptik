package io.github.pho001.synaptik.tensor.operation;

/**
 * Collision handling for functional indexed updates. An unaddressed cell retains its exact base
 * representation. Otherwise reductions include the base once and every addressed update once,
 * including distinct duplicate occurrences, without promotion or saturation.
 *
 * <p>NONE requires unique targets and replaces with the exact update representation; duplicate
 * detection requires runtime index values. Integral ADD/MUL are fixed-width modular arithmetic.
 * Floating ADD/MUL use rounded trees, not a once-rounded exact result or fixed encounter order.
 * Working precision and private rounding order are selected by the backend reduction route.
 * Named FLOAT32 and low-format arithmetic may use same-signed DAZ/FTZ; FLOAT64 may not.
 * MUL requires NaN for a NaN factor or zero/infinity pair, and intermediate overflow can change
 * NaN versus zero outcomes. NaN payload, sign and signaling behavior are unspecified.
 *
 * <p>MIN/MAX compare stored represented values, including subnormals, with no DAZ/FTZ. NaN
 * propagates without a payload/source promise; otherwise numeric order includes infinities.
 * Opposite signed zeros select negative zero for MIN and positive zero for MAX, independently
 * of encounter order. Integral extrema use signed order. BOOL supports only NONE.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
 *
 */
public enum ScatterReduction {
    /**
     * Replace each addressed base cell with its sole update; repeated targets are invalid and require runtime duplicate detection.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
     *
     */
    NONE,
    /**
     * Add the base once and every addressed update once; integral results wrap at the declared width.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
     *
     */
    ADD,
    /**
     * Multiply the base once and every addressed update once; integral results wrap at the declared width.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
     *
     */
    MUL,
    /**
     * Choose the maximum of the base and all addressed updates; NaNs propagate and positive zero wins a signed-zero tie.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
     *
     */
    MAX,
    /**
     * Choose the minimum of the base and all addressed updates; NaNs propagate and negative zero wins a signed-zero tie.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scatterReductionPolicies"}
     *
     */
    MIN
}
