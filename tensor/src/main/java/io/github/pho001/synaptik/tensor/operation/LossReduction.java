package io.github.pho001.synaptik.tensor.operation;

/** Explicit reduction over the loss's sample domain (all elements for squared error).
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="lossReductionPolicies"}
 */
public enum LossReduction {
    /**
     * Retain one loss per sample rather than aggregating; categorical losses remove the class axis, while squared error retains the element shape.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="lossReductionPolicies"}
     *
     */
    NONE,
    /**
     * Sum the sample losses to a scalar; an empty loss domain produces positive zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="lossReductionPolicies"}
     *
     */
    SUM,
    /**
     * Average the sample losses to a scalar using the operation-specific sample count; ignored index labels do not count, and an empty mean is NaN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="lossReductionPolicies"}
     *
     */
    MEAN
}
