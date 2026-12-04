package io.github.pho001.synaptik.tensor.operation;

/** Equal extrema select the first or last logical axis index. NaNs win over numbers;
 * NaNs tie, and negative zero orders before positive zero.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="argExtremaPolicies"}
 */
public enum ArgExtremaTiePolicy {
    /**
     * Choose the smallest logical axis index among equal winning extrema; [4,4] selects index 0.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="argExtremaPolicies"}
     *
     */
    FIRST_INDEX,
    /**
     * Choose the largest logical axis index among equal winning extrema; [4,4] selects index 1.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="argExtremaPolicies"}
     *
     */
    LAST_INDEX
}
