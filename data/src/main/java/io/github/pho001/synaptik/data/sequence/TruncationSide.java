package io.github.pho001.synaptik.data.sequence;

/**
 * Side removed from overlong input; truncation requires explicit fixed output length.
 * For [2,3,4] at width two, LEFT keeps [3,4] and RIGHT keeps [2,3].
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public enum TruncationSide {
    /**
     * Remove prefix positions, retaining the final tokens.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    LEFT,
    /**
     * Remove suffix positions, retaining the initial tokens.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    RIGHT
}
