package io.github.pho001.synaptik.data.sequence;

/**
 * Padding placement selected explicitly on a sequence batcher.
 * For one token 7 at width three, LEFT gives [PAD,PAD,7], RIGHT gives [7,PAD,PAD].
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public enum PaddingSide {
    /**
     * Invalid prefix before a valid suffix; use positional masks rather than prefix-length semantics.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    LEFT,
    /**
     * Invalid suffix after a valid prefix.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    RIGHT
}
