package io.github.pho001.synaptik.execution.embedding;

/**
 * Handling for ordinary target-vocabulary tokens absent from the source.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public enum MissingTokens {
    /**
     * Reject loading and identify the missing token. This is the default.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     */
    ERROR,
    /**
     * Initialize missing ordinary rows with zeros.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     */
    ZERO,
    /**
     * Copy the resolved unknown row; each ordinary row remains an independent parameter row.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     */
    USE_UNKNOWN
}
