package io.github.pho001.synaptik.nn.layers.recurrent;

/**
 * Selects the valid time prefix for each row in a recurrent batch.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentLayers"}
 */
public enum SequenceLengths {
    /** Every row uses the full time extent. */
    FULL,
    /** Read one INT64[batch] input after the features, shared by all steps that request it. */
    SHARED_INPUT
}
