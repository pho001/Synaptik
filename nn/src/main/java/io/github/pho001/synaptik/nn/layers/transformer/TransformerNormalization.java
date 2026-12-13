package io.github.pho001.synaptik.nn.layers.transformer;

/**
 * Normalization used by pre-normalized transformer blocks.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
 */
public enum TransformerNormalization {
    /** Centers and variance-normalizes final features, then applies trainable scale and bias. */
    LAYER_NORM,
    /** Divides by final-feature root mean square and applies scale, without centering or bias. */
    RMS_NORM
}
