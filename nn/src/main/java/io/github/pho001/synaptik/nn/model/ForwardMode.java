package io.github.pho001.synaptik.nn.model;

/**
 * Explicit symbolic capture mode; never mutable model state.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="normalizationModes"}
 */
public enum ForwardMode {
    /** Captures training expressions and explicit next-buffer/RNG updates; does not commit them. */
    TRAINING,
    /** Captures inference expressions with dropout disabled and no published state updates. */
    INFERENCE
}
