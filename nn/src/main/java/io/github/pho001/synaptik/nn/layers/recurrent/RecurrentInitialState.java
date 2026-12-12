package io.github.pho001.synaptik.nn.layers.recurrent;

/**
 * Whether each recurrent layer starts from zeros or explicit per-invocation runtime inputs.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentLayers"}
 */
public enum RecurrentInitialState {
    /** Constructs zero hidden/cell constants for each invocation; adds no state-input ports. */
    ZERO,
    /** Adds hidden[B,H], and cell[B,H] for LSTM, as per-invocation runtime inputs. */
    INPUT
}
