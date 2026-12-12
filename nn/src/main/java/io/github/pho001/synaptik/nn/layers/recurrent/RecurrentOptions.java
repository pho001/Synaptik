package io.github.pho001.synaptik.nn.layers.recurrent;

import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import java.util.Objects;

/**
 * Recurrent layer geometry and traversal. INPUT adds hidden [B,H], and cell [B,H] for LSTM,
 * runtime inputs in parameter dtype. Model input order is features, optional shared lengths,
 * named auxiliary inputs in declaration order, then each INPUT layer's hidden/cell in layer order.
 * Initial hidden/cell values are supplied per invocation.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentLayers"}
 * @param hiddenSize positive number H of hidden features per batch row; LSTM cell width also equals H
 * @param direction forward or reverse traversal of each valid sequence prefix; dense emissions retain original-time alignment
 * @param initialState ZERO constructs zero hidden/cell constants; INPUT adds explicit per-invocation hidden/cell arguments, not an initializer or snapshot
 * @param lengths whether to use the full time extent or the shared vector of valid prefix lengths
 */
public record RecurrentOptions(long hiddenSize, RecurrentDirection direction,
                               RecurrentInitialState initialState, SequenceLengths lengths) {
    /**
     * Creates a forward sequence with zero initial state.
     * @param hiddenSize positive number of hidden features per batch row
     * @param lengths source of the valid prefix lengths
     */
    public RecurrentOptions(long hiddenSize, SequenceLengths lengths) {
        this(hiddenSize, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO, lengths);
    }

    /**
     * Validates and snapshots this immutable declaration and its explicit configuration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentLayers"}
     */
    public RecurrentOptions {
        if (hiddenSize <= 0) throw new IllegalArgumentException("hiddenSize must be positive: " + hiddenSize);
        Objects.requireNonNull(direction, "direction");
        Objects.requireNonNull(initialState, "initialState");
        Objects.requireNonNull(lengths, "lengths");
    }
}
