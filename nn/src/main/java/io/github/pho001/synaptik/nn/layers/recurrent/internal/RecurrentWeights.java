package io.github.pho001.synaptik.nn.layers.recurrent.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.StateDeclaration;
import io.github.pho001.synaptik.tensor.RecurrentScan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;

/** Packed parameters for one recurrent direction. */
public record RecurrentWeights(int gates, Tensor inputWeight, Tensor hiddenWeight, Tensor bias) {
    public static RecurrentWeights declare(String name, long features, long hiddenSize, int gates,
                                           InitializationOptions initialization, StateDeclaration parameter) {
        if (hiddenSize <= 0) throw new IllegalArgumentException("hiddenSize must be positive: " + hiddenSize);
        long packed = Math.multiplyExact(gates, hiddenSize);
        long seed = initialization.seed();
        return new RecurrentWeights(gates,
                parameter.declare(name + "/inputWeight", Shape.of(packed, features),
                        initialization.weights().forFans(features, packed), seed),
                parameter.declare(name + "/hiddenWeight", Shape.of(packed, hiddenSize),
                        initialization.weights().forFans(hiddenSize, packed), seed + 1),
                parameter.declare(name + "/bias", Shape.of(packed), initialization.biases(), seed + 2));
    }

    /** Returns the output sequence, final hidden state and, for LSTM, final cell state, in that order. */
    public List<Tensor> scan(Tensor input, Tensor lengths, Tensor hidden, Tensor cell, RecurrentDirection direction) {
        if (gates == 4) {
            var result = RecurrentScan.lstm(input, lengths, hidden, cell, inputWeight, hiddenWeight, bias, direction);
            return List.of(result.outputs(), result.finalHidden(), result.finalCell());
        }
        var result = gates == 1
                ? RecurrentScan.rnn(input, lengths, hidden, inputWeight, hiddenWeight, bias, direction)
                : RecurrentScan.gru(input, lengths, hidden, inputWeight, hiddenWeight, bias, direction);
        return List.of(result.outputs(), result.finalHidden());
    }
}
