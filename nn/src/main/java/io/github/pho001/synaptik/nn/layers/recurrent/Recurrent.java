package io.github.pho001.synaptik.nn.layers.recurrent;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.layers.recurrent.internal.RecurrentWeights;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Recurrent cells with explicit state inputs and bidirectional sequences with independent parameters.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentCells"}
 */
public final class Recurrent {
    private Recurrent() {}

    /**
     * Creates a tanh RNN cell that maps (x, h) to the next h.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentRnnCell"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating step descriptor [B,I]
     * @param hiddenSize positive hidden width H
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return one-step model with [B,H] state outputs
     */
    public static Model rnnCell(String name, TensorDescriptor input, long hiddenSize,
                                PrecisionPolicy policy, InitializationOptions initialization) {
        return cell(name, input, hiddenSize, 1, policy, initialization);
    }

    /**
     * Creates a reset-after GRU cell that maps (x, h) to the next h.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentGruCell"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating step descriptor [B,I]
     * @param hiddenSize positive hidden width H
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return one-step model with [B,H] state outputs
     */
    public static Model gruCell(String name, TensorDescriptor input, long hiddenSize,
                                PrecisionPolicy policy, InitializationOptions initialization) {
        return cell(name, input, hiddenSize, 3, policy, initialization);
    }

    /**
     * Creates an LSTM cell that maps (x, h, c) to the next (h, c).
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentLstmCell"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating step descriptor [B,I]
     * @param hiddenSize positive hidden width H
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return one-step model with [B,H] state outputs
     */
    public static Model lstmCell(String name, TensorDescriptor input, long hiddenSize,
                                 PrecisionPolicy policy, InitializationOptions initialization) {
        return cell(name, input, hiddenSize, 4, policy, initialization);
    }

    /**
     * Creates a bidirectional tanh RNN with independently initialized forward and reverse parameters.
     * Inputs are x, optional shared lengths, then hForward, hReverse when initial states are supplied.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentBidirectionalRnn"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating time-major sequence descriptor [T,B,I]
     * @param hiddenSize positive hidden width H
     * @param initialState zero or explicit initial states for both directions
     * @param lengths full time extent or one shared INT64[B] valid-prefix input
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return model emitting aligned dense [T,B,2H], followed by hForward, hReverse
     */
    public static Model bidirectionalRnn(String name, TensorDescriptor input, long hiddenSize,
                                         RecurrentInitialState initialState, SequenceLengths lengths,
                                         PrecisionPolicy policy, InitializationOptions initialization) {
        return bidirectional(name, input, hiddenSize, initialState, lengths, 1, policy, initialization);
    }

    /**
     * Creates a bidirectional reset-after GRU with independently initialized forward and reverse parameters.
     * Inputs are x, optional shared lengths, then hForward, hReverse when initial states are supplied.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentBidirectionalGru"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating time-major sequence descriptor [T,B,I]
     * @param hiddenSize positive hidden width H
     * @param initialState zero or explicit initial states for both directions
     * @param lengths full time extent or one shared INT64[B] valid-prefix input
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return model emitting aligned dense [T,B,2H], followed by hForward, hReverse
     */
    public static Model bidirectionalGru(String name, TensorDescriptor input, long hiddenSize,
                                         RecurrentInitialState initialState, SequenceLengths lengths,
                                         PrecisionPolicy policy, InitializationOptions initialization) {
        return bidirectional(name, input, hiddenSize, initialState, lengths, 3, policy, initialization);
    }

    /**
     * Creates a bidirectional LSTM with independently initialized forward and reverse parameters.
     * Inputs are x, optional shared lengths, then hForward, cForward, hReverse, cReverse when initial states are supplied.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="recurrentBidirectionalLstm"}
     * @param name layer name and prefix for its parameter paths
     * @param input floating time-major sequence descriptor [T,B,I]
     * @param hiddenSize positive hidden width H
     * @param initialState zero or explicit initial states for both directions
     * @param lengths full time extent or one shared INT64[B] valid-prefix input
     * @param policy parameter and compute precision
     * @param initialization seed and initializers for weights and bias
     * @return model emitting aligned dense [T,B,2H], followed by hForward, cForward, hReverse, cReverse
     */
    public static Model bidirectionalLstm(String name, TensorDescriptor input, long hiddenSize,
                                          RecurrentInitialState initialState, SequenceLengths lengths,
                                          PrecisionPolicy policy, InitializationOptions initialization) {
        return bidirectional(name, input, hiddenSize, initialState, lengths, 4, policy, initialization);
    }

    private static Model cell(String name, TensorDescriptor input, long hiddenSize, int gates,
                              PrecisionPolicy policy, InitializationOptions options) {
        var state = new LayerState(policy);
        long[] shape = recurrentShape(input, 2, state);
        long batch = shape[0], features = shape[1];
        var weights = recurrentWeights(state, name, features, hiddenSize, gates, options);
        var hidden = new TensorDescriptor(policy.parameterType(), Shape.of(batch, hiddenSize));
        boolean hasCell = gates == 4;
        var boundary = hasCell ? List.of(input, hidden, hidden) : List.of(input, hidden);
        var inputRoles = hasCell ? List.of("x", "h", "c") : List.of("x", "h");
        var outputRoles = hasCell ? List.of("nextHidden", "nextCell") : List.of("nextHidden");
        return state.authoredModel(name, (hasCell ? "LSTM" : gates == 3 ? "GRU" : "RNN") + "Cell",
                Map.of("hiddenSize", Long.toString(hiddenSize), "direction", "FORWARD", "initialState", "INPUT", "bias", "true"),
                boundary, inputRoles, outputRoles, (values, bindings, mode) -> {
                    Tensor x = state.prepare(values.getFirst()).reshape(1, batch, features);
                    Tensor lengths = Tensor.full(Shape.of(batch), ScalarValue.int64(1));
                    List<Tensor> result = weights.scan(x, lengths, values.get(1),
                            hasCell ? values.get(2) : null, RecurrentDirection.FORWARD);
                    return ForwardResult.of(result.subList(1, result.size()));
                });
    }

    private static Model bidirectional(String name, TensorDescriptor input, long hiddenSize,
                                        RecurrentInitialState initialState, SequenceLengths sequenceLengths, int gates,
                                        PrecisionPolicy policy, InitializationOptions options) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(initialState, "initialState");
        boolean lengthAware = Objects.requireNonNull(sequenceLengths, "sequenceLengths") == SequenceLengths.SHARED_INPUT;
        var state = new LayerState(policy);
        long[] shape = recurrentShape(input, 3, state);
        long time = shape[0], batch = shape[1], features = shape[2];
        var forward = recurrentWeights(state, name + "/forward", features, hiddenSize, gates, options);
        var reverse = recurrentWeights(state, name + "/reverse", features, hiddenSize, gates, options);
        var boundary = new ArrayList<>(List.of(input));
        var inputRoles = new ArrayList<>(List.of("x"));
        if (lengthAware) {
            boundary.add(new TensorDescriptor(DataType.INT64, Shape.of(batch)));
            inputRoles.add("lengths");
        }
        int initialIndex = boundary.size();
        boolean hasCell = gates == 4;
        int states = hasCell ? 2 : 1;
        Shape stateShape = Shape.of(batch, hiddenSize);
        if (initialState == RecurrentInitialState.INPUT) {
            boundary.addAll(Collections.nCopies(2 * states, new TensorDescriptor(policy.parameterType(), stateShape)));
            inputRoles.addAll(hasCell
                    ? List.of("initialHiddenForward", "initialCellForward", "initialHiddenReverse", "initialCellReverse")
                    : List.of("initialHiddenForward", "initialHiddenReverse"));
        }
        var outputRoles = hasCell
                ? List.of("sequence", "finalHiddenForward", "finalCellForward", "finalHiddenReverse", "finalCellReverse")
                : List.of("sequence", "finalHiddenForward", "finalHiddenReverse");
        String kind = "Bidirectional" + (hasCell ? "LSTM" : gates == 3 ? "GRU" : "RNN");
        var attributes = Map.of("hiddenSize", Long.toString(hiddenSize), "initialState", initialState.name(),
                "lengthAware", Boolean.toString(lengthAware), "bias", "true");
        return state.authoredModel(name, kind, attributes, boundary, inputRoles, outputRoles, (values, bindings, mode) -> {
            Tensor x = state.prepare(values.getFirst());
            Tensor lengths = lengthAware ? values.get(1) : Tensor.full(Shape.of(batch), ScalarValue.int64(time));
            Tensor zero = initialState == RecurrentInitialState.ZERO
                    ? Tensor.full(stateShape, ScalarValue.zero(policy.parameterType())) : null;
            Tensor forwardHidden = zero == null ? values.get(initialIndex) : zero;
            Tensor reverseHidden = zero == null ? values.get(initialIndex + states) : zero;
            Tensor forwardCell = hasCell ? (zero == null ? values.get(initialIndex + 1) : zero) : null;
            Tensor reverseCell = hasCell ? (zero == null ? values.get(initialIndex + states + 1) : zero) : null;
            List<Tensor> f = forward.scan(x, lengths, forwardHidden, forwardCell, RecurrentDirection.FORWARD);
            List<Tensor> r = reverse.scan(x, lengths, reverseHidden, reverseCell, RecurrentDirection.REVERSE);
            var outputs = new ArrayList<Tensor>();
            // RecurrentScan reverse outputs are already indexed by original valid-prefix time.
            outputs.add(Tensor.concat(2, f.getFirst(), r.getFirst()));
            outputs.addAll(f.subList(1, f.size()));
            outputs.addAll(r.subList(1, r.size()));
            return ForwardResult.of(outputs);
        });
    }

    private static RecurrentWeights recurrentWeights(LayerState state, String name, long features, long hiddenSize,
                                                     int gates, InitializationOptions options) {
        var scoped = new InitializationOptions(NamedSeed.derive(name, options.seed()), options.weights(), options.biases());
        return RecurrentWeights.declare(name, features, hiddenSize, gates, scoped, state.ownedParameters());
    }

    private static long[] recurrentShape(TensorDescriptor input, int rank, LayerState state) {
        if (input.dataType() == DataType.FLOAT8_E4M3 || input.dataType() == DataType.FLOAT8_E5M2)
            throw new IllegalArgumentException("Recurrent input must be F16, BF16, F32 or F64");
        Shape shape = state.prepared(input).shape();
        if (shape.rank() != rank || !shape.isFullyStatic())
            throw new IllegalArgumentException("Recurrent input requires static rank-" + rank + " geometry");
        long[] extents = shape.toLongArray();
        for (long extent : extents)
            if (extent <= 0) throw new IllegalArgumentException("Recurrent input extents must be positive");
        shape.elementCount();
        return extents;
    }
}
