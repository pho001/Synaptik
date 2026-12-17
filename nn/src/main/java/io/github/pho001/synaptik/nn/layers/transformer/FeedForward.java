package io.github.pho001.synaptik.nn.layers.transformer;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Position-wise MLP with explicit hidden-activation dropout state.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
 */
public final class FeedForward {
    private FeedForward() {}

    /**
     * Hidden transformations between the value projection and the output projection.
     *
     * <p>See the initialized, shape-annotated consumer fragment:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
     */
    public enum Activation {
        /** Applies GELU to one value projection before hidden dropout. */
        GELU,
        /** Multiplies the value projection by SiLU of an independent gate projection. */
        SWIGLU
    }

    /**
     * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
     *
     * <p>Components define the complete immutable declaration; copy-style option methods retain every unspecified component.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @param activation hidden nonlinearity: GELU uses one projection, SWIGLU adds an independent SiLU gate projection
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param dropout finite training-only hidden-activation drop probability in [0,1), using this MLP's own RNG stream
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param initialization cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
     */
    public record Options(long hiddenSize, Activation activation, boolean bias, double dropout,
                          PrecisionPolicy precision, InitializationOptions initialization) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         */
        public Options {
            if (hiddenSize <= 0) throw new IllegalArgumentException("Hidden width must be positive");
            Objects.requireNonNull(activation, "activation");
            Objects.requireNonNull(precision, "precision");
            Objects.requireNonNull(initialization, "initialization");
            TransformerLayers.requireProbability(dropout);
        }

        /**
         * Returns immutable family defaults with explicit geometry, precision and cold initialization seed.
         * Defaults select GELU, affine biases and zero hidden dropout, with Glorot-uniform weights
         * and zero biases; output width remains the input feature width.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
         * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public static Options defaults(long hiddenSize, PrecisionPolicy precision, long seed) {
            return new Options(hiddenSize, Activation.GELU, true, 0, precision, InitializationOptions.defaults(seed));
        }

        /**
         * Returns a copy selecting GELU or multiplicative SiLU-gated SWIGLU hidden activation.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         * @param value hidden nonlinearity: GELU uses one projection, SWIGLU adds an independent SiLU gate projection
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options activation(Activation value) {
            return new Options(hiddenSize, value, bias, dropout, precision, initialization);
        }
        /**
         * Returns a copy enabling or omitting every affine projection bias in this block.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         * @param value whether to declare and add trainable affine biases; false omits their state entries
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options bias(boolean value) {
            return new Options(hiddenSize, activation, value, dropout, precision, initialization);
        }
        /**
         * Returns a validated copy with a training-only drop probability in [0,1); all other fields are unchanged.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         * @param value finite element drop probability in [0,1); training rescales kept values, inference is identity
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options dropout(double value) {
            return new Options(hiddenSize, activation, bias, value, precision, initialization);
        }
        /**
         * Returns a copy with replaced cold seed and weight/bias policies; no parameter values are sampled.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardOptions"}
         * @param value cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options initialization(InitializationOptions value) {
            return new Options(hiddenSize, activation, bias, dropout, precision, value);
        }
    }

    /**
     * Accepts rank-two or higher floating tensors and preserves all dimensions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="feedForwardBlock"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model create(String name, TensorDescriptor input, Options options) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(input, "input"); Objects.requireNonNull(options, "options");
        int rank = input.shape().rank();
        if (rank < 2 || !(input.shape().dimension(rank - 1) instanceof StaticDimension width)
                || width.size() <= 0)
            throw new IllegalArgumentException("Feed-forward requires rank >= 2 and static positive features");
        var precision = options.precision();
        var initialization = options.initialization();
        var state = new LayerState(precision);
        TensorDescriptor prepared = state.prepared(input);
        long seed = initialization.seed();
        Model value = TransformerLayers.affine(name + "/value", prepared, options.hiddenSize(), options.bias(), precision, initialization, seed);
        state.add(value);
        Model gate = options.activation() == Activation.SWIGLU
                ? TransformerLayers.affine(name + "/gate", prepared, options.hiddenSize(), options.bias(), precision, initialization, seed)
                : null;
        if (gate != null) state.add(gate);
        Model output = TransformerLayers.affine(name + "/output", value.outputDescriptor(), width.size(), options.bias(),
                precision, initialization, seed);
        state.add(output);
        // Retain the encoder's original hidden-dropout state name and seed when extracted.
        String rng = name + "HiddenRng";
        if (options.dropout() != 0) state.rng(rng, NamedSeed.derive(rng, seed));
        var attributes = Map.of("hiddenSize", Long.toString(options.hiddenSize()), "activation", options.activation().name(),
                "bias", Boolean.toString(options.bias()), "dropout", Double.toString(options.dropout()));
        return state.authoredModel(name, "FeedForward", attributes,
                List.of(input), List.of("input"), List.of("output"), (inputs, bindings, mode) -> {
            Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
            Tensor x = state.prepare(inputs.getFirst());
            Tensor hidden = state.forward(value, List.of(x), bindings, mode, updates).output();
            hidden = gate == null ? hidden.gelu()
                    : TransformerOps.swiGlu(state.forward(gate, List.of(x), bindings, mode, updates).output(), hidden, 1);
            hidden = TransformerLayers.dropout(rng, hidden, options.dropout(), bindings, mode, updates);
            Tensor result = state.forward(output, List.of(hidden), bindings, mode, updates).output();
            return new ForwardResult(List.of(result), updates);
        });
    }
}
