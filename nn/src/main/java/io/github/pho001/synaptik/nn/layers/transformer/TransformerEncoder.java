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
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Pre-normalized, mask-aware encoder composed of existing symbolic layer Models.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
 */
public final class TransformerEncoder {
    private TransformerEncoder() {}

    /**
     * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
     *
     * <p>Components define the complete immutable declaration; copy-style option methods retain every unspecified component.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param feedForwardSize positive intermediate MLP width; the block output returns to its original feature width
     * @param normalization pre-normalization family: affine LayerNorm or scale-only RMSNorm over final feature width
     * @param feedForward MLP nonlinearity: GELU or multiplicative SWIGLU; neither changes the block output width
     * @param dropout finite probability in [0,1) for MLP-hidden and each residual dropout, with independent RNG streams; attention probabilities use attentionDropout instead
     * @param attentionDropout finite probability in [0,1) for attention-probability dropout, independent of residual/MLP dropout
     * @param causal whether key indices greater than the query index are disallowed, intersecting any explicit mask
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param rotary whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
     * @param rotaryBase finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param initialization cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
     */
    public record Options(int heads, long feedForwardSize, TransformerNormalization normalization,
                          FeedForward.Activation feedForward, double dropout, double attentionDropout,
                          boolean causal, boolean paddingMask, boolean rotary, double rotaryBase,
                          double epsilon, PrecisionPolicy precision, InitializationOptions initialization) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         */
        public Options {
            if (heads <= 0 || feedForwardSize <= 0)
                throw new IllegalArgumentException("Heads and feed-forward width must be positive");
            Objects.requireNonNull(normalization, "normalization");
            Objects.requireNonNull(feedForward, "feedForward");
            Objects.requireNonNull(precision, "precision");
            Objects.requireNonNull(initialization, "initialization");
            TransformerLayers.requireProbability(dropout);
            TransformerLayers.requireProbability(attentionDropout);
            if (!Double.isFinite(epsilon) || epsilon <= 0)
                throw new IllegalArgumentException("Epsilon must be finite and positive");
            if (!Double.isFinite(rotaryBase) || rotaryBase <= 0)
                throw new IllegalArgumentException("Rotary base must be finite and positive");
        }

        /**
         * Returns immutable family defaults with explicit geometry, precision and cold initialization seed.
         * Defaults select LayerNorm, GELU, no residual/hidden/attention dropout, no causal or
         * padding mask, no rotary, rotary base 10000 and epsilon 1e-5.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param heads positive attention-head count; the query feature width must divide evenly by this count
         * @param feedForwardSize positive intermediate MLP width; the block output returns to its original feature width
         * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public static Options defaults(int heads, long feedForwardSize, PrecisionPolicy precision, long seed) {
            return new Options(heads, feedForwardSize, TransformerNormalization.LAYER_NORM, FeedForward.Activation.GELU,
                    0, 0, false, false, false, 10000, 1e-5, precision, InitializationOptions.defaults(seed));
        }

        /**
         * Returns a copy selecting feature-wise pre-normalization by LayerNorm or RMSNorm.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value pre-normalization family: affine LayerNorm or scale-only RMSNorm over final feature width
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options normalization(TransformerNormalization value) {
            return new Options(heads, feedForwardSize, value, feedForward, dropout, attentionDropout,
                    causal, paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Selects or constructs a position-wise GELU/SwiGLU MLP returning to the original feature width.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value MLP nonlinearity: GELU or multiplicative SWIGLU; neither changes the block output width
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options feedForward(FeedForward.Activation value) {
            return new Options(heads, feedForwardSize, normalization, value, dropout, attentionDropout,
                    causal, paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a validated copy with a training-only drop probability in [0,1); all other fields are unchanged.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value finite element drop probability in [0,1); training rescales kept values, inference is identity
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options dropout(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, value, attentionDropout,
                    causal, paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy setting probability dropout inside attention, independent of residual and MLP dropout.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value finite probability in [0,1) for attention-probability dropout, independent of residual/MLP dropout
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options attentionDropout(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, value,
                    causal, paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy selecting whether future-key edges are disallowed in addition to any mask.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value whether key indices greater than the query index are disallowed, intersecting any explicit mask
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options causal(boolean value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    value, paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy selecting explicit valid-row boundaries and zeroed padded outputs.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options paddingMask(boolean value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    causal, value, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy enabling or disabling projected self-attention Q/K adjacent-pair rotation.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotary(boolean value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    causal, paddingMask, value, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy selecting the finite positive inverse-frequency base used for rotary positions.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotaryBase(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    causal, paddingMask, rotary, value, epsilon, precision, initialization);
        }
        /**
         * Returns a copy setting the finite positive normalization denominator stabilizer.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value finite positive denominator stabilizer added to variance or mean-square before taking its square root
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options epsilon(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    causal, paddingMask, rotary, rotaryBase, value, precision, initialization);
        }
        /**
         * Returns a copy with replaced cold seed and weight/bias policies; no parameter values are sampled.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="encoderOptions"}
         * @param value cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options initialization(InitializationOptions value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    causal, paddingMask, rotary, rotaryBase, epsilon, precision, value);
        }
    }

    /**
     * Creates a pre-normalized self-attention and MLP residual encoder.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="transformerBlocks"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model create(String name, TensorDescriptor input, Options options) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(input, "input"); Objects.requireNonNull(options, "options");
        if (input.shape().rank() != 3 || !(input.shape().dimension(2) instanceof StaticDimension width)
                || width.size() <= 0)
            throw new IllegalArgumentException("Encoder requires [batch,time,static positive features]");
        if (width.size() % options.heads() != 0)
            throw new IllegalArgumentException("Feature width must be divisible by heads");
        var state = new LayerState(options.precision());
        TensorDescriptor prepared = state.prepared(input);
        Model firstNorm = normalization(name + "/attentionNorm", prepared, width.size(), options);
        state.add(firstNorm);
        var attentionOptions = new Attention.Options(options.heads(), true, options.causal(), options.attentionDropout(),
                options.paddingMask() ? Attention.Mask.PADDING : Attention.Mask.NONE, options.rotary(),
                options.rotaryBase(), false, options.precision(), options.initialization());
        Model attention = Attention.self(name + "/attention", firstNorm.outputDescriptor(), attentionOptions);
        state.add(attention);
        Model secondNorm = normalization(name + "/feedForwardNorm", prepared, width.size(), options);
        state.add(secondNorm);
        Model feedForward = FeedForward.create(name + "/feedForward", secondNorm.outputDescriptor(),
                new FeedForward.Options(options.feedForwardSize(), options.feedForward(), true, options.dropout(),
                        options.precision(), options.initialization()));
        state.add(feedForward);
        String attentionRng = name + "/attentionResidualRng", outputRng = name + "/feedForwardResidualRng";
        if (options.dropout() != 0) {
            state.rng(attentionRng, NamedSeed.derive(attentionRng, options.initialization().seed()));
            state.rng(outputRng, NamedSeed.derive(outputRng, options.initialization().seed()));
        }
        var maskDescriptor = new TensorDescriptor(DataType.BOOL,
                Shape.ofDimensions(input.shape().dimension(0), input.shape().dimension(1)));
        List<TensorDescriptor> inputs = options.paddingMask() ? List.of(input, maskDescriptor) : List.of(input);
        List<String> inputRoles = options.paddingMask() ? List.of("input", "valid") : List.of("input");
        var attributes = Map.ofEntries(Map.entry("heads", Integer.toString(options.heads())),
                Map.entry("feedForwardSize", Long.toString(options.feedForwardSize())),
                Map.entry("normalization", options.normalization().name()), Map.entry("feedForward", options.feedForward().name()),
                Map.entry("dropout", Double.toString(options.dropout())), Map.entry("attentionDropout", Double.toString(options.attentionDropout())),
                Map.entry("causal", Boolean.toString(options.causal())), Map.entry("paddingMask", Boolean.toString(options.paddingMask())),
                Map.entry("rotary", Boolean.toString(options.rotary())), Map.entry("rotaryBase", Double.toString(options.rotaryBase())),
                Map.entry("epsilon", Double.toString(options.epsilon())));
        return state.authoredModel(name, "TransformerEncoder", attributes, inputs, inputRoles, List.of("output"), (values, bindings, mode) -> {
            Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
            Tensor mask = options.paddingMask() ? values.get(1) : null;
            Tensor x = TransformerLayers.masked(state.prepare(values.getFirst()), mask);
            Tensor normalized = state.forward(firstNorm, List.of(x), bindings, mode, updates).output();
            List<Tensor> attentionInputs = mask == null ? List.of(normalized) : List.of(normalized, mask);
            Tensor attended = state.forward(attention, attentionInputs, bindings, mode, updates).output();
            attended = TransformerLayers.dropout(attentionRng, attended, options.dropout(), bindings, mode, updates);
            Tensor residual = TransformerLayers.masked(x.add(attended), mask);
            Tensor feedInput = state.forward(secondNorm, List.of(residual), bindings, mode, updates).output();
            Tensor projected = state.forward(feedForward, List.of(feedInput), bindings, mode, updates).output();
            projected = TransformerLayers.dropout(outputRng, projected, options.dropout(), bindings, mode, updates);
            return new ForwardResult(List.of(TransformerLayers.masked(residual.add(projected), mask)), updates);
        });
    }

    private static Model normalization(String name, TensorDescriptor input, long width, Options options) {
        return TransformerLayers.normalization(name, input, width, options.normalization(), options.epsilon(),
                options.precision(), options.initialization());
    }
}
