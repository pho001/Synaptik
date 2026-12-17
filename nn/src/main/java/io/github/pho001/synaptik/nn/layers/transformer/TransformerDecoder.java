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
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Pre-normalized causal decoder, optionally attending to independent encoder memory.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
 */
public final class TransformerDecoder {
    private TransformerDecoder() {}

    /**
     * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
     *
     * <p>Components define the complete immutable declaration; copy-style option methods retain every unspecified component.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param feedForwardSize positive intermediate MLP width; the block output returns to its original feature width
     * @param normalization pre-normalization family: affine LayerNorm or scale-only RMSNorm over final feature width
     * @param feedForward MLP nonlinearity: GELU or multiplicative SWIGLU; neither changes the block output width
     * @param dropout finite probability in [0,1) for MLP-hidden and each self/cross/MLP residual dropout, with independent RNG streams; attention probabilities use attentionDropout instead
     * @param attentionDropout finite probability in [0,1) for attention-probability dropout, independent of residual/MLP dropout
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param rotary whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
     * @param rotaryBase finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param initialization cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
     */
    public record Options(int heads, long feedForwardSize, TransformerNormalization normalization,
                          FeedForward.Activation feedForward, double dropout, double attentionDropout,
                          boolean paddingMask, boolean rotary, double rotaryBase, double epsilon,
                          PrecisionPolicy precision, InitializationOptions initialization) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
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
         * Defaults select LayerNorm, GELU, no residual/hidden/attention dropout, no padding mask,
         * no rotary, rotary base 10000 and epsilon 1e-5. Self attention is always causal.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param heads positive attention-head count; the query feature width must divide evenly by this count
         * @param feedForwardSize positive intermediate MLP width; the block output returns to its original feature width
         * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public static Options defaults(int heads, long feedForwardSize, PrecisionPolicy precision, long seed) {
            return new Options(heads, feedForwardSize, TransformerNormalization.LAYER_NORM,
                    FeedForward.Activation.GELU, 0, 0, false, false, 10000, 1e-5,
                    precision, InitializationOptions.defaults(seed));
        }

        /**
         * Returns a copy selecting feature-wise pre-normalization by LayerNorm or RMSNorm.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value pre-normalization family: affine LayerNorm or scale-only RMSNorm over final feature width
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options normalization(TransformerNormalization value) {
            return new Options(heads, feedForwardSize, value, feedForward, dropout, attentionDropout,
                    paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Selects or constructs a position-wise GELU/SwiGLU MLP returning to the original feature width.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value MLP nonlinearity: GELU or multiplicative SWIGLU; neither changes the block output width
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options feedForward(FeedForward.Activation value) {
            return new Options(heads, feedForwardSize, normalization, value, dropout, attentionDropout,
                    paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a validated copy with a training-only drop probability in [0,1); all other fields are unchanged.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value finite element drop probability in [0,1); training rescales kept values, inference is identity
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options dropout(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, value, attentionDropout,
                    paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy setting probability dropout inside attention, independent of residual and MLP dropout.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value finite probability in [0,1) for attention-probability dropout, independent of residual/MLP dropout
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options attentionDropout(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, value,
                    paddingMask, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy selecting explicit valid-row boundaries and zeroed padded outputs.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options paddingMask(boolean value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    value, rotary, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy enabling or disabling projected self-attention Q/K adjacent-pair rotation.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotary(boolean value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    paddingMask, value, rotaryBase, epsilon, precision, initialization);
        }
        /**
         * Returns a copy selecting the finite positive inverse-frequency base used for rotary positions.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotaryBase(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    paddingMask, rotary, value, epsilon, precision, initialization);
        }
        /**
         * Returns a copy setting the finite positive normalization denominator stabilizer.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value finite positive denominator stabilizer added to variance or mean-square before taking its square root
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options epsilon(double value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    paddingMask, rotary, rotaryBase, value, precision, initialization);
        }
        /**
         * Returns a copy with replaced cold seed and weight/bias policies; no parameter values are sampled.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderOptions"}
         * @param value cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options initialization(InitializationOptions value) {
            return new Options(heads, feedForwardSize, normalization, feedForward, dropout, attentionDropout,
                    paddingMask, rotary, rotaryBase, epsilon, precision, value);
        }
    }

    /**
     * Inputs: x[B,T,C], then valid[B,T] when paddingMask is enabled. Self attention is always causal.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="decoderWithoutMemory"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model create(String name, TensorDescriptor input, Options options) {
        return block(name, input, null, options);
    }

    /**
     * Inputs: x[B,Q,C], memory[B,K,Cm], then queryValid[B,Q], memoryValid[B,K] when enabled.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="transformerBlocks"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param memory encoder-memory descriptor or runtime input name, with the same batch and independent memory time/feature widths
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model create(String name, TensorDescriptor input, TensorDescriptor memory, Options options) {
        return block(name, input, Objects.requireNonNull(memory, "memory"), options);
    }

    private static Model block(String name, TensorDescriptor input, TensorDescriptor memory, Options options) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(options, "options");
        long width = features(Objects.requireNonNull(input, "input"));
        if (width % options.heads() != 0)
            throw new IllegalArgumentException("Feature width must be divisible by heads");
        if (memory != null) {
            features(memory);
            if (!input.shape().dimension(0).equals(memory.shape().dimension(0)))
                throw new IllegalArgumentException("Decoder and memory batch dimensions must match");
        }
        var state = new LayerState(options.precision());
        TensorDescriptor prepared = state.prepared(input);
        TensorDescriptor preparedMemory = memory == null ? null : state.prepared(memory);
        Model selfNorm = normalization(name + "/selfAttentionNorm", prepared, width, options);
        state.add(selfNorm);
        var mask = options.paddingMask() ? Attention.Mask.PADDING : Attention.Mask.NONE;
        var selfOptions = new Attention.Options(options.heads(), true, true, options.attentionDropout(),
                mask, options.rotary(), options.rotaryBase(), false, options.precision(), options.initialization());
        Model selfAttention = Attention.self(name + "/selfAttention", selfNorm.outputDescriptor(), selfOptions);
        state.add(selfAttention);
        Model crossNorm = memory == null ? null : normalization(name + "/crossAttentionNorm", prepared, width, options);
        Model crossAttention;
        if (crossNorm == null) crossAttention = null;
        else {
            state.add(crossNorm);
            var crossOptions = new Attention.Options(options.heads(), true, false, options.attentionDropout(),
                    mask, false, options.rotaryBase(), false, options.precision(), options.initialization());
            crossAttention = Attention.cross(name + "/crossAttention", crossNorm.outputDescriptor(),
                    preparedMemory, preparedMemory, crossOptions);
            state.add(crossAttention);
        }
        Model feedNorm = normalization(name + "/feedForwardNorm", prepared, width, options);
        state.add(feedNorm);
        Model feedForward = FeedForward.create(name + "/feedForward", feedNorm.outputDescriptor(),
                new FeedForward.Options(options.feedForwardSize(), options.feedForward(), true, options.dropout(),
                        options.precision(), options.initialization()));
        state.add(feedForward);
        String selfRng = name + "/selfAttentionResidualRng", crossRng = name + "/crossAttentionResidualRng",
                feedRng = name + "/feedForwardResidualRng";
        if (options.dropout() != 0) {
            state.rng(selfRng, NamedSeed.derive(selfRng, options.initialization().seed()));
            if (memory != null) state.rng(crossRng, NamedSeed.derive(crossRng, options.initialization().seed()));
            state.rng(feedRng, NamedSeed.derive(feedRng, options.initialization().seed()));
        }
        var boundary = new ArrayList<TensorDescriptor>();
        var inputRoles = new ArrayList<String>();
        boundary.add(input);
        inputRoles.add("input");
        if (memory != null) {
            boundary.add(memory);
            inputRoles.add("memory");
        }
        if (options.paddingMask()) {
            boundary.add(maskDescriptor(input));
            inputRoles.add("queryValid");
            if (memory != null) {
                boundary.add(maskDescriptor(memory));
                inputRoles.add("memoryValid");
            }
        }
        var attributes = Map.of("heads", Integer.toString(options.heads()),
                "feedForwardSize", Long.toString(options.feedForwardSize()), "normalization", options.normalization().name(),
                "feedForward", options.feedForward().name(), "dropout", Double.toString(options.dropout()),
                "attentionDropout", Double.toString(options.attentionDropout()), "paddingMask", Boolean.toString(options.paddingMask()),
                "rotary", Boolean.toString(options.rotary()), "rotaryBase", Double.toString(options.rotaryBase()),
                "epsilon", Double.toString(options.epsilon()));
        return state.authoredModel(name, "TransformerDecoder", attributes, boundary, inputRoles, List.of("output"), (inputs, bindings, mode) -> {
            Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
            int maskIndex = memory == null ? 1 : 2;
            Tensor queryValid = options.paddingMask() ? inputs.get(maskIndex) : null;
            // Selection must precede normalization as well as affine projections to guard parameter gradients.
            Tensor residual = TransformerLayers.masked(state.prepare(inputs.getFirst()), queryValid);
            Tensor normalized = state.forward(selfNorm, List.of(residual), bindings, mode, updates).output();
            List<Tensor> selfInputs = queryValid == null ? List.of(normalized) : List.of(normalized, queryValid);
            Tensor attended = state.forward(selfAttention, selfInputs, bindings, mode, updates).output();
            residual = TransformerLayers.masked(residual.add(TransformerLayers.dropout(selfRng, attended, options.dropout(),
                    bindings, mode, updates)), queryValid);
            if (crossAttention != null) {
                Tensor memoryValid = options.paddingMask() ? inputs.get(maskIndex + 1) : null;
                Tensor encoder = TransformerLayers.masked(state.prepare(inputs.get(1)), memoryValid);
                Tensor query = state.forward(crossNorm, List.of(residual), bindings, mode, updates).output();
                List<Tensor> crossInputs = queryValid == null ? List.of(query, encoder, encoder)
                        : List.of(query, encoder, encoder, queryValid, memoryValid);
                Tensor crossed = state.forward(crossAttention, crossInputs, bindings, mode, updates).output();
                // An empty memory zeros only the cross branch, never the valid decoder residual.
                residual = TransformerLayers.masked(residual.add(TransformerLayers.dropout(crossRng, crossed, options.dropout(),
                        bindings, mode, updates)), queryValid);
            }
            Tensor feedInput = state.forward(feedNorm, List.of(residual), bindings, mode, updates).output();
            Tensor projected = state.forward(feedForward, List.of(feedInput), bindings, mode, updates).output();
            projected = TransformerLayers.dropout(feedRng, projected, options.dropout(), bindings, mode, updates);
            return new ForwardResult(List.of(TransformerLayers.masked(residual.add(projected), queryValid)), updates);
        });
    }

    private static Model normalization(String name, TensorDescriptor input, long width, Options options) {
        return TransformerLayers.normalization(name, input, width, options.normalization(), options.epsilon(),
                options.precision(), options.initialization());
    }

    private static long features(TensorDescriptor input) {
        if (input.shape().rank() != 3 || !(input.shape().dimension(2) instanceof StaticDimension width)
                || width.size() <= 0)
            throw new IllegalArgumentException("Decoder requires [batch,time,static positive features]");
        return width.size();
    }

    private static TensorDescriptor maskDescriptor(TensorDescriptor input) {
        return new TensorDescriptor(DataType.BOOL,
                Shape.ofDimensions(input.shape().dimension(0), input.shape().dimension(1)));
    }
}
