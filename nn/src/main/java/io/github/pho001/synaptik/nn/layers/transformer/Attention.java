package io.github.pho001.synaptik.nn.layers.transformer;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.AttentionMask;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Model-valued multi-head attention over batch/time/features inputs; true mask entries allow attention.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
 */
public final class Attention {
    private Attention() {}

    /**
     * Additional Boolean boundary inputs; true always means valid or allowed, never blocked.
     *
     * <p>See the initialized, shape-annotated consumer fragment:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
     */
    public enum Mask {
        /** Adds no mask input; the causal option may still restrict edges. */
        NONE,
        /** Adds self valid[B,T], or cross queryValid[B,Q] then keyValid[B,K]. */
        PADDING,
        /** Adds exact allowed[B,H,Q,K], where H is the configured head count. */
        ATTENTION
    }

    /**
     * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
     *
     * <p>Components define the complete immutable declaration; copy-style option methods retain every unspecified component.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param causal whether key indices greater than the query index are disallowed, intersecting any explicit mask
     * @param dropout finite training-only probability in [0,1) for dropping/rescaling attention weights, with a dedicated checkpointable RNG stream when nonzero
     * @param mask NONE adds no input, PADDING adds valid-row BOOL inputs, ATTENTION adds allowed-edge BOOL[B,H,Q,K]; true means retained
     * @param rotary whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
     * @param rotaryBase finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
     * @param returnWeights whether to return attention weights as a second output; training dropout returns the dropped/rescaled weights
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param initialization cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
     */
    public record Options(int heads, boolean bias, boolean causal, double dropout, Mask mask,
                          boolean rotary, double rotaryBase, boolean returnWeights,
                          PrecisionPolicy precision, InitializationOptions initialization) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         */
        public Options {
            if (heads <= 0) throw new IllegalArgumentException("heads must be positive");
            if (!Double.isFinite(dropout) || dropout < 0 || dropout >= 1)
                throw new IllegalArgumentException("dropout must be finite and in [0, 1)");
            if (!Double.isFinite(rotaryBase) || rotaryBase <= 0)
                throw new IllegalArgumentException("rotaryBase must be finite and positive");
            Objects.requireNonNull(mask, "mask");
            Objects.requireNonNull(precision, "precision");
            Objects.requireNonNull(initialization, "initialization");
        }
        /**
         * Returns immutable family defaults with explicit geometry, precision and cold initialization seed.
         * Defaults enable projection biases, disable causal/mask/rotary/weight outputs and dropout,
         * use rotary base 10000, and choose Glorot-uniform weights with zero biases.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param heads positive attention-head count; the query feature width must divide evenly by this count
         * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public static Options defaults(int heads, PrecisionPolicy precision, long seed) {
            return new Options(heads, true, false, 0, Mask.NONE, false, 10000, false,
                    precision, InitializationOptions.defaults(seed));
        }
        /**
         * Returns a copy selecting no mask, valid-row padding masks or an exact allowed-edge BOOL attention mask.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value mask convention or declared validity input name; true entries mean allowed attention or valid rows
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options mask(Mask value) { return new Options(heads, bias, causal, dropout, value, rotary, rotaryBase, returnWeights, precision, initialization); }
        /**
         * Returns a copy enabling or omitting every affine projection bias in this block.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value whether to declare and add trainable affine biases; false omits their state entries
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options bias(boolean value) { return new Options(heads, value, causal, dropout, mask, rotary, rotaryBase, returnWeights, precision, initialization); }
        /**
         * Returns a copy selecting whether future-key edges are disallowed in addition to any mask.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value whether key indices greater than the query index are disallowed, intersecting any explicit mask
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options causal(boolean value) { return new Options(heads, bias, value, dropout, mask, rotary, rotaryBase, returnWeights, precision, initialization); }
        /**
         * Returns a validated copy with a training-only drop probability in [0,1); all other fields are unchanged.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value finite element drop probability in [0,1); training rescales kept values, inference is identity
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options dropout(double value) { return new Options(heads, bias, causal, value, mask, rotary, rotaryBase, returnWeights, precision, initialization); }
        /**
         * Returns a copy enabling or disabling projected self-attention Q/K adjacent-pair rotation.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value whether projected self-attention queries/keys receive adjacent-pair rotation; head width must be even
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotary(boolean value) { return new Options(heads, bias, causal, dropout, mask, value, rotaryBase, returnWeights, precision, initialization); }
        /**
         * Returns a copy selecting the finite positive inverse-frequency base used for rotary positions.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value finite positive rotary frequency base, conventionally 10000; validated even if rotation is disabled
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options rotaryBase(double value) { return new Options(heads, bias, causal, dropout, mask, rotary, value, returnWeights, precision, initialization); }
        /**
         * Returns a copy selecting a second attention-weight output, after probability dropout when training.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value whether to return attention weights as a second output; training dropout returns the dropped/rescaled weights
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options returnWeights(boolean value) { return new Options(heads, bias, causal, dropout, mask, rotary, rotaryBase, value, precision, initialization); }
        /**
         * Returns a copy with replaced cold seed and weight/bias policies; no parameter values are sampled.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionOptions"}
         * @param value cold root seed and weight/bias initializer policies; never eagerly sampled parameter data
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public Options initialization(InitializationOptions value) { return new Options(heads, bias, causal, dropout, mask, rotary, rotaryBase, returnWeights, precision, value); }
    }

    /**
     * Inputs: x[B,T,C], then valid[B,T] or allowed[B,H,T,T] when requested.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionBlock"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model self(String name, TensorDescriptor input, Options options) {
        return create(name, input, input, input, options, true);
    }

    /**
     * Inputs: q[B,Q,Cq], k[B,K,Ck], v[B,K,Cv], then queryValid/keyValid or allowed[B,H,Q,K].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionCross"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param query floating [batch,queryTime,queryFeatures] descriptor; its feature width determines output width
     * @param key cross-attention key descriptor or declared runtime key-input name; key/value time and batch must agree
     * @param value floating [batch,keyTime,valueFeatures] descriptor; batch and time must match the key descriptor
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model cross(String name, TensorDescriptor query, TensorDescriptor key,
                              TensorDescriptor value, Options options) {
        return create(name, query, key, value, options, false);
    }

    private static Model create(String name, TensorDescriptor query, TensorDescriptor key,
                                TensorDescriptor value, Options options, boolean self) {
        Objects.requireNonNull(options, "options");
        long width = features(query);
        features(key);
        features(value);
        requireEqual(query.shape(), 0, key.shape(), 0, "query/key batch");
        requireEqual(query.shape(), 0, value.shape(), 0, "query/value batch");
        requireEqual(key.shape(), 1, value.shape(), 1, "key/value time");
        if (width % options.heads() != 0) throw new IllegalArgumentException("query width must be divisible by heads");
        long depth = width / options.heads();
        if (options.rotary() && depth % 2 != 0) throw new IllegalArgumentException("rotary requires an even head dimension");
        var state = new LayerState(options.precision());
        TensorDescriptor preparedQuery = state.prepared(query);
        TensorDescriptor preparedKey = state.prepared(key);
        TensorDescriptor preparedValue = state.prepared(value);
        Model qProjection = projection(name + "/query", preparedQuery, width, options, 0);
        Model kProjection = projection(name + "/key", preparedKey, width, options, 1);
        Model vProjection = projection(name + "/value", preparedValue, width, options, 2);
        Model outputProjection = projection(name + "/output", qProjection.outputDescriptor(), width, options, 3);
        state.add(qProjection); state.add(kProjection); state.add(vProjection); state.add(outputProjection);
        String rng = name + "/dropout/rng";
        if (options.dropout() > 0) state.rng(rng, options.initialization().seed() + 4 * 0x9E3779B97F4A7C15L);
        var boundary = new ArrayList<TensorDescriptor>();
        boundary.add(query);
        if (!self) { boundary.add(key); boundary.add(value); }
        Shape queryRows = rows(query.shape()), keyRows = rows(key.shape());
        Shape scores = Shape.ofDimensions(query.shape().dimension(0), new StaticDimension(options.heads()),
                query.shape().dimension(1), key.shape().dimension(1));
        if (options.mask() == Mask.PADDING) {
            boundary.add(new TensorDescriptor(DataType.BOOL, queryRows));
            if (!self) boundary.add(new TensorDescriptor(DataType.BOOL, keyRows));
        } else if (options.mask() == Mask.ATTENTION) boundary.add(new TensorDescriptor(DataType.BOOL, scores));
        var parameters = new ScaledDotProductAttentionParameters(Optional.empty(), options.causal());
        var inputRoles = new ArrayList<>(self ? List.of("data") : List.of("query", "key", "value"));
        if (options.mask() == Mask.PADDING) {
            inputRoles.add(self ? "valid" : "queryValid");
            if (!self) inputRoles.add("keyValid");
        } else if (options.mask() == Mask.ATTENTION) inputRoles.add("allowed");
        var outputs = options.returnWeights() ? List.of("output", "weights") : List.of("output");
        var attributes = Map.of("heads", Integer.toString(options.heads()), "bias", Boolean.toString(options.bias()),
                "causal", Boolean.toString(options.causal()), "dropout", Double.toString(options.dropout()),
                "mask", options.mask().name(), "rotary", Boolean.toString(options.rotary()),
                "rotaryBase", Double.toString(options.rotaryBase()), "returnWeights", Boolean.toString(options.returnWeights()));
        return state.authoredModel(name, self ? "SelfAttention" : "CrossAttention", attributes, boundary,
                inputRoles, outputs, (inputs, current, mode) -> {
            var updates = new LinkedHashMap<String, Tensor>();
            Tensor q = state.prepare(inputs.getFirst());
            Tensor k = self ? q : state.prepare(inputs.get(1));
            Tensor v = self ? q : state.prepare(inputs.get(2));
            Tensor allowed = null;
            int maskIndex = self ? 1 : 3;
            if (options.mask() == Mask.PADDING) {
                Tensor queryValid = inputs.get(maskIndex), keyValid = self ? queryValid : inputs.get(maskIndex + 1);
                allowed = queryValid.expandDims(1).expandDims(3).logicalAnd(keyValid.expandDims(1).expandDims(1)).expand(scores);
            } else if (options.mask() == Mask.ATTENTION) allowed = inputs.get(maskIndex);
            if (options.causal()) allowed = AttentionMask.causal(scores, allowed);
            Tensor queryActive = null;
            if (allowed != null) {
                queryActive = allowed.any(new int[]{1, 3}, false).expandDims(2);
                Tensor keyActive = allowed.any(new int[]{1, 2}, false).expandDims(2);
                // Selection precedes every affine operation, including its parameter-gradient products.
                q = zeroUnless(queryActive, q);
                k = zeroUnless(keyActive, k);
                v = zeroUnless(keyActive, v);
            }
            q = AttentionOps.splitHeads(state.forward(qProjection, List.of(q), current, mode, updates).output(), options.heads());
            k = AttentionOps.splitHeads(state.forward(kProjection, List.of(k), current, mode, updates).output(), options.heads());
            v = AttentionOps.splitHeads(state.forward(vProjection, List.of(v), current, mode, updates).output(), options.heads());
            if (options.rotary()) {
                q = TransformerOps.rotary(q, Tensor.iota(queryRows, 1, DataType.INT64), options.rotaryBase());
                k = TransformerOps.rotary(k, Tensor.iota(keyRows, 1, DataType.INT64), options.rotaryBase());
            }
            Tensor attended;
            Tensor weights = null;
            boolean dropping = mode == ForwardMode.TRAINING && options.dropout() > 0;
            if (dropping || options.returnWeights()) {
                var result = allowed == null ? q.scaledDotProductAttentionWithWeights(k, v, parameters)
                        : q.scaledDotProductAttentionWithWeights(k, v, allowed, parameters);
                weights = result.weights();
                if (dropping) {
                    weights = TransformerLayers.dropout(rng, weights, options.dropout(), current, mode, updates);
                    attended = AttentionOps.weightedValuesSkippingZeros(weights, v).cast(q.descriptor().dataType());
                } else attended = result.output();
            } else attended = allowed == null ? q.scaledDotProductAttention(k, v, parameters)
                    : q.scaledDotProductAttention(k, v, allowed, parameters);
            Tensor output = state.forward(outputProjection, List.of(AttentionOps.mergeHeads(attended)), current, mode, updates).output();
            if (queryActive != null) output = zeroUnless(queryActive, output);
            return new ForwardResult(options.returnWeights() ? List.of(output, weights) : List.of(output), updates);
        });
    }

    private static Model projection(String name, TensorDescriptor input, long width, Options options, int stream) {
        var initialization = options.initialization();
        long seed = initialization.seed() + stream * 0x9E3779B97F4A7C15L;
        return TransformerLayers.affine(name, input, width, options.bias(), options.precision(), initialization, seed);
    }

    private static Tensor zeroUnless(Tensor condition, Tensor value) {
        return Tensor.where(condition, value, Tensor.full(Shape.scalar(), ScalarValue.zero(value.descriptor().dataType())));
    }

    private static Shape rows(Shape shape) { return Shape.ofDimensions(shape.dimension(0), shape.dimension(1)); }

    private static long features(TensorDescriptor input) {
        Objects.requireNonNull(input, "input");
        if (!input.dataType().isFloating() || input.shape().rank() != 3)
            throw new IllegalArgumentException("attention requires floating [batch,time,features] inputs");
        if (!(input.shape().dimension(2) instanceof StaticDimension fixed) || fixed.size() <= 0)
            throw new IllegalArgumentException("attention requires a positive static feature width");
        return fixed.size();
    }

    private static void requireEqual(Shape left, int a, Shape right, int b, String role) {
        if (!left.dimension(a).equals(right.dimension(b)))
            throw new IllegalArgumentException(role + " dimensions must be equal/proven: " + left.dimension(a) + " vs " + right.dimension(b));
    }
}
