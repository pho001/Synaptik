package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.ScaledDotProductAttentionResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.AttentionBatch;
import io.github.pho001.synaptik.tensor.internal.AttentionMask;
import io.github.pho001.synaptik.tensor.operation.NeuralInference;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiPredicate;
import java.util.function.UnaryOperator;

/**
 * Constructs scaled dot-product, grouped and flex attention.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
 */
public final class AttentionOps {
    private static final ScaledDotProductAttentionParameters DEFAULT = new ScaledDotProductAttentionParameters(Optional.empty(), false);
    private AttentionOps() { }

    /**
     * Views {@code [batch, time, features]} as {@code [batch, heads, time, features / heads]}.
     * The feature width must divide exactly, including when specialized at runtime.
     * @param packed rank-three tensor
     * @param heads positive number of heads
     * @return the same elements in attention head layout
     */
    public static Tensor splitHeads(Tensor packed, long heads) {
        var shape = packed.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != 3 || heads <= 0)
            throw new IllegalArgumentException("Splitting attention heads requires rank three and a positive head count");
        var count = new StaticDimension(heads);
        var width = heads == 1 ? shape.dimension(2) : DimensionExpressions.exactDivide(shape.dimension(2), count);
        return packed.reshape(Shape.ofDimensions(shape.dimension(0), shape.dimension(1), count, width)).permute(0, 2, 1, 3);
    }

    /**
     * Views {@code [batch, heads, time, width]} as {@code [batch, time, heads * width]}.
     * @param split rank-four tensor
     * @return the same elements with heads joined into the feature axis
     */
    public static Tensor mergeHeads(Tensor split) {
        var shape = split.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != 4)
            throw new IllegalArgumentException("Merging attention heads requires rank four");
        var features = DimensionExpressions.multiply(shape.dimension(1), shape.dimension(3));
        return split.permute(0, 2, 1, 3).reshape(Shape.ofDimensions(shape.dimension(0), shape.dimension(2), features));
    }

    /**
     * Reduces precomputed attention weights against values, excluding edges whose weight is
     * exactly zero. Selection precedes multiplication so a dropped edge cannot propagate a
     * nonfinite value into the output or its gradients.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWeightedValuesSkippingZeros"}
     * @param weights floating {@code [batch, heads, queries, keys]} weights, e.g. after dropout
     * @param value floating {@code [batch, heads, keys, width]} values; batch, heads and keys must broadcast with weights
     * @return {@code [batch, heads, queries, width]} in FLOAT64 for FLOAT64 weights, otherwise FLOAT32
     * @throws IllegalArgumentException if the operands are not rank-four floating tensors with compatible shapes
     */
    public static Tensor weightedValuesSkippingZeros(Tensor weights, Tensor value) {
        var wDescriptor = weights.descriptor();
        var vDescriptor = value.descriptor();
        if (!wDescriptor.dataType().isFloating() || !vDescriptor.dataType().isFloating()
                || !wDescriptor.shape().isRanked() || wDescriptor.shape().rank() != 4
                || !vDescriptor.shape().isRanked() || vDescriptor.shape().rank() != 4) {
            throw new IllegalArgumentException("Weighted attention values require rank-four floating operands");
        }
        DataType work = wDescriptor.dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        Tensor w = weights.cast(work).expandDims(4);
        Tensor v = value.cast(work).expandDims(2);
        Tensor zero = Tensor.scalar(ScalarValue.zero(work));
        return w.mul(Tensor.where(w.notEqualTo(zero), v, zero)).sum(3);
    }

    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value) {
        return scaledDotProductAttention(query, key, value, DEFAULT);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param parameters explicit score scaling and causal-mask configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters) {
        return producer(query, key, value, null, parameters).output(0);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, Tensor mask) {
        return scaledDotProductAttention(query, key, value, mask, DEFAULT);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @param parameters explicit score scaling and causal-mask configuration
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters) {
        requireOperands(query, key, value);
        Objects.requireNonNull(mask, "mask");
        return producer(query, key, value, mask, parameters).output(0);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Returns canonical attention weights as well as output. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @return attention output and canonical floating attention weights
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value) {
        return scaledDotProductAttentionWithWeights(query, key, value, DEFAULT);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Returns canonical attention weights as well as output. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param parameters explicit score scaling and causal-mask configuration
     * @return attention output and canonical floating attention weights
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters) {
        return result(producer(query, key, value, null, parameters));
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Returns canonical attention weights as well as output. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @return attention output and canonical floating attention weights
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, Tensor mask) {
        return scaledDotProductAttentionWithWeights(query, key, value, mask, DEFAULT);
    }
    /**
     * Constructs scaled dot-product attention: softmax(scale * query * transpose(key)) * value. Leading batch dimensions broadcast; output is [..., queryLength, valueWidth] and optional weights are [..., queryLength, keyLength], using promoted floating dtype subject to autocast. Returns canonical attention weights as well as output. Without parameters, scaling is inverse square root of embedding width and causal masking is disabled. Boolean masks retain allowed score positions. Floating operands support differentiation; the mask is not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param query floating query tensor [..., queryLength, embeddingWidth]
     * @param key floating keys [..., keyLength, embeddingWidth]
     * @param value floating values [..., keyLength, valueWidth]
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @param parameters explicit score scaling and causal-mask configuration
     * @return attention output and canonical floating attention weights
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters) {
        requireOperands(query, key, value);
        Objects.requireNonNull(mask, "mask");
        return result(producer(query, key, value, mask, parameters));
    }

    /** Cache semantics for explicit-head grouped attention. */
    public sealed interface CachePolicy permits NoCache, AppendCache, ValidLengths {}

    /** Use the supplied K and V directly, with no cache output. */
    public enum NoCache implements CachePolicy {
        /** No cache processing. */
        NONE
    }

    /** Unrepeated key and value cache tensors, both in [batch, heads, time, width] layout. */
    public record KeyValue(Tensor key, Tensor value) {
        public KeyValue {
            Objects.requireNonNull(key, "key");
            Objects.requireNonNull(value, "value");
        }
    }

    /** Append current K and V to optional past tensors and expose the resulting unrepeated cache. */
    public record AppendCache(Optional<KeyValue> past) implements CachePolicy {
        public AppendCache {
            Objects.requireNonNull(past, "past");
        }
    }

    /** Use K and V as an external cache, with one INT64 prefix length in [0, key time] per batch. */
    public record ValidLengths(Tensor lengths) implements CachePolicy {
        public ValidLengths {
            Objects.requireNonNull(lengths, "lengths");
        }
    }

    /** How to align the last axis of a non-scalar attention mask. */
    public enum MaskPadding {
        /** Broadcast only. */
        BROADCAST,
        /** Pad a shorter last axis with negative infinity, then broadcast leading axes. A longer last axis is invalid. */
        PAD_WITH_NEGATIVE_INFINITY
    }

    /** The optional score tensor to return in [batch, queryHeads, queryTime, keyTime] layout. */
    public enum ScoreStage {
        /** Scaled QK before the soft cap or mask. */
        RAW,
        /** Scores after the soft cap, before the mask. */
        CAPPED,
        /** Logits after both the soft cap and mask. */
        MASKED,
        /** Probabilities after softmax and all-masked-row handling. */
        PROBABILITIES
    }

    /**
     * @param scale FLOAT32 or FLOAT64 score multiplier, split equally between Q and K; empty uses inverse square root of Q width computed in FLOAT32
     * @param softcap zero to disable, otherwise apply {@code softcap * tanh(scores / softcap)}
     * @param softmaxPrecision dtype used by softmax; empty uses the query dtype
     * @param causal whether to disallow future keys, overriding the right window
     * @param leftWindow maximum backward distance, or -1 for unbounded
     * @param rightWindow maximum forward distance when not causal, or -1 for unbounded
     * @param maskPadding mask suffix policy
     * @param scores optional score stage to expose
     */
    public record GroupedAttentionOptions(Optional<ScalarValue> scale, double softcap, Optional<DataType> softmaxPrecision,
                                          boolean causal, long leftWindow, long rightWindow, MaskPadding maskPadding,
                                          Optional<ScoreStage> scores) {
        /** Noncausal attention, with no score output or soft cap and broadcast-only mask. */
        public static final GroupedAttentionOptions DEFAULT = new GroupedAttentionOptions(
                Optional.empty(), 0, Optional.empty(), false, -1, -1, MaskPadding.BROADCAST, Optional.empty());

        public GroupedAttentionOptions {
            requirePrecision(scale, softmaxPrecision);
            Objects.requireNonNull(maskPadding, "maskPadding");
            Objects.requireNonNull(scores, "scores");
            if (leftWindow < -1 || rightWindow < -1)
                throw new IllegalArgumentException("Attention window sizes must be -1 or nonnegative");
        }
    }

    /**
     * @param output output in [batch, queryHeads, queryTime, valueWidth] layout
     * @param present cache output, present only for {@link AppendCache}
     * @param scores scores when a {@link ScoreStage} was requested
     */
    public record GroupedAttentionResult(Tensor output, Optional<KeyValue> present, Optional<Tensor> scores) {}

    /**
     * Constructs grouped scaled dot-product attention for ordinary rank-four Q, K and V in
     * [batch, heads, time, width] layout. Q and K share a dtype; V may have a different floating
     * dtype. Query heads must be an integral multiple of KV heads. A boolean mask retains true
     * positions; a numeric mask is additive. Fully masked rows return zero even for nonfinite
     * operands. Output and exposed scores use the query dtype.
     * @param mask optional broadcastable boolean or numeric tensor, or null
     * @param cache cache and query offset policy
     * @param options scaling, window, softmax and score output controls
     * @return attention output and any requested cache and score tensors
     */
    public static GroupedAttentionResult groupedAttention(Tensor query, Tensor key, Tensor value, Tensor mask,
                                                          CachePolicy cache, GroupedAttentionOptions options) {
        return groupedAttention(query, key, value, mask, cache, options, Dimension::equals);
    }

    /**
     * Like {@link #groupedAttention(Tensor, Tensor, Tensor, Tensor, CachePolicy, GroupedAttentionOptions)},
     * with symbolic equality supplied by a surrounding shape-proof scope.
     * @param sameExtent proves required equalities, which must be reflected in the operand descriptors
     */
    public static GroupedAttentionResult groupedAttention(Tensor query, Tensor key, Tensor value, Tensor mask,
                                                          CachePolicy cache, GroupedAttentionOptions options,
                                                          BiPredicate<Dimension, Dimension> sameExtent) {
        requireOperands(query, key, value);
        return AttentionCompositions.grouped(query, key, value, mask, Objects.requireNonNull(cache, "cache"),
                Objects.requireNonNull(options, "options"), Objects.requireNonNull(sameExtent, "sameExtent"));
    }

    /**
     * @param scale FLOAT32 or FLOAT64 score multiplier, split equally between Q and K; empty uses inverse square root of Q width computed in FLOAT32
     * @param softmaxPrecision score, probability and value contraction dtype; empty uses FLOAT64 for FLOAT64 inputs and FLOAT32 otherwise
     * @param scoreModifier optional lexical tensor builder invoked before softmax
     * @param probabilityModifier optional lexical tensor builder invoked after softmax without renormalizing
     */
    public record FlexAttentionOptions(Optional<ScalarValue> scale, Optional<DataType> softmaxPrecision,
                                       Optional<UnaryOperator<Tensor>> scoreModifier,
                                       Optional<UnaryOperator<Tensor>> probabilityModifier) {
        /** No modifiers and default scale and precision. */
        public static final FlexAttentionOptions DEFAULT = new FlexAttentionOptions(
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty());

        public FlexAttentionOptions {
            requirePrecision(scale, softmaxPrecision);
            Objects.requireNonNull(scoreModifier, "scoreModifier");
            Objects.requireNonNull(probabilityModifier, "probabilityModifier");
        }
    }

    /**
     * Constructs flex attention for ordinary floating rank-four Q, K and V of the same dtype in
     * [batch, heads, time, width] layout. Query heads must be an integral multiple of KV heads.
     * Modifiers build tensor expressions, may close over other tensors, and must preserve the
     * stage tensor's shape and element type. The result has the same dtype as Q.
     */
    public static Tensor flexAttention(Tensor query, Tensor key, Tensor value, FlexAttentionOptions options) {
        return flexAttention(query, key, value, options, Dimension::equals);
    }

    /**
     * Like {@link #flexAttention(Tensor, Tensor, Tensor, FlexAttentionOptions)}, with symbolic equality
     * supplied by a surrounding shape-proof scope.
     * @param sameExtent proves required equalities, which must be reflected in the operand descriptors
     */
    public static Tensor flexAttention(Tensor query, Tensor key, Tensor value, FlexAttentionOptions options,
                                       BiPredicate<Dimension, Dimension> sameExtent) {
        requireOperands(query, key, value);
        return AttentionCompositions.flex(query, key, value, Objects.requireNonNull(options, "options"),
                Objects.requireNonNull(sameExtent, "sameExtent"));
    }

    private static void requirePrecision(Optional<ScalarValue> scale, Optional<DataType> softmaxPrecision) {
        var explicitScale = Objects.requireNonNull(scale, "scale").orElse(null);
        if (explicitScale != null && explicitScale.dataType() != DataType.FLOAT32 && explicitScale.dataType() != DataType.FLOAT64)
            throw new IllegalArgumentException("Attention scale must be FLOAT32 or FLOAT64");
        var explicitPrecision = Objects.requireNonNull(softmaxPrecision, "softmaxPrecision").orElse(null);
        if (explicitPrecision != null && !AttentionCompositions.floating(explicitPrecision))
            throw new IllegalArgumentException("Invalid attention softmax precision: " + explicitPrecision);
    }

    /**
     * Composes dense attention using native tensor operations and exact broadcast and mask checks.
     * The composition suppresses masked NaN/Inf values before contraction and publishes both ports.
     */
    public static ScaledDotProductAttentionResult composition(List<Tensor> args,
                                                               ScaledDotProductAttentionParameters parameters) {
        var types = NeuralInference.infer(new NeuralOperation.ScaledDotProductAttention(parameters, true),
                args.stream().map(Tensor::descriptor).toList());
        var scoreShape = types.getLast().shape();
        var type = types.getFirst().dataType();
        var work = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var q = args.get(0);
        var k = args.get(1);
        var v = args.get(2);
        var mask = args.size() == 4 ? args.getLast() : null;
        int rank = scoreShape.rank(), classAxis = rank - 1;
        var scores = q.cast(work).matmul(transposeLast(k.cast(work)));
        if (v.descriptor().shape().rank() > 2) scores = expandScoreBatch(scores, v, scoreShape);
        var one = attentionIndex(1);
        var zero = attentionIndex(0);
        if (k.descriptor().shape().dimension(-2).isDynamic() || v.descriptor().shape().dimension(-2).isDynamic())
            scores = attentionChecked(scores, RuntimeShapeOps.extent(k, -2).equalTo(RuntimeShapeOps.extent(v, -2)));
        var embedding = q.descriptor().shape().dimension(-1).staticSize();
        Tensor scale;
        if (embedding.isEmpty()) {
            var size = RuntimeShapeOps.extent(q, -1);
            scores = attentionChecked(scores, size.greaterThan(zero));
            scale = Tensor.scalar(ScalarValue.float64(1)).div(size.cast(DataType.FLOAT64).sqrt()).cast(work);
        } else scale = null;
        if (parameters.scale().isPresent()) scale = Tensor.scalar(parameters.scale().orElseThrow());
        if (scale == null) scale = attentionNumber(work, 1 / Math.sqrt(embedding.orElseThrow()));
        scores = scores.mul(scale);

        if (mask != null && mask.descriptor().shape().rank() != 0
                && (!scoreShape.isFullyStatic() || !mask.descriptor().shape().isFullyStatic())) {
            var maskShape = RuntimeShapeOps.shape(mask);
            var suffix = RuntimeShapeOps.shape(scores, rank - mask.descriptor().shape().rank(), rank);
            var compatible = maskShape.equalTo(one).logicalOr(maskShape.equalTo(suffix));
            scores = attentionChecked(scores, allAttention(compatible));
        }
        if (parameters.causal()) {
            var qs = attentionRange(scores, classAxis - 1).expandDims(1);
            var ks = attentionRange(scores, classAxis);
            mask = AttentionMask.causal(qs, ks, mask);
        }
        var floatZero = attentionNumber(work, 0);
        var minusInfinity = work == DataType.FLOAT64 ? ScalarValue.float64(Double.NEGATIVE_INFINITY)
                : ScalarValue.float32(Float.NEGATIVE_INFINITY);
        var masked = mask == null ? scores : Tensor.where(mask, scores, Tensor.scalar(minusInfinity));
        var maxSource = masked;
        if (scoreShape.dimension(classAxis).staticSize().orElse(0) == 0) {
            var after = new long[rank];
            after[classAxis] = 1;
            maxSource = TransformOps.pad(masked, new long[rank], after, minusInfinity);
        }
        var exp = masked.sub(maxSource.max(classAxis, true)).exp();
        if (mask != null) exp = Tensor.where(mask, exp, floatZero);
        var weights = exp.div(exp.sum(classAxis, true));
        if (mask != null) weights = Tensor.where(mask, weights, floatZero);
        var value = v.cast(work);
        var result = mask == null ? weights.matmul(value) : maskedValues(weights, mask, value, types.getFirst().shape());
        return new ScaledDotProductAttentionResult(result.cast(type), weights.cast(type));
    }

    private static Tensor maskedValues(Tensor weights, Tensor mask, Tensor value, Shape result) {
        if (weights.descriptor().shape().rank() < 32) return maskedValues(weights, mask, value);
        // Collapse the independent batch axes before introducing a per-query value dimension.
        var batch = new AttentionBatch(weights);
        return batch.restore(maskedValues(batch.pack(weights), batch.packScores(mask), batch.pack(value)), result);
    }

    private static Tensor maskedValues(Tensor weights, Tensor mask, Tensor value) {
        var zero = attentionNumber(weights.descriptor().dataType(), 0);
        var safe = Tensor.where(mask.expandDims(-1), value.expandDims(-3), zero);
        return weights.expandDims(-1).mul(safe).sum(-2);
    }

    private static Tensor transposeLast(Tensor value) {
        int rank = value.descriptor().shape().rank();
        var axes = java.util.stream.IntStream.range(0, rank).toArray();
        axes[rank - 2] = rank - 1;
        axes[rank - 1] = rank - 2;
        return value.permute(axes);
    }

    private static Tensor expandScoreBatch(Tensor score, Tensor value, Shape target) {
        var source = score.descriptor().shape();
        if (target.isFullyStatic()) return score.expand(target);
        var scoreBatch = attentionBatchShape(score, target.rank());
        var valueBatch = attentionBatchShape(value, target.rank());
        var one = attentionIndex(1);
        var useValue = scoreBatch.equalTo(one);
        var agree = useValue.logicalOr(valueBatch.equalTo(one)).logicalOr(scoreBatch.equalTo(valueBatch));
        var batch = Tensor.where(useValue, valueBatch, scoreBatch).add(attentionWitness(allAttention(agree)));
        var sizes = Tensor.concat(0, batch, RuntimeShapeOps.shape(score, source.rank() - 2, source.rank()));
        return expandAttention(score, sizes, target);
    }

    private static Tensor expandAttention(Tensor input, Tensor sizes, Shape target) {
        return new TensorProducer(new Operation.ExpandFromShape(target), List.of(input, sizes)).output(0);
    }

    private static Tensor attentionBatchShape(Tensor input, int rank) {
        int source = input.descriptor().shape().rank();
        var suffix = RuntimeShapeOps.shape(input, 0, source - 2);
        return source == rank ? suffix
                : Tensor.concat(0, Tensor.full(Shape.of(rank - source), ScalarValue.int64(1)), suffix);
    }

    private static Tensor attentionRange(Tensor input, int axis) {
        var length = input.descriptor().shape().dimension(axis).staticSize();
        return length.isPresent() ? Tensor.iota(Shape.of(length.getAsLong()), 0, DataType.INT64)
                : RuntimeShapeOps.iota(RuntimeShapeOps.extent(input, axis));
    }

    private static Tensor allAttention(Tensor value) {
        return value.cast(DataType.INT64).min(0).equalTo(attentionIndex(1));
    }

    private static Tensor attentionChecked(Tensor data, Tensor valid) {
        var shape = RuntimeShapeOps.shape(data).add(attentionWitness(valid));
        return RuntimeShapeOps.reshape(data, shape, true, data.descriptor().shape());
    }

    private static Tensor attentionWitness(Tensor valid) {
        var zero = attentionIndex(0);
        var size = Tensor.where(valid, attentionIndex(1), zero).expandDims(0);
        return RuntimeShapeOps.reshape(zero, size, true, Shape.of(1)).squeeze(0);
    }

    private static Tensor attentionIndex(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor attentionNumber(DataType type, double value) {
        return Tensor.scalar(type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value));
    }

    private static TensorProducer producer(Tensor query, Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters) {
        requireOperands(query, key, value);
        Objects.requireNonNull(parameters, "parameters");
        // The single-output facade still retains canonical weights for AD; unused ports stay private.
        return AutocastRules.produce(new NeuralOperation.ScaledDotProductAttention(parameters, true), mask == null ? List.of(query, key, value) : List.of(query, key, value, mask));
    }
    private static void requireOperands(Tensor query, Tensor key, Tensor value) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(value, "value");
    }
    private static ScaledDotProductAttentionResult result(TensorProducer producer) {
        return new ScaledDotProductAttentionResult(producer.output(0), producer.output(1));
    }
}
