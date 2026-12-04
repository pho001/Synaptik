package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Objects;
import java.util.Optional;

/**
 * Named neural operations, not arithmetic decompositions. Normalization and statistics may
 * use wider floating working values for stability; primitive evaluation order and intermediate
 * rounding sites are not prescribed. Named NaN/infinity/signed-zero behavior and exact guards
 * are retained. Empty sum losses are positive zero and empty mean losses are NaN.
 * <p>Normalized axes are non-negative. Scalar parameters carry exact dtypes, while descriptor inference enforces operation-specific parameter, target and shape constraints. Loss reductions are explicit metadata, not inferred from result rank. Training batch normalization returns new statistics as outputs rather than mutating its running-statistic inputs.</p>
 * <p>Normalization metadata: epsilon must be finite and strictly positive; batch momentum
 * must be finite in [0,1]. Accepted scalar metadata dtypes are FLOAT64, FLOAT32 and BFLOAT16.
 * They must match the inferred result dtype, except that FLOAT16 and either FLOAT8 result
 * require FLOAT32 metadata. For affine layer/RMS normalization the result dtype is the
 * floating promotion of input and affine operands; for batch normalization it is the
 * promotion of all five operands. These constraints are checked by {@link NeuralInference},
 * not by the record constructors.</p>
 * <p>Initialized low-precision inference example (no storage or execution):</p>
 * <pre>{@code
 * var x = new io.github.pho001.synaptik.tensor.TensorDescriptor(
 *     io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT16, Shape.of(2, 4));
 * var op = new NeuralOperation.LayerNorm(Shape.of(4), ScalarValue.float32(0.00001f));
 * var result = NeuralInference.infer(op, java.util.List.of(x));
 * // result[0]: FLOAT16 [2,4]; FLOAT16 epsilon would be rejected.
 * }</pre>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var softmax = new NeuralOperation.Softmax(1);
 * // FLOAT32 [[0,0,0]], shape [1,3], yields probabilities [[1/3,1/3,1/3]].
 * var loss = new NeuralOperation.MeanSquaredError(LossReduction.MEAN);
 * // FLOAT32 prediction [1,3], target [2,1] gives scalar FLOAT32 2.5.
 * }</pre>
 */
public sealed interface NeuralOperation extends Operation {
    /**
     * Slices with a finite maximum use stable maximum-shifted exponential normalization,
     * including slices containing negative infinity. Any NaN poisons the slice. With positive
     * infinity and no NaN, infinite positions are NaN and others positive zero.
     * All-negative-infinity slices are NaN. Empty slices publish no values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSoftmax"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record Softmax(int axis) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSoftmax"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         */
        public Softmax { requireAxis(axis); }
    }
    /**
     * Stable maximum-shifted log normalization, not log of rounded probabilities.
     * Softmax exceptional rules apply, with negative infinity in place of positive zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSoftmax"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record LogSoftmax(int axis) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSoftmax"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         */
        public LogSoftmax { requireAxis(axis); }
    }
    /** Trailing-domain (x-mean(x))/sqrt(mean((x-mean(x))²)+epsilon).
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     *
     * @param normalizedShape non-null trailing shape defining each independent normalization domain
     * @param epsilon non-null finite positive stabilizer; metadata dtype follows the normalization rules on {@link NeuralOperation}
     */
    record LayerNorm(Shape normalizedShape, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
         *
         * @param normalizedShape non-null trailing shape defining each independent normalization domain
         * @param epsilon non-null finite positive stabilizer; metadata dtype follows the normalization rules on {@link NeuralOperation}
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public LayerNorm { Objects.requireNonNull(normalizedShape, "normalizedShape"); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /** Layer normalization followed by exact-normalized-shape scale and bias.
     * Operands are [x, scale, bias]; both affine shapes equal normalizedShape. Epsilon
     * matches their promoted result dtype under the {@link NeuralOperation} metadata rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     *
     * @param normalizedShape non-null trailing shape defining each independent normalization domain
     * @param epsilon non-null finite positive stabilizer with metadata dtype determined by the promoted result
     */
    record AffineLayerNorm(Shape normalizedShape, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
         *
         * @param normalizedShape non-null trailing shape defining each independent normalization domain
         * @param epsilon non-null finite positive stabilizer with metadata dtype determined by the promoted result
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public AffineLayerNorm { Objects.requireNonNull(normalizedShape, "normalizedShape"); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /** Trailing-domain x/sqrt(mean(x²)+epsilon), without centering.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     *
     * @param normalizedShape non-null trailing shape defining each independent normalization domain
     * @param epsilon non-null finite positive stabilizer; metadata dtype follows the normalization rules on {@link NeuralOperation}
     */
    record RmsNorm(Shape normalizedShape, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
         *
         * @param normalizedShape non-null trailing shape defining each independent normalization domain
         * @param epsilon non-null finite positive stabilizer; metadata dtype follows the normalization rules on {@link NeuralOperation}
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public RmsNorm { Objects.requireNonNull(normalizedShape, "normalizedShape"); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /** RMS normalization followed by exact-normalized-shape scale.
     * Operands are [x, scale], with scale shape equal to normalizedShape. Epsilon matches
     * their promoted result dtype under the {@link NeuralOperation} metadata rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     *
     * @param normalizedShape non-null trailing shape defining each independent normalization domain
     * @param epsilon non-null finite positive stabilizer with metadata dtype determined by the promoted result
     */
    record AffineRmsNorm(Shape normalizedShape, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
         *
         * @param normalizedShape non-null trailing shape defining each independent normalization domain
         * @param epsilon non-null finite positive stabilizer with metadata dtype determined by the promoted result
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public AffineRmsNorm { Objects.requireNonNull(normalizedShape, "normalizedShape"); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /** Inputs [x, scale, bias, runningMean, runningVariance]; statistics are channel vectors.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormInference"}
     *
     * @param channelAxis normalized non-negative axis identifying channels; other axes form the statistics domain
     * @param epsilon non-null finite positive stabilizer with metadata dtype determined by promotion of all five inputs; see {@link NeuralOperation}
     */
    record BatchNormInference(int channelAxis, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormInference"}
         *
         * @param channelAxis normalized non-negative axis identifying channels; other axes form the statistics domain
         * @param epsilon non-null finite positive stabilizer with metadata dtype determined by promotion of all five inputs; see {@link NeuralOperation}
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public BatchNormInference { requireAxis(channelAxis); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /**
     * Inputs [x, scale, bias, runningMean, runningVariance]. Slots are affine-normalized output,
     * next mean, next variance, saved batch mean, saved inverse standard deviation.
     * Normalization uses population variance; next variance uses unbiased sample variance.
     * Next statistics are (1-momentum)*running + momentum*batch, not mutable assignments.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormTraining"}
     *
     * @param channelAxis normalized non-negative axis identifying channels; other axes form the statistics domain
     * @param momentum non-null finite weight in [0,1] of current batch statistics; metadata dtype follows all five inputs' promoted result as specified by {@link NeuralOperation}
     * @param epsilon non-null finite positive stabilizer with the same metadata dtype rule as momentum
     */
    record BatchNormTraining(int channelAxis, ScalarValue momentum, ScalarValue epsilon) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormTraining"}
         *
         * @param channelAxis normalized non-negative axis identifying channels; other axes form the statistics domain
         * @param momentum non-null finite weight in [0,1] of current batch statistics; metadata dtype follows all five inputs' promoted result as specified by {@link NeuralOperation}
         * @param epsilon non-null finite positive stabilizer with the same metadata dtype rule as momentum
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public BatchNormTraining { requireAxis(channelAxis); Objects.requireNonNull(momentum, "momentum"); Objects.requireNonNull(epsilon, "epsilon"); }
    }
    /** Exact-shape squared differences; mean divides by all positions, including scalar count one.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMeanSquaredError"}
     *
     * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
     */
    record MeanSquaredError(LossReduction reduction) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMeanSquaredError"}
         *
         * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MeanSquaredError { Objects.requireNonNull(reduction, "reduction"); }
    }
    /**
     * Dense target-weighted max-shifted log-sum-exp loss. Zero target contributes exact positive
     * zero even for exceptional logits. Mean divides by non-class sample count, not target mass.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
     */
    record DenseCategoricalCrossEntropyWithLogits(int axis, LossReduction reduction) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public DenseCategoricalCrossEntropyWithLogits { requireAxis(axis); Objects.requireNonNull(reduction, "reduction"); }
    }
    /**
     * Exact INT32/INT64 class indices select max-shifted log-sum-exp losses. An ignore match is
     * positive zero before bounds/logit evaluation; mean divides by the non-ignored count.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
     * @param ignoreIndex non-null optional exact integral label excluded before bounds and logit evaluation
     */
    record IndexCategoricalCrossEntropyWithLogits(int axis, LossReduction reduction, Optional<ScalarValue> ignoreIndex) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param reduction non-null sample aggregation: NONE preserves per-sample losses, SUM adds them, and MEAN divides by the operation-specific sample count
         * @param ignoreIndex non-null optional exact integral label excluded before bounds and logit evaluation
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public IndexCategoricalCrossEntropyWithLogits { requireAxis(axis); Objects.requireNonNull(reduction, "reduction"); Objects.requireNonNull(ignoreIndex, "ignoreIndex"); }
    }
    /**
     * Ordered [query,key,value,optional Boolean mask], with true meaning eligible; causal masking
     * further restricts eligibility. Scores are scaled query/key contractions; weights use
     * stable maximum-shifted exponential normalization. Eligible NaN, positive-infinite
     * scores and rows of only negative-infinite scores follow ordinary softmax arithmetic,
     * without exceptional-score repair. Structurally empty rows yield positive zeros;
     * excluded score/value specials never contribute. Slot zero is weighted values;
     * optional slot one is normalized weights.
     * Pullbacks use ordinary arithmetic on eligible edges, including numeric zero probabilities
     * and cotangents; only Boolean/causal exclusions suppress nonfinite contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     *
     * @param parameters non-null attention score scale and causal-mask policy
     * @param includeWeights whether normalized attention weights are exposed as a second output
     */
    record ScaledDotProductAttention(ScaledDotProductAttentionParameters parameters, boolean includeWeights) implements NeuralOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
         *
         * @param parameters non-null attention score scale and causal-mask policy
         * @param includeWeights whether normalized attention weights are exposed as a second output
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScaledDotProductAttention { Objects.requireNonNull(parameters, "parameters"); }
    }
    private static void requireAxis(int axis) {
        if (axis < 0) throw new IllegalArgumentException("axis must be non-negative: " + axis);
    }
}
