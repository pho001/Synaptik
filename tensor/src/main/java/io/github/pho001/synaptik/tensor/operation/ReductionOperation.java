package io.github.pho001.synaptik.tensor.operation;

import java.util.List;
import java.util.Objects;

/** Typed aggregate, statistical, scan and stable ordering operations.
 * <p>Axis lists define mathematical contributor domains, not an execution traversal order. The canonical single-axis descriptors use non-negative axes. List-valued metadata is copied; rank bounds and dtype rules are checked by {@link ReductionInference}. Masked reductions remove the selected axis and require the mask to broadcast exactly to the input. Sort and top-k expose values before indices; argsort exposes only indices.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var mean = new ReductionOperation.Mean(java.util.List.of(1), true);
 * // FLOAT32 [[1,2,3],[4,5,6]], shape [2,3], yields [[2],[5]], [2,1].
 * var top = new ReductionOperation.TopK(1, 2, true, true);
 * // On the same input: values [[3,2],[6,5]], INT64 indices [[2,1],[2,1]].
 * }</pre>
 */
public sealed interface ReductionOperation extends Operation {
    /**
     * Reduces across concrete normalized axes, retaining the input dtype. MIN and MAX also accept BOOL.
     * With no axes the formula acts on singleton contributor domains.
     * @param axes normalized axes selecting the domain
     * @param kind reduction formula
     * @param keepDimensions whether to retain each reduced axis with extent one
     */
    record Reduce(List<Integer> axes, Operation.ReduceKind kind, boolean keepDimensions) implements ReductionOperation {
        public Reduce {
            axes = List.copyOf(axes);
            Objects.requireNonNull(kind, "kind");
        }
    }

    /**
     * Arithmetic mean across the selected floating reduction domain, retaining the input dtype.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record Mean(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Mean { axes = List.copyOf(axes); }
    }
    /**
     * Product across selected numeric axes; an empty product uses the multiplicative identity.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record Prod(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Prod { axes = List.copyOf(axes); }
    }
    /**
     * Minimum across selected numeric axes, with the output axes determined by keepDimensions.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record Min(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Min { axes = List.copyOf(axes); }
    }
    /**
     * Maximum across selected numeric axes, with the output axes determined by keepDimensions.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record Max(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Max { axes = List.copyOf(axes); }
    }
    /**
     * Conjunction across selected BOOL axes; the result remains BOOL.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record All(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public All { axes = List.copyOf(axes); }
    }
    /**
     * Disjunction across selected BOOL axes; the result remains BOOL.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record Any(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Any { axes = List.copyOf(axes); }
    }
    /**
     * Named floating log(sum(exp(x))) reduction; the descriptor specifies the domain, not a particular rounded decomposition.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record LogSumExp(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public LogSumExp { axes = List.copyOf(axes); }
    }
    /**
     * Sum of absolute magnitudes over the selected floating axes.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record L1Norm(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public L1Norm { axes = List.copyOf(axes); }
    }
    /**
     * Euclidean norm, mathematically sqrt(sum(x*x)), over the selected floating axes.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     */
    record L2Norm(List<Integer> axes, boolean keepDimensions) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public L2Norm { axes = List.copyOf(axes); }
    }
    /**
     * Floating squared-deviation statistic whose divisor is contributor count minus correction.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     * @param correction non-negative amount subtracted from the reduction contributor count in the variance divisor
     */
    record Variance(List<Integer> axes, boolean keepDimensions, long correction) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @param correction non-negative amount subtracted from the reduction contributor count in the variance divisor
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Variance { axes = List.copyOf(axes); }
    }
    /**
     * Square root of the corrected floating variance over the selected axes.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     * @param correction non-negative amount subtracted from the reduction contributor count in the variance divisor
     */
    record StandardDeviation(List<Integer> axes, boolean keepDimensions, long correction) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @param correction non-negative amount subtracted from the reduction contributor count in the variance divisor
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public StandardDeviation { axes = List.copyOf(axes); }
    }
    /**
     * Sum along one axis using a broadcast-compatible BOOL mask; false positions are excluded contributors.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record MaskedSum(int axis) implements ReductionOperation {}
    /**
     * Mean along one axis using a broadcast-compatible BOOL mask; only true positions count in the divisor.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record MaskedMean(int axis) implements ReductionOperation {}
    /**
     * INT64 indices of minimum values along one axis, resolving equal extrema with the supplied tie policy.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     * @param tiePolicy non-null rule for choosing among equally ordered extrema
     */
    record ArgMin(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @param tiePolicy non-null rule for choosing among equally ordered extrema
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ArgMin { Objects.requireNonNull(tiePolicy, "tiePolicy"); }
    }
    /**
     * INT64 indices of maximum values along one axis, resolving equal extrema with the supplied tie policy.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
     * @param tiePolicy non-null rule for choosing among equally ordered extrema
     */
    record ArgMax(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy) implements ReductionOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param keepDimensions whether each reduced axis is retained with extent one instead of being removed
         * @param tiePolicy non-null rule for choosing among equally ordered extrema
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ArgMax { Objects.requireNonNull(tiePolicy, "tiePolicy"); }
    }
    /**
     * Cumulative sum along an axis. For [1,2,3], inclusive forward results are [1,3,6]; exclusive results are [0,1,3].
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumSum"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param exclusive whether the current element is excluded and the identity starts each scan
     * @param reverse whether traversal proceeds from the final logical time or axis coordinate toward zero
     */
    record CumSum(int axis, boolean exclusive, boolean reverse) implements ReductionOperation {}
    /**
     * Cumulative product along an axis. For [2,3,4], inclusive forward results are [2,6,24]; exclusive results are [1,2,6].
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumProd"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param exclusive whether the current element is excluded and the identity starts each scan
     * @param reverse whether traversal proceeds from the final logical time or axis coordinate toward zero
     */
    record CumProd(int axis, boolean exclusive, boolean reverse) implements ReductionOperation {}
    /** Stable values and their saved source permutation, in that order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSort"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param descending whether larger values precede smaller values along the selected axis
     */
    record Sort(int axis, boolean descending) implements ReductionOperation {}
    /**
     * Stable ordering permutation along an axis, returned as INT64 source indices rather than sorted values.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgsort"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param descending whether larger values precede smaller values along the selected axis
     */
    record Argsort(int axis, boolean descending) implements ReductionOperation {}
    /**
     * Selects k extrema along an axis, returning values followed by INT64 source indices.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTopK"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param k non-negative number of selected positions, no larger than the selected static extent
     * @param largest whether to select largest values rather than smallest values
     * @param sorted whether selected values must be returned in value order
     */
    record TopK(int axis, long k, boolean largest, boolean sorted) implements ReductionOperation {}
}
