package io.github.pho001.synaptik.tensor.operation;

import java.util.List;

/** Logical linear algebra; physical layouts and execution algorithms are planned separately.
 * <p>These records describe logical products, matrix determinants and diagonals independently of storage order. Descriptor inference is available through {@link LinearInference}.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var matmul = new LinearOperation.Matmul();
 * // FLOAT32 [2,3] multiplied by FLOAT32 [3,4] gives FLOAT32 [2,4].
 * var outer = new LinearOperation.Contract(java.util.List.of(), java.util.List.of());
 * // FLOAT32 [2] contracted with FLOAT32 [3] over no axes gives [2,3].
 * }</pre>
 */
public sealed interface LinearOperation extends Operation {
    /**
     * Vector, matrix or batched matrix multiplication with same-category numeric promotion.
     * The final left axis contracts with the final vector or penultimate matrix right axis.
     * Leading batches broadcast right-aligned. Integral arithmetic is modular at promoted width;
     * an empty contraction produces typed positive zero. Floating contractions use native backend
     * reduction order and working precision, with default operand precision and no prescribed
     * accumulation algorithm; low floating inputs do not promise FLOAT32 accumulation. Results
     * retain the promoted dtype, and FLOAT64 never permits DAZ/FTZ.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMatmul"}
     *
     */
    record Matmul() implements LinearOperation {
    }

    /**
     * Fixed-length transform of packed FLOAT64 samples shaped [..., samples, components].
     * Full transforms accept one or two components. RFFT consumes one and IRFFT produces one.
     * Inverse transforms include division by the transform length.
     * @param length positive length of the full transform
     * @param inverse whether to apply the inverse transform
     * @param onesided whether to consume or produce the nonnegative frequency bins only
     */
    record Fourier(long length, boolean inverse, boolean onesided) implements LinearOperation {
        public Fourier {
            if (length < 1) throw new IllegalArgumentException("FFT length must be positive");
        }
    }

    /**
     * Ordinary pairwise tensor contraction without batch axes, using {@link Matmul}'s numeric
     * promotion and arithmetic. Each left axis is paired with the right axis at the same list
     * position; negative axes count from the corresponding input's end. Axes must be unique on
     * each side, and paired static extents must agree. Results retain uncontracted left axes,
     * then uncontracted right axes, in their original order. Empty axis lists form an outer
     * product, including scalar multiplication; an empty contracted extent produces typed zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="contractInference"}
     *
     * @param leftAxes left contraction axes, paired positionally with rightAxes; negative axes count from the end
     * @param rightAxes right contraction axes, paired positionally with leftAxes; negative axes count from the end
     */
    record Contract(List<Integer> leftAxes, List<Integer> rightAxes) implements LinearOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="contractInference"}
         *
         * @param leftAxes left contraction axes, paired positionally with rightAxes; negative axes count from the end
         * @param rightAxes right contraction axes, paired positionally with leftAxes; negative axes count from the end
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public Contract {
            leftAxes = List.copyOf(leftAxes);
            rightAxes = List.copyOf(rightAxes);
            if (leftAxes.size() != rightAxes.size()) {
                throw new IllegalArgumentException("contract axis counts must match: left="
                        + leftAxes.size() + ", right=" + rightAxes.size());
            }
        }
    }

    /** Determinant of each square matrix in the two trailing axes of a floating tensor; det(0 × 0) is one. */
    record Determinant() implements LinearOperation {}

    /**
     * Takes the diagonal of two equally sized axes, retaining the first axis and removing the second.
     * @param firstAxis retained axis, negative indices count from the end
     * @param secondAxis removed axis, distinct from the retained axis
     */
    record Diagonal(int firstAxis, int secondAxis) implements LinearOperation {}

}
