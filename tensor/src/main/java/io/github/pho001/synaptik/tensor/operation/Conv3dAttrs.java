package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for convolution. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1)} uses unit stride and dilation with no padding. Construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
 *
 * @param strideDepth positive displacement between adjacent window starts along depth
 * @param strideHeight positive displacement between adjacent window starts along height
 * @param strideWidth positive displacement between adjacent window starts along width
 * @param paddingDepth non-negative number of padded coordinates on each side along depth
 * @param paddingHeight non-negative number of padded coordinates on each side along height
 * @param paddingWidth non-negative number of padded coordinates on each side along width
 * @param dilationDepth positive spacing between adjacent kernel samples along depth; one means contiguous samples
 * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
 * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
 * @param groups positive number of independent channel groups; input/kernel divisibility is checked during inference
 */
public record Conv3dAttrs(
        long strideDepth,
        long strideHeight,
        long strideWidth,
        long paddingDepth,
        long paddingHeight,
        long paddingWidth,
        long dilationDepth,
        long dilationHeight,
        long dilationWidth,
        long groups) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     *
     * @param strideDepth positive displacement between adjacent window starts along depth
     * @param strideHeight positive displacement between adjacent window starts along height
     * @param strideWidth positive displacement between adjacent window starts along width
     * @param paddingDepth non-negative number of padded coordinates on each side along depth
     * @param paddingHeight non-negative number of padded coordinates on each side along height
     * @param paddingWidth non-negative number of padded coordinates on each side along width
     * @param dilationDepth positive spacing between adjacent kernel samples along depth; one means contiguous samples
     * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
     * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
     * @param groups positive number of independent channel groups; input/kernel divisibility is checked during inference
     */
    public Conv3dAttrs {
        requirePositive(strideDepth, "strideDepth");
        requirePositive(strideHeight, "strideHeight");
        requirePositive(strideWidth, "strideWidth");
        requireNonNegative(paddingDepth, "paddingDepth");
        requireNonNegative(paddingHeight, "paddingHeight");
        requireNonNegative(paddingWidth, "paddingWidth");
        requirePositive(dilationDepth, "dilationDepth");
        requirePositive(dilationHeight, "dilationHeight");
        requirePositive(dilationWidth, "dilationWidth");
        requirePositive(groups, "groups");
    }

    /**
     * Returns convolution geometry with unit stride and dilation, zero padding and one channel group. This preserves spatial extent only when the kernel itself has extent one.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="convolutionDefaults"}
     *
     * @return immutable default convolution attributes
     */
    public static Conv3dAttrs defaults() {
        return new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1);
    }

    private static void requirePositive(long value, String name) {
        if (value <= 0) {
            throw new IllegalArgumentException(name + " must be positive: " + value);
        }
    }

    private static void requireNonNegative(long value, String name) {
        if (value < 0) {
            throw new IllegalArgumentException(name + " must be non-negative: " + value);
        }
    }
}
