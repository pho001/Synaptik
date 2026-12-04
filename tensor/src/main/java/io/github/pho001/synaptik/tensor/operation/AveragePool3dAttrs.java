package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for average pooling. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new AveragePool3dAttrs(3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, false)} uses a three-sample extent on each kernel axis, unit stride and dilation with no padding. Geometry construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
 *
 * @param kernelDepth positive number of kernel samples along depth, before dilation
 * @param kernelHeight positive number of kernel samples along height, before dilation
 * @param kernelWidth positive number of kernel samples along width, before dilation
 * @param strideDepth positive displacement between adjacent window starts along depth
 * @param strideHeight positive displacement between adjacent window starts along height
 * @param strideWidth positive displacement between adjacent window starts along width
 * @param paddingDepth non-negative number of padded coordinates on each side along depth
 * @param paddingHeight non-negative number of padded coordinates on each side along height
 * @param paddingWidth non-negative number of padded coordinates on each side along width
 * @param dilationDepth positive spacing between adjacent kernel samples along depth; one means contiguous samples
 * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
 * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
 * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
 */
public record AveragePool3dAttrs(
        long kernelDepth,
        long kernelHeight,
        long kernelWidth,
        long strideDepth,
        long strideHeight,
        long strideWidth,
        long paddingDepth,
        long paddingHeight,
        long paddingWidth,
        long dilationDepth,
        long dilationHeight,
        long dilationWidth,
        boolean ceilMode) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
     *
     * @param kernelDepth positive number of kernel samples along depth, before dilation
     * @param kernelHeight positive number of kernel samples along height, before dilation
     * @param kernelWidth positive number of kernel samples along width, before dilation
     * @param strideDepth positive displacement between adjacent window starts along depth
     * @param strideHeight positive displacement between adjacent window starts along height
     * @param strideWidth positive displacement between adjacent window starts along width
     * @param paddingDepth non-negative number of padded coordinates on each side along depth
     * @param paddingHeight non-negative number of padded coordinates on each side along height
     * @param paddingWidth non-negative number of padded coordinates on each side along width
     * @param dilationDepth positive spacing between adjacent kernel samples along depth; one means contiguous samples
     * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
     * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
     * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
     */
    public AveragePool3dAttrs {
        requirePositive(kernelDepth, "kernelDepth");
        requirePositive(kernelHeight, "kernelHeight");
        requirePositive(kernelWidth, "kernelWidth");
        requirePositive(strideDepth, "strideDepth");
        requirePositive(strideHeight, "strideHeight");
        requirePositive(strideWidth, "strideWidth");
        requireNonNegative(paddingDepth, "paddingDepth");
        requireNonNegative(paddingHeight, "paddingHeight");
        requireNonNegative(paddingWidth, "paddingWidth");
        requirePositive(dilationDepth, "dilationDepth");
        requirePositive(dilationHeight, "dilationHeight");
        requirePositive(dilationWidth, "dilationWidth");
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
