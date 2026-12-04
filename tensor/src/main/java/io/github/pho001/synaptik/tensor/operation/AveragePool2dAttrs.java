package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for average pooling. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new AveragePool2dAttrs(3, 3, 1, 1, 0, 0, 1, 1, false)} uses a three-sample extent on each kernel axis, unit stride and dilation with no padding. Construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
 *
 * @param kernelHeight positive number of kernel samples along height, before dilation
 * @param kernelWidth positive number of kernel samples along width, before dilation
 * @param strideHeight positive displacement between adjacent window starts along height
 * @param strideWidth positive displacement between adjacent window starts along width
 * @param paddingHeight non-negative number of padded coordinates on each side along height
 * @param paddingWidth non-negative number of padded coordinates on each side along width
 * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
 * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
 * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
 */
public record AveragePool2dAttrs(
        long kernelHeight,
        long kernelWidth,
        long strideHeight,
        long strideWidth,
        long paddingHeight,
        long paddingWidth,
        long dilationHeight,
        long dilationWidth,
        boolean ceilMode) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
     *
     * @param kernelHeight positive number of kernel samples along height, before dilation
     * @param kernelWidth positive number of kernel samples along width, before dilation
     * @param strideHeight positive displacement between adjacent window starts along height
     * @param strideWidth positive displacement between adjacent window starts along width
     * @param paddingHeight non-negative number of padded coordinates on each side along height
     * @param paddingWidth non-negative number of padded coordinates on each side along width
     * @param dilationHeight positive spacing between adjacent kernel samples along height; one means contiguous samples
     * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
     * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
     */
    public AveragePool2dAttrs {
        requirePositive(kernelHeight, "kernelHeight");
        requirePositive(kernelWidth, "kernelWidth");
        requirePositive(strideHeight, "strideHeight");
        requirePositive(strideWidth, "strideWidth");
        requireNonNegative(paddingHeight, "paddingHeight");
        requireNonNegative(paddingWidth, "paddingWidth");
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
