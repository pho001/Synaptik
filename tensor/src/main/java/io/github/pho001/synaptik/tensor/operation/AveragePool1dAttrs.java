package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for average pooling. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new AveragePool1dAttrs(3, 1, 0, 1, false)} uses a three-sample extent on each kernel axis, unit stride and dilation with no padding. Construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool1d"}
 *
 * @param kernelWidth positive number of kernel samples along width, before dilation
 * @param strideWidth positive displacement between adjacent window starts along width
 * @param paddingWidth non-negative number of padded coordinates on each side along width
 * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
 * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
 */
public record AveragePool1dAttrs(
        long kernelWidth,
        long strideWidth,
        long paddingWidth,
        long dilationWidth,
        boolean ceilMode) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool1d"}
     *
     * @param kernelWidth positive number of kernel samples along width, before dilation
     * @param strideWidth positive displacement between adjacent window starts along width
     * @param paddingWidth non-negative number of padded coordinates on each side along width
     * @param dilationWidth positive spacing between adjacent kernel samples along width; one means contiguous samples
     * @param ceilMode whether output-window counting uses ceiling rather than floor, excluding starts entirely in right padding
     */
    public AveragePool1dAttrs {
        requirePositive(kernelWidth, "kernelWidth");
        requirePositive(strideWidth, "strideWidth");
        requireNonNegative(paddingWidth, "paddingWidth");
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
