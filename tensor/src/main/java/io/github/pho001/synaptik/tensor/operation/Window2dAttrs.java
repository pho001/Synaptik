package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for window extraction and overlap-add. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new Window2dAttrs(3, 3, 1, 1, 0, 0, 1, 1, false)} uses a three-sample extent on each kernel axis, unit stride and dilation with no padding. Construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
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
public record Window2dAttrs(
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
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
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
     * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
     */
    public Window2dAttrs {
        if (kernelHeight <= 0) {
            throw new IllegalArgumentException(
                    "kernelHeight must be positive: " + kernelHeight);
        }
        if (kernelWidth <= 0) {
            throw new IllegalArgumentException("kernelWidth must be positive: " + kernelWidth);
        }
        if (strideHeight <= 0) {
            throw new IllegalArgumentException(
                    "strideHeight must be positive: " + strideHeight);
        }
        if (strideWidth <= 0) {
            throw new IllegalArgumentException("strideWidth must be positive: " + strideWidth);
        }
        if (paddingHeight < 0) {
            throw new IllegalArgumentException(
                    "paddingHeight must be non-negative: " + paddingHeight);
        }
        if (paddingWidth < 0) {
            throw new IllegalArgumentException(
                    "paddingWidth must be non-negative: " + paddingWidth);
        }
        if (dilationHeight <= 0) {
            throw new IllegalArgumentException(
                    "dilationHeight must be positive: " + dilationHeight);
        }
        if (dilationWidth <= 0) {
            throw new IllegalArgumentException(
                    "dilationWidth must be positive: " + dilationWidth);
        }
    }









}
