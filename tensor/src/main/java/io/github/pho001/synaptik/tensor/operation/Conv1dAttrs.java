package io.github.pho001.synaptik.tensor.operation;


/**
 * Immutable spatial geometry for convolution. Padding is symmetric on both sides of each spatial axis; dilation spaces adjacent kernel samples, while stride spaces window starts. <p>For example, {@code new Conv1dAttrs(1, 0, 1, 1)} uses unit stride and dilation with no padding. Construction does not inspect tensor shapes or execute an operation.</p>
 *
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
 *
 * @param stride positive spatial displacement between successive convolution windows
 * @param padding non-negative symmetric padding on each side of the spatial axis
 * @param dilation positive spacing between kernel samples; one means adjacent coordinates
 * @param groups positive number of independent channel groups; input/kernel divisibility is checked during inference
 */
public record Conv1dAttrs(long stride, long padding, long dilation, long groups) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
     *
     * @param stride positive spatial displacement between successive convolution windows
     * @param padding non-negative symmetric padding on each side of the spatial axis
     * @param dilation positive spacing between kernel samples; one means adjacent coordinates
     * @param groups positive number of independent channel groups; input/kernel divisibility is checked during inference
     */
    public Conv1dAttrs {
        requirePositive(stride, "stride");
        requireNonNegative(padding, "padding");
        requirePositive(dilation, "dilation");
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
    public static Conv1dAttrs defaults() {
        return new Conv1dAttrs(1, 0, 1, 1);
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
