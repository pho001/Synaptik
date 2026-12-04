package io.github.pho001.synaptik.training;

/**
 * SUM-gradient accumulation protocol. Runtime IDs are part of the frozen graph ABI.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public enum GradientMode {
    /**
     * Ignore old pending sums, apply this microbatch's gradient, and clear pending state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     */
    RESET_AND_STEP(0),
    /**
     * Add this microbatch to persistent SUM gradients without an optimizer application.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     */
    ACCUMULATE(1),
    /**
     * Add this microbatch, apply the complete SUM once, and clear pending state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     */
    ACCUMULATE_AND_STEP(2);

    private final int runtimeId;

    GradientMode(int runtimeId) { this.runtimeId = runtimeId; }

    /**
     * Returns the stable synthetic graph-control encoding: reset-and-step 0, accumulate 1, accumulate-and-step 2.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @return 0 for RESET_AND_STEP, 1 for ACCUMULATE, or 2 for ACCUMULATE_AND_STEP
     */
    public int runtimeId() { return runtimeId; }
}
