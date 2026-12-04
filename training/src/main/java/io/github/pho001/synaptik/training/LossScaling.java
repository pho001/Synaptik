package io.github.pho001.synaptik.training;

/**
 * Dynamic on-device loss scaling policy. Values and finite-step counts are checkpointed as state;
 * this configuration belongs to the graph and must match when resuming a checkpoint.
 * Scaling cannot repair values that already overflowed during the forward pass.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 * @param initialScale finite positive initial multiplier applied to the loss before differentiation
 * @param growthInterval positive number of accepted finite applying steps before attempting scale growth
 * @param growthFactor finite multiplier greater than one used for scale growth, bounded by maxScale
 * @param backoffFactor finite multiplier in (0, 1) applied after nonfinite selected gradients, bounded by minScale
 * @param minScale finite positive lower bound for dynamic loss scaling
 * @param maxScale finite positive upper bound for dynamic loss scaling
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record LossScaling(float initialScale, int growthInterval, float growthFactor,
                          float backoffFactor, float minScale, float maxScale) {
    /**
     * Validates and snapshots the immutable LossScaling components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param initialScale finite positive initial multiplier applied to the loss before differentiation
     * @param growthInterval positive number of accepted finite applying steps before attempting scale growth
     * @param growthFactor finite multiplier greater than one used for scale growth, bounded by maxScale
     * @param backoffFactor finite multiplier in (0, 1) applied after nonfinite selected gradients, bounded by minScale
     * @param minScale finite positive lower bound for dynamic loss scaling
     * @param maxScale finite positive upper bound for dynamic loss scaling
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public LossScaling {
        if (!Float.isFinite(initialScale) || initialScale <= 0
                || !Float.isFinite(minScale) || minScale <= 0
                || !Float.isFinite(maxScale) || maxScale <= 0
                || minScale > initialScale || initialScale > maxScale) {
            throw new IllegalArgumentException("scales must be finite, positive, and minScale <= initialScale <= maxScale");
        }
        if (growthInterval <= 0) {
            throw new IllegalArgumentException("growthInterval must be positive");
        }
        if (!Float.isFinite(growthFactor) || growthFactor <= 1) {
            throw new IllegalArgumentException("growthFactor must be finite and greater than one");
        }
        if (!Float.isFinite(backoffFactor) || backoffFactor <= 0 || backoffFactor >= 1) {
            throw new IllegalArgumentException("backoffFactor must be finite and in (0, 1)");
        }
    }

    /**
     * Returns the default scale policy: initial 65536, interval 2000, growth 2, backoff .5, bounds 1 through 16777216.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return the default immutable dynamic scaling policy
     */
    public static LossScaling dynamic() {
        return new LossScaling(65536f, 2000, 2f, 0.5f, 1f, 16777216f);
    }
}
