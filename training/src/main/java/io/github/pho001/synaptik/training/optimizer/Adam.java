package io.github.pho001.synaptik.training.optimizer;

/**
 * Adam with bias-corrected moments, epsilon outside the square root, and coupled L2 decay.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
 * @param beta1 finite first-moment retention coefficient in [0, 1), also required to remain usable after working-dtype rounding
 * @param beta2 finite second-moment retention coefficient in [0, 1), also required to remain usable after working-dtype rounding
 * @param epsilon finite positive denominator stabilizer added outside the square root; must remain nonzero after working-dtype rounding
 * @param weightDecay finite nonnegative decay coefficient; SGD/Adam couple it to the gradient, AdamW decouples it from the moments
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record Adam(double learningRate, double beta1, double beta2, double epsilon,
                   double weightDecay) implements Optimizer {
    /**
     * Validates and snapshots the immutable Adam components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
     * @param beta1 finite first-moment retention coefficient in [0, 1), also required to remain usable after working-dtype rounding
     * @param beta2 finite second-moment retention coefficient in [0, 1), also required to remain usable after working-dtype rounding
     * @param epsilon finite positive denominator stabilizer added outside the square root; must remain nonzero after working-dtype rounding
     * @param weightDecay finite nonnegative decay coefficient; SGD/Adam couple it to the gradient, AdamW decouples it from the moments
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public Adam {
        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("learningRate must be finite and positive");
        }
        if (!Double.isFinite(beta1) || beta1 < 0 || beta1 >= 1) {
            throw new IllegalArgumentException("beta1 must be finite and in [0, 1)");
        }
        if (!Double.isFinite(beta2) || beta2 < 0 || beta2 >= 1) {
            throw new IllegalArgumentException("beta2 must be finite and in [0, 1)");
        }
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new IllegalArgumentException("epsilon must be finite and positive");
        }
        if (!Double.isFinite(weightDecay) || weightDecay < 0) {
            throw new IllegalArgumentException("weightDecay must be finite and nonnegative");
        }
    }
}
