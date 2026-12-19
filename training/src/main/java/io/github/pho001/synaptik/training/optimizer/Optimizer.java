package io.github.pho001.synaptik.training.optimizer;

/**
 * Frozen optimizer configuration. An optional learning-rate schedule seeds runtime base/factor
 * state from this configuration; raw value checkpoint continuation requires the same frozen graph.
 *
 * <p>Java scalar validation is followed by working-dtype coefficient validation when a step is captured. An epsilon rounding to zero or beta rounding to one rejects instead of being silently substituted. SGD and Adam couple decay to the gradient; AdamW decouples it. F16/BF16/F32/F64 use their canonical parameter dtype; FP8 uses F32 working/master state.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public sealed interface Optimizer permits Sgd, AdamW, Adam {
    /**
     * Returns the frozen positive initial step size. A configured native schedule seeds its runtime
     * base from this number; this accessor does not download the current effective learning rate.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return the configured finite positive initial step size
     */
    double learningRate();

    /**
     * Returns the frozen decay coefficient; whether it is coupled or decoupled is determined by the optimizer algorithm.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return the configured finite nonnegative decay coefficient
     */
    double weightDecay();
}
