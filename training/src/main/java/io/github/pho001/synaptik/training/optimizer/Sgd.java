package io.github.pho001.synaptik.training.optimizer;

/**
 * Ordinary SGD with momentum, optional dampening/Nesterov, and coupled L2 weight decay.
 * Coefficients are frozen into a training graph; an optional learning-rate schedule instead reads
 * its base and factor from runtime state. Raw value checkpoints require the same frozen configuration.
 * Training-step construction rounds and validates each coefficient in the canonical parameter dtype
 * (FLOAT32 for FP8 parameters); coefficients that become unusable are rejected, not substituted.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
 * @param momentum finite SGD velocity retention coefficient in [0, 1); zero disables momentum
 * @param weightDecay finite nonnegative decay coefficient; SGD/Adam couple it to the gradient, AdamW decouples it from the moments
 * @param dampening finite fraction in [0, 1] removed from subsequent SGD gradient contributions; the first momentum buffer is undampened
 * @param nesterov whether to use the Nesterov direction; requires positive momentum and zero dampening
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record Sgd(double learningRate, double momentum, double weightDecay,
                  double dampening, boolean nesterov) implements Optimizer {
    /**
     * Validates and snapshots the immutable Sgd components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
     * @param momentum finite SGD velocity retention coefficient in [0, 1); zero disables momentum
     * @param weightDecay finite nonnegative decay coefficient; SGD/Adam couple it to the gradient, AdamW decouples it from the moments
     * @param dampening finite fraction in [0, 1] removed from subsequent SGD gradient contributions; the first momentum buffer is undampened
     * @param nesterov whether to use the Nesterov direction; requires positive momentum and zero dampening
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public Sgd {
        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("learningRate must be finite and positive");
        }
        if (!Double.isFinite(momentum) || momentum < 0 || momentum >= 1) {
            throw new IllegalArgumentException("momentum must be finite and in [0, 1)");
        }
        if (!Double.isFinite(weightDecay) || weightDecay < 0) {
            throw new IllegalArgumentException("weightDecay must be finite and nonnegative");
        }
        if (!Double.isFinite(dampening) || dampening < 0 || dampening > 1) {
            throw new IllegalArgumentException("dampening must be finite and in [0, 1]");
        }
        if (nesterov && (momentum <= 0 || dampening != 0)) {
            throw new IllegalArgumentException("Nesterov requires positive momentum and zero dampening");
        }
    }

    /**
     * Creates immutable SGD settings; short overloads default dampening to zero and Nesterov to false, and the rate-only overload also disables momentum and decay.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
     * @param momentum finite SGD velocity retention coefficient in [0, 1); zero disables momentum
     * @param weightDecay finite nonnegative decay coefficient; SGD/Adam couple it to the gradient, AdamW decouples it from the moments
     */
    public Sgd(double learningRate, double momentum, double weightDecay) {
        this(learningRate, momentum, weightDecay, 0, false);
    }

    /**
     * Returns a new SGD configuration with this fraction removed from subsequent gradient contributions; first-buffer initialization is unchanged.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param value finite fraction in [0, 1] removed from subsequent SGD gradient contributions; nonzero is incompatible with Nesterov
     * @return new SGD settings retaining the rate/momentum/decay/Nesterov flag with replaced dampening
     */
    public Sgd dampening(double value) {
        return new Sgd(learningRate, momentum, weightDecay, value, nesterov);
    }

    /**
     * Returns a new SGD configuration selecting Nesterov; positive momentum and zero dampening are required.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param value whether to use the Nesterov direction; true requires positive momentum and zero dampening
     * @return new SGD settings retaining all scalar coefficients with the replaced Nesterov flag
     */
    public Sgd nesterov(boolean value) {
        return new Sgd(learningRate, momentum, weightDecay, dampening, value);
    }

    /**
     * Creates immutable SGD settings; short overloads default dampening to zero and Nesterov to false, and the rate-only overload also disables momentum and decay.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param learningRate finite positive initial step size, also validated after conversion to each selected optimizer working dtype
     */
    public Sgd(double learningRate) {
        this(learningRate, 0, 0);
    }
}
