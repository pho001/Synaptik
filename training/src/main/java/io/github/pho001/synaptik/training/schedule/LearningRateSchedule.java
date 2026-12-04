package io.github.pho001.synaptik.training.schedule;

/**
 * Frozen policy for the next accepted optimizer update, independent of the runtime base rate.
 *
 * <p>Factors are computed in native graph arithmetic using accepted optimizer applications, not source batches or accumulation-only microbatches. The runtime F64 base is independently editable. Warmup/cosine uses one-based next-update indexing, a clamped phase and a terminal ratio floor; configuration does not encode Java callbacks for each step.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public sealed interface LearningRateSchedule {
    /**
     * Returns the next-update factor seed: reciprocal warmup length for nonzero warmup, otherwise one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return the initial next-update factor, one or reciprocal nonzero warmup length
     */
    double initialFactor();

    /**
     * Creates a frozen native schedule whose factor is always one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return a frozen constant-one native factor policy
     */
    static Constant constant() { return new Constant(); }

    /**
     * Creates an accepted-update-indexed linear-warmup/cosine factor policy with zero terminal floor by default.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param warmupSteps number of initial accepted optimizer updates using a linearly increasing factor; zero disables warmup
     * @param totalSteps schedule horizon in accepted optimizer updates, at least two and greater than warmupSteps
     * @return a frozen accepted-update warmup/cosine policy with zero floor ratio
     */
    static WarmupCosine warmupCosine(long warmupSteps, long totalSteps) {
        return new WarmupCosine(warmupSteps, totalSteps, 0);
    }

    /**
     * Creates the immutable configuration described by this record's components.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     */
    record Constant() implements LearningRateSchedule {
        /**
         * Returns the next-update factor seed: reciprocal warmup length for nonzero warmup, otherwise one.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
         * @return the initial next-update factor, one or reciprocal nonzero warmup length
         */
        @Override public double initialFactor() { return 1; }
    }

    /**
     * Creates a frozen accepted-update warmup/cosine policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param warmupSteps number of initial accepted optimizer updates using a linearly increasing factor; zero disables warmup
     * @param totalSteps schedule horizon in accepted optimizer updates, at least two and greater than warmupSteps
     * @param minRatio finite terminal cosine factor in [0, 1], relative to the runtime base rate
     */
    record WarmupCosine(long warmupSteps, long totalSteps, double minRatio) implements LearningRateSchedule {
        /**
         * Validates and snapshots the immutable WarmupCosine components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
         * @param warmupSteps number of initial accepted optimizer updates using a linearly increasing factor; zero disables warmup
         * @param totalSteps schedule horizon in accepted optimizer updates, at least two and greater than warmupSteps
         * @param minRatio finite terminal cosine factor in [0, 1], relative to the runtime base rate
         * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
         */
        public WarmupCosine {
            if (totalSteps < 2 || warmupSteps < 0 || warmupSteps >= totalSteps) {
                throw new IllegalArgumentException("Require 0 <= warmupSteps < totalSteps and totalSteps >= 2");
            }
            if (!Double.isFinite(minRatio) || minRatio < 0 || minRatio > 1) {
                throw new IllegalArgumentException("minRatio must be finite and in [0, 1]");
            }
        }

        /**
         * Returns a new cosine policy with the supplied terminal factor in [0, 1].
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
         * @param value finite terminal schedule factor in [0, 1]
         * @return a new warmup/cosine policy retaining its horizon and replacing the floor ratio
         */
        public WarmupCosine minRatio(double value) {
            return new WarmupCosine(warmupSteps, totalSteps, value);
        }

        /**
         * Returns the next-update factor seed: reciprocal warmup length for nonzero warmup, otherwise one.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
         * @return the initial next-update factor, one or reciprocal nonzero warmup length
         */
        @Override public double initialFactor() { return warmupSteps > 0 ? 1.0 / warmupSteps : 1; }
    }
}
