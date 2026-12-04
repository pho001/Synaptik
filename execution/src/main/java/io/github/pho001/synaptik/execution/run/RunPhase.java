package io.github.pho001.synaptik.execution.run;

/**
 * Detached lifecycle of a synchronous training run.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public enum RunPhase {
    /**
     * Constructed, before its once-only owner loop enters.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    READY,
    /**
     * Owner loop admitted to process training or validation work.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    RUNNING,
    /**
     * Pause admitted at a safe boundary; queued exports and reads may still run.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    PAUSED,
    /**
     * Stop requested and admitted without completing the target plan.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    STOPPED,
    /**
     * All target epochs completed.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     */
    COMPLETED,
    /**
     * Completed validation exhausted the monitor's patience; best weights are not restored.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    EARLY_STOPPED,
    /**
     * Work failed; previously committed numerical/source progress is not rolled back.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    FAILED,
    /**
     * Owned session/code/state resources were released; borrowed runtime and sources remain owned by their callers.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    CLOSED
}
