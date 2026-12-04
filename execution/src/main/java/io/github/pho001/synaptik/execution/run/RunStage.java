package io.github.pho001.synaptik.execution.run;

/**
 * Mathematical source stage, independent of the runner lifecycle.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public enum RunStage {
    /**
     * Execute forward, selected gradients and explicit state/control updates.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     */
    TRAINING,
    /**
     * Execute read-only inference-mode metric publications on current model state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     */
    VALIDATION
}
