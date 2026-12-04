package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.runtime.DeviceBuffer;

import java.util.List;

/**
 * Owns only this step's publications. Closing it never closes the session's claimed next state.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class TrainingResult implements AutoCloseable {
    private final StatefulResult publications;
    private final int learningRateOffset;
    private final int accumulationOffset;
    private final int optimizerUpdatesOffset;

    TrainingResult(StatefulResult publications, int learningRateOffset, int accumulationOffset,
                   int optimizerUpdatesOffset) {
        this.learningRateOffset = learningRateOffset;
        this.accumulationOffset = accumulationOffset;
        this.optimizerUpdatesOffset = optimizerUpdatesOffset;
        this.publications = publications;
    }

    /**
     * Borrows the pre-update scalar loss; readback is explicit via the buffer transfer APIs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return the borrowed pre-update scalar loss buffer; close the result, not this borrowed accessor separately
     */
    public DeviceBuffer loss() { return publications.outputs().getFirst(); }

    /**
     * Borrows all publications in ABI order: objective, metric pairs, then optional control telemetry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return the borrowed ordered objective/metric/control publication buffers owned by this result
     */
    public List<DeviceBuffer> outputs() { return publications.outputs(); }

    /**
     * Reports whether the optional runtime learning-rate factor telemetry is available.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return true when next-update factor telemetry was configured
     */
    public boolean hasLearningRate() { return learningRateOffset >= 0; }

    /**
     * Reports whether pending SUM-gradient batch telemetry is available.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return true when pending-gradient telemetry was configured
     */
    public boolean hasAccumulation() { return accumulationOffset >= 0; }

    /**
     * Borrows the committed INT64 number of pending SUM-gradient batches.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return the borrowed committed INT64 pending-gradient microbatch scalar
     */
    public DeviceBuffer pendingGradientBatches() {
        if (!hasAccumulation()) throw new IllegalStateException("Gradient accumulation was not configured");
        return outputs().get(accumulationOffset);
    }

    /**
     * Reports whether an accepted optimizer-update counter was published.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return true when accepted-update telemetry is available
     */
    public boolean hasOptimizerUpdates() { return optimizerUpdatesOffset >= 0; }

    /**
     * Borrows the next accepted update's FLOAT64 schedule factor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return the borrowed FLOAT64 schedule factor for the next accepted optimizer update
     */
    public DeviceBuffer learningRateFactor() {
        requireLearningRate();
        return outputs().get(learningRateOffset);
    }

    /**
     * Borrows the committed INT64 accepted optimizer update count.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return the borrowed INT64 number of accepted optimizer applications
     */
    public DeviceBuffer optimizerUpdates() {
        if (!hasOptimizerUpdates()) throw new IllegalStateException("Optimizer update telemetry was not configured");
        return outputs().get(optimizerUpdatesOffset);
    }

    private void requireLearningRate() {
        if (!hasLearningRate()) throw new IllegalStateException("No runtime learning rate was configured");
    }

    /**
     * Reports whether this lease is closed or its borrowed runtime is unavailable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return true when this lease is closed or its borrowed runtime has closed
     */
    public boolean isClosed() { return publications.isClosed(); }

    /**
     * Releases this result's publication buffers idempotently, not the next state already claimed by the session or the borrowed runtime.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     */
    @Override public void close() { publications.close(); }
}
