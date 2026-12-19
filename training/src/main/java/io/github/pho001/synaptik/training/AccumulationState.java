package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.internal.StatePaths;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.lang.foreign.ValueLayout;
import java.util.Objects;

/**
 * Detached, exact accepted-update and pending-microbatch counts; gradients are summed, not averaged.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
 * @param optimizerUpdates nonnegative number of accepted optimizer applications
 * @param pendingBatches nonnegative number of microbatches represented by persisted pending SUM gradients
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record AccumulationState(long optimizerUpdates, long pendingBatches) {
    /** Reserved INT64 scalar state path counting microbatches in the pending SUM-gradient buffers. */
    public static final String PENDING_STATE = StatePaths.PENDING;

    /**
     * Validates and snapshots the immutable AccumulationState components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @param optimizerUpdates nonnegative number of accepted optimizer applications
     * @param pendingBatches nonnegative number of microbatches represented by persisted pending SUM gradients
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public AccumulationState {
        if (optimizerUpdates < 0 || pendingBatches < 0) {
            throw new IllegalArgumentException("accumulation counts must be nonnegative");
        }
    }

    /**
     * Constructs the generated SUM-gradient slot name for one exact selected parameter path.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @param parameter exact selected parameter path used to construct its generated gradient-state name
     * @return the reserved SUM-gradient slot path for the supplied selected parameter
     */
    public static String gradientState(String parameter) {
        Objects.requireNonNull(parameter, "parameter");
        if (parameter.isBlank()) throw new IllegalArgumentException("parameter must not be blank");
        return StatePaths.accumulatedGradient(parameter);
    }

    /**
     * Reads the matching accepted optimizer-update count and pending SUM-gradient count from detached full training state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @param state detached complete named values containing the scalar slots required by this inspection
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return validated accepted-update and pending SUM-gradient batch counts
     */
    public static AccumulationState from(StateSnapshot state, Optimizer optimizer) {
        Objects.requireNonNull(state, "state");
        return new AccumulationState(read(state, LearningRateState.stepState(optimizer)), read(state, PENDING_STATE));
    }

    private static long read(StateSnapshot state, String name) {
        var entry = state.schema().entry(name);
        if (entry.role() != StateRole.BUFFER
                || !entry.descriptor().equals(new TensorDescriptor(DataType.INT64, Shape.scalar()))) {
            throw new IllegalArgumentException("Invalid accumulation state descriptor: " + name);
        }
        return state.data(name).get(ValueLayout.JAVA_LONG_UNALIGNED, 0);
    }
}
