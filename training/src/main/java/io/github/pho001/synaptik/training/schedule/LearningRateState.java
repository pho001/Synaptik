package io.github.pho001.synaptik.training.schedule;

import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.Sgd;
import java.lang.foreign.ValueLayout;
import java.util.Objects;

/**
 * Detached exact scalar state describing the next optimizer update.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 * @param updates nonnegative number of accepted optimizer applications, not source batches
 * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
 * @param factor finite multiplier in [0, 1] for the next accepted optimizer update
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
public record LearningRateState(long updates, double baseRate, double factor) {
    /** Reserved FLOAT64 scalar state path for the mutable runtime base learning rate. */
    public static final String BASE_STATE = "training/learning_rate/base";
    /** Reserved FLOAT64 scalar state path for the factor used by the next accepted optimizer update. */
    public static final String FACTOR_STATE = "training/learning_rate/factor";

    /**
     * Validates and snapshots the immutable LearningRateState components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param updates nonnegative number of accepted optimizer applications, not source batches
     * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
     * @param factor finite multiplier in [0, 1] for the next accepted optimizer update
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public LearningRateState {
        if (updates < 0) throw new IllegalArgumentException("updates must be nonnegative");
        if (!Double.isFinite(baseRate) || baseRate < 0) {
            throw new IllegalArgumentException("baseRate must be finite and nonnegative");
        }
        if (!Double.isFinite(factor) || factor < 0 || factor > 1) {
            throw new IllegalArgumentException("factor must be finite and in [0, 1]");
        }
    }

    /**
     * Returns runtime base times schedule factor without mutating either scalar.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @return baseRate multiplied by factor
     */
    public double rate() { return baseRate * factor; }

    /**
     * Returns the root optimizer's accepted-update counter path, shared by schedule/accumulation observations.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return the root algorithm's generated accepted-update counter path
     */
    public static String stepState(Optimizer optimizer) {
        return switch (Objects.requireNonNull(optimizer, "optimizer")) {
            case Sgd ignored -> "optimizer/sgd/step";
            case AdamW ignored -> "optimizer/adamw/step";
            case Adam ignored -> "optimizer/adam/step";
        };
    }

    /**
     * Reads and validates scalar accepted-update, F64 base and F64 factor slots from detached full training state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
     * @param state detached complete named values containing the scalar slots required by this inspection
     * @param optimizer frozen algorithm and scalar coefficients; these must match the graph when interpreting or resuming raw state
     * @return validated accepted-update count, F64 runtime base and F64 next-update factor
     */
    public static LearningRateState from(StateSnapshot state, Optimizer optimizer) {
        Objects.requireNonNull(state, "state");
        String step = stepState(optimizer);
        requireScalar(state, BASE_STATE, DataType.FLOAT64);
        requireScalar(state, FACTOR_STATE, DataType.FLOAT64);
        requireScalar(state, step, DataType.INT64);
        return new LearningRateState(state.data(step).get(ValueLayout.JAVA_LONG_UNALIGNED, 0),
                state.data(BASE_STATE).get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0),
                state.data(FACTOR_STATE).get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));
    }

    private static void requireScalar(StateSnapshot state, String name, DataType type) {
        if (!state.schema().entry(name).descriptor().equals(new TensorDescriptor(type, Shape.scalar()))) {
            throw new IllegalArgumentException("Invalid learning rate state descriptor: " + name);
        }
    }
}
