package io.github.pho001.synaptik.execution.run;

import java.util.Objects;
import java.util.Optional;

/**
 * Total target epochs, including epochs already committed before resume.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 * @param epochs positive total target epoch count, including already completed epochs after resume
 * @param monitor optional completed-validation strict-improvement/best/early-stop policy
 * @param plateau optional independent completed-validation policy for reducing the runtime base rate
 * @param accumulationSteps positive microbatch window; gradients are summed rather than implicitly averaged
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunOptions(long epochs, Optional<ValidationMonitor> monitor, Optional<ReduceLROnPlateau> plateau,
                         int accumulationSteps) {
    /**
     * Validates and snapshots the immutable RunOptions components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     * @param monitor optional completed-validation strict-improvement/best/early-stop policy
     * @param plateau optional independent completed-validation policy for reducing the runtime base rate
     * @param accumulationSteps positive microbatch window; gradients are summed rather than implicitly averaged
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunOptions {
        if (epochs <= 0) throw new IllegalArgumentException("epochs must be positive");
        Objects.requireNonNull(monitor, "monitor");
        Objects.requireNonNull(plateau, "plateau");
        if (accumulationSteps <= 0) throw new IllegalArgumentException("accumulationSteps must be positive");
    }
    /**
     * Creates immutable total-epoch options; omitted controllers are absent and omitted accumulation window is one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     */
    public RunOptions(long epochs) { this(epochs, Optional.empty(), Optional.empty(), 1); }
    /**
     * Creates immutable total-epoch options; omitted controllers are absent and omitted accumulation window is one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     * @param monitor optional completed-validation strict-improvement/best/early-stop policy
     */
    public RunOptions(long epochs, Optional<ValidationMonitor> monitor) { this(epochs, monitor, Optional.empty(), 1); }
    /**
     * Creates immutable total-epoch options; omitted controllers are absent and omitted accumulation window is one.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     * @param monitor optional completed-validation strict-improvement/best/early-stop policy
     * @param plateau optional independent completed-validation policy for reducing the runtime base rate
     */
    public RunOptions(long epochs, Optional<ValidationMonitor> monitor, Optional<ReduceLROnPlateau> plateau) {
        this(epochs, monitor, plateau, 1);
    }
    /**
     * Selects a positive total target epoch count, including epochs already completed on resume.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param epochs positive total target epoch count, including already completed epochs after resume
     * @return new immutable run options retaining unrelated controls
     */
    public static RunOptions epochs(long epochs) { return new RunOptions(epochs); }
    /**
     * Attaches completed-validation best/early-stop control without automatic best-weight restoration.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param policy matching named completed-validation strict-improvement policy, including optional patience and best-checkpoint destination
     * @return new immutable run options retaining unrelated controls
     */
    public RunOptions monitor(ValidationMonitor policy) {
        return new RunOptions(epochs, Optional.of(policy), plateau, accumulationSteps);
    }
    /**
     * Attaches independent completed-validation base-rate reduction without changing native schedule indexing.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param policy matching named completed-validation reduction policy, independent of early stopping and native factor indexing
     * @return new immutable run options retaining unrelated controls
     */
    public RunOptions reduceOnPlateau(ReduceLROnPlateau policy) {
        return new RunOptions(epochs, monitor, Optional.of(policy), accumulationSteps);
    }
    /**
     * Selects the positive runner microbatch window; this is SUM accumulation, not automatic averaging.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     * @param steps positive number of microbatches in a runner application window
     * @return new immutable run options retaining unrelated controls
     */
    public RunOptions accumulationSteps(int steps) {
        return new RunOptions(epochs, monitor, plateau, steps);
    }
}
