package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.execution.HostValue;
import java.util.List;

/**
 * Detached, immutable, exactly typed inputs for one committed training transition.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param inputs immutable detached transient host arguments in model order, with the simple training target last
 * @param examples nonnegative number of examples represented by this batch; not inferred from an arbitrary tensor axis
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record TrainingBatch(List<HostValue> inputs, long examples) {
    /**
     * Validates and snapshots the immutable TrainingBatch components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param inputs immutable detached transient host arguments in model order, with the simple training target last
     * @param examples nonnegative number of examples represented by this batch; not inferred from an arbitrary tensor axis
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public TrainingBatch {
        inputs = List.copyOf(inputs);
        if (examples < 0) throw new IllegalArgumentException("examples must be nonnegative");
    }
}
