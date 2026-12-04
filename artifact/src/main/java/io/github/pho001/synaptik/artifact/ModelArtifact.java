package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.ProgramValidation;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.TrainingState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Detached immutable logical program and exact current raw state, with no frontend or native owner.
 * Construction is a cold admission boundary: operation semantics and exact state compatibility are
 * validated before the artifact can be published. Optimizer/scaler metadata is descriptive of the
 * already frozen graph, not a request to rebuild or change it.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
 * @param program captured logical inference and optional frozen or interchange training/evaluation graphs
 * @param state exact current raw values covering {@code program.schema()}, not merely model weights
 * @param storedValues exact current values of named text and sparse storage slots
 */
public record ModelArtifact(ModelProgram program, StateSnapshot state, Map<String, StoredValue> storedValues) {
    /** Creates an artifact without text or sparse storage slots. */
    public ModelArtifact(ModelProgram program, StateSnapshot state) {
        this(program, state, Map.of());
    }

    /**
     * Checks operation semantics, graph/state links and schedule/accumulation consistency.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactStateTransforms"}
     * @param program frozen logical graph/configuration, admitted without native compilation
     * @param state detached exact raw values covering the entire program schema
     * @param storedValues detached current text and sparse values
     * @throws IllegalArgumentException if schema, operation semantics or linked metadata disagree
     */
    public ModelArtifact {
        Objects.requireNonNull(program, "program");
        Objects.requireNonNull(state, "state");
        storedValues = StoredValue.freeze(storedValues);
        if (!program.schema().equals(state.schema())) {
            throw new IllegalArgumentException("artifact state schema differs from program schema");
        }
        ProgramValidation.validate(program, state, storedValues);
        program.training().filter(training -> training.learningRate().isPresent())
                .ifPresent(training -> LearningRateState.from(state, training.optimizer()));
        program.training().filter(training -> training.accumulationClear().isPresent())
                .ifPresent(training -> AccumulationState.from(state, training.optimizer()));
    }

    /**
     * Drops training/evaluation graphs and projects values to the exact inference schema.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactStateTransforms"}
     * @return inference-only artifact, or this instance if already inference-only
     */
    public ModelArtifact inferenceOnly() {
        var inference = program.inferenceOnly();
        if (inference == program) return this;
        var projected = new LinkedHashMap<String, StoredValue>();
        inference.structuredInference().ifPresent(graph -> {
            for (var step : graph.root().steps()) {
                if (step instanceof StructuredGraph.StoredInput input)
                    projected.put(input.stateName(), storedValues.get(input.stateName()));
            }
        });
        return new ModelArtifact(inference, state.project(inference.schema()), projected);
    }

    /**
     * Starts a new phase with exact model bits and fresh captured optimizer/scaler/schedule state.
     * This is intentionally not trajectory-preserving resume; inference-only extra values are retained.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactStateTransforms"}
     * @return artifact with the same frozen program and reset generated training state
     * @throws IllegalStateException if no frozen optimizer training program exists
     */
    public ModelArtifact resetTrainingState() {
        var training = program.training().orElseThrow(() -> new IllegalStateException("Model has no training program"));
        var retained = new HashSet<>(training.modelSchema().entries());
        retained.addAll(program.inference().schema().entries());
        program.evaluation().ifPresent(evaluation -> retained.addAll(evaluation.graph().schema().entries()));
        retained.removeIf(entry -> TrainingState.isGeneratedState(entry.name()));
        var fresh = TrainingState.initialize(program.schema(), state.project(new StateSchema(List.copyOf(retained))),
                training.optimizer(), training.lossScaling(), training.learningRate());
        return new ModelArtifact(program, fresh, storedValues);
    }
}
