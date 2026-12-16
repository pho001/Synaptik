package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;

import java.util.Objects;
import java.util.function.Supplier;

/**
 * Compiles stored logical graphs directly, without recapturing a model or differentiating a loss.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class ArtifactBuilder {
    private final Execution execution;
    private final ModelArtifact artifact;
    private ShapeBindings shapes;
    private ShapeBindings constraints = ShapeBindings.empty();
    private int maxSpecializations;

    /**
     * Enables bounded concrete shape specialization, using eight retained signatures when no bound is supplied.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return this builder with the positive specialization bound recorded
     */
    public ArtifactBuilder polymorphic() { return polymorphic(StatefulSpecializations.DEFAULT_CACHE_LIMIT); }

    /**
     * Enables bounded concrete shape specialization, using eight retained signatures when no bound is supplied.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param maxSpecializations positive upper bound on retained concrete compiled signatures; eviction releases code leases, not logical training state
     * @return this builder with the positive specialization bound recorded
     */
    public ArtifactBuilder polymorphic(int maxSpecializations) {
        if (maxSpecializations <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        this.maxSpecializations = maxSpecializations;
        return this;
    }

    ArtifactBuilder(Execution execution, ModelArtifact artifact) {
        this.execution = execution;
        this.artifact = artifact;
        shapes = new ShapeBindings(artifact.program().dimensions());
    }

    /**
     * Explicitly replaces saved dimension specialization; optimizer configuration remains frozen.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param shapes fixed named-dimension bindings used during concrete lowering and specialization admission
     * @return this builder with fixed named dimensions recorded
     */
    public ArtifactBuilder shapes(ShapeBindings shapes) {
        execution.runtime().checkAccess();
        this.shapes = Objects.requireNonNull(shapes, "shapes");
        return this;
    }

    /**
     * Adds temporary shape constraints without changing the saved program or a later session export.
     * Constraints cannot replace a saved or explicitly overridden extent.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param additional dimension bindings inferred from the current data or set for this session
     * @return this builder with the additional runtime constraints
     */
    public ArtifactBuilder constrainShapes(ShapeBindings additional) {
        execution.runtime().checkAccess();
        var next = InputAdmission.constrain(constraints, Objects.requireNonNull(additional, "additional"));
        InputAdmission.constrain(shapes, next);
        constraints = next;
        return this;
    }

    /**
     * Compiles only the frozen inference program and its required state projection, including any private RNG stream.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return an owned inference session with only inference-required state
     */
    public InferenceSession compileInference() {
        return execution.runtime().withOperation(() -> {
            var inference = artifact.inferenceOnly();
            var fixed = InputAdmission.constrain(shapes, constraints);
            var program = inference.program();
            var structured = program.structuredInference().orElse(null);
            if (structured != null) {
                if (!shapes.dimensions().isEmpty()) {
                    throw new IllegalArgumentException("Structured inference uses per-kernel dimension bindings");
                }
                var state = execution.runtime().uploadState(inference.state());
                try {
                    return new InferenceSession(execution.runtime(), state, program, structured, inference.storedValues(),
                            fixed, execution.trace(), maxSpecializations == 0 ? 8 : maxSpecializations);
                } catch (RuntimeException | Error failure) {
                    closeOnFailure(state, failure);
                    throw failure;
                }
            }
            program = withConfiguredShapes(program);
            if (maxSpecializations != 0) {
                DeviceState state = execution.runtime().uploadState(inference.state());
                try {
                    return new InferenceSession(execution.runtime(), state, program, fixed, execution.trace(), maxSpecializations);
                } catch (RuntimeException | Error failure) {
                    closeOnFailure(state, failure);
                    throw failure;
                }
            }
            return compileInference(execution, program, inference.state(), fixed);
        });
    }

    /**
     * Compiles the embedded frozen training program and restores its complete named state; inference-only artifacts reject.
     * Graphs with unbound inputs or runtime shape requirements specialize as concrete inputs arrive.
     * Inference embedded in a training session must be read-only; compile a separate inference session to run RNG transitions.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return an owned session restored from the embedded full frozen training program/state
     */
    public TrainingSession compileTraining() {
        var runtime = execution.runtime();
        return runtime.withOperation(() -> {
            var metadata = artifact.program().training().orElseThrow(
                    () -> new IllegalStateException("Artifact contains no training program"));
            var program = artifact.program();
            if (program.inference().bindings().stream().anyMatch(binding -> binding.updateIndex().isPresent())) {
                throw new IllegalArgumentException("Training sessions require read-only inference; compile a separate inference session");
            }
            program = withConfiguredShapes(program);
            var fixed = InputAdmission.constrain(shapes, constraints);
            var evaluationMetadata = program.evaluation().orElse(null);
            int cacheLimit = StatefulSpecializations.trainingCacheLimit(maxSpecializations, fixed,
                    metadata.graph(), program.inference(), evaluationMetadata == null ? null : evaluationMetadata.graph());
            if (cacheLimit != 0) {
                DeviceState state = runtime.uploadState(artifact.state());
                try {
                    return new TrainingSession(runtime, null, null, null, state, metadata, program,
                            evaluationMetadata, execution.trace(), fixed, cacheLimit);
                } catch (RuntimeException | Error failure) {
                    closeOnFailure(state, failure);
                    throw failure;
                }
            }
            var target = runtime.device().target();
            var trace = execution.trace();
            var trainingModule = StableHloLowering.lower(metadata.graph(), fixed, target, trace);
            var inferenceModule = StableHloLowering.lower(program.inference(), fixed, target, trace);
            var evaluationModule = evaluationMetadata == null ? null
                    : StableHloLowering.lower(evaluationMetadata.graph(), fixed, target, trace);
            StatefulFunction training = null;
            StatefulFunction inference = null;
            StatefulFunction evaluation = null;
            DeviceState state = null;
            try {
                training = runtime.compile(trainingModule);
                inference = runtime.compile(inferenceModule);
                if (evaluationModule != null) evaluation = runtime.compile(evaluationModule);
                state = runtime.uploadState(artifact.state());
                return new TrainingSession(runtime, training, inference, evaluation, state, metadata, program,
                        evaluationMetadata, execution.trace());
            } catch (RuntimeException | Error failure) {
                closeOnFailure(state, failure);
                closeOnFailure(evaluation, failure);
                closeOnFailure(inference, failure);
                closeOnFailure(training, failure);
                throw failure;
            }
        });
    }

    private ModelProgram withConfiguredShapes(ModelProgram program) {
        if (program.dimensions().equals(shapes.dimensions())) return program;
        return new ModelProgram(program.tensorInference(), program.training(), shapes.dimensions(),
                program.evaluation(), program.structure(), program.portNames(), program.metadata(),
                program.inputDefaults(), program.annotations(), program.structuredInference(), program.statefulTraining());
    }

    static InferenceSession compileInference(Execution execution, ModelProgram program,
                                             StateSnapshot values, ShapeBindings shapes) {
        return compileInference(execution, program, () -> execution.runtime().uploadState(values), shapes);
    }

    static InferenceSession compileInference(Execution execution, ModelProgram program,
                                             Supplier<DeviceState> initialization, ShapeBindings shapes) {
        // The calling builder holds the runtime operation through capture, lowering, and compilation.
        var runtime = execution.runtime();
        if (StatefulSpecializations.requiresRuntime(program.inference())) {
            var state = initialization.get();
            try {
                return new InferenceSession(runtime, state, program, shapes, execution.trace(), 8);
            } catch (RuntimeException | Error failure) {
                closeOnFailure(state, failure);
                throw failure;
            }
        }
        var module = StableHloLowering.lower(program.inference(), shapes, runtime.device().target(), execution.trace());
        StatefulFunction function = null;
        DeviceState state = null;
        try {
            function = runtime.compile(module);
            state = initialization.get();
            return new InferenceSession(runtime, function, state, program);
        } catch (RuntimeException | Error failure) {
            closeOnFailure(state, failure);
            closeOnFailure(function, failure);
            throw failure;
        }
    }

    private static void closeOnFailure(AutoCloseable resource, Throwable failure) {
        if (resource == null) return;
        try { resource.close(); }
        catch (Throwable cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
    }
}
