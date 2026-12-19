package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StatefulProgram;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.function.Supplier;

import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;

/**
 * Compiled training code and its current device state, borrowing the caller's runtime and inputs.
 * State advances only after a checked execution succeeds. Artifact exports include the frozen
 * optimizer program and configuration as well as every current optimizer/model/scaler value.
 *
 * <p>A successful native call claims a complete next state and increments {@link #stateVersion()} before old-state cleanup. Subsequent cleanup or host materialization failure does not roll back that commit. Loss-scaling rejection is different: the execution can commit model/RNG/scaler changes while preserving parameters, optimizer slots and pending gradients. The returned objective is evaluated before the update.</p>
 * <p>Inference/evaluation project current state through independent device leases; snapshots and artifacts explicitly download. Full restore requires exact names, roles and descriptors but cannot prove that a separately rebuilt raw-value program has the same objective or optimizer configuration. Full frozen artifacts retain that configuration; model-only snapshots do not retain training history or source cursors.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class TrainingSession implements AutoCloseable {
    private final DeviceRuntime runtime;
    private final StatefulFunction training;
    private final StatefulFunction inference;
    private final StatefulFunction evaluation;
    private final StatefulSpecializations trainingVariants;
    private final StatefulSpecializations inferenceVariants;
    private final StatefulSpecializations evaluationVariants;
    private final EvaluationProgram evaluationMetadata;
    private final List<TensorDescriptor> evaluationInputs;
    private final StateSchema schema;
    private final StateSchema modelSchema;
    private final boolean projectTraining;
    private final List<TensorDescriptor> inputs;
    private final List<TensorDescriptor> inferenceInputs;
    private final TrainingStep step;
    private final ModelProgram program;
    private DeviceState current;
    private final MemorySegment scalarTransfer;
    private final int learningRateOffset;
    private final int accumulationOffset;
    private final int optimizerUpdatesOffset;
    private final TraceContext trace;
    private final DeviceBuffer[] modeBuffers;
    private final ArrayList<DeviceBuffer> controlledInputs;
    private final TensorDescriptor modeDescriptor;
    private StatefulFunction accumulationClear;
    private final StateReader stateReader = new StateReader();
    private long stateVersion;
    private boolean closed;

    static TrainingSession open(Execution execution, TrainingStep step, ModelProgram program,
                                EvaluationProgram evaluationMetadata, ShapeBindings fixed, int maximum,
                                Supplier<DeviceState> initialization) {
        // The builder owns the runtime operation through capture, lowering, and transferring the leases.
        var runtime = execution.runtime();
        var trace = execution.trace();
        var inferenceGraph = program == null ? null : program.inference();
        var evaluationGraph = evaluationMetadata == null ? null : evaluationMetadata.graph();
        boolean specialize = StatefulSpecializations.needsSpecialization(step.graph(), fixed)
                || inferenceGraph != null && StatefulSpecializations.needsSpecialization(inferenceGraph, fixed)
                || evaluationGraph != null && StatefulSpecializations.needsSpecialization(evaluationGraph, fixed);
        StatefulFunction training = null;
        StatefulFunction inference = null;
        StatefulFunction evaluation = null;
        DeviceState state = null;
        try {
            if (!specialize) {
                var target = runtime.device().target();
                var trainingModule = StableHloLowering.lower(step.graph(), fixed, target, trace);
                var inferenceModule = inferenceGraph == null ? null : StableHloLowering.lower(inferenceGraph, fixed, target, trace);
                var evaluationModule = evaluationGraph == null ? null : StableHloLowering.lower(evaluationGraph, fixed, target, trace);
                training = runtime.compile(trainingModule);
                if (inferenceModule != null) inference = runtime.compile(inferenceModule);
                if (evaluationModule != null) evaluation = runtime.compile(evaluationModule);
            }
            state = initialization.get();
            return new TrainingSession(runtime, training, inference, evaluation, state, step, program,
                    evaluationMetadata, trace, fixed, specialize ? maximum : 0);
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(state, failure);
            Execution.closeOnFailure(evaluation, failure);
            Execution.closeOnFailure(inference, failure);
            Execution.closeOnFailure(training, failure);
            throw failure;
        }
    }

    private TrainingSession(DeviceRuntime runtime, StatefulFunction training, StatefulFunction inference,
                            StatefulFunction evaluation, DeviceState current, TrainingStep step, ModelProgram program,
                            EvaluationProgram evaluationMetadata, TraceContext trace, ShapeBindings fixed, int maximum) {
        this.trainingVariants = maximum == 0 ? null
                : new StatefulSpecializations(runtime, step.graph(), fixed, trace, maximum);
        this.inferenceVariants = maximum == 0 || program == null ? null
                : new StatefulSpecializations(runtime, program.inference(), fixed, trace, maximum);
        this.evaluationVariants = maximum == 0 || evaluationMetadata == null ? null
                : new StatefulSpecializations(runtime, evaluationMetadata.graph(), fixed, trace, maximum);
        this.runtime = runtime;
        this.training = training;
        this.inference = inference;
        this.evaluation = evaluation;
        this.evaluationMetadata = evaluationMetadata;
        this.evaluationInputs = evaluationVariants != null ? evaluationVariants.inputs()
                : evaluation == null ? null : transientDescriptors(evaluation.module());
        this.current = current;
        this.schema = current.schema();
        this.step = step;
        this.projectTraining = !schema.equals(step.schema());
        boolean accumulation = step.accumulationClear().isPresent();
        this.scalarTransfer = step.learningRate().isPresent() || accumulation
                ? MemorySegment.ofArray(new byte[Long.BYTES]) : null;
        int telemetryOffset = 1 + 2 * step.metrics().size();
        this.learningRateOffset = step.learningRate().isPresent() ? telemetryOffset : -1;
        this.accumulationOffset = accumulation ? telemetryOffset + (learningRateOffset >= 0 ? 2 : 0) : -1;
        this.optimizerUpdatesOffset = learningRateOffset >= 0 ? learningRateOffset + 1
                : accumulation ? accumulationOffset + 1 : -1;
        this.trace = trace;
        this.program = program;
        if (projectTraining) {
            var entries = new java.util.HashSet<>(step.modelSchema().entries());
            entries.addAll(program.source().orElseThrow().computation().schema().entries());
            this.modelSchema = new StateSchema(List.copyOf(entries));
        } else {
            this.modelSchema = step.modelSchema();
        }
        var transientInputs = trainingVariants != null ? trainingVariants.inputs() : transientDescriptors(training.module());
        this.inputs = accumulation ? List.copyOf(transientInputs.subList(0, transientInputs.size() - 1)) : transientInputs;
        this.modeDescriptor = accumulation ? transientInputs.getLast() : null;
        this.modeBuffers = accumulation ? new DeviceBuffer[3] : null;
        this.controlledInputs = accumulation ? new ArrayList<>(transientInputs.size()) : null;
        this.inferenceInputs = inferenceVariants != null ? inferenceVariants.inputs()
                : inference == null ? null : transientDescriptors(inference.module());
    }

    /**
     * Borrowed runtime; session and runner closure never close it.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the caller-owned borrowed runtime
     */
    public DeviceRuntime runtime() { return runtime; }

    /**
     * Returns the complete named schema represented by this step/session, including generated training slots where applicable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the complete exact named state schema represented by this object
     */
    public StateSchema schema() { return schema; }
    /**
     * Returns only original model declarations, excluding optimizer/scaler/schedule/accumulation slots.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return original model entries without generated optimizer/control slots
     */
    public StateSchema modelSchema() { return modelSchema; }
    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the immutable ordered transient ABI declarations
     */
    public List<TensorDescriptor> inputDescriptors() { return inputs; }
    /**
     * Returns the frozen default optimizer configuration, not the current scheduled effective learning rate.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the frozen default optimizer coefficients, not the current scheduled effective rate
     */
    public Optimizer optimizer() { return step.optimizer(); }
    /**
     * Returns ordered exact parameter paths optimized by this frozen program.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return immutable ordered exact parameter paths optimized by this graph
     */
    public List<String> parameters() { return step.parameters(); }
    /**
     * Returns immutable ordered optimizer overrides frozen into the program.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return immutable ordered optimizer overrides frozen into this graph
     */
    public List<ParameterGroup> parameterGroups() { return step.parameterGroups(); }
    /**
     * Reports whether persistent SUM-gradient controls were captured into the training program.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @return true when the frozen training program contains SUM-gradient controls
     */
    public boolean hasGradientAccumulation() { return step.accumulationClear().isPresent(); }
    /**
     * Returns the optional frozen scaling policy; current scale/history remain persisted device values.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the optional frozen scale policy, separate from the persisted current scale/history
     */
    public Optional<LossScaling> lossScaling() { return step.lossScaling(); }
    /**
     * Returns ordered names for the total/count pairs following the objective publication.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the immutable ordered names of training metric total/count pairs
     */
    public List<String> metricNames() { return step.metrics(); }
    /**
     * Reports whether a frozen read-only metric graph is available.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return true when read-only inference-mode metric execution is available
     */
    public boolean hasEvaluation() { return evaluation != null || evaluationVariants != null; }

    /**
     * Reports whether this session specializes one frozen graph over admitted concrete argument signatures.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @return true when concrete signatures select from a bounded specialization cache
     */
    public boolean isPolymorphic() { return trainingVariants != null; }

    /**
     * Cold admission check; compiles no native code and never changes current state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param actual ordered concrete logical input descriptors to admit without execution or compilation
     */
    public void validateInputDescriptors(List<TensorDescriptor> actual) {
        runtime.withOperation(() -> {
            requireOpen();
            if (trainingVariants != null) trainingVariants.validate(Execution.Phase.TRAINING, inputs, actual);
            else InputAdmission.check(Execution.Phase.TRAINING, inputs, actual, value -> value);
            return null;
        });
    }

    /**
     * Checks ordered evaluation input admission without executing or changing model state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param actual ordered concrete logical input descriptors to admit without execution or compilation
     */
    public void validateEvaluationInputDescriptors(List<TensorDescriptor> actual) {
        runtime.withOperation(() -> {
            requireOpen(); requireEvaluation();
            if (evaluationVariants != null) evaluationVariants.validate(Execution.Phase.EVALUATION, evaluationInputs, actual);
            else InputAdmission.check(Execution.Phase.EVALUATION, evaluationInputs, actual, value -> value);
            return null;
        });
    }

    /**
     * Returns the optional frozen native factor policy, not the current runtime base/factor values.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the optional frozen factor policy, not the current mutable base/factor values
     */
    public Optional<LearningRateSchedule> learningRateSchedule() { return step.learningRate(); }

    /**
     * Explicitly downloads only the three runtime learning-rate scalars.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return detached accepted-update count, runtime base, and next-update factor
     */
    public LearningRateState learningRateState() {
        synchronized (runtime) {
            requireOpen();
            requireLearningRate();
            double base = readDouble(LearningRateState.BASE_STATE);
            double factor = readDouble(LearningRateState.FACTOR_STATE);
            long updates;
            try (DeviceBuffer value = current.retain(LearningRateState.stepState(optimizer()))) {
                value.copyTo(scalarTransfer);
                updates = scalarTransfer.get(JAVA_LONG_UNALIGNED, 0);
            }
            return new LearningRateState(updates, base, factor);
        }
    }

    /**
     * Explicitly downloads only the accepted optimizer count and pending SUM-gradient batch count.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     * @return detached accepted-update and pending SUM-gradient batch counts
     */
    public AccumulationState accumulationState() {
        synchronized (runtime) {
            requireOpen();
            requireAccumulation();
            return new AccumulationState(readLong(LearningRateState.stepState(optimizer())),
                    readLong(AccumulationState.PENDING_STATE));
        }
    }

    /**
     * Clears pending gradients through the frozen state-only graph; never executes a forward pass.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="accumulation"}
     */
    public void zeroGrad() {
        runtime.withOperation(() -> {
            requireOpen();
            requireAccumulation();
            if (accumulationClear == null) {
                var module = StableHloLowering.lower(step.accumulationClear().orElseThrow(),
                        ShapeBindings.empty(), runtime.device().target(), trace);
                accumulationClear = runtime.compile(module);
            }
            try (var projected = projectTraining ? current.project(step.schema()) : null;
                 var result = accumulationClear.execute(projectTraining ? projected : current, List.of())) {
                commitTraining(result);
            }
            return null;
        });
    }

    /**
     * Changes only the base scalar, without downloading state or recompiling frozen code.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param baseRate finite nonnegative runtime base learning rate before multiplying by the native schedule factor
     */
    public void setBaseLearningRate(double baseRate) {
        synchronized (runtime) {
            requireOpen();
            requireLearningRate();
            if (!Double.isFinite(baseRate) || baseRate < 0) {
                throw new IllegalArgumentException("Base learning rate must be finite and nonnegative");
            }
            scalarTransfer.set(JAVA_DOUBLE_UNALIGNED, 0, baseRate);
            var descriptor = schema.entry(LearningRateState.BASE_STATE).descriptor();
            try (DeviceBuffer replacement = runtime.upload(descriptor, scalarTransfer)) {
                DeviceState next = current.withValue(LearningRateState.BASE_STATE, replacement);
                DeviceState previous = current;
                current = next;
                stateVersion++;
                previous.close();
            }
        }
    }

    private double readDouble(String name) {
        try (DeviceBuffer value = current.retain(name)) {
            value.copyTo(scalarTransfer);
            return scalarTransfer.get(JAVA_DOUBLE_UNALIGNED, 0);
        }
    }

    private long readLong(String name) {
        try (DeviceBuffer value = current.retain(name)) {
            value.copyTo(scalarTransfer);
            return scalarTransfer.get(JAVA_LONG_UNALIGNED, 0);
        }
    }

    private void requireAccumulation() {
        if (!hasGradientAccumulation()) throw new IllegalStateException("Gradient accumulation was not configured");
    }

    private void requireLearningRate() {
        if (step.learningRate().isEmpty()) throw new IllegalStateException("No runtime learning rate was configured");
    }

    /**
     * Returns evaluation total/count publication names in their frozen ABI order.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return immutable metric names in evaluation total/count publication order
     */
    public List<String> evaluationMetricNames() {
        requireEvaluation();
        return evaluationMetadata.metrics();
    }

    /**
     * Returns ordered transient declarations for the frozen read-only evaluation graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return ordered transient input declarations of the frozen evaluation program
     */
    public List<TensorDescriptor> evaluationInputDescriptors() {
        requireEvaluation();
        return evaluationInputs;
    }

    /**
     * Diagnostic commit sequence, not persisted in model state. Changes before old-state cleanup,
     * so a batch runner can detect a committed step even if subsequent cleanup fails.
     * Available after close; comparing before/after a step does not read device memory.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the process-local commit sequence, also available after close
     */
    public long stateVersion() {
        synchronized (runtime) { return stateVersion; }
    }

    /**
     * Tensor-free frozen program; unavailable for a core step configured without inference.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return the immutable tensor-free frozen program step
     */
    public ModelProgram program() {
        if (program == null) throw new IllegalStateException("Artifact export requires a read-only inference graph");
        return program;
    }

    /**
     * Explicit cold full-state artifact readback at the current committed version.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return a detached artifact containing this frozen program and its complete current state
     */
    public ModelArtifact artifact() {
        synchronized (runtime) {
            requireOpen();
            return new ModelArtifact(program(), current.snapshot());
        }
    }

    /**
     * Downloads inference and authored model state without generated training slots or runner continuation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return a detached inference-only frozen program and required state projection
     */
    public ModelArtifact inferenceArtifact() {
        synchronized (runtime) {
            requireOpen();
            ModelProgram inferenceProgram = program().inferenceOnly();
            try (DeviceState view = current.project(inferenceProgram.schema())) {
                return new ModelArtifact(inferenceProgram, view.snapshot());
            }
        }
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void save(Path path) throws IOException { save(path, ArtifactLimits.defaults()); }
    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void save(Path path, ArtifactLimits limits) throws IOException { Artifacts.save(path, artifact(), limits); }
    /**
     * Exports an inference-only artifact, projecting away training-only slots; runner overloads queue this at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void saveInference(Path path) throws IOException { saveInference(path, ArtifactLimits.defaults()); }
    /**
     * Exports an inference-only artifact, projecting away training-only slots; runner overloads queue this at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void saveInference(Path path, ArtifactLimits limits) throws IOException {
        Artifacts.save(path, inferenceArtifact(), limits);
    }

    /**
     * Returns ordered transient declarations for the read-only current-weight inference graph.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return ordered transient input declarations of the read-only inference graph
     */
    public List<TensorDescriptor> inferenceInputDescriptors() {
        if (inference == null && inferenceVariants == null) throw new IllegalStateException("No read-only inference graph was configured");
        return inferenceInputs;
    }

    /**
     * Reports whether this lease is closed or its borrowed runtime is unavailable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return true when this lease is closed or its borrowed runtime has closed
     */
    public boolean isClosed() {
        synchronized (runtime) { return closed || runtime.isClosed(); }
    }

    /**
     * Executes on current weights and claims the next state before publishing the pre-update loss.
     * Inputs remain caller-owned; returned publications outlive this session (but not the runtime).
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param inputs caller-owned live device buffers in exact transient ABI order; no argument ownership is transferred
     * @return owned publications of pre-update objective, metric pairs, and configured committed telemetry
     */
    public TrainingResult step(List<DeviceBuffer> inputs) {
        return step(inputs, GradientMode.RESET_AND_STEP);
    }

    /**
     * Executes one microbatch with explicit SUM-gradient handling and no telemetry readback.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param inputs caller-owned live device buffers in exact transient ABI order; no argument ownership is transferred
     * @param mode explicit SUM-gradient handling; RESET_AND_STEP ignores old pending gradients, ACCUMULATE defers, ACCUMULATE_AND_STEP applies the sum
     * @return owned publications of pre-update objective, metric pairs, and configured committed telemetry
     */
    public TrainingResult step(List<DeviceBuffer> inputs, GradientMode mode) {
        return runtime.withOperation(() -> {
            requireOpen();
            int control = validateMode(mode);
            if (trainingVariants != null) trainingVariants.validate(Execution.Phase.TRAINING, this.inputs,
                    inputs.stream().map(DeviceBuffer::descriptor).toList());
            else InputAdmission.check(Execution.Phase.TRAINING, this.inputs, inputs, DeviceBuffer::descriptor);
            return stepAdmitted(inputs, control);
        });
    }

    private TrainingResult stepAdmitted(List<DeviceBuffer> inputs, int control) {
        List<DeviceBuffer> arguments = inputs;
        if (modeBuffers != null) {
            DeviceBuffer buffer = modeBuffers[control];
            if (buffer == null) {
                buffer = runtime.upload(modeDescriptor, MemorySegment.ofArray(new int[]{control}));
                modeBuffers[control] = buffer;
            }
            for (var input : inputs) controlledInputs.add(input);
            controlledInputs.add(buffer);
            arguments = controlledInputs;
        }
        StatefulResult result = null;
        try (var projected = projectTraining ? current.project(step.schema()) : null) {
            // Central execution admission checks ownership before inspecting buffer liveness.
            var active = projectTraining ? projected : current;
            result = trainingVariants == null ? training.execute(active, arguments)
                    : trainingVariants.execute(arguments, active);
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        } finally {
            if (controlledInputs != null) controlledInputs.clear();
        }
        try {
            TrainingResult publication = new TrainingResult(result, learningRateOffset, accumulationOffset,
                    optimizerUpdatesOffset);
            commitTraining(result);
            return publication;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    private void commitTraining(StatefulResult result) {
        var active = result.takeState();
        var previous = current;
        if (projectTraining) {
            try {
                current = previous.withState(active);
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(active, failure);
                throw failure;
            }
        } else {
            current = active;
        }
        stateVersion++;
        try (previous; var unused = projectTraining ? active : null) {
            // The complete new state is published before releasing either old lease.
        }
    }

    /**
     * Cold host-to-host convenience. All host inputs are validated before upload. The state commits
     * when step succeeds, before loss download: a later materialization failure does not roll it back.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param values detached host transient arguments in exact ABI order; all descriptors are validated before upload
     * @return the detached pre-update scalar objective
     */
    public HostValue run(List<HostValue> values) {
        return run(values, GradientMode.RESET_AND_STEP);
    }

    /**
     * Validates all host inputs before upload, commits the next state through step, then downloads the pre-update objective; a later download failure does not roll back.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param values detached host transient arguments in exact ABI order; all descriptors are validated before upload
     * @param mode explicit SUM-gradient handling; RESET_AND_STEP ignores old pending gradients, ACCUMULATE defers, ACCUMULATE_AND_STEP applies the sum
     * @return the detached pre-update scalar objective
     */
    public HostValue run(List<HostValue> values, GradientMode mode) {
        return runtime.withOperation(() -> {
            requireOpen();
            int control = validateMode(mode);
            List<HostValue> actual = List.copyOf(values);
            if (trainingVariants != null) trainingVariants.validate(Execution.Phase.TRAINING, inputs,
                    actual.stream().map(HostValue::descriptor).toList());
            else InputAdmission.check(Execution.Phase.TRAINING, inputs, actual, HostValue::descriptor);
            var uploaded = new ArrayList<DeviceBuffer>(actual.size());
            Throwable primary = null;
            try {
                for (HostValue value : actual) uploaded.add(runtime.upload(value.descriptor(), value.data()));
                try (TrainingResult result = stepAdmitted(uploaded, control)) {
                    DeviceBuffer loss = result.loss();
                    return HostValue.adopt(loss.descriptor(), loss.toHost());
                }
            } catch (RuntimeException | Error failure) {
                primary = failure;
                throw failure;
            } finally {
                Execution.closeInputs(uploaded, primary);
            }
        });
    }

    private int validateMode(GradientMode mode) {
        Objects.requireNonNull(mode, "mode");
        if (mode != GradientMode.RESET_AND_STEP) requireAccumulation();
        return mode.runtimeId();
    }

    /**
     * Executes a read-only projection of the current version without copies or host readback.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="polymorphicTraining"}
     * @param inputs caller-owned live device buffers in exact transient ABI order; no argument ownership is transferred
     * @return owned read-only result publications with independently retained state leases
     */
    public StatefulResult infer(List<DeviceBuffer> inputs) {
        return runtime.withOperation(() -> {
            requireOpen();
            if (inference == null && inferenceVariants == null) throw new IllegalStateException("No read-only inference graph was configured");
            if (inferenceVariants != null) {
                inferenceVariants.validate(Execution.Phase.INFERENCE, inferenceInputs, inputs.stream().map(DeviceBuffer::descriptor).toList());
                return inferenceVariants.executeProjected(inputs, current);
            }
            InputAdmission.check(Execution.Phase.INFERENCE, inferenceInputs, inputs, DeviceBuffer::descriptor);
            try (DeviceState view = current.project(inference.module().schema())) {
                return inference.execute(view, inputs);
            }
        });
    }

    /**
     * Executes scalar metric publications on current inference-mode state without committing state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param inputs caller-owned live device buffers in exact transient ABI order; no argument ownership is transferred
     * @return owned scalar metric total/count publications using inference-mode current state
     */
    public StatefulResult evaluate(List<DeviceBuffer> inputs) {
        return runtime.withOperation(() -> {
            requireOpen();
            requireEvaluation();
            if (evaluationVariants != null) {
                evaluationVariants.validate(Execution.Phase.EVALUATION, evaluationInputs, inputs.stream().map(DeviceBuffer::descriptor).toList());
                return evaluationVariants.executeProjected(inputs, current);
            }
            InputAdmission.check(Execution.Phase.EVALUATION, evaluationInputs, inputs, DeviceBuffer::descriptor);
            try (DeviceState view = current.project(evaluation.module().schema())) {
                return evaluation.execute(view, inputs);
            }
        });
    }

    /**
     * Downloads only the requested lanes, without executing training or advancing any state.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param name exact existing named state entry whose flattened lanes should be inspected
     * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
     * @param count nonnegative metric denominator, or state-window lane count as declared; a state window is limited to 256 lanes
     * @return the bounded detached lane values, original declaration and current commit sequence
     */
    public StateSlice readState(String name, long offset, int count) {
        return runtime.withOperation(() -> {
            requireOpen();
            TensorDescriptor descriptor = schema.entry(name).descriptor();
            StateSlice.validateRange(descriptor, offset, count);
            HostValue values;
            if (count == 0) {
                values = HostValue.adopt(descriptor.withShape(Shape.of(0)), new byte[0]);
            } else {
                try (DeviceBuffer value = current.retain(name)) {
                    values = stateReader.read(runtime, value, offset, count, trace);
                }
            }
            return new StateSlice(name, descriptor, offset, values, OptionalLong.of(stateVersion));
        });
    }

    /**
     * Explicit cold full-state readback, including optimizer, scaler and declared RNG values.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return a detached exact-schema copy of all current training named state values
     */
    public StateSnapshot snapshot() {
        synchronized (runtime) {
            requireOpen();
            return current.snapshot();
        }
    }

    /**
     * Explicit cold readback of model state only.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @return a detached snapshot containing only original model-schema entries
     */
    public StateSnapshot modelSnapshot() {
        synchronized (runtime) {
            requireOpen();
            try (DeviceState view = current.project(modelSchema)) { return view.snapshot(); }
        }
    }

    /**
     * Uploads a complete replacement before releasing the old version; schema rejection is atomic.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param fullTrainingValues detached complete training values, including optimizer/scaler/schedule/accumulation slots; exact schema is required
     */
    public void restore(StateSnapshot fullTrainingValues) {
        synchronized (runtime) {
            requireOpen();
            Objects.requireNonNull(fullTrainingValues, "fullTrainingValues");
            if (!schema.equals(fullTrainingValues.schema())) {
                throw new IllegalArgumentException("Restore requires the exact full training schema");
            }
            DeviceState next = runtime.uploadState(fullTrainingValues);
            DeviceState previous = current;
            current = next;
            stateVersion++;
            previous.close();
        }
    }

    /**
     * Releases owned training/read-only code and current state leases idempotently, leaving the borrowed runtime and caller input buffers open.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     */
    @Override public void close() {
        synchronized (runtime) {
            if (!runtime.isClosed()) runtime.checkAccess();
            if (closed) return;
            closed = true;
            Throwable failure = null;
            try { current.close(); }
            catch (RuntimeException | Error cleanup) { failure = cleanup; }
            if (training != null) {
                try { training.close(); }
                catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            }
            for (var variants : new StatefulSpecializations[]{trainingVariants, inferenceVariants, evaluationVariants}) {
                if (variants == null) continue;
                try { variants.close(); }
                catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            }
            if (inference != null) {
                try { inference.close(); }
                catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            }
            if (evaluation != null) {
                try { evaluation.close(); }
                catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            }
            try { stateReader.close(); }
            catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            if (accumulationClear != null) {
                try { accumulationClear.close(); }
                catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
            }
            if (modeBuffers != null) {
                for (DeviceBuffer buffer : modeBuffers) {
                    if (buffer == null) continue;
                    try { buffer.close(); }
                    catch (RuntimeException | Error cleanup) { failure = aggregate(failure, cleanup); }
                }
            }
            if (failure instanceof Error error) throw error;
            if (failure != null) throw (RuntimeException) failure;
        }
    }

    private void requireEvaluation() {
        if (!hasEvaluation()) throw new IllegalStateException("No read-only evaluation graph was configured");
    }

    private void requireOpen() {
        runtime.checkAccess();
        if (closed) throw new IllegalStateException("Training session is closed");
    }

    private static List<TensorDescriptor> transientDescriptors(StatefulProgram module) {
        var state = new boolean[module.module().inputs().size()];
        for (var binding : module.bindings()) state[binding.inputIndex()] = true;
        var descriptors = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < state.length; i++) if (!state[i]) descriptors.add(module.module().inputs().get(i));
        return List.copyOf(descriptors);
    }

    private static Throwable aggregate(Throwable failure, Throwable cleanup) {
        if (failure == null) return cleanup;
        if (failure != cleanup) failure.addSuppressed(cleanup);
        return failure;
    }
}
