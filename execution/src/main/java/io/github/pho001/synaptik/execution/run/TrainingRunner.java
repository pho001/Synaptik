package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.execution.TrainingBuilder;
import io.github.pho001.synaptik.execution.TrainingResult;
import io.github.pho001.synaptik.execution.TrainingSession;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.GradientMode;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.RejectedExecutionException;

/**
 * Owns one compiled training session, borrowing its runtime and batch source. Numerical/source work
 * is synchronous on the run caller; other threads may only sample detached values or send controls.
 * Cold exports download state explicitly. No per-step model readback or asynchronous native work.
 *
 * <p>The caller of {@link #run()} is the sole numerical/source owner. Other threads may observe {@link #snapshot()} or request pause/stop/save/read work; requests are serviced at coherent boundaries, including while paused, not by interrupting native work. Terminal saves must use cold exports. Stop and join before closing an active runner.</p>
 * <p>Source acknowledgement follows the session commit and precedes loss download. A later failure can therefore coexist with committed progress; source acknowledgement failures make exports unsafe rather than fabricating a replayable checkpoint. Full run checkpoints preserve both source cursors, partial metrics, pending SUM gradients and independent monitor/plateau histories. Best checkpoints never imply automatic best-weight restoration.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.TrainingSession
 */
public final class TrainingRunner implements AutoCloseable {
    private static final int MAX_COMMANDS = 32;
    private static final int MAX_DIAGNOSTIC = 1024;
    private final Object gate = new Object();
    private final DeviceRuntime runtime;
    private final TrainingSession session;
    private final BatchSource source;
    private final RunOptions options;
    private java.util.Map<String, String> configuration = java.util.Map.of();
    private Optional<Path> configurationDirectory = Optional.empty();
    private boolean requiresConfigurationDirectory;
    private boolean pendingBestSave;
    private boolean loadedPublishedBest;
    private String bestVersion;
    private RunCheckpoint.OpenedDocument opening;
    private final long batchesPerEpoch;
    private final long examplesPerEpoch;
    private final List<TensorDescriptor> descriptors;
    private final List<List<TensorDescriptor>> signatures;
    private final List<List<TensorDescriptor>> validationSignatures;
    private final ArrayList<DeviceBuffer> uploaded;
    private final MemorySegment lossBytes = MemorySegment.ofArray(new byte[Double.BYTES]);
    private final MemorySegment[] lossTransfers = new MemorySegment[Double.BYTES + 1];
    private final ArrayDeque<Command> commands = new ArrayDeque<>(MAX_COMMANDS);
    private volatile RunSnapshot published;
    private RunPhase phase = RunPhase.READY;
    private boolean started;
    private boolean running;
    private boolean pauseRequested;
    private boolean stopRequested;
    private boolean stopAfterEpochRequested;
    private boolean closed;
    private boolean checkpointUnsafe;
    private long epoch;
    private long position;
    private long completedBatches;
    private long completedExamples;
    private long activeNanos;
    private final ArrayList<LossPoint> lossHistory = new ArrayList<>();
    private OptionalDouble lastLoss;
    private double epochLossSum;
    private long epochLossCount;
    private final BatchSource validationSource;
    private final List<TensorDescriptor> validationDescriptors;
    private final long validationBatchesPerEpoch;
    private final long validationExamplesPerEpoch;
    private final MetricAccumulator trainingMetrics;
    private final MetricAccumulator validationMetrics;
    private final double[] pendingTotals;
    private final long[] pendingCounts;
    private RunStage stage;
    private Optional<EpochMetrics> lastEpoch;
    private long validationEpoch;
    private long validationPosition;
    private long validationExamples;
    private long validationActiveNanos;
    private final int monitorMetricIndex;
    private Optional<MonitorState> monitor;
    private final int plateauMetricIndex;
    private Optional<LearningRateState> learningRate;
    private Optional<PlateauState> plateau;
    private Optional<AccumulationState> accumulation;
    private Optional<String> failure = Optional.empty();

    private enum SaveKind { RUN, MODEL, INFERENCE }
    private sealed interface Command permits SaveCommand, ReadCommand {
        CompletableFuture<?> result();
    }
    private record SaveCommand(Path path, SaveKind kind, List<Path> protectedPaths,
                               CompletableFuture<Path> result) implements Command {}
    private record ReadCommand(String name, long offset, int count,
                               CompletableFuture<StateSlice> result) implements Command {}

    private TrainingRunner(TrainingSession session, BatchSource source, BatchSource validation,
                           RunOptions options, BatchSourceState cursor, RunProgress progress,
                           RunMetrics metrics, BatchSourceState validationCursor) {
        runtime = session.runtime();
        this.session = session;
        this.source = source;
        this.validationSource = validation;
        this.options = options;
        batchesPerEpoch = source.batchesPerEpoch();
        examplesPerEpoch = source.examplesPerEpoch();
        descriptors = session.inputDescriptors();
        validationDescriptors = validation == null ? List.of() : session.evaluationInputDescriptors();
        signatures = source.inputSignatures().stream().map(List::copyOf).toList();
        validationSignatures = validation == null ? List.of()
                : validation.inputSignatures().stream().map(List::copyOf).toList();
        validationBatchesPerEpoch = validation == null ? 0 : validation.batchesPerEpoch();
        validationExamplesPerEpoch = validation == null ? 0 : validation.examplesPerEpoch();
        trainingMetrics = new MetricAccumulator(session.metricNames(), metrics.training());
        validationMetrics = new MetricAccumulator(validation == null ? List.of() : session.evaluationMetricNames(),
                metrics.validation().map(ValidationProgress::metrics).orElseGet(MetricProgress::empty));
        int metricCount = Math.max(trainingMetrics.names.size(), validationMetrics.names.size());
        pendingTotals = new double[metricCount];
        pendingCounts = new long[metricCount];
        uploaded = new ArrayList<>(Math.max(descriptors.size(), validationDescriptors.size()));
        for (int bytes = 1; bytes <= Double.BYTES; bytes *= 2) lossTransfers[bytes] = lossBytes.asSlice(0, bytes);
        epoch = cursor.epoch();
        position = cursor.position();
        completedBatches = progress.completedBatches();
        completedExamples = progress.completedExamples();
        activeNanos = progress.activeNanos();
        lastLoss = progress.lastLoss();
        epochLossSum = progress.epochLossSum();
        epochLossCount = progress.epochLossCount();
        stage = metrics.stage();
        lastEpoch = metrics.lastEpoch();
        lossHistory.addAll(metrics.lossHistory());
        monitor = metrics.monitor();
        monitorMetricIndex = options.monitor().isEmpty() ? -1
                : session.evaluationMetricNames().indexOf(options.monitor().orElseThrow().metric());
        learningRate = metrics.learningRate();
        plateau = metrics.plateau();
        accumulation = metrics.accumulation();
        plateauMetricIndex = options.plateau().isEmpty() ? -1
                : session.evaluationMetricNames().indexOf(options.plateau().orElseThrow().metric());
        if (validation != null) {
            var saved = metrics.validation().orElseThrow();
            validationEpoch = validationCursor.epoch();
            validationPosition = saved.position();
            validationExamples = saved.completedExamples();
            validationActiveNanos = saved.activeNanos();
        }
        publish();
    }

    /**
     * Compiles the builder once and takes ownership of that session without exporting its state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param builder model or frozen step configuration; the runner does not mutate it
     * @param source borrowed training source at its initial cursor
     * @param options total epochs and optional run controls; validation-dependent policies require the validation overload
     * @return the owned runner borrowing the builder's runtime and training source
     */
    public static TrainingRunner create(TrainingBuilder builder, BatchSource source, RunOptions options) {
        return compileAndAttach(builder, source, null, options);
    }

    /**
     * Compiles the builder once with the capabilities required by these sources and run controls.
     * A frozen step must already provide the capabilities used by the run.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param builder model or frozen step configuration; the runner does not mutate it
     * @param source borrowed training source at its initial cursor
     * @param validation independent borrowed validation source at its initial cursor
     * @param options total epochs and optional run controls
     * @return the owned runner borrowing the builder's runtime and both sources
     */
    public static TrainingRunner create(TrainingBuilder builder, BatchSource source,
                                        BatchSource validation, RunOptions options) {
        return compileAndAttach(builder, source, Objects.requireNonNull(validation, "validation"), options);
    }

    private static TrainingRunner compileAndAttach(TrainingBuilder builder, BatchSource source,
                                                   BatchSource validation, RunOptions options) {
        Objects.requireNonNull(builder, "builder");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(options, "options");
        requireValidationSource(source, validation, options);
        var monitor = options.monitor().orElse(null);
        var plateau = options.plateau().orElse(null);
        Optional<List<String>> metrics = Optional.empty();
        if (validation != null) {
            List<String> required = monitor == null
                    ? plateau == null ? List.of() : List.of(plateau.metric())
                    : plateau == null || monitor.metric().equals(plateau.metric())
                            ? List.of(monitor.metric()) : List.of(monitor.metric(), plateau.metric());
            metrics = Optional.of(required);
        }
        OptionalDouble minimum = plateau == null ? OptionalDouble.empty() : OptionalDouble.of(plateau.minRate());
        boolean exportable = monitor != null && monitor.bestCheckpoint().isPresent();
        var requirements = new TrainingBuilder.CompileRequirements(
                options.accumulationSteps() > 1, minimum, metrics, exportable);
        var session = builder.compile(requirements);
        try {
            return attach(session, source, validation, options, null, true);
        } catch (RuntimeException | Error failure) {
            closeOnFailure(session, failure);
            throw failure;
        }
    }

    /**
     * Takes session ownership on success; runtime and sources remain borrowed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param session compiled session transferred to a successfully attached runner; the runtime itself remains borrowed
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @return an owned runner borrowing the supplied runtime and sources
     */
    public static TrainingRunner create(TrainingSession session, BatchSource source, RunOptions options) {
        return attach(session, source, null, options, null, true);
    }

    /**
     * Attaches a compiled session to a synchronous owner loop borrowing independent training and validation sources; validates their declared signatures and run plan before entry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param session compiled session transferred to a successfully attached runner; the runtime itself remains borrowed
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param validation independent borrowed validation source whose inputs match the frozen inference-mode evaluation ABI
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @return an owned runner borrowing the supplied runtime and sources
     */
    public static TrainingRunner create(TrainingSession session, BatchSource source,
                                        BatchSource validation, RunOptions options) {
        return attach(session, source, Objects.requireNonNull(validation, "validation"), options, null, true);
    }

    /**
     * Compiles the frozen training artifact and creates a synchronous owner loop borrowing the runtime and training source; validates its declared signatures and run plan before entry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @param model detached frozen inference/training program and complete matching named values
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param trace run trace accumulator whose context coordinates capture/lowering with the borrowed runtime
     * @return an owned runner borrowing the supplied runtime and sources
     */
    public static TrainingRunner create(DeviceRuntime runtime, ModelArtifact model, BatchSource source,
                                        RunOptions options, RunTrace trace) {
        return construct(runtime, model, source, null, options, trace, null);
    }

    /**
     * Compiles the frozen training artifact and creates a synchronous owner loop borrowing the runtime and independent training/validation sources; validates their declared signatures and run plan before entry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @param model detached frozen inference/training program and complete matching named values
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param validation independent borrowed validation source whose inputs match the frozen inference-mode evaluation ABI
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param trace run trace accumulator whose context coordinates capture/lowering with the borrowed runtime
     * @return an owned runner borrowing the supplied runtime and sources
     */
    public static TrainingRunner create(DeviceRuntime runtime, ModelArtifact model, BatchSource source,
                                        BatchSource validation, RunOptions options, RunTrace trace) {
        return construct(runtime, model, source, Objects.requireNonNull(validation, "validation"), options, trace, null);
    }

    /**
     * Resumes a saved full run when called as a factory, or clears the active pause request in the no-argument control overload.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param trace run trace accumulator whose context coordinates capture/lowering with the borrowed runtime
     * @return a new owned runner restoring complete saved state, consumed cursors and observed histories
     */
    public static TrainingRunner resume(DeviceRuntime runtime, RunCheckpoint checkpoint,
                                        BatchSource source, RunTrace trace) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        return construct(runtime, checkpoint.model(), source, null, checkpoint.options(), trace, checkpoint);
    }

    /**
     * Resumes a saved full run when called as a factory, or clears the active pause request in the no-argument control overload.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @param source borrowed training source whose signatures, epoch geometry and consumed cursor must match the run plan
     * @param validation independent borrowed validation source whose inputs match the frozen inference-mode evaluation ABI
     * @param trace run trace accumulator whose context coordinates capture/lowering with the borrowed runtime
     * @return a new owned runner restoring complete saved state, consumed cursors and observed histories
     */
    public static TrainingRunner resume(DeviceRuntime runtime, RunCheckpoint checkpoint,
                                        BatchSource source, BatchSource validation, RunTrace trace) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        return construct(runtime, checkpoint.model(), source, Objects.requireNonNull(validation, "validation"),
                checkpoint.options(), trace, checkpoint);
    }

    private static TrainingRunner construct(DeviceRuntime runtime, ModelArtifact model, BatchSource source,
                                             BatchSource validation, RunOptions options, RunTrace trace,
                                             RunCheckpoint checkpoint) {
        Objects.requireNonNull(runtime, "runtime");
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(trace, "trace");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(options, "options");
        if (checkpoint != null && checkpoint.validationSource().isPresent() != (validation != null)) {
            throw new IllegalArgumentException("Resume requires exactly the saved validation source configuration");
        }
        requireValidationSource(source, validation, options);
        validateMonitoring(options, model.program().evaluation().map(value -> value.metrics()).orElseGet(List::of));
        if (options.plateau().isPresent()) {
            var training = model.program().training().orElseThrow();
            validatePlateau(options, training.learningRate(), training.optimizer().learningRate());
        }
        if (options.accumulationSteps() > 1 && model.program().training().orElseThrow().accumulationClear().isEmpty()) {
            throw new IllegalArgumentException("Accumulation steps require a graph captured with gradient accumulation");
        }
        var cursor = checkpoint == null ? freshCursor(source) : checkpoint.source();
        var progress = checkpoint == null ? new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0) : checkpoint.progress();
        RunValidation.validateProgress(options, cursor, progress, source.batchesPerEpoch(), source.examplesPerEpoch());
        var program = model.program();
        for (var signature : signatures(source, "Training")) {
            Execution.validateInputs(program, Execution.Phase.TRAINING, signature);
        }
        if (validation != null) {
            for (var signature : signatures(validation, "Validation")) {
                Execution.validateInputs(program, Execution.Phase.EVALUATION, signature);
            }
        }
        TrainingSession session = Execution.on(runtime, trace.context()).load(model).compileTraining();
        try {
            return attach(session, source, validation, options, checkpoint, false);
        } catch (RuntimeException | Error failure) {
            closeOnFailure(session, failure);
            throw failure;
        }
    }

    private static List<List<TensorDescriptor>> signatures(BatchSource source, String phase) {
        var signatures = source.inputSignatures();
        if (signatures.isEmpty()) throw new IllegalArgumentException(phase + " source has no signatures");
        return signatures;
    }

    private static TrainingRunner attach(TrainingSession session, BatchSource source, BatchSource validation,
                                         RunOptions options, RunCheckpoint checkpoint, boolean checkSignatures) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(options, "options");
        synchronized (session.runtime()) {
            session.runtime().checkAccess();
            if (session.isClosed()) throw new IllegalStateException("Training session is closed");
            requireValidationSource(source, validation, options);
            if (checkpoint != null && checkpoint.validationSource().isPresent() != (validation != null)) {
                throw new IllegalArgumentException("Resume requires exactly the saved validation source configuration");
            }
            var cursor = checkpoint == null ? freshCursor(source) : checkpoint.source();
            var progress = checkpoint == null ? new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0) : checkpoint.progress();
            RunValidation.validateProgress(options, cursor, progress, source.batchesPerEpoch(), source.examplesPerEpoch());
            if (checkSignatures) {
                for (var signature : signatures(source, "Training")) session.validateInputDescriptors(signature);
            }
            BatchSourceState validationCursor = null;
            if (validation != null) {
                if (!session.hasEvaluation()) throw new IllegalArgumentException("Validation requires a captured evaluation program");
                if (checkSignatures) {
                    for (var signature : signatures(validation, "Validation")) session.validateEvaluationInputDescriptors(signature);
                }
                validationCursor = checkpoint == null ? freshCursor(validation) : checkpoint.validationSource().orElseThrow();
            }
            validateMonitoring(options, validation == null ? List.of() : session.evaluationMetricNames());
            validatePlateau(options, session.learningRateSchedule(), session.optimizer().learningRate());
            if (options.accumulationSteps() > 1 && !session.hasGradientAccumulation()) {
                throw new IllegalArgumentException("Accumulation steps require a graph captured with gradient accumulation");
            }
            if (options.monitor().isPresent() && options.monitor().orElseThrow().bestCheckpoint().isPresent()) session.program();
            RunMetrics metrics = checkpoint == null ? initialMetrics(session, validation, options) : checkpoint.metrics();
            RunValidation.validateMetrics(session.metricNames(),
                    validation == null ? List.of() : session.evaluationMetricNames(),
                    cursor, validationCursor, source, validation, metrics);
            var runner = new TrainingRunner(session, source, validation, options, cursor, progress, metrics, validationCursor);
            if (checkpoint != null) {
                runner.configuration = checkpoint.configuration();
                runner.configurationDirectory = checkpoint.directory();
                runner.requiresConfigurationDirectory = checkpoint.requiresDirectory();
                runner.opening = checkpoint.opening().orElse(null);
                runner.loadedPublishedBest = checkpoint.publishedBest();
                runner.bestVersion = checkpoint.bestDestinationVersion().orElse(null);
                checkpoint.pendingBestSave().ifPresent(pending -> {
                    runner.pendingBestSave = true;
                    runner.bestVersion = pending.expectedVersion().orElse(null);
                });
                if (runner.bestVersion == null && runner.opening != null && (runner.loadedPublishedBest
                        || (runner.opening.bestAlias().isPresent()
                        && runner.opening.bestAlias().equals(options.monitor().flatMap(ValidationMonitor::bestCheckpoint))))) {
                    runner.bestVersion = runner.opening.version();
                }
                restoreSources(source, cursor, validation, validationCursor);
            }
            return runner;
        }
    }

    private static RunMetrics initialMetrics(TrainingSession session, BatchSource validation, RunOptions options) {
        var evaluation = validation == null ? Optional.<ValidationProgress>empty() : Optional.of(new ValidationProgress(
                0, validation.batchesPerEpoch(), validation.examplesPerEpoch(), 0, 0,
                MetricProgress.empty(session.evaluationMetricNames())));
        Optional<LearningRateState> rate = session.learningRateSchedule().isEmpty() ? Optional.empty()
                : Optional.of(session.learningRateState());
        return new RunMetrics(RunStage.TRAINING, MetricProgress.empty(session.metricNames()), evaluation, Optional.empty(),
                options.monitor().map(ignored -> MonitorState.initial()), rate,
                options.plateau().map(ignored -> PlateauState.initial()), session.hasGradientAccumulation()
                        ? Optional.of(session.accumulationState()) : Optional.empty());
    }

    private static void requireValidationSource(BatchSource source, BatchSource validation, RunOptions options) {
        if (validation == source) throw new IllegalArgumentException("Training and validation must have independent cursors");
        if (validation == null && options.monitor().isPresent()) {
            throw new IllegalArgumentException("A validation monitor requires a validation source");
        }
        if (validation == null && options.plateau().isPresent()) {
            throw new IllegalArgumentException("Plateau scheduling requires a validation source");
        }
    }

    private static void validateMonitoring(RunOptions options, List<String> names) {
        if (options.monitor().isPresent() && !names.contains(options.monitor().orElseThrow().metric())) {
            throw new IllegalArgumentException("Monitor metric is not in the frozen evaluation program");
        }
        if (options.plateau().isPresent() && !names.contains(options.plateau().orElseThrow().metric())) {
            throw new IllegalArgumentException("Plateau metric is not in the frozen evaluation program");
        }
    }

    private static void validatePlateau(RunOptions options, Optional<LearningRateSchedule> schedule, double initialRate) {
        if (options.plateau().isEmpty()) return;
        if (schedule.isEmpty()) throw new IllegalArgumentException("Plateau scheduling requires a runtime learning-rate graph");
        if (options.plateau().orElseThrow().minRate() > initialRate) {
            throw new IllegalArgumentException("Plateau minimum exceeds the optimizer's initial learning rate");
        }
    }

    private static void restoreSources(BatchSource source, BatchSourceState cursor,
                                        BatchSource validation, BatchSourceState validationCursor) {
        Runnable trainingCommit = Objects.requireNonNull(source.prepareRestore(cursor));
        Runnable validationCommit = validation == null ? null
                : Objects.requireNonNull(validation.prepareRestore(validationCursor));
        trainingCommit.run();
        if (validationCommit != null) validationCommit.run();
    }

    private static BatchSourceState freshCursor(BatchSource source) {
        Objects.requireNonNull(source, "source");
        BatchSourceState cursor = Objects.requireNonNull(source.snapshot(), "source snapshot");
        if (cursor.epoch() != 0 || cursor.position() != 0) {
            throw new IllegalArgumentException("A new run requires a pristine source at epoch 0, position 0");
        }
        return cursor;
    }

    /**
     * May be invoked exactly once, including when a stop was requested before admission.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @throws java.io.IOException if source reading or an automatic best-checkpoint publication fails during the owner loop
     */
    public void run() throws IOException {
        synchronized (gate) {
            requireOpen();
            if (started) throw new IllegalStateException("Training runner may only run once");
            requireBestVersion();
            started = true;
            running = true;
        }
        RunPhase outcome = RunPhase.STOPPED;
        Throwable primary = null;
        try {
            while (awaitAdmission()) {
                if (pendingBestSave) publishBest();
                if (monitorStopped()) { outcome = RunPhase.EARLY_STOPPED; break; }
                if (stage == RunStage.TRAINING) {
                    if (position == batchesPerEpoch) {
                        if (source.peek() != null) throw new IOException("Batch source exceeds its declared epoch size");
                        if (completedExamples != Math.multiplyExact(epoch + 1, examplesPerEpoch)) {
                            throw new IOException("Batch source examples differ from its declared epoch size");
                        }
                        if (validationSource != null) beginValidation();
                        else if (completeEpoch()) { outcome = completionPhase(); break; }
                        publish();
                        continue;
                    }
                    long startedNanos = System.nanoTime();
                    try {
                        TrainingBatch batch = source.peek();
                        if (batch == null) throw new IOException("Batch source ended before its declared epoch size");
                        step(batch);
                    } finally {
                        activeNanos = saturatingAdd(activeNanos, Math.max(0, System.nanoTime() - startedNanos));
                    }
                } else {
                    if (validationPosition == validationBatchesPerEpoch) {
                        if (validationSource.peek() != null) throw new IOException("Validation source exceeds its declared epoch size");
                        if (validationExamples != validationExamplesPerEpoch) {
                            throw new IOException("Validation examples differ from its declared epoch size");
                        }
                        if (completeEpoch()) { outcome = completionPhase(); break; }
                        publish();
                        continue;
                    }
                    long startedNanos = System.nanoTime();
                    try {
                        TrainingBatch batch = validationSource.peek();
                        if (batch == null) throw new IOException("Validation source ended before its declared epoch size");
                        validationStep(batch);
                    } finally {
                        validationActiveNanos = saturatingAdd(validationActiveNanos, Math.max(0, System.nanoTime() - startedNanos));
                    }
                }
                publish();
            }
        } catch (IOException | RuntimeException | Error error) {
            primary = error;
            outcome = RunPhase.FAILED;
            failure = Optional.of(diagnostic(error));
            throw error;
        } finally {
            finish(outcome, primary);
        }
    }

    /**
     * Returns the latest detached published lifecycle/progress view without downloading state or executing native work.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return the latest detached published lifecycle, committed counters and metric/controller histories without native work
     */
    public RunSnapshot snapshot() { return published; }

    /**
     * Requests pausing at the next safe boundary; it does not interrupt native work already in progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    public void requestPause() {
        synchronized (gate) {
            if (terminal()) return;
            pauseRequested = true;
            gate.notifyAll();
        }
    }

    /**
     * Clears the active pause request and wakes the owner; numerical work remains on the run caller.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    public void resume() {
        synchronized (gate) {
            if (terminal()) return;
            pauseRequested = false;
            gate.notifyAll();
        }
    }

    /**
     * Requests termination at a safe boundary and wakes a paused owner; it does not roll back a committed batch.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runControls"}
     */
    public void requestStop() {
        synchronized (gate) {
            if (terminal()) return;
            stopRequested = true;
            gate.notifyAll();
        }
    }

    /**
     * Requests termination at the next epoch boundary, after training and any validation for the current epoch.
     * If the runner is already at an epoch boundary, it stops before starting the next epoch.
     * A paused run inside an epoch must resume to reach the boundary.
     */
    public void requestStopAfterEpoch() {
        synchronized (gate) {
            if (terminal()) return;
            stopAfterEpochRequested = true;
            gate.notifyAll();
        }
    }

    /**
     * Queues a full run checkpoint including authoritative source cursors and observed controller history at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a future completed with the path after successful coherent run-checkpoint publication
     */
    public CompletableFuture<Path> saveRun(Path path) { return saveRun(path, List.of()); }
    /**
     * Queues a full frozen training-model artifact export on the numerical owner at a coherent boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a future completed with the path after successful coherent full-model publication
     */
    public CompletableFuture<Path> saveModel(Path path) { return saveModel(path, List.of()); }
    /**
     * Exports an inference-only artifact, projecting away training-only slots; runner overloads queue this at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a future completed with the path after successful coherent inference-only publication
     */
    public CompletableFuture<Path> saveInference(Path path) { return saveInference(path, List.of()); }

    /**
     * Queues a full run checkpoint including authoritative source cursors and observed controller history at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param protectedPaths input/checkpoint filesystem targets that this export must not overwrite, including recognized aliases
     * @return a future completed with the path after successful coherent run-checkpoint publication
     */
    public CompletableFuture<Path> saveRun(Path path, List<Path> protectedPaths) {
        return enqueueSave(path, SaveKind.RUN, protectedPaths);
    }
    /**
     * Queues a full frozen training-model artifact export on the numerical owner at a coherent boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param protectedPaths input/checkpoint filesystem targets that this export must not overwrite, including recognized aliases
     * @return a future completed with the path after successful coherent full-model publication
     */
    public CompletableFuture<Path> saveModel(Path path, List<Path> protectedPaths) {
        return enqueueSave(path, SaveKind.MODEL, protectedPaths);
    }
    /**
     * Exports an inference-only artifact, projecting away training-only slots; runner overloads queue this at a safe boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param protectedPaths input/checkpoint filesystem targets that this export must not overwrite, including recognized aliases
     * @return a future completed with the path after successful coherent inference-only publication
     */
    public CompletableFuture<Path> saveInference(Path path, List<Path> protectedPaths) {
        return enqueueSave(path, SaveKind.INFERENCE, protectedPaths);
    }

    /**
     * Queues an explicit read on the numerical owner at a coherent batch boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param name exact existing named state entry whose flattened lanes should be inspected
     * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
     * @param count nonnegative metric denominator, or state-window lane count as declared; a state window is limited to 256 lanes
     * @return a future completed with a coherent bounded detached lane slice
     */
    public CompletableFuture<StateSlice> readState(String name, long offset, int count) {
        Objects.requireNonNull(name, "name");
        var future = new CompletableFuture<StateSlice>();
        enqueue(new ReadCommand(name, offset, count, future));
        return future;
    }

    /**
     * Attaches a detached reopen recipe before the owner loop starts; all run saves retain it.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param values detached immutable string properties used as saved reopen or selection provenance
     * @return this runner after attaching a detached cold reopen/provenance recipe
     */
    public TrainingRunner configuration(java.util.Map<String, String> values) {
        return configure(values, configurationDirectory);
    }

    /**
     * Attaches a cold reopen recipe relative to the supplied document's directory.
     * Live and best saves rebase the recipe to their publication destinations.
     */
    public TrainingRunner configuration(java.util.Map<String, String> values, Path document) throws IOException {
        return configure(values, Optional.of(RunFiles.documentDirectory(document)));
    }

    /**
     * Authorizes automatic best publication to replace the run document it was opened from.
     * Needed only when decoding an already admitted artifact rather than using {@link RunFiles#load(Path)}.
     * Call before running, only when the configured best target aliases that input. Use the same
     * {@link Artifacts.Opened} used to decode the checkpoint, not a separately sampled token.
     */
    public void authorizeBestReplacement(Artifacts.Opened input) {
        synchronized (gate) {
            requireColdAccess();
            if (started) throw new IllegalStateException("Best replacement must be authorized before training starts");
            if (options.monitor().flatMap(ValidationMonitor::bestCheckpoint).isEmpty()) {
                throw new IllegalStateException("The run has no automatic best destination");
            }
            String version = Objects.requireNonNull(input.version(), "input version");
            // A persisted failed CAS must not acquire permission to overwrite a newer document.
            if (bestVersion == null) bestVersion = version;
        }
    }

    private TrainingRunner configure(java.util.Map<String, String> values, Optional<Path> directory) {
        synchronized (gate) {
            requireColdAccess();
            if (started) throw new IllegalStateException("Run configuration must be attached before training starts");
            configuration = java.util.Map.copyOf(values);
            configurationDirectory = directory;
            if (directory.isPresent()) requiresConfigurationDirectory = false;
            return this;
        }
    }

    /**
     * Cold, coherent full training state plus authoritative source position and detached progress.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a full coherent detached run continuation including current device state and authoritative source positions
     */
    public RunCheckpoint checkpoint() {
        synchronized (gate) {
            requireColdAccess();
            return checkpointAtBoundary();
        }
    }

    /**
     * Explicitly downloads the current full training artifact at a cold coherent boundary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a detached complete current training artifact
     */
    public ModelArtifact modelArtifact() {
        synchronized (gate) {
            requireColdAccess();
            return session.artifact().withoutRunSection();
        }
    }

    /**
     * Explicitly downloads only inference-required named state, excluding unused optimizer/scaler/accumulation slots.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a detached inference-only frozen program and required state projection
     */
    public ModelArtifact inferenceArtifact() {
        synchronized (gate) {
            requireColdAccess();
            return session.inferenceArtifact().withoutRunSection();
        }
    }

    /**
     * Releases owned resources idempotently without closing borrowed runtime/data owners; an active runner must first stop and join.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     */
    @Override public void close() {
        List<Command> pending = List.of();
        try {
            synchronized (gate) {
                if (closed) return;
                if (running) throw new IllegalStateException("Request stop and join the active run before closing it");
                closed = true;
                phase = RunPhase.CLOSED;
                pending = drainCommands();
                try {
                    session.close();
                } finally {
                    publish();
                }
            }
        } finally {
            if (!pending.isEmpty()) reject(pending, new IllegalStateException("Training runner is closed"));
        }
    }

    private boolean awaitAdmission() {
        int saved = 0;
        for (;;) {
            Command command;
            synchronized (gate) {
                if (stopRequested || stopAfterEpochRequested && stage == RunStage.TRAINING && position == 0) return false;
                RunPhase next = pauseRequested ? RunPhase.PAUSED : RunPhase.RUNNING;
                if (phase != next) {
                    phase = next;
                    publish();
                }
                // Bound work per running boundary even if producers continuously refill the queue.
                if (!pauseRequested && saved == MAX_COMMANDS) return true;
                command = commands.pollFirst();
                if (command == null) {
                    if (!pauseRequested) return true;
                    try {
                        gate.wait();
                    } catch (InterruptedException interrupted) {
                        stopRequested = true;
                        Thread.currentThread().interrupt();
                    }
                    continue;
                }
            }
            if (!command.result().isDone()) executeCommand(command);
            saved++;
        }
    }

    private void beginValidation() throws IOException {
        if (validationEpoch != epoch) {
            validationSource.nextEpoch();
            validationEpoch++;
            validationPosition = 0;
            validationExamples = 0;
            validationActiveNanos = 0;
            validationMetrics.clear();
        }
        stage = RunStage.VALIDATION;
    }

    private boolean completeEpoch() throws IOException {
        lastEpoch = Optional.of(new EpochMetrics(epoch, trainingMetrics.snapshot(),
                validationSource == null ? Optional.empty() : Optional.of(validationMetrics.snapshot()),
                epochLossCount == 0 ? OptionalDouble.empty() : OptionalDouble.of(epochLossSum / epochLossCount)));
        if (lossHistory.isEmpty() || lossHistory.getLast().epoch() != epoch) {
            if (lossHistory.size() == RunMetrics.MAX_LOSS_HISTORY) lossHistory.removeFirst();
            lossHistory.add(LossPoint.from(lastEpoch.orElseThrow()));
        }
        observePlateau();
        observeValidation();
        if (monitorStopped() || epoch + 1 == options.epochs()) return true;
        source.nextEpoch();
        epoch++;
        position = 0;
        epochLossSum = 0;
        epochLossCount = 0;
        trainingMetrics.clear();
        stage = RunStage.TRAINING;
        return false;
    }

    private void observePlateau() {
        if (plateau.isEmpty() || plateau.orElseThrow().history().lastEvaluatedEpoch() == epoch) return;
        LearningRateState previous = learningRate.orElseThrow();
        MetricTotal metric = lastEpoch.orElseThrow().validation().orElseThrow().totals().get(plateauMetricIndex);
        PlateauState.Decision decision = plateau.orElseThrow().observe(epoch, metric,
                options.plateau().orElseThrow(), previous.baseRate());
        Optional<PlateauState> nextPlateau = Optional.of(decision.state());
        boolean changed = decision.baseRate() != previous.baseRate();
        Optional<LearningRateState> nextRate = changed
                ? Optional.of(new LearningRateState(previous.updates(), decision.baseRate(), previous.factor())) : learningRate;
        if (changed) {
            long before = session.stateVersion();
            try {
                session.setBaseLearningRate(decision.baseRate());
            } catch (RuntimeException | Error error) {
                if (session.stateVersion() != before) {
                    learningRate = nextRate;
                    plateau = nextPlateau;
                }
                throw error;
            }
        }
        learningRate = nextRate;
        plateau = nextPlateau;
    }

    private void observeValidation() throws IOException {
        if (monitor.isEmpty() || monitor.orElseThrow().lastEvaluatedEpoch() == epoch) return;
        ValidationMonitor policy = options.monitor().orElseThrow();
        MetricTotal metric = lastEpoch.orElseThrow().validation().orElseThrow().totals().get(monitorMetricIndex);
        MonitorState candidate = monitor.orElseThrow().observe(epoch, metric, policy);
        monitor = Optional.of(candidate);
        if (candidate.bestEpoch().isPresent() && candidate.bestEpoch().getAsLong() == epoch
                && policy.bestCheckpoint().isPresent()) {
            pendingBestSave = true;
            publishBest();
        }
    }

    /** Retries a failed automatic best publication without executing batches or controller decisions. */
    public void retryBestSave() throws IOException {
        synchronized (gate) {
            requireColdAccess();
            if (!pendingBestSave) throw new IllegalStateException("No pending best publication to retry");
            publishBest();
        }
    }

    private void publishBest() throws IOException {
        Path target = options.monitor().orElseThrow().bestCheckpoint().orElseThrow();
        var opened = openingAt(target);
        boolean replacesOpening = opened != null && ArtifactPaths.samePublicationPath(opening.path(), target);
        if (bestVersion == null && opened != null) bestVersion = opened.version();
        bestVersion = RunFiles.publishBest(target, bestVersion, checkpointAtBoundary());
        if (replacesOpening) opening = new RunCheckpoint.OpenedDocument(opening.path(), bestVersion, Optional.of(target));
        pendingBestSave = false;
    }

    private boolean monitorStopped() {
        return monitor.isPresent() && monitor.orElseThrow().shouldStop(options.monitor().orElseThrow());
    }

    private RunPhase completionPhase() {
        return monitorStopped() ? RunPhase.EARLY_STOPPED : RunPhase.COMPLETED;
    }

    private void step(TrainingBatch batch) {
        List<HostValue> values = batch.inputs();
        if (!matchesSignature(signatures, values)) throw new IllegalArgumentException("Undeclared training batch signature");
        long nextExamples = Math.addExact(completedExamples, batch.examples());
        if (nextExamples > Math.multiplyExact(epoch + 1, examplesPerEpoch)) {
            throw new IllegalArgumentException("Training batch exceeds the source's declared example count");
        }
        long before = session.stateVersion();
        boolean acknowledgementAttempted = false;
        Throwable primary = null;
        try {
            for (int i = 0; i < values.size(); i++) {
                HostValue value = values.get(i);
                uploaded.add(runtime.upload(value.descriptor(), value.data()));
            }
            try (TrainingResult result = session.step(uploaded, nextGradientMode())) {
                acknowledgementAttempted = true;
                acknowledge(nextExamples);
                double loss = downloadLoss(result.loss());
                lastLoss = OptionalDouble.of(loss);
                epochLossSum += loss;
                epochLossCount++;
                readMetrics(result.outputs(), 1, trainingMetrics);
                double factor = learningRate.isEmpty() ? 0 : downloadLoss(result.learningRateFactor());
                long updates = learningRate.isEmpty() && accumulation.isEmpty() ? 0 : downloadCounter(result.optimizerUpdates());
                LearningRateState nextRate = readLearningRate(factor, updates);
                AccumulationState nextAccumulation = readAccumulation(result, updates);
                Optional<LearningRateState> rate = nextRate == null || nextRate == learningRate.orElseThrow()
                        ? learningRate : Optional.of(nextRate);
                Optional<AccumulationState> pending = nextAccumulation == null || nextAccumulation == accumulation.orElseThrow()
                        ? accumulation : Optional.of(nextAccumulation);
                trainingMetrics.commit(pendingTotals, pendingCounts);
                learningRate = rate;
                accumulation = pending;
            }
        } catch (RuntimeException | Error error) {
            primary = error;
            if (!acknowledgementAttempted && session.stateVersion() != before) {
                // step may have committed before old-state/publication cleanup failed.
                try { acknowledge(nextExamples); }
                catch (RuntimeException | Error acknowledgement) {
                    if (acknowledgement != error) error.addSuppressed(acknowledgement);
                }
            }
            throw error;
        } finally {
            closeInputs(primary);
        }
    }

    private void validationStep(TrainingBatch batch) {
        List<HostValue> values = batch.inputs();
        if (!matchesSignature(validationSignatures, values)) throw new IllegalArgumentException("Undeclared validation batch signature");
        long nextExamples = Math.addExact(validationExamples, batch.examples());
        if (nextExamples > validationExamplesPerEpoch) throw new IllegalArgumentException("Validation example count exceeded");
        Throwable primary = null;
        try {
            for (HostValue value : values) uploaded.add(runtime.upload(value.descriptor(), value.data()));
            try (StatefulResult result = session.evaluate(uploaded)) {
                readMetrics(result.outputs(), 0, validationMetrics);
                checkpointUnsafe = true;
                validationSource.advance();
                validationPosition++;
                validationExamples = nextExamples;
                validationMetrics.commit(pendingTotals, pendingCounts);
                checkpointUnsafe = false;
            }
        } catch (RuntimeException | Error error) {
            primary = error;
            throw error;
        } finally {
            closeInputs(primary);
        }
    }

    private static boolean matchesSignature(List<List<TensorDescriptor>> signatures, List<HostValue> values) {
        for (var signature : signatures) {
            if (signature.size() != values.size()) continue;
            boolean matches = true;
            for (int i = 0; i < signature.size(); i++) {
                if (!signature.get(i).equals(values.get(i).descriptor())) { matches = false; break; }
            }
            if (matches) return true;
        }
        return false;
    }

    private GradientMode nextGradientMode() {
        if (accumulation.isEmpty()) return GradientMode.RESET_AND_STEP;
        long pending = accumulation.orElseThrow().pendingBatches();
        if (options.accumulationSteps() == 1) {
            return pending == 0 ? GradientMode.RESET_AND_STEP : GradientMode.ACCUMULATE_AND_STEP;
        }
        return pending >= options.accumulationSteps() - 1L || position + 1 == batchesPerEpoch
                ? GradientMode.ACCUMULATE_AND_STEP : GradientMode.ACCUMULATE;
    }

    private AccumulationState readAccumulation(TrainingResult result, long updates) {
        if (accumulation.isEmpty()) return null;
        long pending = downloadCounter(result.pendingGradientBatches());
        AccumulationState previous = accumulation.orElseThrow();
        if (updates < previous.optimizerUpdates()) throw new IllegalStateException("Optimizer update counter regressed");
        return updates == previous.optimizerUpdates() && pending == previous.pendingBatches()
                ? previous : new AccumulationState(updates, pending);
    }

    private LearningRateState readLearningRate(double factor, long updates) {
        if (learningRate.isEmpty()) return null;
        LearningRateState previous = learningRate.orElseThrow();
        if (updates < previous.updates()) throw new IllegalStateException("Optimizer update counter regressed");
        if (updates == previous.updates()
                && Double.doubleToRawLongBits(factor) == Double.doubleToRawLongBits(previous.factor())) return previous;
        return new LearningRateState(updates, previous.baseRate(), factor);
    }

    private long downloadCounter(DeviceBuffer value) {
        if (value.descriptor().shape().rank() != 0
                || value.descriptor().dataType() != io.github.pho001.synaptik.tensor.dtype.DataType.INT64) {
            throw new IllegalStateException("Counter must be an INT64 scalar");
        }
        value.copyTo(lossTransfers[8]);
        return lossBytes.get(ValueLayout.JAVA_LONG_UNALIGNED, 0);
    }

    private void readMetrics(List<DeviceBuffer> outputs, int offset, MetricAccumulator accumulator) {
        for (int i = 0; i < accumulator.names.size(); i++) {
            double total = downloadLoss(outputs.get(offset + i * 2));
            long count = downloadCounter(outputs.get(offset + i * 2 + 1));
            if (count < 0 || (count == 0 && total != 0)) throw new IllegalStateException("Invalid metric total/count");
            pendingTotals[i] = accumulator.totals[i] + total;
            pendingCounts[i] = Math.addExact(accumulator.counts[i], count);
        }
        Math.incrementExact(accumulator.observedBatches);
    }

    private void acknowledge(long nextExamples) {
        completedBatches++;
        completedExamples = nextExamples;
        checkpointUnsafe = true;
        source.advance();
        position++;
        checkpointUnsafe = false;
    }

    private double downloadLoss(DeviceBuffer loss) {
        TensorDescriptor descriptor = loss.descriptor();
        if (descriptor.shape().rank() != 0 || !descriptor.dataType().isFloating()) {
            throw new IllegalStateException("Training loss must be a floating scalar");
        }
        int bytes = descriptor.dataType().bitWidth() / Byte.SIZE;
        loss.copyTo(lossTransfers[bytes]);
        return switch (descriptor.dataType()) {
            case FLOAT64 -> lossBytes.get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0);
            case FLOAT32 -> lossBytes.get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0);
            case FLOAT16 -> Float16Bits.toFloat(lossBytes.get(ValueLayout.JAVA_SHORT_UNALIGNED, 0));
            case BFLOAT16 -> BFloat16Bits.toFloat(lossBytes.get(ValueLayout.JAVA_SHORT_UNALIGNED, 0));
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(lossBytes.get(ValueLayout.JAVA_BYTE, 0));
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(lossBytes.get(ValueLayout.JAVA_BYTE, 0));
            default -> throw new IllegalStateException("Unsupported floating loss type: " + descriptor.dataType());
        };
    }

    private void closeInputs(Throwable primary) {
        Throwable failure = primary;
        for (int i = uploaded.size() - 1; i >= 0; i--) {
            try { uploaded.get(i).close(); }
            catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (failure != cleanup) failure.addSuppressed(cleanup);
            }
        }
        uploaded.clear();
        if (primary == null) {
            if (failure instanceof Error error) throw error;
            if (failure != null) throw (RuntimeException) failure;
        }
    }

    private CompletableFuture<Path> enqueueSave(Path path, SaveKind kind, List<Path> protectedPaths) {
        Objects.requireNonNull(path, "path");
        var future = new CompletableFuture<Path>();
        enqueue(new SaveCommand(path, kind, List.copyOf(protectedPaths), future));
        return future;
    }

    private void enqueue(Command command) {
        synchronized (gate) {
            if (command instanceof SaveCommand save && options.monitor().isPresent()
                    && options.monitor().orElseThrow().bestCheckpoint().isPresent()
                    && options.monitor().orElseThrow().bestCheckpoint().orElseThrow()
                    .equals(save.path().toAbsolutePath().normalize())) {
                command.result().completeExceptionally(new RejectedExecutionException("The best checkpoint target is reserved for improvements"));
            } else if (terminal()) {
                command.result().completeExceptionally(new RejectedExecutionException("Training runner is terminal; use a cold export"));
            } else if (commands.size() == MAX_COMMANDS) {
                command.result().completeExceptionally(new RejectedExecutionException("Training command queue is full"));
            } else {
                commands.addLast(command);
                gate.notifyAll();
            }
        }
    }

    private void executeCommand(Command command) {
        if (command instanceof SaveCommand save) {
            executeSave(save);
            return;
        }
        ReadCommand read = (ReadCommand) command;
        try {
            requireCoherent();
            read.result().complete(session.readState(read.name(), read.offset(), read.count()));
        } catch (RuntimeException error) {
            read.result().completeExceptionally(error);
        } catch (Error error) {
            read.result().completeExceptionally(error);
            throw error;
        }
    }

    private void executeSave(SaveCommand command) {
        try {
            requireCoherent();
            for (Path protectedPath : command.protectedPaths()) {
                if (ArtifactPaths.sameTarget(command.path(), protectedPath)) {
                    throw new IllegalArgumentException("Save target aliases protected input: " + protectedPath);
                }
            }
            if (options.monitor().isPresent() && options.monitor().orElseThrow().bestCheckpoint().isPresent()
                    && ArtifactPaths.sameTarget(command.path(), options.monitor().orElseThrow().bestCheckpoint().orElseThrow())) {
                throw new IllegalArgumentException("The best checkpoint target is reserved for improvements");
            }
            var path = command.path();
            var opened = openingAt(path);
            boolean replacesOpening = opened != null && ArtifactPaths.samePublicationPath(opening.path(), path);
            String version = switch (command.kind()) {
                case RUN -> RunFiles.publish(path, checkpointAtBoundary(opened), RunCheckpointLimits.defaults());
                case MODEL -> RunFiles.publishArtifact(path, session.artifact().withoutRunSection(), opened);
                case INFERENCE -> RunFiles.publishArtifact(path, session.inferenceArtifact().withoutRunSection(), opened);
            };
            if (replacesOpening) opening = new RunCheckpoint.OpenedDocument(opening.path(), version, opened.bestAlias());
            command.result().complete(path);
        } catch (IOException | RuntimeException error) {
            command.result().completeExceptionally(error);
        } catch (Error error) {
            command.result().completeExceptionally(error);
            throw error;
        }
    }

    private RunCheckpoint.OpenedDocument openingAt(Path path) throws IOException {
        if (opening == null || !RunFiles.isOpenedTarget(path, opening)) return null;
        // Bind the CAS to the requested path even if a hard link ceases to alias the input before publishing.
        return new RunCheckpoint.OpenedDocument(path, opening.version(), opening.bestAlias());
    }

    private RunCheckpoint checkpointAtBoundary() {
        return checkpointAtBoundary(opening);
    }

    private RunCheckpoint checkpointAtBoundary(RunCheckpoint.OpenedDocument opened) {
        requireBestVersion();
        requireCoherent();
        BatchSourceState cursor = source.snapshot();
        if (cursor.epoch() != epoch || cursor.position() != position) {
            checkpointUnsafe = true;
            throw new IllegalStateException("Batch source cursor changed outside the training owner loop");
        }
        RunProgress progress = progress();
        RunValidation.validateProgress(options, cursor, progress, batchesPerEpoch, examplesPerEpoch);
        BatchSourceState validationCursor = validationSource == null ? null : validationSource.snapshot();
        if (validationCursor != null && (validationCursor.epoch() != validationEpoch
                || validationCursor.position() != validationPosition)) {
            checkpointUnsafe = true;
            throw new IllegalStateException("Validation source cursor changed outside the training owner loop");
        }
        ModelArtifact model = session.artifact();
        Optional<LearningRateState> exactRate = session.learningRateSchedule().isEmpty() ? Optional.empty()
                : Optional.of(LearningRateState.from(model.state(), session.optimizer()));
        Optional<AccumulationState> exactAccumulation = session.hasGradientAccumulation()
                ? Optional.of(AccumulationState.from(model.state(), session.optimizer())) : Optional.empty();
        RunMetrics metrics = metrics(monitor, exactRate, exactAccumulation);
        RunValidation.validateMetrics(session.metricNames(),
                validationSource == null ? List.of() : session.evaluationMetricNames(),
                cursor, validationCursor, source, validationSource, metrics);
        var knownBest = Optional.ofNullable(bestVersion);
        Optional<RunCheckpoint.PendingBestSave> pending = pendingBestSave
                ? Optional.of(new RunCheckpoint.PendingBestSave(knownBest)) : Optional.empty();
        return new RunCheckpoint(model.withoutRunSection(), options, cursor, progress, metrics,
                Optional.ofNullable(validationCursor), configuration, configurationDirectory, pending,
                Optional.ofNullable(opened), false, pendingBestSave ? Optional.empty() : knownBest,
                requiresConfigurationDirectory);
    }

    private void requireBestVersion() {
        if (loadedPublishedBest && opening == null && bestVersion == null) {
            throw new IllegalStateException("Open the best checkpoint with its exact document version before resuming or exporting its run");
        }
    }

    private void requireColdAccess() {
        requireOpen();
        if (running) throw new IllegalStateException("Cold exports require a non-running training runner; queue a save instead");
        requireCoherent();
    }

    private void requireCoherent() {
        if (checkpointUnsafe) throw new IllegalStateException("Cannot export: model committed but source acknowledgement failed");
    }

    private void requireOpen() {
        if (closed) throw new IllegalStateException("Training runner is closed");
    }

    private boolean terminal() {
        return closed || phase == RunPhase.STOPPED || phase == RunPhase.COMPLETED
                || phase == RunPhase.EARLY_STOPPED || phase == RunPhase.FAILED;
    }

    private RunProgress progress() {
        return new RunProgress(completedBatches, completedExamples, activeNanos, lastLoss, epochLossSum, epochLossCount);
    }

    private void publish() {
        published = new RunSnapshot(phase, options, epoch, position, batchesPerEpoch, examplesPerEpoch,
                progress(), failure, metrics(monitor, learningRate, accumulation));
    }

    private RunMetrics metrics(Optional<MonitorState> monitorState, Optional<LearningRateState> rate,
                               Optional<AccumulationState> pending) {
        return new RunMetrics(stage, trainingMetrics.snapshot(),
                validationSource == null ? Optional.empty() : Optional.of(new ValidationProgress(
                        validationPosition, validationBatchesPerEpoch, validationExamplesPerEpoch,
                        validationExamples, validationActiveNanos, validationMetrics.snapshot())), lastEpoch, monitorState, rate, plateau, pending, lossHistory);
    }

    private void finish(RunPhase outcome, Throwable cause) {
        List<Command> pending;
        synchronized (gate) {
            phase = outcome;
            running = false;
            publish();
            pending = drainCommands();
            gate.notifyAll();
        }
        reject(pending, cause == null ? new IllegalStateException("Training run is " + outcome) : cause);
    }

    private List<Command> drainCommands() {
        List<Command> pending = new ArrayList<>(commands);
        commands.clear();
        return pending;
    }

    private static void reject(List<Command> commands, Throwable failure) {
        for (Command command : commands) command.result().completeExceptionally(failure);
    }


    private static void requireMetricNames(MetricProgress progress, List<String> expected) {
        if (progress.totals().size() != expected.size()) throw new IllegalArgumentException("Metric names differ from frozen graph");
        for (int i = 0; i < expected.size(); i++) {
            if (!expected.get(i).equals(progress.totals().get(i).name())) {
                throw new IllegalArgumentException("Metric names differ from frozen graph");
            }
        }
    }

    private static final class MetricAccumulator {
        private final List<String> names;
        private final double[] totals;
        private final long[] counts;
        private long observedBatches;

        private MetricAccumulator(List<String> names, MetricProgress progress) {
            requireMetricNames(progress, names);
            this.names = List.copyOf(names);
            totals = new double[names.size()];
            counts = new long[names.size()];
            observedBatches = progress.observedBatches();
            for (int i = 0; i < names.size(); i++) {
                totals[i] = progress.totals().get(i).total();
                counts[i] = progress.totals().get(i).count();
            }
        }

        private void commit(double[] nextTotals, long[] nextCounts) {
            System.arraycopy(nextTotals, 0, totals, 0, totals.length);
            System.arraycopy(nextCounts, 0, counts, 0, counts.length);
            observedBatches++;
        }

        private void clear() {
            java.util.Arrays.fill(totals, 0);
            java.util.Arrays.fill(counts, 0);
            observedBatches = 0;
        }

        private MetricProgress snapshot() {
            if (names.isEmpty() && observedBatches == 0) return MetricProgress.empty();
            ArrayList<MetricTotal> values = new ArrayList<>(names.size());
            for (int i = 0; i < names.size(); i++) values.add(new MetricTotal(names.get(i), totals[i], counts[i]));
            return new MetricProgress(observedBatches, values);
        }
    }

    private static long saturatingAdd(long value, long increment) {
        return increment > Long.MAX_VALUE - value ? Long.MAX_VALUE : value + increment;
    }

    private static String diagnostic(Throwable failure) {
        String type = failure.getClass().getSimpleName();
        if (type.length() > MAX_DIAGNOSTIC - 2) {
            return type.substring(0, Math.min(type.length(), MAX_DIAGNOSTIC));
        }
        String message = failure.getMessage();
        if (message == null || message.isBlank()) return type;
        int available = Math.max(0, MAX_DIAGNOSTIC - type.length() - 2);
        return type + ": " + message.substring(0, Math.min(message.length(), available));
    }

    private static void closeOnFailure(AutoCloseable resource, Throwable failure) {
        try { resource.close(); }
        catch (Throwable cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
    }
}
