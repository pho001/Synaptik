package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.TrainingSession;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;

/**
 * Metadata validation for application preflight and the runner's final admission.
 * These checks neither open a native runtime nor consume or restore a batch source.
 * They do not replace the runner's final validation of a live session.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class RunValidation {
    final BatchSourceState cursor;
    final BatchSourceState validationCursor;
    final RunProgress progress;
    private final List<List<TensorDescriptor>> signatures;
    private final List<List<TensorDescriptor>> validationSignatures;

    private RunValidation(BatchSourceState cursor, BatchSourceState validationCursor, RunProgress progress,
                          List<List<TensorDescriptor>> signatures, List<List<TensorDescriptor>> validationSignatures) {
        this.cursor = cursor;
        this.validationCursor = validationCursor;
        this.progress = progress;
        this.signatures = signatures;
        this.validationSignatures = validationSignatures;
    }

    /** {@return immutable training signatures in source order, including targets} */
    public List<List<TensorDescriptor>> signatures() { return signatures; }

    /** {@return immutable evaluation signatures, or an empty list without a validation source} */
    public List<List<TensorDescriptor>> validationSignatures() { return validationSignatures; }

    /** A descriptor mismatch in one of a source's declared signatures. */
    public static final class SignatureMismatch extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        private final int signatureIndex;

        private SignatureMismatch(int index, Execution.InputMismatch mismatch) {
            super(label(mismatch.phase())
                    + " signature " + index + " is incompatible: " + mismatch.getMessage(), mismatch);
            signatureIndex = index;
        }

        /** {@return the zero-based signature index within the source} */
        public int signatureIndex() { return signatureIndex; }

        /** {@return the phase, port and reason reported by input admission} */
        public Execution.InputMismatch mismatch() { return (Execution.InputMismatch) getCause(); }
    }

    /** Validates a fresh run without opening a device or reading a batch. */
    public static RunValidation validate(ModelProgram program, BatchSource train, BatchSource validation, RunOptions options) {
        return prepare(program, train, validation, options, null);
    }

    /** Checks the saved program, progress and both restore operations without committing either cursor. */
    public static RunValidation validateResume(RunCheckpoint checkpoint, BatchSource train, BatchSource validation) {
        var program = checkpoint.model().program();
        var start = prepare(program, train, validation, checkpoint.options(), checkpoint);
        validateMetrics(program.training().orElseThrow().metrics(), program.evaluation().map(value -> value.metrics()).orElseGet(List::of),
                start.cursor, start.validationCursor, train, validation, checkpoint.metrics());
        train.validateRestore(start.cursor);
        if (validation != null) validation.validateRestore(start.validationCursor);
        return start;
    }

    /** Checks a single source independently, including every declared target port. */
    public static List<List<TensorDescriptor>> validateInputs(ModelProgram program, Execution.Phase phase, BatchSource source) {
        var inputs = signatures(source, label(phase));
        check(program, phase, inputs);
        return inputs;
    }

    private static String label(Execution.Phase phase) {
        return switch (phase) {
            case INFERENCE -> "Inference";
            case TRAINING -> "Training";
            case EVALUATION -> "Validation";
        };
    }

    private static void check(ModelProgram program, Execution.Phase phase, List<List<TensorDescriptor>> inputs) {
        for (int i = 0; i < inputs.size(); i++) {
            try {
                Execution.validateInputs(program, phase, inputs.get(i));
            } catch (Execution.InputMismatch failure) {
                throw new SignatureMismatch(i, failure);
            }
        }
    }

    static RunValidation prepare(ModelProgram program, BatchSource source, BatchSource validation, RunOptions options,
                                 RunCheckpoint checkpoint) {
        var start = prepare(source, validation, options, checkpoint);
        var step = program.training().orElseThrow(() -> new IllegalArgumentException("Training requires a captured training program"));
        if (validation != null && program.evaluation().isEmpty())
            throw new IllegalArgumentException("Validation requires a captured evaluation program");
        validateControls(options, program.evaluation().map(value -> value.metrics()).orElseGet(List::of),
                step.learningRate(), step.optimizer().learningRate(), step.accumulationClear().isPresent());
        check(program, Execution.Phase.TRAINING, start.signatures);
        check(program, Execution.Phase.EVALUATION, start.validationSignatures);
        return start;
    }

    void validateSession(TrainingSession session, RunOptions options, boolean validation) {
        if (validation && !session.hasEvaluation())
            throw new IllegalArgumentException("Validation requires a captured evaluation program");
        validateControls(options, validation ? session.evaluationMetricNames() : List.of(),
                session.learningRateSchedule(), session.optimizer().learningRate(), session.hasGradientAccumulation());
        signatures.forEach(session::validateInputDescriptors);
        validationSignatures.forEach(session::validateEvaluationInputDescriptors);
    }

    static RunValidation prepare(BatchSource source, BatchSource validation, RunOptions options, RunCheckpoint checkpoint) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(options, "options");
        requireValidationSource(source, validation, options);
        if (checkpoint != null && checkpoint.validationSource().isPresent() != (validation != null)) {
            throw new IllegalArgumentException("Resume requires exactly the saved validation source configuration");
        }
        var cursor = checkpoint == null ? freshCursor(source) : checkpoint.source();
        var progress = checkpoint == null ? new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0) : checkpoint.progress();
        validateProgress(options, cursor, progress, source.batchesPerEpoch(), source.examplesPerEpoch());
        var validationCursor = validation == null ? null
                : checkpoint == null ? freshCursor(validation) : checkpoint.validationSource().orElseThrow();
        if (validation != null && (validation.batchesPerEpoch() <= 0 || validation.examplesPerEpoch() < 0))
            throw new IllegalArgumentException("Invalid validation source size");
        return new RunValidation(cursor, validationCursor, progress, signatures(source, "Training"),
                validation == null ? List.of() : signatures(validation, "Validation"));
    }

    private static List<List<TensorDescriptor>> signatures(BatchSource source, String phase) {
        var signatures = source.inputSignatures();
        if (signatures.isEmpty()) throw new IllegalArgumentException(phase + " source has no signatures");
        return signatures.stream().map(List::copyOf).toList();
    }

    private static BatchSourceState freshCursor(BatchSource source) {
        Objects.requireNonNull(source, "source");
        BatchSourceState cursor = Objects.requireNonNull(source.snapshot(), "source snapshot");
        if (cursor.epoch() != 0 || cursor.position() != 0) {
            throw new IllegalArgumentException("A new run requires a pristine source at epoch 0, position 0");
        }
        return cursor;
    }

    static void requireValidationSource(BatchSource source, BatchSource validation, RunOptions options) {
        if (validation == source) throw new IllegalArgumentException("Training and validation must have independent cursors");
        if (validation == null && options.monitor().isPresent()) {
            throw new IllegalArgumentException("A validation monitor requires a validation source");
        }
        if (validation == null && options.plateau().isPresent()) {
            throw new IllegalArgumentException("Plateau scheduling requires a validation source");
        }
    }

    private static void validateControls(RunOptions options, List<String> names, Optional<LearningRateSchedule> schedule,
                                         double initialRate, boolean accumulation) {
        if (options.monitor().isPresent() && !names.contains(options.monitor().orElseThrow().metric())) {
            throw new IllegalArgumentException("Monitor metric is not in the frozen evaluation program");
        }
        if (options.plateau().isPresent() && !names.contains(options.plateau().orElseThrow().metric())) {
            throw new IllegalArgumentException("Plateau metric is not in the frozen evaluation program");
        }
        if (options.accumulationSteps() > 1 && !accumulation) {
            throw new IllegalArgumentException("Accumulation steps require a graph captured with gradient accumulation");
        }
        if (options.plateau().isEmpty()) return;
        if (schedule.isEmpty()) throw new IllegalArgumentException("Plateau scheduling requires a training program with runtime learning rate support");
        if (options.plateau().orElseThrow().minRate() > initialRate) {
            throw new IllegalArgumentException("Plateau minimum exceeds the optimizer's initial learning rate");
        }
    }

    /**
     * Checks saved or initial progress against the run plan and source epoch sizes.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     *
     * @param options immutable total-epoch plan and optional validation/plateau/accumulation controls
     * @param cursor authoritative consumed source state rather than prefetched work
     * @param progress detached committed training counters and separately materialized last/epoch batch-objective observations
     * @param batches declared positive number of batches in each training source epoch
     * @param examples declared nonnegative {@link BatchSource#examplesPerEpoch()} total after its last-batch policy; not a single-batch count
     * @throws IllegalArgumentException if counters, cursor or epoch sizes are inconsistent or overflow
     */
    public static void validateProgress(RunOptions options, BatchSourceState cursor, RunProgress progress,
                                        long batches, long examples) {
        if (batches <= 0 || examples < 0) throw new IllegalArgumentException("Invalid batch source epoch sizes");
        try {
            Math.multiplyExact(options.epochs(), batches);
            Math.multiplyExact(options.epochs(), examples);
            if (cursor.epoch() >= options.epochs() || cursor.position() > batches) {
                throw new IllegalArgumentException("Saved source cursor lies outside the run");
            }
            long expected = Math.addExact(Math.multiplyExact(cursor.epoch(), batches), cursor.position());
            if (progress.completedBatches() != expected || progress.epochLossCount() > cursor.position()) {
                throw new IllegalArgumentException("Saved progress does not match the committed source cursor");
            }
            long firstExample = Math.multiplyExact(cursor.epoch(), examples);
            long finalExample = Math.addExact(firstExample, examples);
            long committed = progress.completedExamples();
            if (committed < firstExample || committed > finalExample
                    || (cursor.position() == 0 && committed != firstExample)
                    || (cursor.position() == batches && committed != finalExample)) {
                throw new IllegalArgumentException("Saved example count does not match the source epoch");
            }
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Run counters exceed the supported long range", overflow);
        }
    }

    /** Checks what can be proved from detached progress alone; providers still validate geometry and payloads. */
    static void validateSectionProgress(RunOptions options, BatchSourceState cursor, RunProgress progress,
                                        RunMetrics metrics, BatchSourceState validationCursor) {
        long epoch = cursor.epoch(), position = cursor.position();
        long priorBatches = progress.completedBatches() - position;
        if (epoch >= options.epochs() || progress.epochLossCount() > position
                || (epoch == 0 ? priorBatches != 0 : priorBatches < epoch || priorBatches % epoch != 0)) {
            throw new IllegalArgumentException("Saved progress does not match the committed source cursor");
        }
        if (metrics.training().observedBatches() > progress.epochLossCount()) {
            throw new IllegalArgumentException("Training metrics exceed observed batch losses");
        }
        boolean trainingComplete = trainingAtEpochEnd(cursor, metrics);
        // After the first epoch, completed batches imply the fixed training epoch size.
        // Within epoch zero it is only known if training reached the end of the epoch.
        long batches = epoch != 0 ? priorBatches / epoch : trainingComplete ? position : 0;
        validateTrainingBoundary(cursor, metrics, batches);
        if (batches != 0 && position > batches) {
            throw new IllegalArgumentException("Saved source cursor lies outside the run");
        }
        // Even when the first epoch size is still unknown, it cannot be smaller than the cursor.
        Math.multiplyExact(options.epochs(), batches != 0 ? batches : position);

        long completedEpochs = position == 0 ? epoch : position == batches ? epoch + 1 : 0;
        long examples = progress.completedExamples();
        if (position == 0 && epoch == 0 && examples != 0
                || completedEpochs > 0 && examples % completedEpochs != 0) {
            throw new IllegalArgumentException("Saved example count does not match the source epoch");
        }
        if (completedEpochs > 0) {
            Math.multiplyExact(options.epochs(), examples / completedEpochs);
        } else if (position != 0) {
            // At an interior cursor, e * epochSize <= examples <= (e + 1) * epochSize.
            // The smallest possible epoch size must satisfy the lower bound and the total run limit.
            long minimumEpochExamples = Math.ceilDiv(examples, epoch + 1);
            if (minimumEpochExamples > Long.MAX_VALUE / options.epochs()
                    || (epoch != 0 && minimumEpochExamples > examples / epoch)) {
                throw new IllegalArgumentException("Saved example count does not match any valid source epoch");
            }
        }
        validateMetricCursors(cursor, validationCursor, metrics);
        if (metrics.lastEpoch().isPresent()) {
            var previous = metrics.lastEpoch().orElseThrow();
            if (previous.epoch() < epoch - 1) {
                throw new IllegalArgumentException("Completed epoch summary is stale for the saved cursor");
            }
            if (previous.training().observedBatches() > batches) {
                throw new IllegalArgumentException("Completed training metrics exceed the training epoch size");
            }
            if (validationCursor != null && previous.validation().orElseThrow().observedBatches()
                    != metrics.validation().orElseThrow().batchesPerEpoch()) {
                throw new IllegalArgumentException("Completed validation metrics differ from the validation epoch size");
            }
        }
    }

    /**
     * Checks stored metric names, stage and epoch accounting against committed source cursors.
     * Queries only source epoch sizes; callers retain source ownership and validate restoration
     * separately through {@link BatchSource#validateRestore(BatchSourceState)}.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
     *
     * @param trainingNames frozen training metric publication names in ABI order
     * @param evaluationNames frozen evaluation metric publication names in ABI order
     * @param trainCursor authoritative consumed training position used for consistency checks
     * @param validationCursor validation consumed position matching the detached validation metrics; absent only when validation is absent
     * @param train training source supplying declared signatures and epoch geometry
     * @param validation independent borrowed validation source whose inputs match the frozen inference-mode evaluation ABI
     * @param metrics detached current-stage total/count observations, completed epoch and optional controller/rate/accumulation/loss histories
     * @throws IllegalArgumentException if stored metrics and source progress are inconsistent
     */
    public static void validateMetrics(List<String> trainingNames, List<String> evaluationNames,
                                       BatchSourceState trainCursor, BatchSourceState validationCursor,
                                       BatchSource train, BatchSource validation, RunMetrics metrics) {
        metrics.training().requireNames(trainingNames);
        if (metrics.validation().isPresent() != (validation != null)) {
            throw new IllegalArgumentException("Validation progress/source mismatch");
        }
        if (validation != null) {
            ValidationProgress progress = metrics.validation().orElseThrow();
            progress.metrics().requireNames(evaluationNames);
            validateValidationGeometry(progress, validation.batchesPerEpoch(), validation.examplesPerEpoch());
        }
        if (metrics.lastEpoch().isPresent()) {
            EpochMetrics previous = metrics.lastEpoch().orElseThrow();
            previous.training().requireNames(trainingNames);
            previous.validation().ifPresent(value -> value.requireNames(evaluationNames));
        }
        validateTrainingBoundary(trainCursor, metrics, train.batchesPerEpoch());
        validateMetricCursors(trainCursor, validation == null ? null : validationCursor, metrics);
    }

    // A snapshot knows the training length. A checkpoint carries the validation epoch instead.
    static boolean validateDecisions(RunOptions options, RunMetrics metrics, long epoch, boolean atBoundary) {
        if (options.monitor().isPresent() != metrics.monitor().isPresent()) {
            throw new IllegalArgumentException("monitor policy and state must be present together");
        }
        if (options.plateau().isPresent() != metrics.plateau().isPresent()) {
            throw new IllegalArgumentException("plateau policy and state must be present together");
        }
        boolean completed = atBoundary && metrics.stage() == RunStage.VALIDATION
                && metrics.validation().orElseThrow().position() == metrics.validation().orElseThrow().batchesPerEpoch()
                && metrics.lastEpoch().isPresent() && metrics.lastEpoch().orElseThrow().epoch() == epoch;
        metrics.monitor().ifPresent(state -> requireDecision(state, epoch, completed));
        metrics.plateau().ifPresent(state -> requireDecision(state.history(), epoch, completed));
        if (metrics.monitor().isPresent() && metrics.plateau().isPresent()
                && metrics.monitor().orElseThrow().lastEvaluatedEpoch()
                > metrics.plateau().orElseThrow().history().lastEvaluatedEpoch()) {
            throw new IllegalArgumentException("monitor cannot precede plateau decision");
        }
        return completed;
    }

    private static void requireDecision(MonitorState state, long epoch, boolean completed) {
        if (state.lastEvaluatedEpoch() == epoch - 1) return;
        if (state.lastEvaluatedEpoch() != epoch)
            throw new IllegalArgumentException("controller history differs from current epoch");
        if (!completed) throw new IllegalArgumentException("controller decision requires completed validation");
    }

    static void validateValidationGeometry(ValidationProgress progress, long batches, long examples) {
        if (batches <= 0 || examples < 0) throw new IllegalArgumentException("Invalid validation source size");
        if (progress.batchesPerEpoch() != batches || progress.examplesPerEpoch() != examples) {
            throw new IllegalArgumentException("Validation progress differs from its source");
        }
    }

    static void validateTrainingBoundary(BatchSourceState cursor, RunMetrics metrics, long batches) {
        if (trainingAtEpochEnd(cursor, metrics) && (batches == 0 || cursor.position() != batches)) {
            throw new IllegalArgumentException("Training epoch has not completed");
        }
    }

    private static boolean trainingAtEpochEnd(BatchSourceState cursor, RunMetrics metrics) {
        return metrics.stage() == RunStage.VALIDATION
                || (metrics.lastEpoch().isPresent() && metrics.lastEpoch().orElseThrow().epoch() == cursor.epoch());
    }

    private static void validateMetricCursors(BatchSourceState trainCursor, BatchSourceState validationCursor,
                                              RunMetrics metrics) {
        if (metrics.training().observedBatches() > trainCursor.position()) {
            throw new IllegalArgumentException("Training metrics exceed committed batches");
        }
        if (metrics.validation().isPresent() != (validationCursor != null)) {
            throw new IllegalArgumentException("Validation progress/source mismatch");
        }
        boolean validationComplete = false;
        if (validationCursor != null) {
            ValidationProgress progress = metrics.validation().orElseThrow();
            validationComplete = progress.position() == progress.batchesPerEpoch();
            if (validationCursor.position() != progress.position()
                    || (progress.position() == 0 && progress.completedExamples() != 0)
                    || (validationComplete && progress.completedExamples() != progress.examplesPerEpoch())) {
                throw new IllegalArgumentException("Validation progress differs from its source");
            }
            if (metrics.stage() == RunStage.VALIDATION) {
                if (validationCursor.epoch() != trainCursor.epoch()) {
                    throw new IllegalArgumentException("Invalid validation-stage cursors");
                }
            } else if (trainCursor.epoch() == 0) {
                if (validationCursor.epoch() != 0 || progress.position() != 0) {
                    throw new IllegalArgumentException("Validation advanced before the first training epoch");
                }
            } else if (validationCursor.epoch() != trainCursor.epoch() - 1 || !validationComplete) {
                throw new IllegalArgumentException("Prior validation epoch is incomplete");
            }
        }
        if (metrics.lastEpoch().isPresent()) {
            EpochMetrics previous = metrics.lastEpoch().orElseThrow();
            if (previous.validation().isPresent() != (validationCursor != null)) {
                throw new IllegalArgumentException("Epoch validation presence mismatch");
            }
            if (previous.epoch() > trainCursor.epoch()
                    || (previous.epoch() == trainCursor.epoch()
                    && validationCursor != null && (metrics.stage() != RunStage.VALIDATION || !validationComplete))) {
                throw new IllegalArgumentException("Reported epoch has not completed");
            }
        }
    }
}
