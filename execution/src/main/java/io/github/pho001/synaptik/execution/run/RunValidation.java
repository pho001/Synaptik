package io.github.pho001.synaptik.execution.run;

import java.util.List;

/**
 * Metadata validation for application preflight and the runner's final admission.
 * These checks neither open a native runtime nor consume or restore a batch source.
 * They do not replace the runner's final validation of a live session.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="metricMetadata"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class RunValidation {
    private RunValidation() {}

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
        requireMetricNames(metrics.training(), trainingNames);
        if (metrics.validation().isPresent() != (validation != null)) {
            throw new IllegalArgumentException("Validation progress/source mismatch");
        }
        if (validation != null) {
            ValidationProgress progress = metrics.validation().orElseThrow();
            requireMetricNames(progress.metrics(), evaluationNames);
            validateValidationGeometry(progress, validation.batchesPerEpoch(), validation.examplesPerEpoch());
        }
        if (metrics.lastEpoch().isPresent()) {
            EpochMetrics previous = metrics.lastEpoch().orElseThrow();
            requireMetricNames(previous.training(), trainingNames);
            previous.validation().ifPresent(value -> requireMetricNames(value, evaluationNames));
        }
        validateTrainingBoundary(trainCursor, metrics, train.batchesPerEpoch());
        validateMetricCursors(trainCursor, validation == null ? null : validationCursor, metrics);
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

    private static void requireMetricNames(MetricProgress progress, List<String> expected) {
        if (progress.totals().size() != expected.size()) throw new IllegalArgumentException("Metric names differ from frozen graph");
        for (int i = 0; i < expected.size(); i++) {
            if (!expected.get(i).equals(progress.totals().get(i).name())) {
                throw new IllegalArgumentException("Metric names differ from frozen graph");
            }
        }
    }
}
