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
        if (metrics.training().observedBatches() > trainCursor.position()) {
            throw new IllegalArgumentException("Training metrics exceed committed batches");
        }
        if (metrics.validation().isPresent() != (validation != null)) {
            throw new IllegalArgumentException("Validation progress/source mismatch");
        }
        if (validation != null) {
            long batches = validation.batchesPerEpoch(), examples = validation.examplesPerEpoch();
            if (batches <= 0 || examples < 0) throw new IllegalArgumentException("Invalid validation source size");
            ValidationProgress progress = metrics.validation().orElseThrow();
            requireMetricNames(progress.metrics(), evaluationNames);
            if (progress.batchesPerEpoch() != batches || progress.examplesPerEpoch() != examples
                    || validationCursor.position() != progress.position()
                    || progress.completedExamples() > examples
                    || (progress.position() == 0 && progress.completedExamples() != 0)
                    || (progress.position() == batches && progress.completedExamples() != examples)) {
                throw new IllegalArgumentException("Validation progress differs from its source");
            }
            if (metrics.stage() == RunStage.VALIDATION) {
                if (trainCursor.position() != train.batchesPerEpoch() || validationCursor.epoch() != trainCursor.epoch()) {
                    throw new IllegalArgumentException("Invalid validation-stage cursors");
                }
            } else if (trainCursor.epoch() == 0) {
                if (validationCursor.epoch() != 0 || progress.position() != 0) {
                    throw new IllegalArgumentException("Validation advanced before the first training epoch");
                }
            } else if (validationCursor.epoch() != trainCursor.epoch() - 1 || progress.position() != batches) {
                throw new IllegalArgumentException("Prior validation epoch is incomplete");
            }
        }
        if (metrics.lastEpoch().isPresent()) {
            EpochMetrics previous = metrics.lastEpoch().orElseThrow();
            requireMetricNames(previous.training(), trainingNames);
            if (previous.validation().isPresent() != (validation != null)) {
                throw new IllegalArgumentException("Epoch validation presence mismatch");
            }
            previous.validation().ifPresent(value -> requireMetricNames(value, evaluationNames));
            if (previous.epoch() > trainCursor.epoch()
                    || (previous.epoch() == trainCursor.epoch()
                    && (trainCursor.position() != train.batchesPerEpoch()
                    || (validation != null && (metrics.stage() != RunStage.VALIDATION
                    || validationCursor.position() != validation.batchesPerEpoch()))))) {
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
