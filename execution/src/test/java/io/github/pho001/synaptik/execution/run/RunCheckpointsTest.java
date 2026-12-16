package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class RunCheckpointsTest {
    @TempDir Path directory;

    @Test void standaloneSectionsRoundTripTrainingAndValidationWithSeparatelySuppliedModels() throws Exception {
        var training = new RunCheckpoint(accumulationModel(true), RunOptions.epochs(3).accumulationSteps(4),
                new BatchSourceState("train-v1", "train-id", 0, 2, new byte[]{1, 2, 3}),
                new RunProgress(2, 8, 41, OptionalDouble.of(1.25), 3.25, 2))
                .withConfiguration(Map.of("training.data", "@/data/training.batch", "training.seed", "-91"));
        var validation = sectionValidationCheckpoint(scheduledCheckpoint()).withConfiguration(
                Map.of("training.data", "@/data/training.batch", "validation.data", "@/data/česká.batch"));
        var defaults = ArtifactLimits.defaults();
        // The metadata must not require a model-file reader or its byte/object budgets.
        var limits = new RunCheckpointLimits(4096, 4096, 4096, new ArtifactLimits(0, 0,
                defaults.maxCollectionElements(), defaults.maxStringBytes(), defaults.maxTotalStringBytes(),
                defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()));
        var output = new ByteArrayOutputStream() {
            @Override public void close() { fail("section writer closed borrowed output"); }
            @Override public void flush() { fail("section writer flushed borrowed output"); }
        };
        long trainingBytes = RunSectionCodec.writeTo(output, training, limits);
        long validationBytes = RunSectionCodec.writeTo(output, validation, limits);
        output.write(0x5a);
        var input = new ByteArrayInputStream(output.toByteArray()) {
            @Override public void close() { fail("section reader closed borrowed input"); }
        };
        var trained = RunSectionCodec.readFrom(input, trainingBytes, training.model(), limits);
        var validated = RunSectionCodec.readFrom(input, validationBytes, validation.model(), limits);

        assertEquals(training, trained);
        assertSame(training.model(), trained.model());
        assertEquals(9_007_199_254_740_993L, trained.metrics().accumulation().orElseThrow().optimizerUpdates());
        assertEquals(2, trained.metrics().accumulation().orElseThrow().pendingBatches());
        assertEquals(validation, validated);
        assertSame(validation.model(), validated.model());
        assertEquals(0x7ff8000000001234L, Double.doubleToRawLongBits(
                validated.metrics().validation().orElseThrow().metrics().totals().getFirst().total()));
        assertEquals(0x5a, input.read());
        assertEquals(-1, input.read());
    }

    @Test void standaloneSectionRejectsInconsistentTrainingAndValidationCursors() throws Exception {
        var original = sectionValidationCheckpoint(validationCheckpoint());
        var limits = RunCheckpointLimits.defaults();
        var output = new ByteArrayOutputStream();
        RunSectionCodec.writeTo(output, original, limits);
        byte[] valid = output.toByteArray();
        var validation = original.validationSource().orElseThrow();

        for (var cursor : List.of(original.source(), validation)) {
            byte[] corrupt = valid.clone();
            ByteBuffer.wrap(corrupt).putLong(sectionSourcePositionOffset(corrupt, cursor), cursor.position() + 1);
            assertThrows(IOException.class, () -> RunSectionCodec.readFrom(new ByteArrayInputStream(corrupt),
                    corrupt.length, original.model(), limits), cursor.kind());
        }

        // Without a monitor policy the legacy checkpoint view admits the detached cursors;
        // the standalone section must still check them against the stage/progress.
        var wrong = new BatchSourceState(validation.kind(), validation.identity(), validation.epoch() - 1,
                validation.position(), validation.payload());
        var inconsistent = new RunCheckpoint(original.model(), original.options(), original.source(),
                original.progress(), original.metrics(), Optional.of(wrong));
        assertThrows(IOException.class, () -> RunSectionCodec.writeTo(new ByteArrayOutputStream(), inconsistent, limits));
    }

    @Test void standaloneSectionRejectsImpossibleExampleTotalsAtAnInteriorCursor() throws Exception {
        var model = model();
        var options = RunOptions.epochs(3);
        var middle = new BatchSourceState("train-v1", "train-id", 2, 1, new byte[0]);
        var impossible = new RunCheckpoint(model, options, middle,
                new RunProgress(7, 1, 0, OptionalDouble.empty(), 0, 0));
        assertInvalidSection(impossible, "example count");

        var firstEpoch = new BatchSourceState("train-v1", "train-id", 0, 1, new byte[0]);
        var overflow = new RunCheckpoint(model, options, firstEpoch,
                new RunProgress(1, Long.MAX_VALUE, 0, OptionalDouble.empty(), 0, 0));
        assertInvalidSection(overflow, "example count");

        var hugeCursor = new BatchSourceState("train-v1", "train-id", 0, Long.MAX_VALUE, new byte[0]);
        var impossibleRunSize = new RunCheckpoint(model, options, hugeCursor,
                new RunProgress(Long.MAX_VALUE, 0, 0, OptionalDouble.empty(), 0, 0));
        assertInvalidSection(impossibleRunSize, "overflow");

        var feasible = new RunCheckpoint(model, options, middle,
                new RunProgress(7, 10, 0, OptionalDouble.empty(), 0, 0));
        var output = new ByteArrayOutputStream();
        var limits = RunCheckpointLimits.defaults();
        var encoded = RunSectionCodec.writeTo(output, feasible, limits);
        assertEquals(feasible, RunSectionCodec.readFrom(new ByteArrayInputStream(output.toByteArray()), encoded, model, limits));
    }

    @Test void standaloneSectionRejectsIncompleteValidationInTheCompletedEpochSummary() throws Exception {
        var original = sectionValidationCheckpoint(validationCheckpoint());
        long completed = original.metrics().validation().orElseThrow().batchesPerEpoch();
        var metrics = withPreviousValidationCount(original.metrics(), completed - 1);
        var inconsistent = new RunCheckpoint(original.model(), original.options(), original.source(),
                original.progress(), metrics, original.validationSource());
        assertInvalidSection(inconsistent, "Completed validation metrics");
    }

    @Test void standaloneSectionRejectsTooManyObservationsInTheCompletedTrainingEpoch() throws Exception {
        var original = sectionValidationCheckpoint(validationCheckpoint());
        var previous = original.metrics().lastEpoch().orElseThrow();
        var overcount = new MetricProgress(4, previous.training().totals());
        var inconsistent = new EpochMetrics(previous.epoch(), overcount, previous.validation(), previous.trainingBatchMean());
        assertInvalidSection(withLastEpoch(original, inconsistent), "Completed training metrics");
    }

    @Test void standaloneSectionRejectsAStaleCompletedEpochEvenWithoutAController() throws Exception {
        var empty = MetricProgress.empty();
        var previous = new EpochMetrics(0, empty, Optional.empty(), OptionalDouble.of(1));
        var metrics = new RunMetrics(RunStage.TRAINING, empty, Optional.empty(), Optional.of(previous));
        var cursor = new BatchSourceState("train-v1", "train-id", 2, 1, new byte[0]);
        var old = new RunCheckpoint(model(), RunOptions.epochs(3), cursor,
                new RunProgress(7, 10, 0, OptionalDouble.empty(), 0, 0), metrics, Optional.empty());
        assertInvalidSection(old, "summary is stale");
    }

    @Test void standaloneSectionRequiresLossForObservedTrainingMetricsButNotTheReverse() throws Exception {
        var model = model();
        var options = RunOptions.epochs(3);
        var cursor = new BatchSourceState("train-v1", "train-id", 0, 1, new byte[0]);
        var metrics = new RunMetrics(RunStage.TRAINING, new MetricProgress(1, List.of()), Optional.empty(), Optional.empty());
        var invalid = new RunCheckpoint(model, options, cursor,
                new RunProgress(1, 3, 0, OptionalDouble.empty(), 0, 0), metrics, Optional.empty());
        assertInvalidSection(invalid, "exceed observed batch losses");

        var lossOnly = new RunCheckpoint(model, options, cursor,
                new RunProgress(1, 3, 0, OptionalDouble.of(1), 1, 1));
        var output = new ByteArrayOutputStream();
        var limits = RunCheckpointLimits.defaults();
        var encoded = RunSectionCodec.writeTo(output, lossOnly, limits);
        assertEquals(lossOnly, RunSectionCodec.readFrom(new ByteArrayInputStream(output.toByteArray()), encoded, model, limits));
    }

    private static RunCheckpoint withLastEpoch(RunCheckpoint checkpoint, EpochMetrics epoch) {
        var metrics = checkpoint.metrics();
        var altered = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), Optional.of(epoch),
                metrics.monitor(), metrics.learningRate(), metrics.plateau(), metrics.accumulation(), metrics.lossHistory());
        return new RunCheckpoint(checkpoint.model(), checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                altered, checkpoint.validationSource(), checkpoint.configuration());
    }

    private static void assertInvalidSection(RunCheckpoint checkpoint, String message) throws IOException {
        var limits = RunCheckpointLimits.defaults();
        var write = assertThrows(IOException.class,
                () -> RunSectionCodec.writeTo(new ByteArrayOutputStream(), checkpoint, limits));
        assertTrue(write.getCause().getMessage().contains(message));
        var bytes = new ByteArrayOutputStream();
        var output = new DataOutputStream(bytes);
        output.writeInt(1);
        RunSectionCodec.writeMetadata(output, checkpoint, limits); // Build inconsistent metadata without the section admission check.
        var read = assertThrows(IOException.class, () -> RunSectionCodec.readFrom(
                new ByteArrayInputStream(bytes.toByteArray()), bytes.size(), checkpoint.model(), limits));
        assertTrue(read.getCause().getMessage().contains(message));
    }

    @Test void standaloneSectionEnforcesExactLengthAndLimitsWithoutReadingSiblingBytes() throws Exception {
        var checkpoint = checkpoint();
        var defaults = RunCheckpointLimits.defaults();
        var output = new ByteArrayOutputStream();
        RunSectionCodec.writeTo(output, checkpoint, defaults);
        byte[] valid = output.toByteArray();
        byte[] adjacent = Arrays.copyOf(valid, valid.length + 2);
        adjacent[valid.length - 1] = (byte) 0x5a;
        adjacent[valid.length + 1] = (byte) 0x6b;
        var shortSection = new ByteArrayInputStream(adjacent);
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(shortSection, valid.length - 1,
                checkpoint.model(), defaults));
        byte[] unread = shortSection.readAllBytes();
        assertArrayEquals(new byte[]{0x5a, 0, 0x6b}, Arrays.copyOfRange(unread, unread.length - 3, unread.length));

        adjacent[valid.length - 1] = valid[valid.length - 1];
        var extra = new ByteArrayInputStream(adjacent);
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(extra, valid.length + 1,
                checkpoint.model(), defaults));
        unread = extra.readAllBytes();
        assertEquals(0x6b, Byte.toUnsignedInt(unread[unread.length - 1]));
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(
                new ByteArrayInputStream(Arrays.copyOf(valid, valid.length - 1)), valid.length, checkpoint.model(), defaults));

        var tooSmall = new RunCheckpointLimits(valid.length - 1, defaults.maxStringBytes(),
                defaults.maxSourceStateBytes(), defaults.artifactLimits());
        var oversized = new ByteArrayInputStream(valid);
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(oversized, valid.length, checkpoint.model(), tooSmall));
        assertEquals(Byte.toUnsignedInt(valid[0]), oversized.read());
        assertThrows(IOException.class, () -> RunSectionCodec.writeTo(new ByteArrayOutputStream(), checkpoint, tooSmall));

        var shortPayload = new RunCheckpointLimits(valid.length, defaults.maxStringBytes(),
                checkpoint.source().payload().length - 1, defaults.artifactLimits());
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(
                new ByteArrayInputStream(valid), valid.length, checkpoint.model(), shortPayload));
        assertThrows(IOException.class, () -> RunSectionCodec.writeTo(new ByteArrayOutputStream(), checkpoint, shortPayload));

        ByteBuffer.wrap(valid).putInt(0, 2);
        assertThrows(IOException.class, () -> RunSectionCodec.readFrom(
                new ByteArrayInputStream(valid), valid.length, checkpoint.model(), defaults));
    }

    private static RunCheckpoint sectionValidationCheckpoint(RunCheckpoint original) {
        // At epoch 2, a completed three-batch training epoch gives nine total committed batches.
        var progress = new RunProgress(9, 72, original.progress().activeNanos(), original.progress().lastLoss(),
                original.progress().epochLossSum(), original.progress().epochLossCount());
        var history = List.of(new LossPoint(0, OptionalDouble.of(.8), OptionalDouble.of(.9)),
                new LossPoint(1, OptionalDouble.of(.3), OptionalDouble.empty()));
        var metrics = withPreviousValidationCount(original.metrics(),
                original.metrics().validation().orElseThrow().batchesPerEpoch());
        return new RunCheckpoint(original.model(), original.options(), original.source(), progress,
                metrics.withLossHistory(history), original.validationSource(), original.configuration());
    }

    private static RunMetrics withPreviousValidationCount(RunMetrics metrics, long batches) {
        var previous = metrics.lastEpoch().orElseThrow();
        var validation = new MetricProgress(batches, previous.validation().orElseThrow().totals());
        var completed = new EpochMetrics(previous.epoch(), previous.training(), Optional.of(validation), previous.trainingBatchMean());
        return new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), Optional.of(completed),
                metrics.monitor(), metrics.learningRate(), metrics.plateau(), metrics.accumulation(), metrics.lossHistory());
    }

    private static int sectionSourcePositionOffset(byte[] wire, BatchSourceState cursor) {
        byte[] identity = cursor.identity().getBytes(StandardCharsets.UTF_8);
        for (int i = 0; i <= wire.length - identity.length; i++) {
            if (Arrays.equals(wire, i, i + identity.length, identity, 0, identity.length)) {
                return i + identity.length + Long.BYTES; // The source epoch precedes its position.
            }
        }
        throw new AssertionError("Missing encoded cursor identity");
    }

    @Test void persistsLossHistoryAndImportsV6LatestEpochWithoutInventingEarlierPoints() throws Exception {
        var original = validationCheckpoint();
        var points = List.of(new LossPoint(0, OptionalDouble.of(.8), OptionalDouble.of(.9)),
                new LossPoint(1, OptionalDouble.of(.3), OptionalDouble.empty()));
        var checkpoint = new RunCheckpoint(original.model(), original.options(), original.source(), original.progress(),
                original.metrics().withLossHistory(points), original.validationSource(), original.configuration());
        Path file = directory.resolve("history.synrun");
        RunCheckpoints.save(file, checkpoint);
        assertEquals(points, RunCheckpoints.load(file).metrics().lossHistory());
        byte[] wire = Files.readAllBytes(file);
        int start = modelOffset(wire) - lossHistoryBytes(checkpoint);
        byte[] corrupt = wire.clone();
        ByteBuffer.wrap(corrupt).putInt(start, RunMetrics.MAX_LOSS_HISTORY + 1);
        resign(corrupt); Files.write(file, corrupt);
        assertThrows(IOException.class, () -> RunCheckpoints.load(file));
        corrupt = wire.clone();
        ByteBuffer.wrap(corrupt).putLong(start + 4, 7); // epochs no longer ordered
        resign(corrupt); Files.write(file, corrupt);
        assertThrows(IOException.class, () -> RunCheckpoints.load(file));
        corrupt = wire.clone(); corrupt[start + 13] ^= 1; Files.write(file, corrupt);
        assertThrows(IOException.class, () -> RunCheckpoints.load(file));
        byte[] v6 = new byte[wire.length - lossHistoryBytes(checkpoint)];
        System.arraycopy(wire, 0, v6, 0, start);
        System.arraycopy(wire, modelOffset(wire), v6, start, wire.length - modelOffset(wire));
        ByteBuffer.wrap(v6).putInt(8, 6); resign(v6); Files.write(file, v6);
        var loaded = RunCheckpoints.load(file);
        assertEquals(List.of(LossPoint.from(original.metrics().lastEpoch().orElseThrow())), loaded.metrics().lossHistory());
        assertEquals(original.progress(), loaded.progress());
    }

    @Test void persistsBoundedConfigurationInsideChecksumAndImportsV5WithoutInventingPaths() throws Exception {
        var original = checkpoint();
        Path file = directory.resolve("configuration.synrun");
        var values = new java.util.HashMap<String, String>(Map.of("training.data", "/tmp/česká cesta/batches", "runtime.backend", "metal"));
        var configured = original.withConfiguration(values);
        values.clear();
        RunCheckpoints.save(file, configured);
        assertEquals(configured.configuration(), RunCheckpoints.load(file).configuration());
        assertThrows(UnsupportedOperationException.class, () -> configured.configuration().clear());
        byte[] valid = Files.readAllBytes(file);
        assertThrows(IOException.class, () -> RunCheckpoints.save(file,
                configured.withConfiguration(Map.of("large", "x".repeat(4097)))));
        assertArrayEquals(valid, Files.readAllBytes(file));
        RunCheckpoints.save(file, original);
        byte[] v6 = Files.readAllBytes(file);
        int config = modelOffset(v6) - lossHistoryBytes(original) - 4;
        byte[] v5 = new byte[v6.length - 4 - lossHistoryBytes(original)];
        System.arraycopy(v6, 0, v5, 0, config);
        System.arraycopy(v6, config + 4 + lossHistoryBytes(original), v5, config, v5.length - config);
        ByteBuffer.wrap(v5).putInt(8, 5);
        resign(v5);
        Files.write(file, v5);
        var loaded = RunCheckpoints.load(file);
        assertTrue(loaded.configuration().isEmpty());
        assertEquals(original.source(), loaded.source());
        assertEquals(original.model().program(), loaded.model().program());
    }

    @Test void importsGenuineV3WithFrozenMonitorAndNoInventedSchedulerState() throws Exception {
        Path path = directory.resolve("legacy-v3.run");
        try (var input = getClass().getResourceAsStream("/legacy/run-v3.synrun")) {
            assertNotNull(input);
            Files.copy(input, path);
        }
        assertEquals(3, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var loaded = RunCheckpoints.load(path);
        assertTrue(loaded.model().program().training().orElseThrow().learningRate().isEmpty());
        assertTrue(loaded.metrics().learningRate().isEmpty());
        assertTrue(loaded.options().plateau().isEmpty());
        assertTrue(loaded.metrics().plateau().isEmpty());
        assertEquals(ValidationMonitor.minimize("loss").minDelta(1e6).patience(2), loaded.options().monitor().orElseThrow());
        assertEquals(0, loaded.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
        assertEquals(1, loaded.source().epoch());
        assertEquals(RunStage.VALIDATION, loaded.metrics().stage());
        assertEquals(1, loaded.validationSource().orElseThrow().position());
        assertEquals(2, loaded.metrics().validation().orElseThrow().batchesPerEpoch());
        RunCheckpoints.save(path, loaded);
        assertEquals(7, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var restored = RunCheckpoints.load(path);
        assertEquals(loaded.options(), restored.options());
        assertEquals(loaded.metrics(), restored.metrics());
        assertEquals(loaded.source(), restored.source());
        assertEquals(loaded.validationSource(), restored.validationSource());
        assertEquals(loaded.model().program(), restored.model().program());
        for (var entry : loaded.model().state().schema().entries()) {
            assertArrayEquals(loaded.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    restored.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
    }

    @Test void persistsAuthoritativeRuntimeLearningRateAndIndependentPlateauHistory() throws Exception {
        var checkpoint = scheduledCheckpoint();
        Path path = directory.resolve("scheduler.run");
        RunCheckpoints.save(path, checkpoint);
        var loaded = RunCheckpoints.load(path);
        assertEquals(checkpoint.options(), loaded.options());
        assertEquals(checkpoint.metrics(), loaded.metrics());
        assertEquals(checkpoint.model().program(), loaded.model().program());
        assertEquals(9_007_199_254_740_993L, loaded.metrics().learningRate().orElseThrow().updates());
        assertTrue(loaded.metrics().learningRate().orElseThrow().updates() > loaded.progress().completedBatches());
        assertEquals(1, loaded.metrics().plateau().orElseThrow().reductions());
        assertEquals(0, loaded.metrics().plateau().orElseThrow().history().badEpochs());
        assertEquals(1, loaded.metrics().monitor().orElseThrow().badEpochs());
        for (var entry : checkpoint.model().state().schema().entries()) {
            assertArrayEquals(checkpoint.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    loaded.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
        var policy = loaded.options().plateau().orElseThrow();
        var originalDecision = checkpoint.metrics().plateau().orElseThrow().observe(2, new MetricTotal("loss", 1, 1),
                policy, checkpoint.metrics().learningRate().orElseThrow().baseRate());
        var restoredDecision = loaded.metrics().plateau().orElseThrow().observe(2, new MetricTotal("loss", 1, 1),
                policy, loaded.metrics().learningRate().orElseThrow().baseRate());
        assertEquals(originalDecision, restoredDecision);
    }

    @Test void persistsLearningRateWithoutPlateauAndInitialMaxPlateauWithoutBaseline() throws Exception {
        var checkpoint = scheduledCheckpoint();
        var metrics = checkpoint.metrics();
        var initial = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), Optional.empty(),
                Optional.empty(), metrics.learningRate(), Optional.of(PlateauState.initial()));
        var source = new BatchSourceState("training", "identity", 0, 3, new byte[0]);
        var validation = Optional.of(new BatchSourceState("validation", "identity", 0, 1, new byte[0]));
        var plateauOnly = new RunCheckpoint(checkpoint.model(), new RunOptions(8).reduceOnPlateau(
                ReduceLROnPlateau.maximize("loss").minDelta(-0.0).minRate(-0.0)), source, checkpoint.progress(), initial, validation);
        var rateOnlyMetrics = new RunMetrics(initial.stage(), initial.training(), initial.validation(), initial.lastEpoch(),
                Optional.empty(), initial.learningRate(), Optional.empty());
        var rateOnly = new RunCheckpoint(checkpoint.model(), new RunOptions(8), source, checkpoint.progress(), rateOnlyMetrics, validation);
        for (var value : List.of(plateauOnly, rateOnly)) {
            Path path = directory.resolve("optional-scheduler.run");
            RunCheckpoints.save(path, value);
            var restored = RunCheckpoints.load(path);
            assertEquals(value.options(), restored.options());
            assertEquals(value.metrics(), restored.metrics());
        }
    }

    @Test void validatesRuntimeStatePresenceRawStateAndPlateauPlan() {
        var checkpoint = scheduledCheckpoint();
        var metrics = checkpoint.metrics();
        var rate = metrics.learningRate().orElseThrow();
        for (var invalid : List.of(new LearningRateState(rate.updates() + 1, rate.baseRate(), rate.factor()),
                new LearningRateState(rate.updates(), rate.baseRate() / 2, rate.factor()),
                new LearningRateState(rate.updates(), rate.baseRate(), rate.factor() / 2))) {
            assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                    checkpoint.source(), checkpoint.progress(), new RunMetrics(metrics.stage(), metrics.training(),
                    metrics.validation(), metrics.lastEpoch(), metrics.monitor(), Optional.of(invalid), metrics.plateau()),
                    checkpoint.validationSource()));
        }
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), new RunOptions(8),
                checkpoint.source(), checkpoint.progress(), new RunMetrics(metrics.stage(), metrics.training(),
                metrics.validation(), metrics.lastEpoch()), checkpoint.validationSource()));
        var plain = validationCheckpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(), plain.options(), plain.source(),
                plain.progress(), new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                plain.metrics().lastEpoch(), Optional.empty(), Optional.of(rate), Optional.empty()), plain.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(),
                checkpoint.options().reduceOnPlateau(ReduceLROnPlateau.minimize("missing")), checkpoint.source(),
                checkpoint.progress(), metrics, checkpoint.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(),
                checkpoint.options().reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minRate(0.02)), checkpoint.source(),
                checkpoint.progress(), metrics, checkpoint.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), new RunOptions(8, checkpoint.options().monitor()),
                checkpoint.source(), checkpoint.progress(), metrics, checkpoint.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(RunStage.TRAINING, MetricProgress.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.of(rate), Optional.of(PlateauState.initial())));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(metrics.stage(), metrics.training(),
                metrics.validation(), metrics.lastEpoch(), metrics.monitor(), Optional.empty(), metrics.plateau()));
    }

    @Test void permitsCommittedPlateauWithPendingMonitorButRejectsInverseAndAdvancedEarlyStop() throws Exception {
        var checkpoint = scheduledCheckpoint();
        var metrics = checkpoint.metrics();
        var totals = new MetricProgress(4, List.of(new MetricTotal("loss", 8, 4)));
        var complete = new ValidationProgress(4, 4, 16, 16, 991, totals);
        var latest = Optional.of(new EpochMetrics(2, metrics.training(), Optional.of(totals), OptionalDouble.empty()));
        var current = new MonitorState(2, OptionalDouble.of(-0.0), OptionalLong.of(0), 0);
        var committed = new RunMetrics(RunStage.VALIDATION, metrics.training(), Optional.of(complete), latest,
                metrics.monitor(), metrics.learningRate(), Optional.of(new PlateauState(current, 1)));
        var validationSource = Optional.of(new BatchSourceState("validation", "identity", 2, 4, new byte[0]));
        var pending = new RunCheckpoint(checkpoint.model(), checkpoint.options(), checkpoint.source(),
                checkpoint.progress(), committed, validationSource);
        Path path = directory.resolve("pending-monitor.run");
        RunCheckpoints.save(path, pending);
        assertEquals(committed, RunCheckpoints.load(path).metrics());
        new RunSnapshot(RunPhase.FAILED, checkpoint.options(), 2, 3, 3, 12,
                checkpoint.progress(), Optional.of("best save failed"), committed);
        var inverse = new RunMetrics(RunStage.VALIDATION, metrics.training(), Optional.of(complete), latest,
                Optional.of(current), metrics.learningRate(), metrics.plateau());
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                checkpoint.source(), checkpoint.progress(), inverse, validationSource));
        assertThrows(IllegalArgumentException.class, () -> new RunSnapshot(RunPhase.FAILED, checkpoint.options(),
                2, 3, 3, 12, checkpoint.progress(), Optional.of("failure"), inverse));
        var stoppedPolicy = ValidationMonitor.minimize("loss").patience(1);
        var exhausted = new MonitorState(1, OptionalDouble.of(1), OptionalLong.of(0), 1);
        var advanced = new RunMetrics(RunStage.TRAINING, metrics.training(), metrics.validation(), metrics.lastEpoch(),
                Optional.of(exhausted), metrics.learningRate(), metrics.plateau());
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options().monitor(stoppedPolicy),
                checkpoint.source(), checkpoint.progress(), advanced, checkpoint.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunSnapshot(RunPhase.EARLY_STOPPED,
                checkpoint.options().monitor(stoppedPolicy), 2, 0, 3, 12, checkpoint.progress(), Optional.empty(), advanced));
        // A failed readback can leave observational telemetry behind raw native state; snapshots do not compare counters.
        var lagged = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), metrics.lastEpoch(),
                metrics.monitor(), Optional.of(new LearningRateState(0, 0.01, 1)), metrics.plateau());
        new RunSnapshot(RunPhase.FAILED, checkpoint.options(), 2, 3, 3, 12,
                checkpoint.progress(), Optional.of("readback failed"), lagged);
    }

    @Test void rejectsCorruptSchedulerFieldsCanonicalTagsAndBoundedPlateauMetadataAtomically() throws Exception {
        var checkpoint = scheduledCheckpoint();
        Path path = directory.resolve("scheduler-corrupt.run");
        RunCheckpoints.save(path, checkpoint);
        byte[] valid = Files.readAllBytes(path);
        // LR tag+three lanes; plateau tag, policy, history and reduction count.
        int plateauBytes = 1 + 4 + 4 + 1 + 8 + 8 + 8 + 8 + 8 + 1 + 8 + 8 + 8 + 8;
        int lr = modelOffset(valid) - lossHistoryBytes(checkpoint) - 4 - 5 - plateauBytes - 25;
        int plateau = lr + 25;
        int direction = plateau + 9;
        int factor = direction + 1;
        int patience = factor + 8;
        int delta = patience + 8;
        int floor = delta + 8;
        int last = floor + 8;
        int best = last + 8;
        for (int field = 0; field < 21; field++) {
            byte[] corrupt = valid.clone();
            var bytes = ByteBuffer.wrap(corrupt);
            switch (field) {
                case 0 -> corrupt[lr] = 2;
                case 1 -> bytes.putLong(lr + 1, -1);
                case 2 -> bytes.putLong(lr + 9, Double.doubleToRawLongBits(Double.NaN));
                case 3 -> bytes.putLong(lr + 17, Double.doubleToRawLongBits(1.1));
                case 4 -> bytes.putLong(lr + 1, 0); // valid scalar, inconsistent with raw model step
                case 5 -> corrupt[plateau] = 2;
                case 6 -> bytes.putInt(plateau + 1, Integer.MAX_VALUE);
                case 7 -> corrupt[direction] = 2;
                case 8 -> bytes.putLong(factor, Double.doubleToRawLongBits(1));
                case 9 -> bytes.putLong(patience, 0);
                case 10 -> bytes.putLong(delta, Double.doubleToRawLongBits(-1));
                case 11 -> bytes.putLong(floor, Double.doubleToRawLongBits(Double.POSITIVE_INFINITY));
                case 12 -> bytes.putLong(last, -2);
                case 13 -> corrupt[best] = 2;
                case 14 -> bytes.putLong(best + 1, Double.doubleToRawLongBits(Double.NaN));
                case 15 -> bytes.putLong(best + 9, 2);
                case 16 -> bytes.putLong(best + 17, -1);
                case 17 -> bytes.putLong(best + 25, -1);
                case 18 -> bytes.putLong(best + 25, 3);
                case 19 -> bytes.putLong(last, 0); // controller lags source epoch
                case 20 -> bytes.putLong(floor, Double.doubleToRawLongBits(0.02)); // floor exceeds initial LR
                default -> throw new AssertionError();
            }
            resign(corrupt);
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> RunCheckpoints.load(path), "scheduler field " + field);
        }
        Files.write(path, valid);
        var defaults = ArtifactLimits.defaults();
        int stringBytes = runMetadataStringBytes(checkpoint);
        var limits = new RunCheckpointLimits(1 << 20, 4096, 1 << 20, new ArtifactLimits(defaults.maxFileBytes(),
                defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(), stringBytes - 1,
                defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()));
        assertThrows(IOException.class, () -> RunCheckpoints.load(path, limits));
        assertThrows(IOException.class, () -> RunCheckpoints.save(path, checkpoint, limits));
        assertArrayEquals(valid, Files.readAllBytes(path));
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    private static int runMetadataStringBytes(RunCheckpoint checkpoint) {
        int bytes = checkpoint.source().kind().length() + checkpoint.source().identity().length();
        var source = checkpoint.validationSource().orElseThrow();
        bytes += source.kind().length() + source.identity().length();
        for (var total : checkpoint.metrics().training().totals()) bytes += total.name().length();
        for (var total : checkpoint.metrics().validation().orElseThrow().metrics().totals()) bytes += total.name().length();
        for (var total : checkpoint.metrics().lastEpoch().orElseThrow().training().totals()) bytes += total.name().length();
        for (var total : checkpoint.metrics().lastEpoch().orElseThrow().validation().orElseThrow().totals()) bytes += total.name().length();
        return bytes + checkpoint.options().monitor().orElseThrow().metric().length()
                + checkpoint.options().plateau().orElseThrow().metric().length();
    }

    private static RunCheckpoint scheduledCheckpoint() {
        var plain = monitoredCheckpoint(ValidationMonitor.minimize("loss").patience(7));
        var model = scheduledModel();
        var metrics = new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                plain.metrics().lastEpoch(), plain.metrics().monitor(),
                Optional.of(LearningRateState.from(model.state(), model.program().training().orElseThrow().optimizer())),
                Optional.of(new PlateauState(new MonitorState(1, OptionalDouble.of(-0.0), OptionalLong.of(0), 0), 1)));
        return new RunCheckpoint(model, plain.options().reduceOnPlateau(ReduceLROnPlateau.minimize("loss")
                .factor(0.7).patience(2).minDelta(-0.0).minRate(0.001)), plain.source(), plain.progress(), metrics,
                plain.validationSource());
    }

    private static ModelArtifact scheduledModel() {
        return model(true, Optional.of(LearningRateSchedule.warmupCosine(2, 10).minRatio(0.1)));
    }

    @Test void importsGenuineV1RunAndNestedV1ModelWithoutInventingMetricHistory() throws Exception {
        Path path = directory.resolve("legacy.run");
        try (var input = getClass().getResourceAsStream("/legacy/run-v1.synrun")) {
            assertNotNull(input);
            Files.copy(input, path);
        }
        assertEquals(1, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        byte[] legacyWire = Files.readAllBytes(path);
        var imported = RunCheckpoints.load(path);
        assertEquals(RunMetrics.trainingOnly(), imported.metrics());
        assertTrue(imported.validationSource().isEmpty());
        assertTrue(imported.model().program().training().orElseThrow().metrics().isEmpty());
        assertTrue(imported.model().program().evaluation().isEmpty());
        assertTrue(imported.progress().completedBatches() > 0);
        var raw = imported.model().state();
        RunCheckpoints.save(path, imported);
        assertEquals(7, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var loaded = RunCheckpoints.load(path);
        assertEquals(imported.source(), loaded.source());
        assertEquals(imported.progress(), loaded.progress());
        for (var entry : raw.schema().entries()) {
            assertArrayEquals(raw.data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    loaded.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
        byte[] v2 = Files.readAllBytes(path);
        int legacyModel = modelOffset(legacyWire), currentModel = modelOffset(v2);
        byte[] nestedV1 = Arrays.copyOf(v2, currentModel + legacyWire.length - legacyModel);
        System.arraycopy(legacyWire, legacyModel, nestedV1, currentModel, legacyWire.length - legacyModel - 32);
        resign(nestedV1);
        Files.write(path, nestedV1);
        assertEquals(imported.model().program(), RunCheckpoints.load(path).model().program());
    }

    @Test void exactlyPersistsPartialValidationBothSourcesAndLatestEpochWithoutSidecars() throws Exception {
        Path path = directory.resolve("validation.run");
        var checkpoint = validationCheckpoint();
        RunCheckpoints.save(path, checkpoint);
        var loaded = RunCheckpoints.load(path);
        assertEquals(checkpoint.metrics(), loaded.metrics());
        assertEquals(checkpoint.source(), loaded.source());
        assertEquals(checkpoint.validationSource(), loaded.validationSource());
        assertEquals(checkpoint.model().program(), loaded.model().program());
        assertEquals(0x7ff8000000001234L, Double.doubleToRawLongBits(
                loaded.metrics().validation().orElseThrow().metrics().totals().getFirst().total()));
        assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(
                loaded.metrics().lastEpoch().orElseThrow().training().totals().getFirst().total()));
        assertEquals(9_007_199_254_740_993L, loaded.metrics().training().totals().getFirst().count());
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    @Test void importsGenuineV2WithoutInventingMonitorHistory() throws Exception {
        Path path = directory.resolve("legacy-v2.run");
        try (var input = getClass().getResourceAsStream("/legacy/run-v2.synrun")) {
            assertNotNull(input);
            Files.copy(input, path);
        }
        assertEquals(2, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var loaded = RunCheckpoints.load(path);
        assertTrue(loaded.options().monitor().isEmpty());
        assertTrue(loaded.metrics().monitor().isEmpty());
        assertEquals(RunStage.VALIDATION, loaded.metrics().stage());
        assertEquals(0, loaded.source().epoch());
        assertEquals(1, loaded.validationSource().orElseThrow().position());
        assertEquals(2, loaded.metrics().validation().orElseThrow().batchesPerEpoch());
        assertTrue(loaded.metrics().lastEpoch().isEmpty());
        RunCheckpoints.save(path, loaded);
        var roundTrip = RunCheckpoints.load(path);
        assertEquals(loaded.metrics(), roundTrip.metrics());
        assertEquals(loaded.options(), roundTrip.options());
        assertEquals(loaded.model().program(), roundTrip.model().program());
        for (var entry : loaded.model().state().schema().entries()) {
            assertArrayEquals(loaded.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    roundTrip.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
    }

    @Test void persistsMonitorPolicyRawBitsHistoryAndOptionalPortableTarget() throws Exception {
        for (boolean withTarget : new boolean[]{false, true}) {
            var policy = ValidationMonitor.maximize("loss").minDelta(-0.0).patience(7);
            if (withTarget) policy = policy.saveBest(directory.resolve("best.run"));
            var checkpoint = monitoredCheckpoint(policy);
            Path path = directory.resolve("monitor.run");
            RunCheckpoints.save(path, checkpoint);
            var loaded = RunCheckpoints.load(path);
            assertEquals(7, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
            assertEquals(checkpoint.options(), loaded.options());
            assertEquals(checkpoint.metrics(), loaded.metrics());
            assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(loaded.options().monitor().orElseThrow().minDelta()));
            assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(loaded.metrics().monitor().orElseThrow().bestValue().orElseThrow()));
        }
    }

    @Test void persistsInitialAndCompletedStoppedMonitorWithoutInventingHistory() throws Exception {
        var plain = validationCheckpoint();
        var policy = ValidationMonitor.minimize("loss").patience(1);
        var emptyHistory = new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                Optional.empty(), Optional.of(MonitorState.initial()));
        var initial = new RunCheckpoint(plain.model(), plain.options().monitor(policy),
                new BatchSourceState("train", "identity", 0, 3, new byte[0]), plain.progress(), emptyHistory,
                Optional.of(new BatchSourceState("validation", "identity", 0, 1, new byte[0])));
        var validation = plain.metrics().validation().orElseThrow();
        var totals = new MetricProgress(4, List.of(new MetricTotal("loss", 8, 4)));
        var complete = new ValidationProgress(4, 4, 16, 16, validation.activeNanos(), totals);
        var history = new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(1), 1);
        var metrics = new RunMetrics(RunStage.VALIDATION, plain.metrics().training(), Optional.of(complete),
                Optional.of(new EpochMetrics(2, plain.metrics().training(), Optional.of(totals), OptionalDouble.empty())),
                Optional.of(history));
        var stopped = new RunCheckpoint(plain.model(), plain.options().monitor(policy), plain.source(), plain.progress(),
                metrics, Optional.of(new BatchSourceState("validation", "identity", 2, 4, new byte[0])));
        for (var checkpoint : List.of(initial, stopped)) {
            Path path = directory.resolve("history.run");
            RunCheckpoints.save(path, checkpoint);
            var loaded = RunCheckpoints.load(path);
            assertEquals(checkpoint.options(), loaded.options());
            assertEquals(checkpoint.metrics(), loaded.metrics());
        }
    }

    @Test void rejectsMalformedMonitorMetadataAndPreservesAtomicTargetOnMonitorLimitFailure() throws Exception {
        var policy = ValidationMonitor.minimize("loss").minDelta(0.25).patience(7).saveBest(directory.resolve("best.run"));
        var checkpoint = monitoredCheckpoint(policy);
        Path path = directory.resolve("monitor.run");
        RunCheckpoints.save(path, checkpoint);
        byte[] valid = Files.readAllBytes(path);
        int pathBytes = policy.bestCheckpoint().orElseThrow().toString().getBytes(java.nio.charset.StandardCharsets.UTF_8).length;
        int monitor = modelOffset(valid) - lossHistoryBytes(checkpoint) - 4 - 5 - 2 - (1 + 4 + 4 + 1 + 8 + 1 + 8 + 1 + 4 + pathBytes + 8 + 1 + 8 + 8 + 8);
        int direction = monitor + 9;
        int patience = direction + 9;
        int pathTag = patience + 9;
        int pathLength = pathTag + 1;
        int last = pathLength + 4 + pathBytes;
        int bestTag = last + 8;
        for (int field = 0; field < 16; field++) {
            byte[] corrupt = valid.clone();
            var bytes = ByteBuffer.wrap(corrupt);
            switch (field) {
                case 0 -> corrupt[monitor] = 2;
                case 1 -> bytes.putInt(monitor + 1, Integer.MAX_VALUE);
                case 2 -> corrupt[direction] = 2;
                case 3 -> bytes.putLong(direction + 1, Double.doubleToRawLongBits(Double.NaN));
                case 4 -> corrupt[patience] = 2;
                case 5 -> bytes.putLong(patience + 1, 0);
                case 6 -> corrupt[pathTag] = 2;
                case 7 -> bytes.putInt(pathLength, Integer.MAX_VALUE);
                case 8 -> corrupt[pathLength + 4] = 'x'; // no longer absolute
                case 9 -> corrupt[pathLength + 4] = 0; // invalid platform path
                case 10 -> bytes.putLong(last, -2);
                case 11 -> corrupt[bestTag] = 2;
                case 12 -> bytes.putLong(bestTag + 1, Double.doubleToRawLongBits(Double.POSITIVE_INFINITY));
                case 13 -> bytes.putLong(bestTag + 9, 2);
                case 14 -> bytes.putLong(bestTag + 17, -1);
                case 15 -> bytes.putLong(bestTag + 17, 2);
                default -> throw new AssertionError();
            }
            resign(corrupt);
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> RunCheckpoints.load(path), "monitor field " + field);
        }
        Files.write(path, valid);
        int bound = pathBytes - 1;
        var limits = new RunCheckpointLimits(1 << 20, bound, 1 << 20, ArtifactLimits.defaults());
        assertThrows(IOException.class, () -> RunCheckpoints.load(path, limits));
        assertThrows(IOException.class, () -> RunCheckpoints.save(path, checkpoint, limits));
        assertArrayEquals(valid, Files.readAllBytes(path));
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    @Test void rejectsMonitorPlanAndCoordinateMismatchesBeforeSourceUse() {
        var plain = validationCheckpoint();
        var policy = ValidationMonitor.minimize("loss");
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(), plain.options().monitor(policy),
                plain.source(), plain.progress(), plain.metrics(), plain.validationSource()));
        var monitored = monitoredCheckpoint(policy);
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), plain.options(),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options().monitor(ValidationMonitor.minimize("missing")),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource()));
        var invalidState = new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(2), 0);
        var invalidMetrics = new RunMetrics(monitored.metrics().stage(), monitored.metrics().training(),
                monitored.metrics().validation(), monitored.metrics().lastEpoch(), Optional.of(invalidState));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options(),
                monitored.source(), monitored.progress(), invalidMetrics, monitored.validationSource()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options().monitor(policy.patience(1)),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource()));
    }

    private static RunCheckpoint monitoredCheckpoint(ValidationMonitor policy) {
        var plain = validationCheckpoint();
        var state = new MonitorState(1, OptionalDouble.of(-0.0), OptionalLong.of(0), 1);
        var metrics = new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                plain.metrics().lastEpoch(), Optional.of(state));
        return new RunCheckpoint(plain.model(), plain.options().monitor(policy), plain.source(), plain.progress(),
                metrics, plain.validationSource());
    }

    @Test void rejectsMalformedStageOptionalMetricLengthsCountsAndAggregateBudgets() throws Exception {
        Path path = directory.resolve("adversarial.run");
        RunCheckpoints.save(path, validationCheckpoint());
        byte[] valid = Files.readAllBytes(path);
        int metrics = metricsOffset(valid);
        // stage, train observed batches, train metric count, first metric string length.
        for (int offset : new int[]{metrics, metrics + 1, metrics + 9, metrics + 13}) {
            byte[] corrupt = valid.clone();
            if (offset == metrics) corrupt[offset] = 2;
            else if (offset == metrics + 1) ByteBuffer.wrap(corrupt).putLong(offset, -1);
            else ByteBuffer.wrap(corrupt).putInt(offset, Integer.MAX_VALUE);
            resign(corrupt);
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> RunCheckpoints.load(path));
        }
        int total = metrics + 17 + "loss".length();
        for (boolean negativeCount : new boolean[]{false, true}) {
            byte[] corrupt = valid.clone();
            ByteBuffer.wrap(corrupt).putLong(total, Double.doubleToRawLongBits(Double.NaN));
            ByteBuffer.wrap(corrupt).putLong(total + 8, negativeCount ? -1 : 0);
            resign(corrupt);
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> RunCheckpoints.load(path));
        }
        byte[] optional = valid.clone();
        optional[total + 16] = 2;
        resign(optional);
        Files.write(path, optional);
        assertThrows(IOException.class, () -> RunCheckpoints.load(path));
        Files.write(path, valid);
        var defaults = ArtifactLimits.defaults();
        var bounded = new RunCheckpointLimits(1 << 20, 4096, 1 << 20,
                new ArtifactLimits(defaults.maxFileBytes(), defaults.maxObjects(), 3,
                        defaults.maxStringBytes(), defaults.maxTotalStringBytes(), defaults.maxDepth(),
                        defaults.maxRank(), defaults.stateLimits()));
        assertThrows(IOException.class, () -> RunCheckpoints.load(path, bounded));
        assertThrows(IOException.class, () -> RunCheckpoints.save(path, validationCheckpoint(), bounded));
        assertArrayEquals(valid, Files.readAllBytes(path));
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    private static int metricsOffset(byte[] wire) {
        var input = ByteBuffer.wrap(wire);
        input.position(20);
        for (int i = 0; i < 2; i++) { int length = input.getInt(); input.position(input.position() + length); }
        input.position(input.position() + 16);
        int payload = input.getInt();
        input.position(input.position() + payload + 24);
        if (input.get() == 1) input.getLong();
        input.getLong(); input.getLong();
        return input.position();
    }

    private static int lossHistoryBytes(RunCheckpoint checkpoint) {
        return 4 + checkpoint.metrics().lossHistory().stream().mapToInt(point ->
                10 + (point.training().isPresent() ? 8 : 0) + (point.validation().isPresent() ? 8 : 0)).sum();
    }

    private static int modelOffset(byte[] wire) {
        byte[] magic = "SYNMODEL".getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        outer: for (int i = 0; i <= wire.length - magic.length; i++) {
            for (int j = 0; j < magic.length; j++) if (wire[i + j] != magic[j]) continue outer;
            return i;
        }
        throw new AssertionError("missing nested model");
    }

    private static RunCheckpoint validationCheckpoint() {
        var training = new MetricProgress(3, List.of(new MetricTotal("loss", 15, 9_007_199_254_740_993L)));
        var validation = new ValidationProgress(1, 4, 16, 4, 991,
                new MetricProgress(1, List.of(new MetricTotal("loss",
                        Double.longBitsToDouble(0x7ff8000000001234L), 2))));
        var previous = new MetricProgress(3, List.of(new MetricTotal("loss", -0.0, 0)));
        var metrics = new RunMetrics(RunStage.VALIDATION, training, Optional.of(validation),
                Optional.of(new EpochMetrics(1, previous, Optional.of(previous), OptionalDouble.of(Double.POSITIVE_INFINITY))));
        return new RunCheckpoint(metricModel(), RunOptions.epochs(8),
                new BatchSourceState("training-v1", "train-sha", 2, 3, new byte[]{1, 2, 3}),
                new RunProgress(13, 71, 999, OptionalDouble.of(1.25), 4.25, 3), metrics,
                Optional.of(new BatchSourceState("validation-v1", "validation-sha", 2, 1, new byte[]{9, 8, 7})));
    }

    private static ModelArtifact metricModel() {
        return model(true, Optional.empty());
    }

    @Test void preservesActualModelStateTrainingOptionsSamplerAndRawMetricsInOneFile() throws Exception {
        Path data = directory.resolve("data.batch");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(HostValue.floats(Shape.scalar(), 3)), 5),
                new TrainingBatch(List.of(HostValue.floats(Shape.scalar(), 7)), 9)));
        Path path = directory.resolve("saved.run");
        RunCheckpoint checkpoint;
        try (var source = BatchFiles.open(data, -91, true)) {
            source.peek(); source.advance(); source.peek(); source.advance();
            source.nextEpoch();
            source.peek(); source.advance();
            var progress = new RunProgress(3, 19, 123456789,
                    OptionalDouble.of(Double.longBitsToDouble(0x7ff8000000001234L)), -0.0, 1);
            checkpoint = new RunCheckpoint(model(), RunOptions.epochs(13), source.snapshot(), progress);
            RunCheckpoints.save(path, checkpoint);
        }
        RunCheckpoint loaded = RunCheckpoints.load(path);
        assertEquals(checkpoint.options(), loaded.options());
        assertEquals(checkpoint.source(), loaded.source());
        assertEquals(checkpoint.model().program(), loaded.model().program());
        assertEquals(checkpoint.model().state().schema(), loaded.model().state().schema());
        assertTrue(loaded.model().program().training().isPresent());
        assertEquals(checkpoint.model().program().training().orElseThrow().optimizer(),
                loaded.model().program().training().orElseThrow().optimizer());
        for (StateEntry entry : checkpoint.model().state().schema().entries()) {
            assertArrayEquals(checkpoint.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    loaded.model().state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
        assertEquals(3, loaded.progress().completedBatches());
        assertEquals(19, loaded.progress().completedExamples());
        assertEquals(123456789, loaded.progress().activeNanos());
        assertEquals(1, loaded.progress().epochLossCount());
        assertEquals(0x7ff8000000001234L, Double.doubleToRawLongBits(loaded.progress().lastLoss().orElseThrow()));
        assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(loaded.progress().epochLossSum()));
        try (var expected = BatchFiles.open(data, -91, true); var actual = BatchFiles.open(data, 999, false)) {
            expected.restore(checkpoint.source()); actual.restore(loaded.source());
            assertEquals(expected.peek().examples(), actual.peek().examples());
            assertArrayEquals(expected.peek().inputs().getFirst().toByteArray(), actual.peek().inputs().getFirst().toByteArray());
        }
        Files.delete(data);
        // The run file has no external model or state dependency.
        assertEquals(checkpoint.model().program(), RunCheckpoints.load(path).model().program());
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    @Test void supportsAbsentAndInfiniteMetricsAndEofCursor() throws Exception {
        Path path = directory.resolve("metrics.run");
        var source = new BatchSourceState("provider-v1", "content-sha", 7, 11, new byte[]{-1, 0, 1});
        var progress = new RunProgress(99, 0, 0, OptionalDouble.empty(), Double.NEGATIVE_INFINITY, 0);
        RunCheckpoints.save(path, new RunCheckpoint(model(), RunOptions.epochs(8), source, progress));
        RunCheckpoint loaded = RunCheckpoints.load(path);
        assertEquals(source, loaded.source());
        assertTrue(loaded.progress().lastLoss().isEmpty());
        assertEquals(Double.NEGATIVE_INFINITY, loaded.progress().epochLossSum());
    }

    @Test void rejectsOuterAndNestedCorruptionTruncationVersionsAndHostileLengths() throws Exception {
        Path path = directory.resolve("bad.run");
        RunCheckpoints.save(path, checkpoint());
        byte[] valid = Files.readAllBytes(path);
        var corruptions = new ArrayList<byte[]>();
        for (int offset : new int[]{0, 8, 20, valid.length - 1, valid.length - 33, valid.length - 65}) {
            byte[] corrupt = valid.clone(); corrupt[offset] ^= 1; corruptions.add(corrupt);
        }
        for (int length : new int[]{0, 7, 12, 20, 24, 31, valid.length / 2, valid.length - 33, valid.length - 1}) {
            corruptions.add(Arrays.copyOf(valid, length));
        }
        corruptions.add(Arrays.copyOf(valid, valid.length + 1));
        byte[] hostile = valid.clone(); ByteBuffer.wrap(hostile).putInt(20, Integer.MAX_VALUE);
        resign(hostile); corruptions.add(hostile);
        byte[] nested = valid.clone(); nested[nested.length - 65] ^= 1;
        resign(nested); corruptions.add(nested);
        byte[] version = valid.clone(); ByteBuffer.wrap(version).putInt(8, 99);
        resign(version); corruptions.add(version);
        for (byte[] corrupt : corruptions) {
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> RunCheckpoints.load(path));
        }
        Files.write(path, valid);
        assertThrows(IOException.class, () -> RunCheckpoints.load(path,
                new RunCheckpointLimits(valid.length - 1, 4096, 1 << 20, ArtifactLimits.defaults())));
        assertThrows(IOException.class, () -> RunCheckpoints.load(path,
                new RunCheckpointLimits(1 << 20, 1, 1 << 20, ArtifactLimits.defaults())));
        assertThrows(IOException.class, () -> RunCheckpoints.load(path,
                new RunCheckpointLimits(1 << 20, 4096, 0, ArtifactLimits.defaults())));
    }

    @Test void atomicSaveFailurePreservesTargetAndCleansEveryTemporaryFile() throws Exception {
        Path path = directory.resolve("atomic.run");
        byte[] original = {8, 6, 7, 5, 3, 0, 9};
        Files.write(path, original);
        for (var limits : List.of(
                new RunCheckpointLimits(16, 4096, 1 << 20, ArtifactLimits.defaults()),
                new RunCheckpointLimits(1 << 20, 1, 1 << 20, ArtifactLimits.defaults()),
                new RunCheckpointLimits(1 << 20, 4096, 0, ArtifactLimits.defaults()),
                new RunCheckpointLimits(1 << 20, 4096, 1 << 20,
                        new ArtifactLimits(1, 100, 100, 100, 100, 10, 10,
                                ArtifactLimits.defaults().stateLimits())))) {
            assertThrows(IOException.class, () -> RunCheckpoints.save(path, checkpoint(), limits));
            assertArrayEquals(original, Files.readAllBytes(path));
            try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
        }
    }

    @Test void immutableDtosRejectInvalidCountsAndProtectOpaqueState() {
        byte[] payload = {1, 2};
        var state = new BatchSourceState("kind", "identity", 0, 0, payload);
        payload[0] = 9; state.payload()[1] = 9;
        assertArrayEquals(new byte[]{1, 2}, state.payload());
        assertEquals(state, new BatchSourceState("kind", "identity", 0, 0, new byte[]{1, 2}));
        assertThrows(IllegalArgumentException.class, () -> new RunOptions(0));
        assertThrows(IllegalArgumentException.class, () -> new BatchSourceState(" ", "identity", 0, 0, payload));
        assertThrows(IllegalArgumentException.class, () -> new BatchSourceState("kind", "identity", -1, 0, payload));
        assertThrows(IllegalArgumentException.class, () -> new RunProgress(0, -1, 0, OptionalDouble.empty(), 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new TrainingBatch(List.of(), -1));
        assertThrows(IllegalArgumentException.class, () -> new MetricTotal(" ", 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new MetricTotal("loss", 0, -1));
        assertThrows(IllegalArgumentException.class, () -> new MetricTotal("loss", Double.NaN, 0));
        assertThrows(IllegalArgumentException.class, () -> new MetricTotal("loss", 1, 0));
        assertTrue(new MetricTotal("loss", 0, 0).value().isEmpty());
        assertTrue(Double.isNaN(new MetricTotal("loss", Double.NaN, 1).value().orElseThrow()));
        assertEquals(2.5, new MetricTotal("loss", 10, 4).value().orElseThrow());
        var totals = new ArrayList<>(List.of(new MetricTotal("loss", 10, 4)));
        var metric = new MetricProgress(1, totals);
        totals.clear();
        assertEquals(1, metric.totals().size());
        assertThrows(UnsupportedOperationException.class, () -> metric.totals().clear());
        assertThrows(IllegalArgumentException.class, () -> MetricProgress.empty(List.of("x", "x")));
        assertThrows(IllegalArgumentException.class, () -> new MetricProgress(-1, List.of()));
        assertThrows(IllegalArgumentException.class, () -> new ValidationProgress(2, 1, 1, 1, 0, metric));
        assertThrows(IllegalArgumentException.class, () -> new ValidationProgress(0, 1, 1, 0, 0, metric));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(RunStage.VALIDATION, metric,
                Optional.empty(), Optional.empty()));
        var checkpoint = checkpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                checkpoint.source(), checkpoint.progress(), new RunMetrics(RunStage.TRAINING, metric,
                Optional.empty(), Optional.empty()), Optional.empty()));
        var validation = validationCheckpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(validation.model(), validation.options(),
                validation.source(), validation.progress(), validation.metrics(), Optional.empty()));
    }

    @Test void importsGenuineV4WithScheduleAndBothControllerHistories() throws Exception {
        Path path = directory.resolve("legacy-v4.synrun");
        try (var input = getClass().getResourceAsStream("/legacy/run-v4.synrun")) {
            assertNotNull(input);
            Files.copy(input, path);
        }
        assertEquals(4, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var checkpoint = RunCheckpoints.load(path);
        assertEquals(1, checkpoint.options().accumulationSteps());
        assertTrue(checkpoint.metrics().accumulation().isEmpty());
        assertEquals(2, checkpoint.source().epoch());
        assertEquals(1, checkpoint.validationSource().orElseThrow().position());
        assertEquals(3, checkpoint.metrics().validation().orElseThrow().batchesPerEpoch());
        assertEquals(3, checkpoint.options().monitor().orElseThrow().patience().orElseThrow());
        assertEquals(1, checkpoint.options().plateau().orElseThrow().patience());
        assertEquals(LearningRateState.from(checkpoint.model().state(),
                checkpoint.model().program().training().orElseThrow().optimizer()), checkpoint.metrics().learningRate().orElseThrow());
        RunCheckpoints.save(path, checkpoint);
        var restored = RunCheckpoints.load(path);
        assertEquals(checkpoint.options(), restored.options());
        assertEquals(checkpoint.metrics(), restored.metrics());
        assertEquals(checkpoint.source(), restored.source());
        assertEquals(checkpoint.validationSource(), restored.validationSource());
        for (var entry : checkpoint.model().state().schema().entries()) {
            assertEquals(-1, checkpoint.model().state().data(entry.name()).mismatch(restored.model().state().data(entry.name())));
        }
    }

    @Test void persistsPendingSumAndGroupsWithExactAuthoritativeCounters() throws Exception {
        for (boolean scheduled : List.of(false, true)) {
            var model = accumulationModel(scheduled);
            var source = new BatchSourceState("test", "pending", 0, 1, new byte[0]);
            var progress = new RunProgress(1, 1, 0, OptionalDouble.empty(), 0, 0);
            var checkpoint = new RunCheckpoint(model, new RunOptions(3).accumulationSteps(4), source, progress);
            var accumulation = checkpoint.metrics().accumulation().orElseThrow();
            assertEquals(9_007_199_254_740_993L, accumulation.optimizerUpdates());
            assertEquals(2, accumulation.pendingBatches());
            assertTrue(accumulation.optimizerUpdates() > progress.completedBatches());
            Path path = directory.resolve("pending-" + scheduled);
            RunCheckpoints.save(path, checkpoint);
            var restored = RunCheckpoints.load(path);
            assertEquals(checkpoint.options(), restored.options());
            assertEquals(checkpoint.metrics(), restored.metrics());
            assertEquals(model.program(), restored.model().program());
            for (var entry : model.state().schema().entries()) {
                assertEquals(-1, model.state().data(entry.name()).mismatch(restored.model().state().data(entry.name())));
            }
            var missing = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                    Optional.empty(), checkpoint.metrics().learningRate(), Optional.empty());
            assertThrows(IllegalArgumentException.class,
                    () -> new RunCheckpoint(model, checkpoint.options(), source, progress, missing, Optional.empty()));
            var wrong = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                    Optional.empty(), checkpoint.metrics().learningRate(), Optional.empty(),
                    Optional.of(new io.github.pho001.synaptik.training.AccumulationState(accumulation.optimizerUpdates(), 0)));
            assertThrows(IllegalArgumentException.class,
                    () -> new RunCheckpoint(model, checkpoint.options(), source, progress, wrong, Optional.empty()));
            byte[] valid = Files.readAllBytes(path);
            int offset = modelOffset(valid) - lossHistoryBytes(checkpoint) - 4 - 21;
            for (int field = 0; field < 6; field++) {
                byte[] corrupt = valid.clone();
                var bytes = ByteBuffer.wrap(corrupt);
                switch (field) {
                    case 0 -> bytes.putInt(offset, 0);
                    case 1 -> corrupt[offset + 4] = 2;
                    case 2 -> bytes.putLong(offset + 5, -1);
                    case 3 -> bytes.putLong(offset + 13, -1);
                    case 4 -> bytes.putLong(offset + 5, 0);
                    case 5 -> bytes.putLong(offset + 13, 0);
                    default -> throw new AssertionError();
                }
                resign(corrupt);
                Files.write(path, corrupt);
                assertThrows(IOException.class, () -> RunCheckpoints.load(path), "accumulation field " + field);
            }
        }
    }

    @Test void accumulationOptionsPreservePoliciesAndTelemetryCountersStayPaired() {
        var monitor = ValidationMonitor.minimize("loss");
        var plateau = ReduceLROnPlateau.minimize("loss");
        var expected = new RunOptions(3).monitor(monitor).reduceOnPlateau(plateau).accumulationSteps(7);
        assertEquals(expected, new RunOptions(3).accumulationSteps(7).reduceOnPlateau(plateau).monitor(monitor));
        assertEquals(1, new RunOptions(3, Optional.of(monitor), Optional.of(plateau)).accumulationSteps());
        assertThrows(IllegalArgumentException.class, () -> expected.accumulationSteps(0));
        assertThrows(IllegalArgumentException.class, () -> expected.accumulationSteps(-1));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(RunStage.TRAINING, MetricProgress.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.of(new LearningRateState(2, .1, 1)),
                Optional.empty(), Optional.of(new io.github.pho001.synaptik.training.AccumulationState(1, 2))));
        var plain = checkpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(),
                plain.options().accumulationSteps(2), plain.source(), plain.progress()));
    }

    private static ModelArtifact accumulationModel(boolean scheduled) {
        var p = io.github.pho001.synaptik.tensor.Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        var optimizer = new io.github.pho001.synaptik.training.Sgd(.1);
        var request = new io.github.pho001.synaptik.training.TrainingRequest(p.mul(p), List.of(), schema,
                Map.of("p", p), List.of("p")).withGradientAccumulation().withParameterGroups(List.of(
                new io.github.pho001.synaptik.training.ParameterGroup(List.of("p"), new AdamW(.025, .9, .99, 1e-8, .01))));
        if (scheduled) request = request.withLearningRate(LearningRateSchedule.warmupCosine(2, 10));
        var step = io.github.pho001.synaptik.training.TrainingStep.sgd(request, optimizer);
        var training = new TrainingProgram(step.graph(), step.modelSchema(), optimizer, step.parameters(),
                step.lossScaling(), step.metrics(), step.learningRate(), step.parameterGroups(), step.accumulationClear());
        var inference = io.github.pho001.synaptik.graph.capture.StateCapture.capture(
                io.github.pho001.synaptik.graph.capture.CaptureRequest.forward(List.of(p.sin())).withInputs(List.of(p)),
                schema, Map.of("p", p), Map.of());
        var initial = step.initialState(StateSnapshot.of(schema, Map.of("p", lane(Double.doubleToRawLongBits(2)))));
        var raw = new java.util.HashMap<String, byte[]>();
        for (var entry : initial.schema().entries()) raw.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        raw.put(LearningRateState.stepState(optimizer), lane(9_007_199_254_740_993L));
        raw.put(io.github.pho001.synaptik.training.AccumulationState.PENDING_STATE, lane(2));
        raw.put(io.github.pho001.synaptik.training.AccumulationState.gradientState("p"), lane(Double.doubleToRawLongBits(7)));
        return new ModelArtifact(new ModelProgram(inference, Optional.of(training), Map.of()), StateSnapshot.of(initial.schema(), raw));
    }

    private static RunCheckpoint checkpoint() {
        return new RunCheckpoint(model(), RunOptions.epochs(8),
                new BatchSourceState("provider-v1", "content-sha", 2, 3, new byte[]{1, 2, 3}),
                new RunProgress(13, 71, 999, OptionalDouble.of(1.25), 4.25, 3));
    }

    private static ModelArtifact model() {
        return model(false, Optional.empty());
    }

    private static ModelArtifact model(boolean measured, Optional<LearningRateSchedule> schedule) {
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var states = Map.of("weight", weight);
        var optimizer = new AdamW(0.01, 0.9, 0.99, 1e-7, 0.02);
        var request = new TrainingRequest(weight, List.of(), schema, states, List.of("weight"));
        Optional<EvaluationProgram> evaluation = Optional.empty();
        if (measured) {
            var count = Tensor.scalar(ScalarValue.int64(1));
            request = request.withMetrics(Map.of("loss", new MetricValue(weight, count)));
            var evaluationGraph = StateCapture.capture(CaptureRequest.forward(List.of(weight, count))
                    .withInputs(List.of(weight)), schema, states, Map.of());
            evaluation = Optional.of(new EvaluationProgram(evaluationGraph, List.of("loss")));
        }
        if (schedule.isPresent()) request = request.withLearningRate(schedule.orElseThrow());
        var step = TrainingStep.adamW(request, optimizer);
        var training = new TrainingProgram(step.graph(), schema, optimizer, step.parameters(),
                step.lossScaling(), step.metrics(), step.learningRate());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight)),
                schema, states, Map.of());
        var initial = step.initialState(StateSnapshot.of(schema, Map.of("weight", lane(Long.MIN_VALUE))));
        var raw = new java.util.HashMap<String, byte[]>();
        for (var entry : initial.schema().entries()) raw.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        raw.put("optimizer/adamw/first/weight", lane(0x7ff0000000000001L));
        if (schedule.isPresent()) {
            raw.put(LearningRateState.BASE_STATE, lane(Double.doubleToRawLongBits(0.007)));
            raw.put(LearningRateState.FACTOR_STATE, lane(Double.doubleToRawLongBits(0.1)));
            raw.put(LearningRateState.stepState(optimizer), lane(9_007_199_254_740_993L));
        }
        var program = new ModelProgram(inference, Optional.of(training), Map.of(), evaluation);
        return new ModelArtifact(program, StateSnapshot.of(initial.schema(), raw));
    }

    private static byte[] lane(long bits) {
        return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(bits).array();
    }
    private static void resign(byte[] bytes) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        digest.update(bytes, 0, bytes.length - 32);
        System.arraycopy(digest.digest(), 0, bytes, bytes.length - 32, 32);
    }
}
