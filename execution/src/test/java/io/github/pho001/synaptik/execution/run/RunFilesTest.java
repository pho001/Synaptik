package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.RunSection;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class RunFilesTest {
    @TempDir Path directory;

    @Test void renamingAnAnnotatedLayerKeepsTheResumableRun() throws IOException {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("linear").linear(2)
                .named("activation").relu().build();
        var objective = new ModelPreparation.Objective(0, model.outputDescriptor(),
                (prediction, target) -> prediction.sub(target).mean(), Map.of());
        var artifact = ModelPreparation.training(model, model.initialState(), objective, Optional.empty(),
                new AdamW(0.01, 0.9, 0.99, 1e-7, 0.02), false, Optional.empty());
        var program = artifact.program();
        int node = program.inference().graph().graph().nodes().getLast().id().value();
        var description = new GraphAnnotations.Node("activation", "clipped", Map.of("stage", "output"), List.of());
        var annotated = new ModelArtifact(program.withAnnotations(new GraphAnnotations(Map.of(node, description), List.of())),
                artifact.state());
        var cursor = new BatchSourceState("train", "records", 0, 0, new byte[]{1, 2});
        var progress = new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0);
        var run = RunFiles.encode(new RunCheckpoint(annotated, RunOptions.epochs(1), cursor, progress));
        var revision = ModelRevision.open(run);
        var use = revision.definition().children().getLast().useId().orElseThrow();
        var output = directory.resolve("renamed.synmodel");
        Artifacts.save(output, revision.withUseName(use, "rectify").build(true).artifact());
        var resumed = RunFiles.load(output);
        assertEquals(cursor, resumed.source());
        assertEquals(progress, resumed.progress());
        assertEquals(program.phaseOrigins(), resumed.model().program().phaseOrigins());
        assertEquals("rectify", resumed.model().program().annotations().orElseThrow().nodes().get(node).name());
        for (var entry : run.state().schema().entries())
            assertEquals(-1L, run.state().data(entry.name()).mismatch(resumed.model().state().data(entry.name())));
    }

    @Test void bindsTheSelectedPhaseAndExactSnapshotButNotPortLabels() throws Exception {
        var checkpoint = validationCheckpoint();
        var original = RunFiles.encode(checkpoint);
        var section = original.runSection().orElseThrow();

        byte[] wrongReceipt = section.bytes();
        wrongReceipt[5] ^= 1;
        rejectSection(original, wrongReceipt);

        var raw = new java.util.HashMap<String, byte[]>();
        for (var entry : original.state().schema().entries()) {
            raw.put(entry.name(), original.state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        }
        raw.put("weight", lane(0L)); // +0.0 rather than -0.0; numerically equal, not an identical snapshot.
        var changedState = new ModelArtifact(original.program(), StateSnapshot.of(original.state().schema(), raw));
        assertThrows(IOException.class, () -> RunFiles.decode(changedState.withRunSection(section)));

        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var count = Tensor.scalar(ScalarValue.int64(1));
        var training = original.program().training().orElseThrow();
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(weight.abs(), count)).withInputs(List.of(weight)),
                training.initialModelSchema(), Map.of("weight", weight), Map.of());
        var revised = new ModelProgram(original.program().tensorInference().orElseThrow(), Optional.of(training),
                original.program().dimensions(), Optional.of(new EvaluationProgram(graph, List.of("loss"))));
        assertThrows(IOException.class, () -> RunFiles.decode(
                new ModelArtifact(revised, original.state()).withRunSection(section)));

        var renamed = original.program().withPortNames(List.of(), List.of("renamed_output"));
        var displayOnly = new ModelArtifact(renamed, original.state()).withRunSection(section);
        var loaded = RunFiles.decode(displayOnly).orElseThrow();
        assertEquals(checkpoint.source(), loaded.source());
        assertEquals(checkpoint.validationSource(), loaded.validationSource());
        assertEquals(checkpoint.metrics(), loaded.metrics());
    }

    @Test void retainsReversedEqualBindingsForDistinctAnonymousAxes() throws Exception {
        var bound = Optional.<Dimension>of(new StaticDimension(8));
        Dimension u = DimensionExpressions.unknown(1, bound), v = DimensionExpressions.unknown(1, bound);
        var input = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(u, v));
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var output = input.mul(weight);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var states = Map.of("weight", weight);
        var step = TrainingStep.capture(new TrainingRequest(output.sum(), List.of(input), schema, states, List.of("weight")),
                new io.github.pho001.synaptik.training.optimizer.Sgd(.1));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(input, weight)),
                schema, states, Map.of());
        var bindings = new LinkedHashMap<Dimension, Long>();
        bindings.put(v, 4L);
        bindings.put(u, 4L);
        var program = new ModelProgram(inference, Optional.of(step), bindings);
        var model = new ModelArtifact(program, step.initialState(StateSnapshot.of(schema, Map.of("weight", lane(Long.MIN_VALUE)))));
        var cursor = new BatchSourceState("train", "anonymous-extents", 0, 0, new byte[0]);
        var checkpoint = new RunCheckpoint(model, RunOptions.epochs(1), cursor, new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0));
        Path path = directory.resolve("anonymous-extents.synmodel");
        RunFiles.save(path, checkpoint);

        var loaded = RunFiles.load(path);
        assertEquals(cursor, loaded.source());
        var restored = loaded.model().program();
        var shape = ((ValueType.Tensor) restored.inputTypes().getFirst()).descriptor().shape();
        assertNotEquals(shape.dimension(0), shape.dimension(1));
        assertEquals(4L, restored.dimensions().get(shape.dimension(0)));
        assertEquals(4L, restored.dimensions().get(shape.dimension(1)));
        assertEquals(-1, model.state().data("weight").mismatch(loaded.model().state().data("weight")));
    }

    @Test void rebasePreservesDocumentReferencesRegardlessOfConfigurationKey() throws Exception {
        Path first = Files.createDirectory(directory.resolve("first")).resolve("run.synmodel");
        Path second = Files.createDirectory(directory.resolve("second")).resolve("run.synmodel");
        var recipe = Map.of("training.data", "@/data/batches", "training.seed", "4",
                "training.property.asset", "@/weights", "validation.property.asset", "@/weights", "custom.path", "@/weights");
        RunFiles.save(first, checkpoint().withConfiguration(recipe));
        var opaque = Artifacts.load(first);
        assertThrows(IOException.class, () -> Artifacts.save(second, opaque));
        var initial = RunFiles.decode(opaque).orElseThrow();
        var rebased = RunFiles.rebase(initial, first, second);
        Artifacts.save(second, RunFiles.encode(rebased));
        var moved = RunFiles.load(second);
        assertEquals(initial.source(), moved.source());
        assertEquals("4", moved.configuration().get("training.seed"));
        assertEquals(first.getParent().toRealPath().resolve("data/batches"),
                RunFiles.resolvePath(moved.configuration(), "training.data", second));
        for (String key : List.of("training.property.asset", "validation.property.asset", "custom.path")) {
            assertEquals(first.getParent().toRealPath().resolve("weights"),
                    RunFiles.resolvePath(moved.configuration(), key, second), key);
        }
    }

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
                original.progress(), original.metrics(), Optional.of(wrong), Map.of(), RunPublication.empty());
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
                original.progress(), metrics, original.validationSource(), Map.of(), RunPublication.empty());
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
        var metrics = new RunMetrics(RunStage.TRAINING, empty, Optional.empty(), Optional.of(previous),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                List.of(LossPoint.from(previous)));
        var cursor = new BatchSourceState("train-v1", "train-id", 2, 1, new byte[0]);
        var old = new RunCheckpoint(model(), RunOptions.epochs(3), cursor,
                new RunProgress(7, 10, 0, OptionalDouble.empty(), 0, 0), metrics, Optional.empty(), Map.of(), RunPublication.empty());
        assertInvalidSection(old, "summary is stale");
    }

    @Test void standaloneSectionRequiresLossForObservedTrainingMetricsButNotTheReverse() throws Exception {
        var model = model();
        var options = RunOptions.epochs(3);
        var cursor = new BatchSourceState("train-v1", "train-id", 0, 1, new byte[0]);
        var metrics = new RunMetrics(RunStage.TRAINING, new MetricProgress(1, List.of()), Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), List.of());
        var invalid = new RunCheckpoint(model, options, cursor,
                new RunProgress(1, 3, 0, OptionalDouble.empty(), 0, 0), metrics, Optional.empty(), Map.of(), RunPublication.empty());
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
                altered, checkpoint.validationSource(), checkpoint.configuration(), RunPublication.empty());
    }

    private static void assertInvalidSection(RunCheckpoint checkpoint, String message) throws IOException {
        var limits = RunCheckpointLimits.defaults();
        var write = assertThrows(IOException.class,
                () -> RunSectionCodec.writeTo(new ByteArrayOutputStream(), checkpoint, limits));
        assertTrue(write.getCause().getMessage().contains(message));
        var bytes = new ByteArrayOutputStream();
        var output = new DataOutputStream(bytes);
        output.writeInt(0x0201);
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

        assertEquals(0x0201, ByteBuffer.wrap(valid).getInt());
        for (int legacy = 1; legacy <= 4; legacy++) {
            ByteBuffer.wrap(valid).putInt(0, legacy);
            var rejected = assertThrows(IOException.class, () -> RunSectionCodec.readFrom(
                    new ByteArrayInputStream(valid), valid.length, checkpoint.model(), defaults));
            assertTrue(rejected.getMessage().contains("Unsupported run section version"));
        }
        ByteBuffer.wrap(valid).putInt(0, Integer.MAX_VALUE);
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
                withHistory(metrics, history), original.validationSource(), original.configuration(), RunPublication.empty());
    }

    private static RunMetrics withHistory(RunMetrics metrics, List<LossPoint> history) {
        return new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), metrics.lastEpoch(),
                metrics.monitor(), metrics.learningRate(), metrics.plateau(), metrics.accumulation(), history);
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

    @Test void persistsLossHistoryAndRejectsMalformedHistory() throws Exception {
        var original = validationCheckpoint();
        var points = List.of(new LossPoint(0, OptionalDouble.of(.8), OptionalDouble.of(.9)),
                new LossPoint(1, OptionalDouble.of(.3), OptionalDouble.empty()));
        var checkpoint = new RunCheckpoint(original.model(), original.options(), original.source(), original.progress(),
                withHistory(original.metrics(), points), original.validationSource(), original.configuration(), RunPublication.empty());
        Path file = directory.resolve("history.synmodel");
        RunFiles.save(file, checkpoint);
        assertEquals(points, RunFiles.load(file).metrics().lossHistory());
        var model = Artifacts.load(file);
        byte[] wire = model.runSection().orElseThrow().bytes();
        int start = wire.length - lossHistoryBytes(checkpoint);
        byte[] corrupt = wire.clone();
        ByteBuffer.wrap(corrupt).putInt(start, RunMetrics.MAX_LOSS_HISTORY + 1);
        rejectSection(model, corrupt);
        corrupt = wire.clone();
        ByteBuffer.wrap(corrupt).putLong(start + 4, 7); // epochs no longer ordered
        rejectSection(model, corrupt);
    }

    @Test void persistsBoundedConfigurationInsideChecksum() throws Exception {
        var original = checkpoint();
        Path file = directory.resolve("configuration.synmodel");
        var values = new java.util.HashMap<String, String>(Map.of("training.data", "/tmp/česká cesta/batches", "runtime.backend", "metal"));
        var configured = original.withConfiguration(values);
        values.clear();
        RunFiles.save(file, configured);
        assertEquals(configured.configuration(), RunFiles.load(file).configuration());
        assertThrows(UnsupportedOperationException.class, () -> configured.configuration().clear());
        byte[] valid = Files.readAllBytes(file);
        assertThrows(IOException.class, () -> RunFiles.save(file,
                configured.withConfiguration(Map.of("large", "x".repeat(4097)))));
        assertArrayEquals(valid, Files.readAllBytes(file));
    }

    @Test void persistsAuthoritativeRuntimeLearningRateAndIndependentPlateauHistory() throws Exception {
        var checkpoint = scheduledCheckpoint();
        Path path = directory.resolve("scheduler.run");
        RunFiles.save(path, checkpoint);
        var loaded = RunFiles.load(path);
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
                Optional.empty(), metrics.learningRate(), Optional.of(PlateauState.initial()), Optional.empty(),
                List.of());
        var source = new BatchSourceState("training", "identity", 0, 3, new byte[0]);
        var validation = Optional.of(new BatchSourceState("validation", "identity", 0, 1, new byte[0]));
        var firstEpoch = new RunProgress(3, 24, 999, OptionalDouble.of(1.25), 4.25, 3);
        var plateauOnly = new RunCheckpoint(checkpoint.model(), new RunOptions(8).reduceOnPlateau(
                ReduceLROnPlateau.maximize("loss").minDelta(-0.0).minRate(-0.0)), source, firstEpoch, initial, validation, Map.of(), RunPublication.empty());
        var rateOnlyMetrics = new RunMetrics(initial.stage(), initial.training(), initial.validation(), initial.lastEpoch(),
                Optional.empty(), initial.learningRate(), Optional.empty(), Optional.empty(), initial.lossHistory());
        var rateOnly = new RunCheckpoint(checkpoint.model(), new RunOptions(8), source, firstEpoch, rateOnlyMetrics, validation, Map.of(), RunPublication.empty());
        for (var value : List.of(plateauOnly, rateOnly)) {
            Path path = directory.resolve("optional-scheduler.run");
            RunFiles.save(path, value);
            var restored = RunFiles.load(path);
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
                    metrics.validation(), metrics.lastEpoch(), metrics.monitor(), Optional.of(invalid), metrics.plateau(),
                            Optional.empty(), metrics.lossHistory()),
                    checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        }
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), new RunOptions(8),
                checkpoint.source(), checkpoint.progress(), new RunMetrics(metrics.stage(), metrics.training(),
                metrics.validation(), metrics.lastEpoch(), Optional.empty(), Optional.empty(), Optional.empty(),
                        Optional.empty(), metrics.lossHistory()), checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        var plain = validationCheckpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(), plain.options(), plain.source(),
                plain.progress(), new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                plain.metrics().lastEpoch(), Optional.empty(), Optional.of(rate), Optional.empty(),
                        Optional.empty(), plain.metrics().lossHistory()), plain.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(),
                checkpoint.options().reduceOnPlateau(ReduceLROnPlateau.minimize("missing")), checkpoint.source(),
                checkpoint.progress(), metrics, checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(),
                checkpoint.options().reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minRate(0.02)), checkpoint.source(),
                checkpoint.progress(), metrics, checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), new RunOptions(8, checkpoint.options().monitor()),
                checkpoint.source(), checkpoint.progress(), metrics, checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(RunStage.TRAINING, MetricProgress.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.of(rate), Optional.of(PlateauState.initial()),
                Optional.empty(), List.of()));
        assertThrows(IllegalArgumentException.class, () -> new RunMetrics(metrics.stage(), metrics.training(),
                metrics.validation(), metrics.lastEpoch(), metrics.monitor(), Optional.empty(), metrics.plateau(),
                Optional.empty(), metrics.lossHistory()));
    }

    @Test void permitsCommittedPlateauWithPendingMonitorButRejectsInverseAndAdvancedEarlyStop() throws Exception {
        var checkpoint = scheduledCheckpoint();
        var metrics = checkpoint.metrics();
        var totals = new MetricProgress(4, List.of(new MetricTotal("loss", 8, 4)));
        var complete = new ValidationProgress(4, 4, 16, 16, 991, totals);
        var latest = Optional.of(new EpochMetrics(2, metrics.training(), Optional.of(totals), OptionalDouble.empty()));
        var current = new MonitorState(2, OptionalDouble.of(-0.0), OptionalLong.of(0), 0);
        var committed = new RunMetrics(RunStage.VALIDATION, metrics.training(), Optional.of(complete), latest,
                metrics.monitor(), metrics.learningRate(), Optional.of(new PlateauState(current, 1)),
                Optional.empty(), latest.stream().map(LossPoint::from).toList());
        var validationSource = Optional.of(new BatchSourceState("validation", "identity", 2, 4, new byte[0]));
        var pending = new RunCheckpoint(checkpoint.model(), checkpoint.options(), checkpoint.source(),
                checkpoint.progress(), committed, validationSource, Map.of(), RunPublication.empty());
        Path path = directory.resolve("pending-monitor.run");
        RunFiles.save(path, pending);
        assertEquals(committed, RunFiles.load(path).metrics());
        new RunSnapshot(RunPhase.FAILED, checkpoint.options(), 2, 3, 3, 12,
                checkpoint.progress(), Optional.of("best save failed"), committed);
        var inverse = new RunMetrics(RunStage.VALIDATION, metrics.training(), Optional.of(complete), latest,
                Optional.of(current), metrics.learningRate(), metrics.plateau(), Optional.empty(),
                latest.stream().map(LossPoint::from).toList());
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                checkpoint.source(), checkpoint.progress(), inverse, validationSource, Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunSnapshot(RunPhase.FAILED, checkpoint.options(),
                2, 3, 3, 12, checkpoint.progress(), Optional.of("failure"), inverse));
        var stoppedPolicy = ValidationMonitor.minimize("loss").patience(1);
        var exhausted = new MonitorState(1, OptionalDouble.of(1), OptionalLong.of(0), 1);
        var advanced = new RunMetrics(RunStage.TRAINING, metrics.training(), metrics.validation(), metrics.lastEpoch(),
                Optional.of(exhausted), metrics.learningRate(), metrics.plateau(), Optional.empty(),
                metrics.lossHistory());
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options().monitor(stoppedPolicy),
                checkpoint.source(), checkpoint.progress(), advanced, checkpoint.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunSnapshot(RunPhase.EARLY_STOPPED,
                checkpoint.options().monitor(stoppedPolicy), 2, 0, 3, 12, checkpoint.progress(), Optional.empty(), advanced));
        // A failed readback can leave observational telemetry behind raw native state; snapshots do not compare counters.
        var lagged = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(), metrics.lastEpoch(),
                metrics.monitor(), Optional.of(new LearningRateState(0, 0.01, 1)), metrics.plateau(),
                Optional.empty(), metrics.lossHistory());
        new RunSnapshot(RunPhase.FAILED, checkpoint.options(), 2, 3, 3, 12,
                checkpoint.progress(), Optional.of("readback failed"), lagged);
    }

    @Test void rejectsCorruptSchedulerFieldsCanonicalTagsAndBoundedPlateauMetadataAtomically() throws Exception {
        var checkpoint = scheduledCheckpoint();
        Path path = directory.resolve("scheduler-corrupt.run");
        RunFiles.save(path, checkpoint);
        byte[] valid = Files.readAllBytes(path);
        var model = Artifacts.load(path);
        byte[] section = model.runSection().orElseThrow().bytes();
        // Plateau tag, policy, history and reduction count.
        int plateauBytes = 1 + 4 + 4 + 1 + 8 + 8 + 8 + 8 + 8 + 1 + 8 + 8 + 8 + 8;
        int plateau = section.length - lossHistoryBytes(checkpoint) - 4 - 4 - plateauBytes;
        int direction = plateau + 9;
        int factor = direction + 1;
        int patience = factor + 8;
        int delta = patience + 8;
        int floor = delta + 8;
        int last = floor + 8;
        int best = last + 8;
        for (int field = 0; field < 16; field++) {
            byte[] corrupt = section.clone();
            var bytes = ByteBuffer.wrap(corrupt);
            switch (field) {
                case 0 -> corrupt[plateau] = 2;
                case 1 -> bytes.putInt(plateau + 1, Integer.MAX_VALUE);
                case 2 -> corrupt[direction] = 2;
                case 3 -> bytes.putLong(factor, Double.doubleToRawLongBits(1));
                case 4 -> bytes.putLong(patience, 0);
                case 5 -> bytes.putLong(delta, Double.doubleToRawLongBits(-1));
                case 6 -> bytes.putLong(floor, Double.doubleToRawLongBits(Double.POSITIVE_INFINITY));
                case 7 -> bytes.putLong(last, -2);
                case 8 -> corrupt[best] = 2;
                case 9 -> bytes.putLong(best + 1, Double.doubleToRawLongBits(Double.NaN));
                case 10 -> bytes.putLong(best + 9, 2);
                case 11 -> bytes.putLong(best + 17, -1);
                case 12 -> bytes.putLong(best + 25, -1);
                case 13 -> bytes.putLong(best + 25, 3);
                case 14 -> bytes.putLong(last, 0); // controller lags source epoch
                case 15 -> bytes.putLong(floor, Double.doubleToRawLongBits(0.02)); // floor exceeds initial LR
                default -> throw new AssertionError();
            }
            rejectSection(model, corrupt);
        }
        var defaults = ArtifactLimits.defaults();
        int stringBytes = runMetadataStringBytes(checkpoint);
        var limits = new RunCheckpointLimits(1 << 20, 4096, 1 << 20, new ArtifactLimits(defaults.maxFileBytes(),
                defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(), stringBytes - 1,
                defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()));
        assertThrows(IOException.class, () -> RunFiles.load(path, limits));
        assertThrows(IOException.class, () -> RunFiles.save(path, checkpoint, limits));
        assertArrayEquals(valid, Files.readAllBytes(path));
        assertOnlyDocument(path);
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
                Optional.of(new PlateauState(new MonitorState(1, OptionalDouble.of(-0.0), OptionalLong.of(0), 0), 1)),
                Optional.empty(), plain.metrics().lossHistory());
        return new RunCheckpoint(model, plain.options().reduceOnPlateau(ReduceLROnPlateau.minimize("loss")
                .factor(0.7).patience(2).minDelta(-0.0).minRate(0.001)), plain.source(), plain.progress(), metrics,
                plain.validationSource(), Map.of(), RunPublication.empty());
    }

    private static ModelArtifact scheduledModel() {
        return model(true, Optional.of(LearningRateSchedule.warmupCosine(2, 10).minRatio(0.1)));
    }

    @Test void exactlyPersistsPartialValidationBothSourcesAndLatestEpochWithoutSidecars() throws Exception {
        Path path = directory.resolve("validation.run");
        var checkpoint = validationCheckpoint();
        RunFiles.save(path, checkpoint);
        var loaded = RunFiles.load(path);
        assertEquals(checkpoint.metrics(), loaded.metrics());
        assertEquals(checkpoint.source(), loaded.source());
        assertEquals(checkpoint.validationSource(), loaded.validationSource());
        assertEquals(checkpoint.model().program(), loaded.model().program());
        assertEquals(0x7ff8000000001234L, Double.doubleToRawLongBits(
                loaded.metrics().validation().orElseThrow().metrics().totals().getFirst().total()));
        assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(
                loaded.metrics().lastEpoch().orElseThrow().training().totals().getFirst().total()));
        assertEquals(9_007_199_254_740_993L, loaded.metrics().training().totals().getFirst().count());
        assertOnlyDocument(path);
    }

    @Test void persistsMonitorPolicyRawBitsHistoryAndOptionalPortableTarget() throws Exception {
        for (boolean withTarget : new boolean[]{false, true}) {
            var policy = ValidationMonitor.maximize("loss").minDelta(-0.0).patience(7);
            if (withTarget) policy = policy.saveBest(directory.resolve("best.run"));
            var checkpoint = monitoredCheckpoint(policy);
            Path path = directory.resolve("monitor.run");
            RunFiles.save(path, checkpoint);
            var loaded = RunFiles.load(path);
            assertTrue(Artifacts.hasHeader(path));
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
                Optional.empty(), Optional.of(MonitorState.initial()), Optional.empty(), Optional.empty(),
                Optional.empty(), List.of());
        var initial = new RunCheckpoint(plain.model(), plain.options().monitor(policy),
                new BatchSourceState("train", "identity", 0, 3, new byte[0]),
                new RunProgress(3, 24, 999, OptionalDouble.of(1.25), 4.25, 3), emptyHistory,
                Optional.of(new BatchSourceState("validation", "identity", 0, 1, new byte[0])), Map.of(), RunPublication.empty());
        var validation = plain.metrics().validation().orElseThrow();
        var totals = new MetricProgress(4, List.of(new MetricTotal("loss", 8, 4)));
        var complete = new ValidationProgress(4, 4, 16, 16, validation.activeNanos(), totals);
        var history = new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(1), 1);
        var epoch = new EpochMetrics(2, plain.metrics().training(), Optional.of(totals), OptionalDouble.empty());
        var metrics = new RunMetrics(RunStage.VALIDATION, plain.metrics().training(), Optional.of(complete),
                Optional.of(epoch),
                Optional.of(history), Optional.empty(), Optional.empty(), Optional.empty(),
                List.of(LossPoint.from(epoch)));
        var stopped = new RunCheckpoint(plain.model(), plain.options().monitor(policy), plain.source(), plain.progress(),
                metrics, Optional.of(new BatchSourceState("validation", "identity", 2, 4, new byte[0])), Map.of(), RunPublication.empty());
        for (var checkpoint : List.of(initial, stopped)) {
            Path path = directory.resolve("history.run");
            RunFiles.save(path, checkpoint);
            var loaded = RunFiles.load(path);
            assertEquals(checkpoint.options(), loaded.options());
            assertEquals(checkpoint.metrics(), loaded.metrics());
        }
    }

    @Test void rejectsMalformedMonitorMetadataAndPreservesAtomicTargetOnMonitorLimitFailure() throws Exception {
        var policy = ValidationMonitor.minimize("loss").minDelta(0.25).patience(7).saveBest(directory.resolve("best.run"));
        var checkpoint = monitoredCheckpoint(policy);
        Path path = directory.resolve("monitor.run");
        RunFiles.save(path, checkpoint);
        byte[] valid = Files.readAllBytes(path);
        var model = Artifacts.load(path);
        byte[] section = model.runSection().orElseThrow().bytes();
        int pathBytes = policy.bestCheckpoint().orElseThrow().toString().getBytes(java.nio.charset.StandardCharsets.UTF_8).length;
        int monitor = section.length - lossHistoryBytes(checkpoint) - 4 - 4 - 1 - (1 + 4 + 4 + 1 + 8 + 1 + 8 + 1 + 4 + pathBytes + 8 + 1 + 8 + 8 + 8);
        int direction = monitor + 9;
        int patience = direction + 9;
        int pathTag = patience + 9;
        int pathLength = pathTag + 1;
        int last = pathLength + 4 + pathBytes;
        int bestTag = last + 8;
        for (int field = 0; field < 16; field++) {
            byte[] corrupt = section.clone();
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
            rejectSection(model, corrupt);
        }
        int bound = pathBytes - 1;
        var limits = new RunCheckpointLimits(1 << 20, bound, 1 << 20, ArtifactLimits.defaults());
        assertThrows(IOException.class, () -> RunFiles.load(path, limits));
        assertThrows(IOException.class, () -> RunFiles.save(path, checkpoint, limits));
        assertArrayEquals(valid, Files.readAllBytes(path));
        assertOnlyDocument(path);
    }

    @Test void rejectsMonitorPlanAndCoordinateMismatchesBeforeSourceUse() {
        var plain = validationCheckpoint();
        var policy = ValidationMonitor.minimize("loss");
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(), plain.options().monitor(policy),
                plain.source(), plain.progress(), plain.metrics(), plain.validationSource(), Map.of(), RunPublication.empty()));
        var monitored = monitoredCheckpoint(policy);
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), plain.options(),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options().monitor(ValidationMonitor.minimize("missing")),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource(), Map.of(), RunPublication.empty()));
        var invalidState = new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(2), 0);
        var invalidMetrics = new RunMetrics(monitored.metrics().stage(), monitored.metrics().training(),
                monitored.metrics().validation(), monitored.metrics().lastEpoch(), Optional.of(invalidState),
                Optional.empty(), Optional.empty(), Optional.empty(), monitored.metrics().lossHistory());
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options(),
                monitored.source(), monitored.progress(), invalidMetrics, monitored.validationSource(), Map.of(), RunPublication.empty()));
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(monitored.model(), monitored.options().monitor(policy.patience(1)),
                monitored.source(), monitored.progress(), monitored.metrics(), monitored.validationSource(), Map.of(), RunPublication.empty()));
    }

    @Test void savingAnOpenedBestAliasPersistsTheVersionOnlyWhenLeavingTheMonitoredEntry() throws Exception {
        Path best = directory.resolve("best.synmodel");
        var checkpoint = monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best));
        RunFiles.save(best, checkpoint);
        var opened = RunFiles.load(best);
        var initial = Artifacts.versionToken(best);
        assertFalse(opened.publication().publishedBest());

        Path copy = directory.resolve("sibling.synmodel");
        RunFiles.save(copy, opened);
        assertEquals(initial, RunFiles.load(copy).publication().bestDestinationVersion().orElseThrow());

        var edited = opened.withConfiguration(Map.of("label", "edited original"));
        RunFiles.save(best, edited);
        assertNotEquals(initial, Artifacts.versionToken(best));
        assertTrue(RunFiles.load(best).publication().bestDestinationVersion().isEmpty());

        var alternate = directory.resolve("different-best.synmodel");
        var retargeted = directory.resolve("retargeted.synmodel");
        RunFiles.save(retargeted, opened.withOptions(opened.options().monitor(ValidationMonitor.minimize("loss").saveBest(alternate))));
        var moved = RunFiles.load(retargeted);
        assertEquals(alternate, moved.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElseThrow());
        assertTrue(moved.publication().bestDestinationVersion().isEmpty(), "an old destination token cannot guard the new target");
        var disabled = directory.resolve("no-best.synmodel");
        RunFiles.save(disabled, opened.withOptions(opened.options().monitor(ValidationMonitor.minimize("loss"))));
        assertTrue(RunFiles.load(disabled).publication().bestDestinationVersion().isEmpty());
    }

    @Test void replacingTheTargetOfAnOpenedSymbolicLinkRefreshesTheOpening() throws Exception {
        Path target = directory.resolve("run.synmodel");
        RunFiles.save(target, validationCheckpoint());
        Path link = Files.createSymbolicLink(directory.resolve("link.synmodel"), target.getFileName());
        var opened = RunFiles.load(link).withConfiguration(Map.of("label", "edited"));
        var saved = RunFiles.save(target, opened);
        assertEquals(Artifacts.versionToken(link), saved.publication().opening().orElseThrow().version());
        RunFiles.save(link, saved.withConfiguration(Map.of("label", "again")));
        assertEquals("again", RunFiles.load(link).configuration().get("label"));
        assertEquals("edited", RunFiles.load(target).configuration().get("label"));
    }

    @Test void replacingAHardLinkKeepsTheOriginalBestVersionInMemoryAndOnDisk() throws Exception {
        Path best = directory.resolve("best.synmodel");
        RunFiles.save(best, monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best)));
        Path alias = Files.createLink(directory.resolve("alias.synmodel"), best);
        var opened = RunFiles.load(alias).withConfiguration(Map.of("label", "edited"));
        var saved = RunFiles.save(alias, opened);
        var reloaded = RunFiles.load(alias);
        assertNotEquals(Artifacts.versionToken(best), Artifacts.versionToken(alias));
        assertEquals(Artifacts.versionToken(best), saved.publication().bestDestinationVersion().orElseThrow());
        assertEquals(reloaded.publication().bestDestinationVersion(), saved.publication().bestDestinationVersion());
        assertEquals(reloaded.publication().opening().orElseThrow().version(), saved.publication().opening().orElseThrow().version());
    }

    @Test void retargetingBestToTheOpenedDocumentGuardsSubsequentCopies() throws Exception {
        Path file = directory.resolve("run.synmodel");
        var policy = ValidationMonitor.minimize("loss");
        RunFiles.save(file, monitoredCheckpoint(policy.saveBest(directory.resolve("other.synmodel"))));
        var opened = RunFiles.load(file);
        var saved = RunFiles.save(file, opened.withOptions(opened.options().monitor(policy.saveBest(file))));
        assertEquals(RunFiles.load(file).publication().opening(), saved.publication().opening());
        Path copy = directory.resolve("copy.synmodel");
        RunFiles.save(copy, saved);
        assertEquals(Artifacts.versionToken(file), RunFiles.load(copy).publication().bestDestinationVersion().orElseThrow());
    }

    @Test void savingOverBestUsesItsGuardOnlyForTheCurrentReplacement() throws Exception {
        Path best = directory.resolve("best.synmodel");
        RunFiles.save(best, monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best)));
        var original = RunFiles.load(best).withBestPublicationVersion(Optional.of(Artifacts.versionToken(best)));
        var saved = RunFiles.save(best, original.withConfiguration(Map.of("label", "edited")));
        assertTrue(saved.publication().bestDestinationVersion().isEmpty());
        assertTrue(RunFiles.load(best).publication().bestDestinationVersion().isEmpty());
        assertEquals(RunFiles.load(best).publication().opening(), saved.publication().opening());
        assertThrows(IOException.class, () -> RunFiles.save(best, original));
        assertEquals("edited", RunFiles.load(best).configuration().get("label"));
    }

    @Test void aDanglingBestSymlinkDoesNotPreventSavingACopy() throws Exception {
        Path old = Files.createDirectory(directory.resolve("old"));
        Path original = old.resolve("run.synmodel");
        Path best = directory.resolve("best.synmodel");
        RunFiles.save(original, monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best)));
        Files.createSymbolicLink(best, original);
        var opened = RunFiles.load(best);
        Files.move(old, directory.resolve("moved"));
        Path copy = Files.createDirectory(directory.resolve("backup")).resolve("run.synmodel");
        RunFiles.save(copy, opened);
        assertEquals(opened.publication().opening().orElseThrow().version(), RunFiles.load(copy).publication().bestDestinationVersion().orElseThrow());
    }

    @Test void aDetachedCopyOfAnOrdinaryBestCannotOverwriteANewerVersion() throws Exception {
        Path best = directory.resolve("best.synmodel");
        RunFiles.save(best, monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best)));
        var guard = Optional.of(Artifacts.versionToken(best));
        var guarded = RunFiles.load(best).withBestPublicationVersion(guard);
        var saved = RunFiles.save(best, guarded.withConfiguration(Map.of("label", "edited")));
        var token = Optional.of(Artifacts.versionToken(best));
        assertNotEquals(guard, token);
        var encoded = RunFiles.decode(RunFiles.encode(RunFiles.load(best))).orElseThrow();
        var copy = Files.copy(best, directory.resolve("copy.synmodel"));
        var alias = Files.createLink(directory.resolve("alias.synmodel"), best);
        RunFiles.save(best, saved.withConfiguration(Map.of("label", "winner")));
        for (var detached : List.of(encoded, RunFiles.load(copy), RunFiles.load(alias),
                RunFiles.decode(Artifacts.load(copy)).orElseThrow())) {
            assertFalse(detached.publication().publishedBest());
            assertEquals(token, detached.publication().bestDestinationVersion());
            assertThrows(IOException.class, () -> RunFiles.save(best, detached));
            assertEquals("winner", RunFiles.load(best).configuration().get("label"));
        }
    }

    @Test void aCycleAtBestDoesNotPreventRescuingAnUnrelatedCheckpoint() throws Exception {
        Path best = directory.resolve("best.synmodel");
        Path link = Files.createSymbolicLink(directory.resolve("link.synmodel"), best);
        Files.createSymbolicLink(best, link);
        Path latest = directory.resolve("latest.synmodel");
        var checkpoint = monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best));
        RunFiles.save(latest, checkpoint);
        assertEquals(checkpoint.options(), RunFiles.load(latest).options());
        assertEquals(best, Files.readSymbolicLink(link));
        assertEquals(link, Files.readSymbolicLink(best));

        Path rootLink = Files.createSymbolicLink(directory.resolve("root.synmodel"), directory.getRoot());
        var redirected = checkpoint.withOptions(checkpoint.options().monitor(ValidationMonitor.minimize("loss").saveBest(rootLink)));
        RunFiles.save(latest, redirected);
        assertEquals(redirected.options(), RunFiles.load(latest).options());
    }

    @Test void metadataAndOpeningEditsPreserveTheRunAndGuardCopiesOfBest() throws Exception {
        Path best = directory.resolve("best.synmodel");
        RunFiles.save(best, monitoredCheckpoint(ValidationMonitor.minimize("loss").saveBest(best)));
        var opened = RunFiles.load(best);
        var token = "b".repeat(64);
        var versioned = opened.withOpeningVersion(token);
        assertEquals(new RunPublication.OpenedDocument(best, token, Optional.of(best)), versioned.publication().opening().orElseThrow());
        assertSame(versioned, versioned.withOpeningVersion(token));
        assertEquals(opened, versioned.withOpeningVersion(opened.publication().opening().orElseThrow().version()));

        var guarded = versioned.withBestPublicationVersion(Optional.of("a".repeat(64)));
        var metadata = ModelMetadata.EMPTY.withApplicationProperties(Map.of("layout", "vertical"));
        var described = guarded.withModelMetadata(metadata);
        assertEquals(metadata, described.model().program().metadata().orElseThrow());
        assertSame(guarded.model().state(), described.model().state());
        assertSame(guarded.publication(), described.publication());
        assertEquals(guarded.source(), described.source());
        assertEquals(guarded.validationSource(), described.validationSource());
        assertEquals(guarded.metrics(), described.metrics());

        var copy = directory.resolve("copy.synmodel");
        assertSame(described, RunFiles.save(copy, described));
        var reopened = RunFiles.load(copy);
        assertEquals(described.publication().bestDestinationVersion(), reopened.publication().bestDestinationVersion());
        assertEquals(metadata, reopened.model().program().metadata().orElseThrow());
        assertEquals(guarded.model().program().phaseOrigins(), reopened.model().program().phaseOrigins());
    }

    private static RunCheckpoint monitoredCheckpoint(ValidationMonitor policy) {
        var plain = validationCheckpoint();
        var state = new MonitorState(1, OptionalDouble.of(-0.0), OptionalLong.of(0), 1);
        var metrics = new RunMetrics(plain.metrics().stage(), plain.metrics().training(), plain.metrics().validation(),
                plain.metrics().lastEpoch(), Optional.of(state), Optional.empty(), Optional.empty(),
                Optional.empty(), plain.metrics().lossHistory());
        return new RunCheckpoint(plain.model(), plain.options().monitor(policy), plain.source(), plain.progress(),
                metrics, plain.validationSource(), Map.of(), RunPublication.empty());
    }

    @Test void rejectsMalformedStageOptionalMetricLengthsCountsAndAggregateBudgets() throws Exception {
        Path path = directory.resolve("adversarial.run");
        RunFiles.save(path, validationCheckpoint());
        byte[] valid = Files.readAllBytes(path);
        var model = Artifacts.load(path);
        byte[] section = model.runSection().orElseThrow().bytes();
        int metrics = metricsOffset(section);
        // stage, train observed batches, train metric count, first metric string length.
        for (int offset : new int[]{metrics, metrics + 1, metrics + 9, metrics + 13}) {
            byte[] corrupt = section.clone();
            if (offset == metrics) corrupt[offset] = 2;
            else if (offset == metrics + 1) ByteBuffer.wrap(corrupt).putLong(offset, -1);
            else ByteBuffer.wrap(corrupt).putInt(offset, Integer.MAX_VALUE);
            rejectSection(model, corrupt);
        }
        int total = metrics + 17 + "loss".length();
        for (boolean negativeCount : new boolean[]{false, true}) {
            byte[] corrupt = section.clone();
            ByteBuffer.wrap(corrupt).putLong(total, Double.doubleToRawLongBits(Double.NaN));
            ByteBuffer.wrap(corrupt).putLong(total + 8, negativeCount ? -1 : 0);
            rejectSection(model, corrupt);
        }
        byte[] optional = section.clone();
        optional[total + 16] = 2;
        rejectSection(model, optional);
        var defaults = ArtifactLimits.defaults();
        var bounded = new RunCheckpointLimits(1 << 20, 4096, 1 << 20,
                new ArtifactLimits(defaults.maxFileBytes(), defaults.maxObjects(), 3,
                        defaults.maxStringBytes(), defaults.maxTotalStringBytes(), defaults.maxDepth(),
                        defaults.maxRank(), defaults.stateLimits()));
        assertThrows(IOException.class, () -> RunFiles.load(path, bounded));
        assertThrows(IOException.class, () -> RunFiles.save(path, validationCheckpoint(), bounded));
        assertArrayEquals(valid, Files.readAllBytes(path));
        assertOnlyDocument(path);
    }

    private static int metricsOffset(byte[] wire) {
        var input = ByteBuffer.wrap(wire);
        input.position(4 + 1 + 32 + 4 + 8); // binding envelope, section version, total epochs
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

    private void assertOnlyDocument(Path path) throws IOException {
        try (var files = Files.list(directory)) {
            assertEquals(List.of(path), files.filter(file -> !file.getFileName().toString().endsWith(".lock")).toList());
        }
    }

    private static void rejectSection(ModelArtifact model, byte[] section) {
        assertThrows(IOException.class, () -> RunFiles.decode(model.withRunSection(new RunSection(section))));
    }

    private static RunCheckpoint validationCheckpoint() {
        var training = new MetricProgress(3, List.of(new MetricTotal("loss", 15, 9_007_199_254_740_993L)));
        var validation = new ValidationProgress(1, 4, 16, 4, 991,
                new MetricProgress(1, List.of(new MetricTotal("loss",
                        Double.longBitsToDouble(0x7ff8000000001234L), 2))));
        var previous = new MetricProgress(3, List.of(new MetricTotal("loss", -0.0, 0)));
        var previousValidation = new MetricProgress(4, previous.totals());
        var epoch = new EpochMetrics(1, previous, Optional.of(previousValidation), OptionalDouble.of(Double.POSITIVE_INFINITY));
        var metrics = new RunMetrics(RunStage.VALIDATION, training, Optional.of(validation),
                Optional.of(epoch), Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                List.of(LossPoint.from(epoch)));
        return new RunCheckpoint(metricModel(), RunOptions.epochs(8),
                new BatchSourceState("training-v1", "train-sha", 2, 3, new byte[]{1, 2, 3}),
                new RunProgress(9, 72, 999, OptionalDouble.of(1.25), 4.25, 3), metrics,
                Optional.of(new BatchSourceState("validation-v1", "validation-sha", 2, 1, new byte[]{9, 8, 7})), Map.of(), RunPublication.empty());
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
            RunFiles.save(path, checkpoint);
        }
        RunCheckpoint loaded = RunFiles.load(path);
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
        assertEquals(checkpoint.model().program(), RunFiles.load(path).model().program());
        assertOnlyDocument(path);
    }

    @Test void supportsAbsentAndInfiniteMetricsAndEofCursor() throws Exception {
        Path path = directory.resolve("metrics.run");
        var source = new BatchSourceState("provider-v1", "content-sha", 7, 11, new byte[]{-1, 0, 1});
        var progress = new RunProgress(88, 0, 0, OptionalDouble.empty(), Double.NEGATIVE_INFINITY, 0);
        RunFiles.save(path, new RunCheckpoint(model(), RunOptions.epochs(8), source, progress));
        RunCheckpoint loaded = RunFiles.load(path);
        assertEquals(source, loaded.source());
        assertTrue(loaded.progress().lastLoss().isEmpty());
        assertEquals(Double.NEGATIVE_INFINITY, loaded.progress().epochLossSum());
    }

    @Test void rejectsOuterAndNestedCorruptionTruncationVersionsAndHostileLengths() throws Exception {
        Path path = directory.resolve("bad.run");
        RunFiles.save(path, checkpoint());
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
            assertThrows(IOException.class, () -> RunFiles.load(path));
        }
        Files.write(path, valid);
        assertThrows(IOException.class, () -> RunFiles.load(path,
                new RunCheckpointLimits(valid.length - 1, 4096, 1 << 20, ArtifactLimits.defaults())));
        assertThrows(IOException.class, () -> RunFiles.load(path,
                new RunCheckpointLimits(1 << 20, 1, 1 << 20, ArtifactLimits.defaults())));
        assertThrows(IOException.class, () -> RunFiles.load(path,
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
            assertThrows(IOException.class, () -> RunFiles.save(path, checkpoint(), limits));
            assertArrayEquals(original, Files.readAllBytes(path));
            assertOnlyDocument(path);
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
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), List.of()));
        var checkpoint = checkpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                checkpoint.source(), checkpoint.progress(), new RunMetrics(RunStage.TRAINING, metric,
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                        Optional.empty(), List.of()), Optional.empty(), Map.of(), RunPublication.empty()));
        var validation = validationCheckpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(validation.model(), validation.options(),
                validation.source(), validation.progress(), validation.metrics(), Optional.empty(), Map.of(), RunPublication.empty()));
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
            RunFiles.save(path, checkpoint);
            var restored = RunFiles.load(path);
            assertEquals(checkpoint.options(), restored.options());
            assertEquals(checkpoint.metrics(), restored.metrics());
            assertEquals(model.program(), restored.model().program());
            for (var entry : model.state().schema().entries()) {
                assertEquals(-1, model.state().data(entry.name()).mismatch(restored.model().state().data(entry.name())));
            }
            var missing = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                    Optional.empty(), checkpoint.metrics().learningRate(), Optional.empty(), Optional.empty(),
                    List.of());
            assertThrows(IllegalArgumentException.class,
                    () -> new RunCheckpoint(model, checkpoint.options(), source, progress, missing, Optional.empty(), Map.of(), RunPublication.empty()));
            var wrong = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                    Optional.empty(), checkpoint.metrics().learningRate(), Optional.empty(),
                    Optional.of(new io.github.pho001.synaptik.training.AccumulationState(accumulation.optimizerUpdates(), 0)),
                    List.of());
            assertThrows(IllegalArgumentException.class,
                    () -> new RunCheckpoint(model, checkpoint.options(), source, progress, wrong, Optional.empty(), Map.of(), RunPublication.empty()));
            var encoded = Artifacts.load(path);
            byte[] valid = encoded.runSection().orElseThrow().bytes();
            int offset = valid.length - lossHistoryBytes(checkpoint) - 4 - Integer.BYTES;
            assertEquals(4, ByteBuffer.wrap(valid).getInt(offset));
            ByteBuffer.wrap(valid).putInt(offset, 0);
            rejectSection(encoded, valid);
        }
    }

    @Test void sectionPayloadOmitsOptimizerLanesAndDerivesThemFromTheBoundModel() throws IOException {
        var model = accumulationModel(true);
        var source = new BatchSourceState("train", "data", 0, 0, new byte[0]);
        var progress = new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0);
        var options = RunOptions.epochs(1).accumulationSteps(4);
        var pending = new RunCheckpoint(model, options, source, progress);
        var fresh = new RunCheckpoint(model.resetTrainingState(), options, source, progress);
        assertNotEquals(pending.metrics().learningRate(), fresh.metrics().learningRate());
        assertNotEquals(pending.metrics().accumulation(), fresh.metrics().accumulation());
        var first = new ByteArrayOutputStream();
        var second = new ByteArrayOutputStream();
        var limits = RunCheckpointLimits.defaults();
        RunSectionCodec.writeTo(first, pending, limits);
        RunSectionCodec.writeTo(second, fresh, limits);
        assertArrayEquals(first.toByteArray(), second.toByteArray());
        for (var checkpoint : List.of(pending, fresh)) {
            var restored = RunSectionCodec.readFrom(new ByteArrayInputStream(first.toByteArray()), first.size(), checkpoint.model(), limits);
            assertEquals(checkpoint.metrics(), restored.metrics());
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
                Optional.empty(), Optional.of(new io.github.pho001.synaptik.training.AccumulationState(1, 2)),
                List.of()));
        var plain = checkpoint();
        assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(plain.model(),
                plain.options().accumulationSteps(2), plain.source(), plain.progress()));
    }

    private static ModelArtifact accumulationModel(boolean scheduled) {
        var p = io.github.pho001.synaptik.tensor.Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        var optimizer = new io.github.pho001.synaptik.training.optimizer.Sgd(.1);
        var request = new io.github.pho001.synaptik.training.TrainingRequest(p.mul(p), List.of(), schema,
                Map.of("p", p), List.of("p")).withGradientAccumulation().withParameterGroups(List.of(
                new io.github.pho001.synaptik.training.optimizer.ParameterGroup(List.of("p"), new AdamW(.025, .9, .99, 1e-8, .01))));
        if (scheduled) request = request.withLearningRate(LearningRateSchedule.warmupCosine(2, 10));
        var step = TrainingStep.capture(request, optimizer);
        var inference = io.github.pho001.synaptik.graph.capture.StateCapture.capture(
                io.github.pho001.synaptik.graph.capture.CaptureRequest.forward(List.of(p.sin())).withInputs(List.of(p)),
                schema, Map.of("p", p), Map.of());
        var initial = step.initialState(StateSnapshot.of(schema, Map.of("p", lane(Double.doubleToRawLongBits(2)))));
        var raw = new java.util.HashMap<String, byte[]>();
        for (var entry : initial.schema().entries()) raw.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        raw.put(LearningRateState.stepState(optimizer), lane(9_007_199_254_740_993L));
        raw.put(io.github.pho001.synaptik.training.AccumulationState.PENDING_STATE, lane(2));
        raw.put(io.github.pho001.synaptik.training.AccumulationState.gradientState("p"), lane(Double.doubleToRawLongBits(7)));
        return new ModelArtifact(new ModelProgram(inference, Optional.of(step), Map.of()), StateSnapshot.of(initial.schema(), raw));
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
        var step = TrainingStep.capture(request, optimizer);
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
        var program = new ModelProgram(inference, Optional.of(step), Map.of(), evaluation);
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
