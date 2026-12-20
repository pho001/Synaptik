package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.nio.file.*;
import java.time.Instant;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ExperimentTest {
    @TempDir Path directory;
    private static final ExperimentData.Source NONE = new ExperimentData.Source(null, null);

    @Test void storesAnUntrainedModelWithoutInventingDataOrTrainingProgress() throws Exception {
        var model = ExperimentFixture.model(); Path original = directory.resolve("untrained.synmodel"); Artifacts.save(original, model);
        var project = Experiment.create(directory.resolve("my-model"), ArtifactInspection.from(model, null, "model"), original, null, () -> false, ignored -> {});
        assertEquals(project.baseline(), project.active()); assertEquals(model.program(), Artifacts.load(project.baseline()).program());
        assertEquals(-1, model.state().data("weight").mismatch(Artifacts.load(project.baseline()).state().data("weight")));
        assertFalse(Files.exists(project.root().resolve("data"))); assertFalse(Files.exists(project.root().resolve("snapshots")));
        assertEquals(project.baseline(), ArtifactInspection.open(project.root()).options().model());
        assertEquals(project.baseline(), ArtifactInspection.open(project.root().resolve(Experiment.FILE)).options().model());
        assertEquals(model.program(), ArtifactInspection.load(project.root().resolve(Experiment.FILE), null).model().program());
    }
    @Test void importedCheckpointSurvivesOriginalDeletionDirectoryMoveAndResumeWithoutResplitting() throws Exception {
        Path original = ExperimentFixture.checkpoint(directory); byte[] before = Files.readAllBytes(original);
        var opened = ArtifactInspection.open(original); var options = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", original.toString()));
        var plan = ExperimentData.plan(TrainingConfiguration.source(options, false), NONE, directory.resolve("experiment/data/v001"));
        var project = Experiment.create(directory.resolve("experiment"), opened.document(), original, plan, () -> false, ignored -> {});
        Path imported = project.active();
        var saved = RunFiles.load(imported);
        assertTrue(saved.configuration().get("training.data").startsWith("@/"));
        assertTrue(Files.isSameFile(project.root().resolve("data/v001/training.synbatches"),
                RunFiles.resolvePath(saved.configuration(), "training.data", imported)));
        Path copy = Files.createDirectory(directory.resolve("outside")).resolve("copy.synmodel");
        RunFiles.save(copy, saved);
        var copied = TrainingConfiguration.load(copy);
        assertEquals(project.root().toRealPath(), RunFiles.resolvePath(copied.configuration(), Experiment.ROOT_KEY, copy));
        assertTrue(Files.isSameFile(project.root().resolve("data/v001/training.synbatches"),
                RunFiles.resolvePath(copied.configuration(), "training.data", copy)));
        var invalid = new java.util.HashMap<>(copied.configuration());
        invalid.put("training.data", "@/outside.synbatches");
        RunFiles.save(copy, copied.withConfiguration(invalid));
        assertThrows(java.io.IOException.class, () -> TrainingConfiguration.load(copy));
        assertArrayEquals(before, Files.readAllBytes(original));
        Files.delete(original); Files.delete(directory.resolve("source.synmodel")); Files.delete(directory.resolve("source.synbatches"));
        Path moved = directory.resolve("moved-experiment"); Files.move(project.root(), moved); project = new Experiment(moved);
        imported = project.active();
        try (var prepared = RunPreparation.open(CliOptions.parse("resume", "--run", imported.toString(), "--epochs", "4"))) {
            assertTrue(Files.isSameFile(moved.resolve("data/v001/training.synbatches"), prepared.options().data()));
            assertEquals(4, prepared.options().epochs());
            assertEquals(0, prepared.saved().progress().completedBatches());
            prepared.source().validateRestore(prepared.saved().source());
        }
        assertFalse(Files.exists(moved.resolve("data/v002")));
    }
    @Test void nativeDataCopiesAreExactAndCancellationPublishesNothing() throws Exception {
        Path train = ExperimentFixture.batches(directory.resolve("train"), 3), valid = ExperimentFixture.batches(directory.resolve("valid"), 7);
        var plan = ExperimentData.plan(new ExperimentData.Source(train, null), new ExperimentData.Source(valid, null), directory.resolve("data/v001"));
        var version = ExperimentData.create(plan, () -> false, ignored -> {});
        assertArrayEquals(Files.readAllBytes(train), Files.readAllBytes(version.training().data()));
        assertArrayEquals(Files.readAllBytes(valid), Files.readAllBytes(version.validation().data()));
        var cancelled = new AtomicBoolean(); Path target = directory.resolve("data/v002");
        var next = ExperimentData.plan(new ExperimentData.Source(train, null), NONE, target);
        assertThrows(CancellationException.class, () -> ExperimentData.create(next, cancelled::get, progress -> cancelled.set(true)));
        assertFalse(Files.exists(target));
        try (var paths = Files.list(target.getParent())) { assertTrue(paths.noneMatch(p -> p.getFileName().toString().startsWith(".preparing"))); }
        assertTrue(Files.isRegularFile(train));
    }
    @Test void pipelineCopyRetainsVocabularySettingsOrderAndSamplerAfterMovingTheProject() throws Exception {
        Path sources = directory.resolve("text"); Files.createDirectories(sources);
        Files.writeString(sources.resolve("vocab.txt"), "<pad>\n<unk>\nhello\nworld\n");
        Files.writeString(sources.resolve("sample.txt"), "hello world");
        Files.writeString(sources.resolve("manifest.tsv"), "sample.txt\t1\nsample.txt\t0\n");
        Path pipeline = sources.resolve("pipeline.properties");
        Files.writeString(pipeline, "reader=text\nmanifest=manifest.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\nshuffle=true\nseed=42\ntext.vocabulary=vocab.txt\ntext.length=3\ntext.padding=RIGHT\ntext.truncate=REJECT\ntarget.dtype=INT64\ntarget.shape=1\n");
        var source = new ExperimentData.Source(null, pipeline);
        var plan = ExperimentData.plan(source, NONE, directory.resolve("data/v001"));
        var version = ExperimentData.create(plan, () -> false, ignored -> {});
        io.github.pho001.synaptik.execution.run.data.BatchSourceState cursor;
        try (var opened = source.config().open()) { assertNotNull(opened.peek()); opened.advance(); cursor = opened.snapshot(); }
        Experiment.removeTree(sources);
        Path moved = directory.resolve("moved"); Files.move(version.directory(), moved); version = ExperimentData.load(moved);
        assertEquals(plan.trainingIdentity(), version.training().identity());
        try (var copy = version.training().config().open()) { copy.validateRestore(cursor); copy.restore(cursor); assertNotNull(copy.peek()); }
        assertEquals("42", version.training().config().configuration().get("seed"));
        assertTrue(Files.isRegularFile(moved.resolve("training/vocabulary.txt")));
    }
    @Test void fineTuningUsesFreshCountersOwnDataVersionAndAnExplicitParentWithoutChangingActiveSnapshot() throws Exception {
        Path original = ExperimentFixture.checkpoint(directory); var opened = ArtifactInspection.open(original);
        var options = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", original.toString()));
        var copy = ExperimentData.plan(TrainingConfiguration.source(options, false), NONE, directory.resolve("experiment/data/v001"));
        var project = Experiment.create(directory.resolve("experiment"), opened.document(), original, copy, () -> false, ignored -> {});
        Path parent = project.active(); byte[] before = Files.readAllBytes(parent);
        Path phase = project.createFineTuning(parent, RunFiles.load(parent).model(), true);
        Path data = ExperimentFixture.batches(directory.resolve("fine-data"), 100);
        var next = CliOptions.parse("train", "--model", phase.resolve("model.synmodel").toString(), "--data", data.toString(), "--epochs", "1");
        var plan = project.dataPlan(next); assertEquals("v002", plan.destination().getFileName().toString());
        next = project.attach(next, plan, () -> false, ignored -> {});
        try (var prepared = RunPreparation.open(next)) {
            assertNull(prepared.saved()); assertEquals(1, prepared.options().epochs()); assertEquals(0, prepared.source().snapshot().epoch());
            assertEquals(0, prepared.source().snapshot().position());
            assertEquals("fine-tuning", prepared.configuration().get("experiment.kind"));
            assertEquals("data/v002", prepared.configuration().get("experiment.dataset"));
        }
        assertEquals(parent, project.active()); assertArrayEquals(before, Files.readAllBytes(parent));
        var changedResume = options.withSources(data, null, null, null);
        changedResume = CliOptions.parse("resume", "--run", parent.toString(), "--data", data.toString());
        final var invalid = changedResume;
        assertThrows(IllegalArgumentException.class, () -> project.dataPlan(invalid));
    }
    @Test void snapshotNamingSortsInUtcAndNeverReplacesAnExistingSnapshot() throws Exception {
        Path source = ExperimentFixture.checkpoint(directory); var checkpoint = RunFiles.load(source);
        Instant time = Instant.parse("2026-11-23T18:42:08.127Z");
        Path first = SnapshotFiles.suggest(directory, 30, time);
        assertEquals("2026-11-23_18-42-08.127Z_training-snapshot_epoch-0030.synmodel", first.getFileName().toString());
        SnapshotFiles.saveNew(first, checkpoint); byte[] bytes = Files.readAllBytes(first);
        assertThrows(java.io.IOException.class, () -> SnapshotFiles.saveNew(first, checkpoint));
        assertNotEquals(first, SnapshotFiles.suggest(directory, 30, time));
        assertArrayEquals(bytes, Files.readAllBytes(first));
    }
    @Test void validationConfigurationAndBestCheckpointRemainInsideAMovedExperiment() throws Exception {
        Path model = directory.resolve("model.synmodel"); Artifacts.save(model, ExperimentFixture.model());
        Path train = ExperimentFixture.batches(directory.resolve("train"), 3), valid = ExperimentFixture.batches(directory.resolve("valid"), 7);
        var options = CliOptions.parse("train", "--model", model.toString(), "--data", train.toString(), "--validation-data", valid.toString(),
                "--epochs", "2", "--monitor", "loss", "--best-checkpoint", directory.resolve("old-best.synmodel").toString());
        Path file = directory.resolve("saved.synmodel");
        try (var prepared = RunPreparation.open(options)) {
            var captured = prepared.model().program().training().orElseThrow();
            var metrics = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(captured.metrics()), java.util.Optional.of(new ValidationProgress(
                    0, prepared.validation().batchesPerEpoch(), prepared.validation().examplesPerEpoch(), 0, 0, MetricProgress.empty(java.util.List.of("loss")))),
                    java.util.Optional.empty(), java.util.Optional.of(MonitorState.initial()), java.util.Optional.of(LearningRateState.from(prepared.model().state(), captured.optimizer())),
                    java.util.Optional.empty(), java.util.Optional.of(io.github.pho001.synaptik.training.AccumulationState.from(prepared.model().state(), captured.optimizer())), java.util.List.of());
            RunFiles.save(file, new RunCheckpoint(prepared.model(), prepared.runOptions(), prepared.source().snapshot(),
                    new RunProgress(0, 0, 0, java.util.OptionalDouble.empty(), 0, 0), metrics, java.util.Optional.of(prepared.validation().snapshot()), prepared.configuration(),
                    new RunPublication(java.util.Optional.empty(), false, java.util.Optional.empty(),
                            java.util.Optional.empty(), false, java.util.Optional.of("a".repeat(64)))));
        }
        var opened = ArtifactInspection.open(file);
        var copy = ExperimentData.plan(new ExperimentData.Source(train, null), new ExperimentData.Source(valid, null), directory.resolve("project/data/v001"));
        var project = Experiment.create(directory.resolve("project"), opened.document(), file, copy, () -> false, ignored -> {});
        Path moved = directory.resolve("moved");
        Files.move(project.root(), moved);
        Path alias = Files.createSymbolicLink(directory.resolve("alias"), moved);
        project = new Experiment(alias);
        Files.delete(train); Files.delete(valid); Files.delete(model); Files.delete(file);
        try (var prepared = RunPreparation.open(CliOptions.parse("resume", "--run", project.active().toString(), "--epochs", "3"))) {
            assertTrue(Files.isSameFile(moved.resolve("data/v001/validation.synbatches"), prepared.options().validationData()));
            assertTrue(prepared.saved().publication().bestDestinationVersion().isEmpty());
            assertEquals(moved.toRealPath().resolve("snapshots/initial-training/best.synmodel"),
                    prepared.runOptions().monitor().orElseThrow().bestCheckpoint().orElseThrow());
            assertEquals("@/best.synmodel", prepared.configuration().get("policy.best-checkpoint"));
            prepared.validation().validateRestore(prepared.saved().validationSource().orElseThrow());
        }
    }
    @Test void incompatibleCheckpointDataCannotPublishAHalfWorkingExperiment() throws Exception {
        Path file = ExperimentFixture.checkpoint(directory); var opened = ArtifactInspection.open(file);
        byte[] before = Files.readAllBytes(file);
        Path different = ExperimentFixture.batches(directory.resolve("different"), 100);
        Path target = directory.resolve("invalid-project");
        var copy = ExperimentData.plan(new ExperimentData.Source(different, null), NONE, target.resolve("data/v001"));
        assertThrows(IllegalArgumentException.class, () -> Experiment.create(target, opened.document(), file, copy, () -> false, ignored -> {}));
        assertFalse(Files.exists(target)); assertArrayEquals(before, Files.readAllBytes(file));
    }
}
