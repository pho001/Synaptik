package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.execution.run.internal.BucketCursor;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.TreeMap;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class PipelineMigrationTest {
    @TempDir Path directory;

    @Test void migratesBothCursorsFromRealV23AndContinuesMidValidation() throws Exception {
        var source = archivedRun();
        var expected = RunFiles.load(fixture("pipeline-before-v2-expected.synmodel"));
        var original = RunFiles.load(source);
        var oldToken = Artifacts.versionToken(source);
        assertEquals(RunStage.VALIDATION, original.metrics().stage());
        assertEquals(1, original.validationSource().orElseThrow().position());
        var fixed = recipe(original, source, "training");
        var buckets = recipe(original, source, "validation");
        try (var train = fixed.open(); var validation = buckets.open()) {
            assertThrows(IllegalArgumentException.class, () -> train.validateRestore(original.source()));
            assertThrows(IllegalArgumentException.class,
                    () -> validation.validateRestore(original.validationSource().orElseThrow()));
        }

        var destination = Files.createDirectory(directory.resolve("new")).resolve("run.synmodel");
        RunMigration.migratePipeline(source, destination);
        var migrated = RunFiles.load(destination);
        assertEquals(oldToken, Artifacts.versionToken(source));
        assertEquals(Artifacts.programFingerprint(original.model().program()),
                Artifacts.programFingerprint(migrated.model().program()));
        assertState(original.model().state(), migrated.model().state());
        assertEquals(original.progress(), migrated.progress());
        assertEquals(original.metrics(), migrated.metrics());
        assertArrayEquals(original.source().payload(), migrated.source().payload());
        for (String role : List.of("training", "validation")) {
            assertEquals(RunFiles.resolvePath(original.configuration(), role + ".pipeline", source),
                    RunFiles.resolvePath(migrated.configuration(), role + ".pipeline", destination));
        }
        try (var runtime = XlaBackend.open(); var train = fixed.open(); var validation = buckets.open();
             var runner = TrainingRunner.resume(runtime, migrated, train, validation, new RunTrace())) {
            runner.run();
            var actual = runner.checkpoint();
            assertEquals(expected.progress().completedBatches(), actual.progress().completedBatches());
            assertEquals(expected.progress().completedExamples(), actual.progress().completedExamples());
            assertEquals(expected.progress().lastLoss(), actual.progress().lastLoss());
            assertEquals(expected.metrics().lastEpoch(), actual.metrics().lastEpoch());
            assertEquals(expected.metrics().accumulation(), actual.metrics().accumulation());
            assertState(expected.model().state(), actual.model().state());
        }
    }

    @Test void refusesMissingEvidenceOrDifferentValidationWithoutPublishing() throws Exception {
        var original = RunFiles.load(archivedRun());
        var noRecipe = new TreeMap<>(original.configuration());
        noRecipe.keySet().removeIf(key -> key.startsWith("training.property."));
        var missing = directory.resolve("missing-properties.synmodel");
        RunFiles.save(missing, original.withConfiguration(noRecipe));
        var target = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(missing, target));
        assertTrue(refusal.getMessage().contains("training continuation: missing saved pipeline properties"), refusal::getMessage);
        assertFalse(Files.exists(target));

        var changed = new TreeMap<>(original.configuration());
        changed.put("validation.property.text.buckets", "2,5");
        var different = directory.resolve("different-geometry.synmodel");
        RunFiles.save(different, original.withConfiguration(changed));
        refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(different, target));
        assertTrue(refusal.getMessage().contains("validation continuation"), refusal::getMessage);
        assertFalse(Files.exists(target));
    }

    @Test void refusesACursorWhoseChildrenDisagreeWithTheAcknowledgedSchedule() throws Exception {
        var original = RunFiles.load(archivedRun());
        var validation = original.validationSource().orElseThrow();
        var cursor = BucketCursor.decode(validation.payload(), 2);
        var children = new ArrayList<>(cursor.children());
        var child = children.getFirst();
        children.set(0, new BatchSourceState(child.kind(), child.identity(), child.epoch(), child.position() + 1,
                child.payload()));
        var invalid = new BatchSourceState(validation.kind(), validation.identity(), validation.epoch(),
                validation.position(), new BucketCursor(cursor.seed(), cursor.shuffle(), children).encode());
        var source = directory.resolve("invalid-child.synmodel");
        RunFiles.save(source, new RunCheckpoint(original.model(), original.options(), original.source(),
                original.progress(), original.metrics(), Optional.of(invalid), original.configuration(),
                original.directory()));
        var target = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, target));
        assertTrue(refusal.getMessage().contains("Bucket child cursor differs from acknowledged prefix"), refusal::getMessage);
        assertFalse(Files.exists(target));
    }

    @Test void leavesAnIndependentProgrammaticBucketCursorUntouched() throws Exception {
        var original = RunFiles.load(archivedRun());
        var values = new TreeMap<>(original.configuration());
        values.keySet().removeIf(key -> key.startsWith("validation."));
        var source = directory.resolve("mixed-providers.synmodel");
        try (var buckets = BatchSources.bucketed(List.of(programmaticRows(2), programmaticRows(4)), false, 0)) {
            buckets.peek();
            buckets.advance();
            var validation = buckets.snapshot();
            RunFiles.save(source, new RunCheckpoint(original.model(), original.options(), original.source(),
                    original.progress(), original.metrics(), Optional.of(validation), values, original.directory()));

            var destination = directory.resolve("no-validation-recipe-needed.synmodel");
            RunMigration.migratePipeline(source, destination);
            var migrated = RunFiles.load(destination);
            assertEquals(validation, migrated.validationSource().orElseThrow());
            assertNotEquals(original.source().identity(), migrated.source().identity());
        }
    }

    @Test void refusesValidationWhileTheProvedTrainingSourceIsNotExhausted() throws Exception {
        var original = RunFiles.load(archivedRun());
        var metrics = original.metrics();
        var premature = new RunMetrics(metrics.stage(), MetricProgress.empty(metrics.training().totals().stream()
                .map(MetricTotal::name).toList()), metrics.validation(), metrics.lastEpoch(), metrics.monitor(),
                metrics.learningRate(), metrics.plateau(), metrics.accumulation(), metrics.lossHistory());
        var cursor = original.source();
        var interior = new BatchSourceState(cursor.kind(), cursor.identity(), cursor.epoch(), 1, cursor.payload());
        var progress = new RunProgress(1, 1, 0, OptionalDouble.empty(), 0, 0);
        var source = directory.resolve("premature-validation.synmodel");
        RunFiles.save(source, new RunCheckpoint(original.model(), original.options(), interior, progress, premature,
                original.validationSource(), original.configuration(), original.directory()));
        var destination = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, destination));
        assertTrue(refusal.getMessage().contains("Training epoch has not completed"), refusal::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void refusesAProviderThatContradictsTheSavedPipeline() throws Exception {
        var original = RunFiles.load(archivedRun());
        var cursor = original.validationSource().orElseThrow();
        var foreign = new BatchSourceState("example.val.v1", cursor.identity(), cursor.epoch(), cursor.position(),
                cursor.payload());
        var source = directory.resolve("foreign-validation-provider.synmodel");
        RunFiles.save(source, new RunCheckpoint(original.model(), original.options(), original.source(), original.progress(),
                original.metrics(), Optional.of(foreign), original.configuration(), original.directory()));
        var destination = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, destination));
        assertTrue(refusal.getMessage().contains("validation continuation: cursor provider differs"), refusal::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void refusesUnprovableValidationGeometryBeforePublishing() throws Exception {
        var original = RunFiles.load(archivedRun());
        var metrics = original.metrics();
        var validation = metrics.validation().orElseThrow();
        var inconsistent = new ValidationProgress(validation.position(), validation.batchesPerEpoch(),
                validation.examplesPerEpoch() + 1, validation.completedExamples(), validation.activeNanos(), validation.metrics());
        var altered = new RunMetrics(metrics.stage(), metrics.training(), Optional.of(inconsistent), metrics.lastEpoch(),
                metrics.monitor(), metrics.learningRate(), metrics.plateau(), metrics.accumulation(), metrics.lossHistory());
        var source = directory.resolve("inconsistent-progress.synmodel");
        RunFiles.save(source, new RunCheckpoint(original.model(), original.options(), original.source(),
                original.progress(), altered, original.validationSource(), original.configuration(), original.directory()));
        var destination = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, destination));
        assertTrue(refusal.getMessage().contains("Validation progress differs from its source"), refusal::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void rebasesOnlyTheOuterPipelineLocationNotItsLiteralManifestPath() throws Exception {
        var original = RunFiles.load(archivedRun());
        var nested = Files.createDirectory(directory.resolve("recipe/@"));
        Files.copy(directory.resolve("recipe/manifest.tsv"), nested.resolve("manifest.tsv"));
        var values = new TreeMap<>(original.configuration());
        values.put("training.property.manifest", "@/manifest.tsv");
        var source = directory.resolve("pipeline-relative-manifest.synmodel");
        RunFiles.save(source, original.withConfiguration(values));
        var destination = Files.createDirectory(directory.resolve("new-directory")).resolve("run.synmodel");
        RunMigration.migratePipeline(source, destination);
        var migrated = RunFiles.load(destination);
        assertEquals("@/manifest.tsv", migrated.configuration().get("training.property.manifest"));
        try (var train = recipe(migrated, destination, "training").open()) {
            train.restore(migrated.source());
            assertNull(train.peek(), "The migrated training cursor remains at the end of the epoch");
        }
    }

    @Test void refusesSavedValidationRecipeWithoutAValidationCursor() throws Exception {
        var original = RunFiles.load(archivedRun());
        var previous = original.metrics();
        var trainingOnly = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(previous.training().totals().stream()
                .map(MetricTotal::name).toList()), Optional.empty(), Optional.empty(), Optional.empty(),
                previous.learningRate(), Optional.empty(), previous.accumulation(), List.of());
        var cursor = original.source();
        var initial = new BatchSourceState(cursor.kind(), cursor.identity(), 0, 0, cursor.payload());
        var progress = new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0);
        var checkpoint = new RunCheckpoint(original.model(), original.options(), initial,
                progress, trainingOnly, Optional.empty(), original.configuration(), original.directory());

        var source = directory.resolve("unexpected-validation-recipe.synmodel");
        RunFiles.save(source, checkpoint);
        var destination = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, destination));
        assertTrue(refusal.getMessage().contains("Saved validation recipe has no validation cursor"), refusal::getMessage);
        assertFalse(Files.exists(destination));

        var configuration = new TreeMap<>(original.configuration());
        configuration.keySet().removeIf(key -> key.startsWith("validation."));
        var training = directory.resolve("training-only.synmodel");
        RunFiles.save(training, checkpoint.withConfiguration(configuration));
        RunMigration.migratePipeline(training, destination);
        assertTrue(RunFiles.load(destination).validationSource().isEmpty());
    }

    @Test void refusesAnOutputThatWouldOccupyTheOriginalConfigurationPath() throws Exception {
        var original = RunFiles.load(archivedRun());
        var values = new TreeMap<>(original.configuration());
        values.put("output.save-model", "@/recipe/fixed.properties");
        var source = directory.resolve("prospective-output-alias.synmodel");
        RunFiles.save(source, original.withConfiguration(values));
        var destination = directory.resolve("not-created.synmodel");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, destination));
        assertTrue(refusal.getMessage().contains("output.save-model"), refusal::getMessage);
        assertTrue(refusal.getMessage().contains("pipeline configuration"), refusal::getMessage);
        assertFalse(Files.exists(destination));
        assertFalse(Files.exists(directory.resolve("recipe/fixed.properties")));
    }

    @Test void refusesToReplaceAnExistingPipelineSample() throws Exception {
        var source = archivedRun();
        var sample = directory.resolve("recipe/0.txt");
        var original = Files.readAllBytes(sample);
        assertThrows(IOException.class, () -> RunMigration.migratePipeline(source, sample));
        assertArrayEquals(original, Files.readAllBytes(sample));
        // With the same valid recipe, a new destination succeeds.
        RunMigration.migratePipeline(source, directory.resolve("converted.synmodel"));
    }

    private static BatchSource programmaticRows(int width) throws IOException {
        var row = List.of(HostValue.longs(Shape.of(width), new long[width]), HostValue.doubles(Shape.scalar(), 1));
        return BatchSources.from(Datasets.memory(List.of(row, row))).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
    }

    private Path archivedRun() throws IOException {
        // Both actual V23 files were written on XLA CPU by f033a6ace4, before identity v2.
        // The original was saved after the first validation batch; the reference resumes that exact file.
        var recipe = Files.createDirectory(directory.resolve("recipe"));
        Files.writeString(recipe.resolve("vocab.txt"), "a\nb\nc\n");
        var manifest = new StringBuilder();
        var texts = List.of("a", "b c", "a b c", "c b a b");
        for (int i = 0; i < texts.size(); i++) {
            Files.writeString(recipe.resolve(i + ".txt"), texts.get(i));
            manifest.append(i).append(".txt\t").append(i + 1).append('\n');
        }
        Files.writeString(recipe.resolve("manifest.tsv"), manifest);
        // No live properties files: the proof uses the properties saved in the run.
        return fixture("pipeline-before-v2.synmodel");
    }

    private Path fixture(String filename) throws IOException {
        var path = directory.resolve(filename);
        try (var input = getClass().getResourceAsStream("/legacy/" + filename)) {
            Files.copy(input, path);
        }
        return path;
    }

    private static PipelineConfig recipe(RunCheckpoint checkpoint, Path source, String role) throws IOException {
        var properties = new TreeMap<String, String>();
        String prefix = role + ".property.";
        checkpoint.configuration().forEach((key, value) -> {
            if (key.startsWith(prefix)) properties.put(key.substring(prefix.length()), value);
        });
        return PipelineConfig.restore(RunFiles.resolvePath(checkpoint.configuration(), role + ".pipeline", source), properties);
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }
}
