package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpointLimits;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMigration;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class PromotedRunExecutionTest {
    @TempDir Path directory;

    @Test void resumesThePendingWindowAfterPromotingAndReopeningInAnotherDirectory() throws Exception {
        Path data = directory.resolve("training.batches");
        BatchFiles.save(data, List.of(batch(1), batch(2), batch(3)));
        Path original = Files.createDirectory(directory.resolve("legacy")).resolve("run.synmodel");
        Path destination = Files.createDirectories(directory.resolve("authored/converted")).resolve("run.synmodel");
        // The V22 writer saved this run after the first real XLA batch in 37e82a5cc3.
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-v22.synmodel")) {
            Files.copy(fixture, original);
        }
        try (var runtime = XlaBackend.open()) {
            try (var header = new DataInputStream(Files.newInputStream(original))) {
                header.readLong();
                assertEquals(22, header.readInt());
            }
            var refused = assertThrows(IOException.class, () -> RunFiles.load(original));
            assertTrue(refused.getMessage().contains("V22"), refused::getMessage);
            var token = Artifacts.versionToken(original);
            var admitted = RunMigration.loadModel(original);
            var archive = admitted.archive();
            var legacy = admitted.checkpoint();
            assertTrue(archive.hierarchy().isPresent());
            assertTrue(legacy.model().program().source().isEmpty());
            var opening = legacy.opening().orElseThrow();
            assertEquals(original.toAbsolutePath(), opening.path());
            assertEquals(token, opening.version());
            assertEquals(1, legacy.source().position());
            assertEquals(1, legacy.progress().completedBatches());
            assertEquals(new AccumulationState(0, 1), legacy.metrics().accumulation().orElseThrow());

            var promoted = admitted.promoteDefinition();
            assertEquals(legacy.directory(), promoted.directory());
            assertEquals(legacy.opening(), promoted.opening());
            assertEquals(legacy.source(), promoted.source());
            assertTrue(promoted.model().program().source().isPresent());
            assertStateEquals(legacy.model().state(), promoted.model().state());

            var sourceAlias = assertThrows(IOException.class, () -> RunMigration.migrateModel(original, original));
            assertTrue(sourceAlias.getMessage().contains("aliases legacy run input"), sourceAlias::getMessage);
            var dataAlias = assertThrows(IOException.class, () -> RunMigration.migrateModel(original, data));
            assertTrue(dataAlias.getMessage().contains("aliases training.data"), dataAlias::getMessage);
            RunMigration.migrateModel(original, destination);
            assertEquals(token, Artifacts.versionToken(original));
            try (var header = new DataInputStream(Files.newInputStream(destination))) {
                header.readLong();
                assertEquals(23, header.readInt());
            }
            var reopened = RunFiles.load(destination);
            assertEquals(destination.getParent().toRealPath(), reopened.directory().orElseThrow());
            assertTrue(reopened.model().program().source().orElseThrow().structure().children().getFirst().useId().isPresent());
            assertEquals(legacy.source(), reopened.source());
            assertEquals(legacy.progress(), reopened.progress());
            assertEquals(legacy.metrics(), reopened.metrics());
            assertEquals(legacy.options(), reopened.options());
            assertEquals(legacy.model().program().training(), reopened.model().program().training());
            assertEquals(legacy.model().program().evaluation(), reopened.model().program().evaluation());
            assertStateEquals(legacy.model().state(), reopened.model().state());

            var staleSection = archive.model().runSection().orElseThrow();
            assertThrows(IOException.class, () -> RunFiles.decode(reopened.model().withRunSection(staleSection)));

            var expected = resumeOneBatch(runtime, data, legacy);
            var rebasedData = RunFiles.resolvePath(reopened.configuration(), "training.data", destination);
            assertEquals(data.toRealPath(), rebasedData.toRealPath());
            var actual = resumeOneBatch(runtime, rebasedData, reopened);
            assertEquals(2, actual.source().position());
            assertEquals(2, actual.progress().completedBatches());
            assertEquals(2, actual.progress().completedExamples());
            assertEquals(16.0, actual.progress().lastLoss().orElseThrow());
            assertEquals(2, actual.progress().epochLossCount());
            assertEquals(legacy.progress().epochLossSum() + 16.0, actual.progress().epochLossSum());
            assertEquals(new AccumulationState(1, 0), actual.metrics().accumulation().orElseThrow());
            assertEquals(1, actual.metrics().learningRate().orElseThrow().updates());
            assertEquals(expected.source(), actual.source());
            assertEquals(expected.metrics(), actual.metrics());
            assertEquals(expected.model().program().training().orElseThrow().optimizer(),
                    actual.model().program().training().orElseThrow().optimizer());
            assertStateEquals(expected.model().state(), actual.model().state());
        }
    }

    @Test void rejectsAContinuationExceedingItsExplicitLimitsEvenWhenTheModelFits() throws IOException {
        var source = directory.resolve("run-with-long-source-v22.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-v22.synmodel")) {
            Files.copy(fixture, source);
        }
        var defaults = RunCheckpointLimits.defaults();
        assertTrue(RunMigration.loadModel(source, defaults).checkpoint().source().kind().length() > 1);
        var limits = new RunCheckpointLimits(defaults.maxFileBytes(), 1, defaults.maxSourceStateBytes(),
                defaults.artifactLimits());
        var refusal = assertThrows(IOException.class, () -> RunMigration.loadModel(source, limits));
        assertEquals("Invalid source string length", refusal.getMessage());
    }

    @Test void refusesToReplaceAReservedBestOutputWithoutAMonitor() throws IOException {
        var source = directory.resolve("run-with-reserved-best-v22.synmodel");
        // The same V22 run with policy.best-checkpoint=@/best.synmodel and no active monitor.
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-reserved-best-v22.synmodel")) {
            Files.copy(fixture, source);
        }
        var best = directory.resolve("best.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-v22.synmodel")) {
            Files.copy(fixture, best);
        }
        var before = Artifacts.versionToken(best);
        var refusal = assertThrows(IOException.class, () -> RunMigration.migrateModel(source, best));
        assertTrue(refusal.getMessage().contains("aliases policy.best-checkpoint"), refusal::getMessage);
        assertEquals(before, Artifacts.versionToken(best));
    }

    @Test void refusesToCreateTheTargetOfAReservedDanglingLink() throws IOException {
        var source = directory.resolve("run-with-reserved-best-v22.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-reserved-best-v22.synmodel")) {
            Files.copy(fixture, source);
        }
        var target = directory.resolve("converted.synmodel");
        var best = Files.createSymbolicLink(directory.resolve("best.synmodel"), target.getFileName());

        var refusal = assertThrows(IOException.class, () -> RunMigration.migrateModel(source, target));
        assertTrue(refusal.getMessage().contains("aliases policy.best-checkpoint"), refusal::getMessage);
        assertFalse(Files.exists(target));
        assertEquals(target.getFileName(), Files.readSymbolicLink(best));
    }

    @Test void neverReplacesAnExistingPipelineSample() throws IOException {
        var source = directory.resolve("run-with-pipeline-v22.synmodel");
        // The V22 recipe references recipe/pipeline.json and its manifest.csv, not individual samples.
        try (var fixture = getClass().getResourceAsStream("/legacy/linear-accumulation-pipeline-v22.synmodel")) {
            Files.copy(fixture, source);
        }

        var recipe = Files.createDirectory(directory.resolve("recipe"));
        Files.writeString(recipe.resolve("manifest.csv"), "sample.txt\t1\n");
        var sample = Files.writeString(recipe.resolve("sample.txt"), "keep this training sample");
        var refusal = assertThrows(IOException.class, () -> RunMigration.migrateModel(source, sample));
        assertTrue(refusal.getMessage().contains("changed on disk"), refusal::getMessage);
        assertEquals("keep this training sample", Files.readString(sample));
    }

    private static RunCheckpoint resumeOneBatch(DeviceRuntime runtime, Path data, RunCheckpoint checkpoint) throws IOException {
        try (var source = new StopAfterAdvance(BatchFiles.open(data));
             var runner = TrainingRunner.resume(runtime, checkpoint, source, new RunTrace())) {
            return runOneBatch(runner, source);
        }
    }

    private static RunCheckpoint runOneBatch(TrainingRunner runner, StopAfterAdvance source) throws IOException {
        source.onAdvance = runner::requestStop;
        runner.run();
        return runner.checkpoint();
    }

    private static TrainingBatch batch(double input) {
        return new TrainingBatch(List.of(scalar(input), scalar(0)), 1);
    }

    private static HostValue scalar(double value) {
        return HostValue.doubles(Shape.of(1, 1), value);
    }

    private static void assertStateEquals(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }

    private static final class StopAfterAdvance implements BatchSource {
        private final BatchSource delegate;
        private Runnable onAdvance;

        private StopAfterAdvance(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<TensorDescriptor> inputDescriptors() { return delegate.inputDescriptors(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); onAdvance.run(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public Runnable prepareRestore(BatchSourceState state) { return delegate.prepareRestore(state); }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
