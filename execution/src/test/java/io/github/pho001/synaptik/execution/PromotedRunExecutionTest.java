package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMigration;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class PromotedRunExecutionTest {
    @TempDir Path directory;

    @Test void resumesThePendingWindowAfterPromotingAndReopeningInAnotherDirectory() throws Exception {
        Path data = directory.resolve("training.batches");
        BatchFiles.save(data, List.of(batch(1), batch(2), batch(3)));
        Path original = Files.createDirectory(directory.resolve("legacy")).resolve("run.synmodel");
        Path destination = Files.createDirectories(directory.resolve("authored/converted")).resolve("run.synmodel");
        try (var runtime = XlaBackend.open()) {
            try (var source = new StopAfterAdvance(BatchFiles.open(data));
                 var runner = TrainingRunner.create(runtime, legacyModel(runtime), source,
                         RunOptions.epochs(1).accumulationSteps(2), new RunTrace())) {
                RunFiles.save(original, runOneBatch(runner, source)
                        .withConfiguration(Map.of("training.data", "@/../training.batches")));
            }

            var originalDocument = openV22(original);
            var legacy = RunFiles.decode(originalDocument, original).orElseThrow();
            assertTrue(legacy.model().program().structure().isPresent());
            assertTrue(legacy.model().program().source().isEmpty());
            assertEquals(1, legacy.source().position());
            assertEquals(1, legacy.progress().completedBatches());
            assertEquals(new AccumulationState(0, 1), legacy.metrics().accumulation().orElseThrow());

            var promoted = RunMigration.promoteDefinition(legacy);
            assertEquals(legacy.directory(), promoted.directory());
            assertEquals(legacy.opening(), promoted.opening());
            RunFiles.save(destination, promoted);
            var reopened = RunFiles.decode(openV22(destination), destination).orElseThrow();
            assertEquals(destination.getParent().toRealPath(), reopened.directory().orElseThrow());
            assertTrue(reopened.model().program().structure().isEmpty());
            assertTrue(reopened.model().program().source().orElseThrow().structure().children().getFirst().useId().isPresent());
            assertEquals(legacy.source(), reopened.source());
            assertEquals(legacy.progress(), reopened.progress());
            assertEquals(legacy.metrics(), reopened.metrics());
            assertStateEquals(legacy.model().state(), reopened.model().state());

            var staleSection = originalDocument.artifact().runSection().orElseThrow();
            assertThrows(IOException.class, () -> RunFiles.decode(reopened.model().withRunSection(staleSection)));

            var expected = resumeOneBatch(runtime, data, legacy);
            var rebasedData = RunFiles.resolvePath(reopened.configuration(), "training.data", destination);
            assertEquals(data.toRealPath(), rebasedData.toRealPath());
            var actual = resumeOneBatch(runtime, rebasedData, reopened);
            assertEquals(2, actual.source().position());
            assertEquals(2, actual.progress().completedBatches());
            assertEquals(2, actual.progress().completedExamples());
            assertEquals(16.0, actual.progress().lastLoss().orElseThrow());
            assertEquals(new AccumulationState(1, 0), actual.metrics().accumulation().orElseThrow());
            assertEquals(1, actual.metrics().learningRate().orElseThrow().updates());
            assertEquals(expected.source(), actual.source());
            assertEquals(expected.metrics(), actual.metrics());
            assertEquals(expected.model().program().training().orElseThrow().optimizer(),
                    actual.model().program().training().orElseThrow().optimizer());
            assertStateEquals(expected.model().state(), actual.model().state());
        }
    }

    private static ModelArtifact legacyModel(DeviceRuntime runtime) {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64)
                .linear(1, false).build();
        try (var session = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (prediction, target) -> {
                    var error = prediction.sub(target);
                    return error.mul(error).sum();
                })
                .initialState(model.initialState(Map.of("layers/0/weight", scalar(2).data().toArray(JAVA_BYTE))))
                .optimizer(new Sgd(.125, .5, 0, 0, false)).gradientAccumulation()
                .learningRate(LearningRateSchedule.warmupCosine(2, 20).minRatio(.2)).compile()) {
            var artifact = session.artifact();
            var program = artifact.program();
            var root = model.structure();
            var linear = new ModelStructure(root.children().getFirst().layer(), List.of(),
                    Map.of("outFeatures", "1", "bias", "false"));
            var hierarchy = new ModelStructure(root.layer(), List.of(linear), root.attributes());
            var legacy = new ModelProgram(program.tensorInference(), program.training(), program.dimensions(),
                    program.evaluation(), Optional.of(hierarchy), program.portNames(), program.metadata(),
                    program.inputDefaults(), program.annotations(), program.structuredInference(), program.statefulTraining());
            return new ModelArtifact(legacy, artifact.state(), artifact.storedValues());
        }
    }

    private static Artifacts.Opened openV22(Path path) throws IOException {
        try (var header = new DataInputStream(Files.newInputStream(path))) {
            header.readLong();
            assertEquals(22, header.readInt());
        }
        return Artifacts.open(path);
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
