package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletionException;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class MonitorRunnerTest {
    @TempDir Path directory;

    @Test
    void bestAndLastRemainDistinctAndResumingBestDoesNotCountItsEpochTwice() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("best.synrun");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(2).saveBest(bestPath));
        ModelArtifact initial;
        RunCheckpoint last;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation())) {
            initial = initial(runtime);
            try (var runner = TrainingRunner.create(runtime, initial, train, val, options, new RunTrace())) {
                runner.run();
                last = runner.checkpoint();
                assertStopped(last, runner.snapshot(), 2, .84375);
            }
        }
        var best = RunCheckpoints.load(bestPath);
        assertEquals(0, best.source().epoch());
        assertEquals(1, best.source().position());
        assertEquals(2, best.validationSource().orElseThrow().position());
        assertEquals(1.5, weight(best.model().state()));
        assertEquals(3, best.metrics().monitor().orElseThrow().bestValue().orElseThrow());
        assertEquals(0, best.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
        assertEquals(0, best.metrics().monitor().orElseThrow().badEpochs());
        assertEquals(options, best.options());
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train(), 999, true);
             var val = BatchFiles.open(data.validation(), -1, true);
             var runner = TrainingRunner.resume(runtime, best, train, val, new RunTrace())) {
            runner.run();
            var resumed = runner.checkpoint();
            assertStopped(resumed, runner.snapshot(), 2, .84375);
            assertState(last.model().state(), resumed.model().state());
            assertEquals(last.source(), resumed.source());
            assertEquals(last.validationSource(), resumed.validationSource());
            assertEquals(last.metrics().monitor(), resumed.metrics().monitor());
        }
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(runtime, last, train, val, new RunTrace())) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            assertEquals(last.progress().completedBatches(), runner.snapshot().progress().completedBatches());
        }
    }

    @Test
    void minDeltaComparesAgainstBestAndOnlyRealImprovementResetsPatience() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("threshold-best.synrun");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.minimize("score").minDelta(.8).patience(2).saveBest(bestPath));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(runtime, initial(runtime), train, val, options, new RunTrace())) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 4, .474609375);
            var best = RunCheckpoints.load(bestPath);
            assertEquals(2, best.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
            assertEquals(1.6875, best.metrics().monitor().orElseThrow().bestValue().orElseThrow());
            assertEquals(.84375, weight(best.model().state()));
        }
    }

    @Test
    void persistedBadEpochsSurviveMidValidationAndPendingEofDecision() throws Exception {
        Data data = data();
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(2));
        for (int position : new int[]{1, 2}) {
            Path saved = directory.resolve("pending-" + position + ".synrun");
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train());
                 var val = new HookSource(BatchFiles.open(data.validation()));
                 var runner = TrainingRunner.create(runtime, initial(runtime), train, val, options, new RunTrace())) {
                val.onAdvance = () -> {
                    var cursor = val.snapshot();
                    if (cursor.epoch() == 2 && cursor.position() == position) runner.requestStop();
                };
                runner.run();
                var pending = runner.checkpoint();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                assertEquals(1, pending.metrics().monitor().orElseThrow().badEpochs());
                assertEquals(1, pending.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
                assertEquals(position, pending.validationSource().orElseThrow().position());
                RunCheckpoints.save(saved, pending);
            }
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.resume(runtime, RunCheckpoints.load(saved), train, val, new RunTrace())) {
                runner.run();
                assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            }
        }
    }

    @Test
    void failedBestSaveRetainsPendingDecisionAndRestartDoesNotRepeatTraining() throws Exception {
        Data data = data();
        Path parent = directory.resolve("not-a-directory");
        Files.writeString(parent, "keep existing data");
        Path bestPath = parent.resolve("best.synrun");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(2).saveBest(bestPath));
        RunCheckpoint pending;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(runtime, initial(runtime), train, val, options, new RunTrace())) {
            assertThrows(IOException.class, runner::run);
            assertEquals(RunPhase.FAILED, runner.snapshot().phase());
            pending = runner.checkpoint();
            assertEquals(MonitorState.initial(), pending.metrics().monitor().orElseThrow());
            assertEquals(0, pending.metrics().lastEpoch().orElseThrow().epoch());
            assertEquals(1, pending.progress().completedBatches());
            assertEquals(1.5, weight(pending.model().state()));
            assertEquals("keep existing data", Files.readString(parent));
        }
        Files.delete(parent);
        Files.createDirectory(parent);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(runtime, pending, train, val, new RunTrace())) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            assertEquals(1.5, weight(RunCheckpoints.load(bestPath).model().state()));
        }
    }

    @Test
    void emptyMetricsDoNotConsumePatienceAndNonfiniteMetricsNeverBecomeBest() throws Exception {
        Path trainPath = directory.resolve("finite-train.batches");
        BatchFiles.save(trainPath, List.of(batch(1, 0)));
        for (double input : new double[]{Double.NaN, Double.POSITIVE_INFINITY, 99}) {
            boolean empty = input == 99;
            String name = empty ? "empty" : Double.isNaN(input) ? "nan" : "infinity";
            Path valPath = directory.resolve(name + ".batches"), bestPath = directory.resolve(name + ".synrun");
            BatchFiles.save(valPath, List.of(batch(input, empty ? 0 : 1)));
            var policy = ValidationMonitor.minimize("score").patience(2).saveBest(bestPath);
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(trainPath); var val = BatchFiles.open(valPath);
                 var runner = TrainingRunner.create(runtime, initial(runtime), train, val, RunOptions.epochs(3).monitor(policy), new RunTrace())) {
                runner.run();
                var state = runner.snapshot().metrics().monitor().orElseThrow();
                assertEquals(empty ? RunPhase.COMPLETED : RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                assertEquals(empty ? 0 : 2, state.badEpochs());
                assertTrue(state.bestValue().isEmpty());
                assertFalse(Files.exists(bestPath));
                assertEquals(empty ? .84375 : 1.125, weight(runner.modelArtifact().state()));
                assertEquals(empty ? 2 : 1, state.lastEvaluatedEpoch());
            }
        }
    }

    @Test
    void monitorAdmissionPreservesBorrowedOwnersAndBestTargetCannotBeOverwrittenBySaveCommands() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("reserved.synrun");
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation())) {
            var session = Execution.on(runtime).load(initial(runtime)).compileTraining();
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(session, train,
                    RunOptions.epochs(3).monitor(ValidationMonitor.minimize("score"))));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(session, train, val,
                    RunOptions.epochs(3).monitor(ValidationMonitor.minimize("missing"))));
            assertFalse(session.isClosed());
            assertEquals(0, train.snapshot().position());
            assertEquals(0, val.snapshot().position());
            try (var runner = TrainingRunner.create(session, train, val,
                    RunOptions.epochs(3).monitor(ValidationMonitor.maximize("score").patience(2).saveBest(bestPath)))) {
                assertThrows(CompletionException.class, () -> runner.saveRun(bestPath).join());
                assertThrows(CompletionException.class, () -> runner.saveModel(bestPath).join());
                assertThrows(CompletionException.class, () -> runner.saveInference(bestPath).join());
                runner.run();
                assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            }
        }
    }

    private record Data(Path train, Path validation) {}
    private Data data() throws IOException {
        Path train = directory.resolve("train.batches"), validation = directory.resolve("validation.batches");
        BatchFiles.save(train, List.of(batch(1, 0)));
        BatchFiles.save(validation, List.of(batch(1, 1), batch(3, 1)));
        return new Data(train, validation);
    }

    private static TrainingBatch batch(double x, double target) {
        return new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), x), HostValue.doubles(Shape.of(1, 1), target)), 1);
    }

    private static ModelArtifact initial(DeviceRuntime runtime) {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64).linear(1, false).build();
        try (var session = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                .metric("score", (p, y) -> MetricValue.mean(p, y.cast(DataType.BOOL)))
                .initialState(model.initialState(Map.of("layers/0/weight", HostValue.doubles(Shape.scalar(), 2).data().toArray(JAVA_BYTE))))
                .optimizer(new Sgd(.125)).compile()) {
            return session.artifact();
        }
    }

    private static double weight(StateSnapshot state) {
        return state.data("layers/0/weight").get(java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED, 0);
    }

    private static void assertStopped(RunCheckpoint checkpoint, RunSnapshot snapshot, long epoch, double weight) {
        assertEquals(RunPhase.EARLY_STOPPED, snapshot.phase());
        assertEquals(epoch, checkpoint.source().epoch());
        assertEquals(epoch + 1, checkpoint.progress().completedBatches());
        assertEquals(epoch, checkpoint.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
        assertEquals(2, checkpoint.metrics().monitor().orElseThrow().badEpochs());
        assertEquals(weight, weight(checkpoint.model().state()));
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }

    private static final class HookSource implements BatchSource {
        private final BatchSource delegate;
        private Runnable onAdvance = () -> {};
        private HookSource(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<TensorDescriptor> inputDescriptors() { return delegate.inputDescriptors(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); onAdvance.run(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public void restore(BatchSourceState state) { delegate.restore(state); }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
