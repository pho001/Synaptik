package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.trace.TraceStatistics;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ArtifactPaths;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class TrainingRunnerTest {
    private static final String WEIGHT = "model/weight";
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final double RATE = .0625;
    @TempDir Path directory;

    @Test
    void prebuiltStepCanRunAndCompileStandaloneWithoutAnArtifactOrInferenceGraph() throws Exception {
        Tensor weight = Tensor.input(SCALAR);
        Tensor input = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, SCALAR)));
        var request = new TrainingRequest(weight.mul(input), List.of(input), schema,
                Map.of(WEIGHT, weight), List.of(WEIGHT));
        var step = TrainingStep.capture(request, new Sgd(.125));
        var initial = StateSnapshot.of(schema, Map.of(WEIGHT, encode(DataType.FLOAT64, 2)));
        var batch = new TrainingBatch(List.of(HostValue.doubles(Shape.scalar(), 3)), 1);
        try (var source = new MemorySource(List.of(batch)); var runtime = XlaBackend.open()) {
            var builder = Execution.on(runtime).training(step).initialState(initial);
            try (var runner = TrainingRunner.create(builder, source, null, RunOptions.epochs(3).accumulationSteps(1))) {
                runner.run();
                assertEquals(3.75, runner.snapshot().progress().lastLoss().orElseThrow());
                assertEquals(3, runner.snapshot().progress().completedBatches());
                assertThrows(IllegalStateException.class, runner::checkpoint);
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            }
            try (var session = builder.compile()) {
                assertEquals(6, session.run(batch.inputs()).toDoubleArray()[0]);
                var state = session.snapshot();
                assertEquals(1.625, scalar(state, WEIGHT));
                assertEquals(1, counter(state, "optimizer/sgd/step"));
            }
        }
    }

    @Test
    void builderRunnerMatchesSessionTrajectoryWithoutExtraCompilationOrStateTransfers() throws Exception {
        Model model = model(PrecisionPolicy.FLOAT64);
        var baselineTrace = new TraceStatistics();
        StateSnapshot expected;
        double expectedLoss = Double.NaN;
        long compilations;
        TraceStatistics.PhaseStats stateUploads;
        try (var source = source(); var runtime = XlaBackend.open(baselineTrace.context());
             var session = Execution.on(runtime, baselineTrace.context()).training(model)
                     .objective(SCALAR, TrainingRunnerTest::squaredError)
                     .optimizer(new Sgd(RATE)).compile()) {
            compilations = stats(baselineTrace, TracePhase.COMPILE).count();
            stateUploads = stats(baselineTrace, TracePhase.HOST_TO_DEVICE);
            for (int epoch = 0; epoch < 3; epoch++) {
                TrainingBatch batch;
                while ((batch = source.peek()) != null) {
                    expectedLoss = session.run(batch.inputs()).toDoubleArray()[0];
                    source.advance();
                }
                if (epoch < 2) source.nextEpoch();
            }
            expected = session.snapshot();
        }
        var trace = new TraceStatistics();
        try (var source = source(); var runtime = XlaBackend.open(trace.context())) {
            var builder = Execution.on(runtime, trace.context()).training(model)
                    .objective(SCALAR, TrainingRunnerTest::squaredError)
                    .optimizer(new Sgd(RATE));
            try (var runner = TrainingRunner.create(builder, source, null, RunOptions.epochs(3))) {
                assertEquals(0, stats(trace, TracePhase.DEVICE_TO_HOST).count(), "Opening must not download model state");
                assertEquals(compilations, stats(trace, TracePhase.COMPILE).count());
                assertEquals(stateUploads.count(), stats(trace, TracePhase.HOST_TO_DEVICE).count());
                assertEquals(stateUploads.bytes(), stats(trace, TracePhase.HOST_TO_DEVICE).bytes());
                builder.optimizer(new Sgd(1));
                runner.run();
                // Each batch uploads two scalar inputs and downloads one scalar loss; inspect before exporting state.
                var downloads = stats(trace, TracePhase.DEVICE_TO_HOST);
                assertEquals(9, downloads.count());
                assertEquals(9 * Double.BYTES, downloads.bytes());
                var uploads = stats(trace, TracePhase.HOST_TO_DEVICE);
                assertEquals(stateUploads.count() + 18, uploads.count());
                assertEquals(stateUploads.bytes() + 18 * Double.BYTES, uploads.bytes());
                assertSnapshot(expected, runner.modelArtifact().state());
                assertEquals(expectedLoss, runner.snapshot().progress().lastLoss().orElseThrow());
                assertEquals(9, runner.snapshot().progress().completedBatches());
            }
            assertNull(source.peek(), "Runner closure must leave the borrowed EOF source usable");
            try (var value = runtime.upload(SCALAR, encode(DataType.FLOAT64, 3))) {
                assertArrayEquals(encode(DataType.FLOAT64, 3), value.toHost());
            }
        }
    }

    @Test
    void attachingAUsedSessionPreservesStateAndTransfersOwnershipOnlyOnSuccess() throws Exception {
        var trace = new TraceStatistics();
        try (var source = source(); var wrong = new MemorySource(List.of(new TrainingBatch(List.of(
                HostValue.floats(Shape.scalar(), 1), HostValue.doubles(Shape.scalar(), 0)), 1)));
             var runtime = XlaBackend.open(trace.context())) {
            Model model = model(PrecisionPolicy.FLOAT64);
            var session = Execution.on(runtime, trace.context()).training(model)
                    .objective(SCALAR, TrainingRunnerTest::squaredError)
                    .optimizer(new Sgd(RATE)).compile();
            try {
                var unsupported = assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(
                        session, wrong, null, RunOptions.epochs(1).accumulationSteps(2)));
                assertTrue(unsupported.getMessage().contains("gradient accumulation"), unsupported::getMessage);
                assertThrows(IllegalArgumentException.class,
                        () -> TrainingRunner.create(session, wrong, null, RunOptions.epochs(1)));
                assertEquals(0, wrong.snapshot().position());
                assertEquals(4, session.run(batch(1, 0, 1).inputs()).toDoubleArray()[0]);
                var before = trace.snapshot();
                try (var runner = TrainingRunner.create(session, source, null, RunOptions.epochs(1))) {
                    assertEquals(1, source.signatureReads);
                    assertEquals(before, trace.snapshot(), "Attachment must perform no native work");
                    runner.run();
                    double weight = 2 - RATE * 4;
                    for (var batch : List.of(batch(1, 0, 2), batch(.5, 1, 3), batch(1.5, -.5, 5))) {
                        double x = batch.inputs().get(0).toDoubleArray()[0];
                        double y = batch.inputs().get(1).toDoubleArray()[0];
                        weight -= RATE * 2 * (weight * x - y) * x;
                    }
                    var artifact = runner.modelArtifact();
                    assertEquals(weight, scalar(artifact.state(), WEIGHT), 1e-12);
                    assertEquals(4, counter(artifact.state(), "optimizer/sgd/step"));
                }
                assertThrows(IllegalStateException.class, () -> session.run(batch(1, 0, 1).inputs()));
                assertThrows(IllegalStateException.class,
                        () -> TrainingRunner.create(session, source, null, RunOptions.epochs(1)));
            } finally {
                session.close();
            }
        }
    }

    @Test
    void multipleEpochsMatchNumericalTrajectoryAndObserveOnlyScalarLossTransfers() throws Exception {
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context())) {
            ModelArtifact model = artifact(runtime, PrecisionPolicy.FLOAT64);
            try (var source = source();
                 var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), model, source, null, RunOptions.epochs(3))) {
                assertEquals(1, source.signatureReads);
                RunSnapshot initial = runner.snapshot();
                long downloads = stats(trace, TracePhase.DEVICE_TO_HOST).count();
                long downloadBytes = stats(trace, TracePhase.DEVICE_TO_HOST).bytes();
                long uploads = stats(trace, TracePhase.HOST_TO_DEVICE).count();
                long executions = stats(trace, TracePhase.EXECUTE).count();
                long compilations = stats(trace, TracePhase.COMPILE).count();
                runner.run();
                RunSnapshot end = runner.snapshot();
                Oracle expected = oracle(3);
                assertEquals(RunPhase.COMPLETED, end.phase());
                assertEquals(2, end.epoch());
                assertEquals(3, end.position());
                assertEquals(9, end.progress().completedBatches());
                assertEquals(30, end.progress().completedExamples());
                assertEquals(expected.lastLoss(), end.progress().lastLoss().orElseThrow(), 1e-12);
                assertEquals(expected.lastEpochSum(), end.progress().epochLossSum(), 1e-12);
                assertEquals(3, end.progress().epochLossCount());
                assertTrue(end.progress().activeNanos() > 0);
                assertEquals(downloads + 9, stats(trace, TracePhase.DEVICE_TO_HOST).count());
                assertEquals(downloadBytes + 9 * Double.BYTES, stats(trace, TracePhase.DEVICE_TO_HOST).bytes());
                assertEquals(uploads + 18, stats(trace, TracePhase.HOST_TO_DEVICE).count());
                assertEquals(executions + 9, stats(trace, TracePhase.EXECUTE).count());
                assertEquals(compilations, stats(trace, TracePhase.COMPILE).count());
                assertEquals(expected.weight(), scalar(runner.modelArtifact().state(), WEIGHT), 1e-12);
                assertEquals(9, counter(runner.modelArtifact().state(), "optimizer/sgd/step"));
                assertEquals(RunPhase.READY, initial.phase());
                assertEquals(0, initial.progress().completedBatches());
                assertTrue(initial.progress().lastLoss().isEmpty());
                assertEquals(0, initial.progress().epochLossCount());
                assertTrue(end.failure().isEmpty());
                assertThrows(IllegalStateException.class, runner::run);
                assertTrue(runner.saveRun(directory.resolve("too-late.run")).isCompletedExceptionally());
            }
        }
    }

    @Test
    void checkpointContinuesFullOptimizerAndSamplerStateAcrossRuntimes() throws Exception {
        ModelArtifact initial;
        StateSnapshot expected;
        RunProgress expectedProgress;
        var firstTrace = new TraceStatistics();
        try (var runtime = XlaBackend.open(firstTrace.context())) {
            initial = adamArtifact(runtime);
            try (var source = source();
                 var runner = TrainingRunner.create(Execution.on(runtime, firstTrace.context()), initial, source, null, RunOptions.epochs(3))) {
                runner.run();
                expected = runner.modelArtifact().state();
                expectedProgress = runner.snapshot().progress();
            }
        }
        for (int stopAfter : List.of(3, 4)) {
            Path path = directory.resolve("continued-" + stopAfter + ".run");
            var partialTrace = new TraceStatistics();
            try (var runtime = XlaBackend.open(partialTrace.context()); var source = source();
                 var runner = TrainingRunner.create(Execution.on(runtime, partialTrace.context()), initial, source, null, RunOptions.epochs(3))) {
                source.onAdvance = () -> {
                    if (source.advances == stopAfter) runner.requestStop();
                };
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                RunCheckpoint checkpoint = runner.checkpoint();
                assertEquals(stopAfter == 3 ? 0 : 1, checkpoint.source().epoch());
                assertEquals(stopAfter == 3 ? 3 : 1, checkpoint.source().position());
                assertEquals(stopAfter, checkpoint.progress().completedBatches());
                assertEquals(stopAfter == 3 ? 10 : 12, checkpoint.progress().completedExamples());
                assertEquals(stopAfter == 3 ? 3 : 1, checkpoint.progress().epochLossCount());
                if (stopAfter == 4) {
                    assertEquals(checkpoint.progress().lastLoss().orElseThrow(), checkpoint.progress().epochLossSum());
                }
                RunFiles.save(path, checkpoint);
            }
            var resumedTrace = new TraceStatistics();
            try (var runtime = XlaBackend.open(resumedTrace.context()); var source = source();
                 var runner = TrainingRunner.resume(Execution.on(runtime, resumedTrace.context()), RunFiles.load(path), source, null)) {
                assertEquals(stopAfter == 3 ? 0 : 1, source.epoch);
                assertEquals(stopAfter == 3 ? 3 : 1, source.position);
                runner.run();
                assertSnapshot(expected, runner.modelArtifact().state());
                RunProgress actual = runner.snapshot().progress();
                assertEquals(expectedProgress.completedBatches(), actual.completedBatches());
                assertEquals(expectedProgress.completedExamples(), actual.completedExamples());
                assertEquals(expectedProgress.lastLoss(), actual.lastLoss());
                assertEquals(expectedProgress.epochLossSum(), actual.epochLossSum());
                assertEquals(expectedProgress.epochLossCount(), actual.epochLossCount());
            }
        }
    }

    @Test
    void pauseSavesResumeAndStopExecuteOnWorkerBoundariesAndBorrowLifetimes() throws Exception {
        var reference = new AtomicReference<TrainingRunner>();
        var workerFailure = new AtomicReference<Throwable>();
        var finalSnapshot = new AtomicReference<RunSnapshot>();
        var ready = new CountDownLatch(1);
        var start = new CountDownLatch(1);
        Thread worker = Thread.ofPlatform().start(() -> {
            var trace = new TraceStatistics();
            try (var runtime = XlaBackend.open(trace.context()); var source = source()) {
                var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                        RunOptions.epochs(3));
                try (runner) {
                    source.onAdvance = () -> {
                        if (source.epoch == 0 && source.position == 1) runner.requestPause();
                    };
                    reference.set(runner);
                    ready.countDown();
                    assertTrue(start.await(30, TimeUnit.SECONDS));
                    runner.run();
                    finalSnapshot.set(runner.snapshot());
                }
                assertFalse(runtime.isClosed());
                assertFalse(source.closed);
                assertEquals(1, source.position);
                assertEquals(1, source.advances);
            } catch (Throwable error) {
                workerFailure.set(error);
            } finally {
                ready.countDown();
            }
        });
        try {
            assertTrue(ready.await(30, TimeUnit.SECONDS));
            assertNull(workerFailure.get());
            TrainingRunner runner = reference.get();
            runner.requestPause();
            Path initialPath = directory.resolve("initial.run");
            CompletableFuture<StateSlice> initialRead = runner.readState(WEIGHT, 0, 1);
            CompletableFuture<StateSlice> cancelledRead = runner.readState("does-not-exist", 0, 1);
            assertTrue(cancelledRead.cancel(false));
            CompletableFuture<Path> initialSave = runner.saveRun(initialPath);
            assertFalse(initialSave.isDone());
            assertFalse(Files.exists(initialPath));
            start.countDown();
            assertEquals(initialPath, initialSave.get(30, TimeUnit.SECONDS));
            StateSlice initial = initialRead.get(30, TimeUnit.SECONDS);
            assertEquals(0, initial.stateVersion().orElseThrow());
            assertArrayEquals(new double[]{2}, initial.values().toDoubleArray());
            assertTrue(cancelledRead.isCancelled());
            awaitPhase(runner, RunPhase.PAUSED);
            assertEquals(0, RunFiles.load(initialPath).progress().completedBatches());
            assertThrows(IllegalStateException.class, runner::checkpoint);
            assertThrows(IllegalStateException.class, runner::modelArtifact);
            assertThrows(IllegalStateException.class, runner::close);
            CompletableFuture<Path> badSave = runner.saveRun(directory.resolve("missing/failed.run"));
            assertThrows(Exception.class, () -> badSave.get(30, TimeUnit.SECONDS));
            assertEquals(RunPhase.PAUSED, runner.snapshot().phase());
            assertThrows(Exception.class, () -> runner.readState(WEIGHT, Long.MAX_VALUE, 2).get(30, TimeUnit.SECONDS));
            assertThrows(Exception.class, () -> runner.readState("missing", 0, 1).get(30, TimeUnit.SECONDS));
            assertEquals(RunPhase.PAUSED, runner.snapshot().phase());
            Path alias = directory.resolve("protected-alias.run");
            Files.createLink(alias, initialPath);
            var protectedPaths = new ArrayList<>(List.of(initialPath));
            CompletableFuture<Path> protectedSave = runner.saveRun(alias, protectedPaths);
            protectedPaths.clear();
            assertThrows(Exception.class, () -> protectedSave.get(30, TimeUnit.SECONDS));
            assertEquals(0, RunFiles.load(initialPath).progress().completedBatches());
            Path training = directory.resolve("training.synmodel");
            Path inference = directory.resolve("inference.synmodel");
            assertEquals(training, runner.saveModel(training).get(30, TimeUnit.SECONDS));
            assertEquals(inference, runner.saveInference(inference).get(30, TimeUnit.SECONDS));
            var trainingOnly = Artifacts.load(training);
            var inferenceOnly = Artifacts.load(inference);
            assertTrue(trainingOnly.program().training().isPresent());
            assertTrue(inferenceOnly.program().training().isEmpty());
            assertTrue(RunFiles.decode(trainingOnly).isEmpty());
            assertTrue(RunFiles.decode(inferenceOnly).isEmpty());
            var initialRun = RunFiles.load(initialPath);
            assertEquals(0, initialRun.source().position());
            for (var entry : initialRun.model().state().schema().entries()) {
                assertEquals(-1, initialRun.model().state().data(entry.name()).mismatch(trainingOnly.state().data(entry.name())));
            }
            runner.resume();
            awaitProgress(runner, 1, RunPhase.PAUSED);
            StateSlice updated = runner.readState(WEIGHT, 0, 1).get(30, TimeUnit.SECONDS);
            assertEquals(1, updated.stateVersion().orElseThrow());
            assertArrayEquals(new double[]{1.75}, updated.values().toDoubleArray());
            Path paused = directory.resolve("paused.run");
            runner.saveRun(paused).get(30, TimeUnit.SECONDS);
            RunCheckpoint checkpoint = RunFiles.load(paused);
            assertEquals(1, checkpoint.source().position());
            assertEquals(2, checkpoint.progress().completedExamples());
            assertEquals(4, checkpoint.progress().lastLoss().orElseThrow());
            assertEquals(1.75, scalar(checkpoint.model().state(), WEIGHT));
            assertEquals(1, checkpoint.progress().epochLossCount());
            runner.requestStop();
            worker.join(30_000);
            assertFalse(worker.isAlive());
            assertNull(workerFailure.get());
            assertEquals(RunPhase.STOPPED, finalSnapshot.get().phase());
            assertEquals(1, finalSnapshot.get().progress().completedBatches());
        } finally {
            start.countDown();
            TrainingRunner runner = reference.get();
            if (runner != null) runner.requestStop();
            worker.join(30_000);
        }
    }

    @Test
    void liveExportsAdvanceTheirOpenedVersionAndRejectStaleWriters() throws Exception {
        Path path = directory.resolve("opened.synmodel");
        try (var runtime = XlaBackend.open(); var source = source()) {
            RunFiles.save(path, initialCheckpoint(runtime, source));
            var opened = RunFiles.load(path);
            // The competing edit changes only the continuation, not the model or any of its state.
            RunFiles.save(path, opened.withConfiguration(Map.of("owner", "competing editor")));
            String winner = Artifacts.versionToken(path);
            assertNotEquals(opened.publication().opening().orElseThrow().version(), winner);

            try (var runner = TrainingRunner.resume(Execution.on(runtime), opened, source, null)) {
                var run = runner.saveRun(path);
                var model = runner.saveModel(path);
                var inference = runner.saveInference(path);
                runner.run();
                for (var save : List.of(run, model, inference)) {
                    var error = assertThrows(CompletionException.class, save::join);
                    var cause = assertInstanceOf(IOException.class, error.getCause());
                    assertTrue(cause.getMessage().contains("changed on disk"), cause::getMessage);
                }
            }
            assertEquals(winner, Artifacts.versionToken(path));

            try (var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(path), source, null)) {
                runner.configuration(Map.of("owner", "current runner"));
                var run = runner.saveRun(path);
                var model = runner.saveModel(path);
                var inference = runner.saveInference(path);
                runner.run();
                assertEquals(path, run.join());
                assertEquals(path, model.join());
                assertEquals(path, inference.join());
                assertEquals(Artifacts.versionToken(path), runner.checkpoint().publication().opening().orElseThrow().version());
                assertTrue(Artifacts.load(path).program().training().isEmpty());
            }
        }
    }

    @Test
    void liveSaveThroughHardLinkKeepsTheOriginalOpenedPathProtected() throws Exception {
        Path path = directory.resolve("opened.synmodel");
        try (var runtime = XlaBackend.open(); var source = source()) {
            RunFiles.save(path, initialCheckpoint(runtime, source));
            var alias = Files.createLink(directory.resolve("alias.synmodel"), path);
            var winner = new AtomicReference<String>();
            try (var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(path), source, null)) {
                runner.configuration(Map.of("owner", "alias writer"));
                var copy = runner.saveRun(alias);
                var staleSave = copy.thenCompose(ignored -> {
                    try {
                        var original = RunFiles.load(path);
                        RunFiles.save(path, original.withConfiguration(Map.of("owner", "newer writer")));
                        winner.set(Artifacts.versionToken(path));
                        return runner.saveRun(path);
                    } catch (IOException failure) {
                        throw new CompletionException(failure);
                    }
                });
                runner.run();
                assertEquals(alias, copy.join());
                var error = assertThrows(CompletionException.class, staleSave::join);
                var cause = assertInstanceOf(IOException.class, error.getCause());
                assertTrue(cause.getMessage().contains("changed on disk"), cause::getMessage);
            }
            assertEquals("alias writer", RunFiles.load(alias).configuration().get("owner"));
            assertEquals("newer writer", RunFiles.load(path).configuration().get("owner"));
            assertEquals(winner.get(), Artifacts.versionToken(path));
        }
    }

    @Test
    void caseOnlyLiveSaveAdvancesTheTokenForTheOriginalEntry() throws Exception {
        Path path = directory.resolve("opened.synmodel");
        Path alternate = directory.resolve("OPENED.synmodel");
        try (var runtime = XlaBackend.open(); var source = source()) {
            RunFiles.save(path, initialCheckpoint(runtime, source));
            if (!Files.exists(alternate)) {
                assertFalse(ArtifactPaths.samePublicationPath(path, alternate));
                return;
            }
            try (var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(path), source, null)) {
                runner.configuration(Map.of("owner", "case-only save"));
                var first = runner.saveRun(alternate);
                var second = runner.saveModel(path);
                runner.run();
                assertEquals(alternate, first.join());
                assertEquals(path, second.join());
            }
            assertTrue(Artifacts.load(path).runSection().isEmpty(), "Second export replaced the saved run with a model");
        }
    }

    @Test
    void resumedStreamCheckpointRequiresAnExplicitOriginBeforePublishing() throws Exception {
        Path path = directory.resolve("opened.synmodel");
        Path copy = Files.createDirectory(directory.resolve("moved")).resolve("copy.synmodel");
        try (var runtime = XlaBackend.open(); var source = source()) {
            var recipe = Map.of("training.data", "@/train.synbatches");
            RunFiles.save(path, initialCheckpoint(runtime, source).withConfiguration(recipe));
            RunCheckpoint streamed;
            try (var input = Files.newInputStream(path)) {
                streamed = RunFiles.decode(Artifacts.readFrom(input, Files.size(path), ArtifactLimits.defaults())).orElseThrow();
            }
            try (var runner = TrainingRunner.resume(Execution.on(runtime), streamed, source, null)) {
                runner.configuration(recipe);
                assertThrows(IOException.class, () -> RunFiles.save(copy, runner.checkpoint()));
                assertFalse(Files.exists(copy));
                runner.configuration(recipe, path);
                var saved = runner.saveRun(copy);
                runner.run();
                assertEquals(copy, saved.join());
                assertEquals(RunFiles.resolvePath(recipe, "training.data", path),
                        RunFiles.resolvePath(RunFiles.load(copy).configuration(), "training.data", copy));
            }
        }
    }

    @Test
    void boundedSaveQueueCannotBlockStopAndEveryPendingFutureSettles() throws Exception {
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var source = source()) {
            var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                    RunOptions.epochs(1));
            try (runner) {
                var saves = new ArrayList<CompletableFuture<Path>>();
                for (int i = 0; i < 32; i++) saves.add(runner.saveRun(directory.resolve("pending-" + i + ".run")));
                assertTrue(runner.saveModel(directory.resolve("overflow.model")).isCompletedExceptionally());
                runner.requestStop();
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                assertEquals(0, source.peeks);
                assertEquals(0, source.advances);
                assertEquals(0, runner.checkpoint().progress().completedBatches());
                for (CompletableFuture<Path> save : saves) assertTrue(save.isCompletedExceptionally());
                assertFalse(Files.exists(directory.resolve("pending-0.run")));
            }
            assertFalse(runtime.isClosed());
            assertFalse(source.closed);
            runner.close();
        }
        try (var runtime = XlaBackend.open(); var source = source()) {
            var runner = TrainingRunner.create(Execution.on(runtime), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                    RunOptions.epochs(1));
            CompletableFuture<Path> pending = runner.saveRun(directory.resolve("closed.run"));
            runtime.close();
            runner.close();
            runner.close();
            assertEquals(RunPhase.CLOSED, runner.snapshot().phase());
            assertTrue(pending.isCompletedExceptionally());
            assertFalse(source.closed);
        }
    }

    @Test
    void readsAndSavesShareBoundedQueueAndClosingSettlesEveryRequest() {
        try (var runtime = XlaBackend.open(); var source = source()) {
            var runner = TrainingRunner.create(Execution.on(runtime), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                    RunOptions.epochs(1));
            var requests = new ArrayList<CompletableFuture<?>>();
            for (int i = 0; i < 16; i++) {
                requests.add(runner.readState(WEIGHT, 0, 1));
                requests.add(runner.saveModel(directory.resolve("queued-" + i + ".model")));
            }
            assertTrue(runner.readState(WEIGHT, 0, 1).isCompletedExceptionally());
            assertTrue(runner.saveRun(directory.resolve("full.run")).isCompletedExceptionally());
            assertTrue(requests.getFirst().cancel(false));
            runner.close();
            for (CompletableFuture<?> request : requests) assertTrue(request.isDone());
            assertEquals(0, source.peeks);
            assertEquals(0, source.advances);
            assertTrue(runner.readState(WEIGHT, 0, 1).isCompletedExceptionally());
        }
    }

    @Test
    void rejectedBatchLeavesModelSourceAndCheckpointAtLastSuccessfulCommit() throws Exception {
        var trace = new TraceStatistics();
        var queued = new AtomicReference<CompletableFuture<Path>>();
        try (var runtime = XlaBackend.open(trace.context()); var source = source()) {
            ModelArtifact initial = artifact(runtime, PrecisionPolicy.FLOAT64);
            source.batches = List.of(source.batches.getFirst(), new TrainingBatch(
                    List.of(HostValue.floats(Shape.scalar(), .5f), HostValue.doubles(Shape.scalar(), 1)), 3),
                    source.batches.getLast());
            try (var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), initial, source, null, RunOptions.epochs(1))) {
                source.onPeek = () -> {
                    if (source.position == 1) queued.set(runner.saveModel(directory.resolve("never.model")));
                };
                assertThrows(IllegalArgumentException.class, runner::run);
                assertEquals(RunPhase.FAILED, runner.snapshot().phase());
                assertTrue(runner.snapshot().failure().isPresent());
                assertEquals(1, source.advances);
                assertEquals(1, source.position);
                RunCheckpoint safe = runner.checkpoint();
                assertEquals(1, safe.progress().completedBatches());
                assertEquals(2, safe.progress().completedExamples());
                assertEquals(1, safe.progress().epochLossCount());
                assertEquals(1.75, scalar(safe.model().state(), WEIGHT));
                assertEquals(1, counter(safe.model().state(), "optimizer/sgd/step"));
                assertTrue(queued.get().isCompletedExceptionally());
                assertFalse(Files.exists(directory.resolve("never.model")));
            }
        }
    }

    @Test
    void failedSourceAcknowledgementCountsNativeCommitButForbidsUnsafeExports() throws Exception {
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var source = source();
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                     RunOptions.epochs(1))) {
            source.failAdvance = true;
            assertThrows(IllegalStateException.class, runner::run);
            RunSnapshot failed = runner.snapshot();
            assertEquals(RunPhase.FAILED, failed.phase());
            assertEquals(1, failed.progress().completedBatches());
            assertEquals(2, failed.progress().completedExamples());
            assertEquals(0, failed.position());
            assertEquals(0, failed.progress().epochLossCount());
            assertEquals(0, source.position);
            assertThrows(IllegalStateException.class, runner::checkpoint);
            assertThrows(IllegalStateException.class, runner::modelArtifact);
            assertThrows(IllegalStateException.class, runner::inferenceArtifact);
        }
    }

    @Test
    void readbackFailureDoesNotUndoSuccessfulAcknowledgementOrInventALoss() throws Exception {
        var trace = new TraceStatistics();
        DeviceRuntime runtime = XlaBackend.open(trace.context());
        try (var source = source();
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                     RunOptions.epochs(1))) {
            source.onAdvance = runtime::close;
            assertThrows(IllegalStateException.class, runner::run);
            RunSnapshot failed = runner.snapshot();
            assertEquals(RunPhase.FAILED, failed.phase());
            assertEquals(1, source.advances);
            assertEquals(1, failed.position());
            assertEquals(1, failed.progress().completedBatches());
            assertEquals(2, failed.progress().completedExamples());
            assertTrue(failed.progress().lastLoss().isEmpty());
            assertEquals(0, failed.progress().epochLossCount());
        } finally {
            runtime.close();
        }
    }

    @Test
    void nonfiniteLossesRemainObservedDataAndPureLowLossesDecodeWithoutHostConversion() throws Exception {
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context());
             var source = new MemorySource(List.of(batch(Double.POSITIVE_INFINITY, 0, 1), batch(0, 0, 1)));
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                     RunOptions.epochs(1))) {
            runner.run();
            assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            assertEquals(2, runner.snapshot().progress().completedBatches());
            assertEquals(2, runner.snapshot().progress().epochLossCount());
            assertTrue(Double.isNaN(runner.snapshot().progress().lastLoss().orElseThrow()));
            assertTrue(Double.isNaN(runner.snapshot().progress().epochLossSum()));
            RunCheckpoint saved = runner.checkpoint();
            Path path = directory.resolve("nonfinite.run");
            RunFiles.save(path, saved);
            assertTrue(Double.isNaN(RunFiles.load(path).progress().epochLossSum()));
        }
        for (PrecisionPolicy precision : List.of(PrecisionPolicy.FLOAT16, PrecisionPolicy.BFLOAT16)) {
            var lowTrace = new TraceStatistics();
            var descriptor = new TensorDescriptor(precision.parameterType(), Shape.scalar());
            TrainingBatch batch = new TrainingBatch(List.of(host(descriptor, 3), host(descriptor, 0)), 1);
            try (var runtime = XlaBackend.open(lowTrace.context());
                 var source = new MemorySource(List.of(batch));
                 var runner = TrainingRunner.create(Execution.on(runtime, lowTrace.context()), artifact(runtime, precision), source, null,
                         RunOptions.epochs(1))) {
                runner.run();
                assertEquals(36, runner.snapshot().progress().lastLoss().orElseThrow());
                assertEquals(36, runner.snapshot().progress().epochLossSum());
                assertEquals(1, runner.snapshot().progress().epochLossCount());
                assertEquals(-.25, read(runner.modelArtifact().state().data(WEIGHT).toArray(JAVA_BYTE),
                        precision.parameterType()));
            }
        }
    }

    @Test
    void noTransientInputsStillCommitRealStateAndLoss() throws Exception {
        Tensor p = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, SCALAR)));
        var initial = StateSnapshot.of(schema, Map.of(WEIGHT, encode(DataType.FLOAT64, 2)));
        var step = TrainingStep.capture(new TrainingRequest(p.mul(p), List.of(), schema, Map.of(WEIGHT, p),
                List.of(WEIGHT)), new Sgd(RATE));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(p)).withInputs(List.of(p)),
                schema, Map.of(WEIGHT, p), Map.of());
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context());
             var compiled = Execution.on(runtime).training(step).initialState(initial).inference(inference).compile();
             var source = new MemorySource(List.of(new TrainingBatch(List.of(), 1)));
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), compiled.artifact(), source, null, RunOptions.epochs(1))) {
            runner.run();
            assertEquals(4, runner.snapshot().progress().lastLoss().orElseThrow());
            assertEquals(1.75, scalar(runner.modelArtifact().state(), WEIGHT));
            assertEquals(1, source.advances);
        }
    }

    @Test
    void resumeValidatesAllMetadataBeforeMutatingSourceAndCompletedBoundaryIsStable() throws Exception {
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var source = source();
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                     RunOptions.epochs(1))) {
            runner.run();
            RunCheckpoint complete = runner.checkpoint();
            try (var fresh = source(); var resumed = TrainingRunner.resume(Execution.on(runtime, trace.context()), complete, fresh, null)) {
                assertEquals(1, fresh.signatureReads);
                long executions = stats(trace, TracePhase.EXECUTE).count();
                resumed.run();
                assertEquals(RunPhase.COMPLETED, resumed.snapshot().phase());
                assertEquals(executions, stats(trace, TracePhase.EXECUTE).count());
                assertSnapshot(complete.model().state(), resumed.modelArtifact().state());
            }
            try (var fresh = source()) {
                var invalid = new RunCheckpoint(complete.model(), complete.options(), complete.source(),
                        new RunProgress(0, complete.progress().completedExamples(), 0,
                                complete.progress().lastLoss(), complete.progress().epochLossSum(), 3));
                assertThrows(IllegalArgumentException.class, () -> TrainingRunner.resume(Execution.on(runtime, trace.context()), invalid, fresh, null));
                assertEquals(0, fresh.restores);
                assertEquals(0, fresh.position);
            }
            try (var wrong = new MemorySource(List.of(new TrainingBatch(List.of(host(SCALAR, 1)), 10),
                    new TrainingBatch(List.of(host(SCALAR, 2)), 0),
                    new TrainingBatch(List.of(host(SCALAR, 3)), 0)))) {
                var unsupported = assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(
                        Execution.on(runtime, trace.context()), complete.model(), wrong, null, RunOptions.epochs(1).accumulationSteps(2)));
                assertTrue(unsupported.getMessage().contains("gradient accumulation"), unsupported::getMessage);
                assertThrows(IllegalArgumentException.class, () -> TrainingRunner.resume(Execution.on(runtime, trace.context()), complete, wrong, null));
                assertEquals(0, wrong.restores);
            }
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(Execution.on(runtime, trace.context()), complete.model(), source, null,
                    RunOptions.epochs(1)));
            try (var fresh = source()) {
                assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(Execution.on(runtime, trace.context()), complete.model(), fresh, null,
                        RunOptions.epochs(Long.MAX_VALUE)));
            }
        }
    }

    @Test
    void interruptWhilePausedRequestsCooperativeStopAndRestoresInterruptFlag() throws Exception {
        var reference = new AtomicReference<TrainingRunner>();
        var workerFailure = new AtomicReference<Throwable>();
        var ready = new CountDownLatch(1);
        Thread worker = Thread.ofPlatform().start(() -> {
            var trace = new TraceStatistics();
            try (var runtime = XlaBackend.open(trace.context()); var source = source();
                 var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                         RunOptions.epochs(1))) {
                runner.requestPause();
                reference.set(runner);
                ready.countDown();
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                assertTrue(Thread.currentThread().isInterrupted());
                assertEquals(0, source.advances);
                assertEquals(0, source.peeks);
            } catch (Throwable error) {
                workerFailure.set(error);
            } finally {
                ready.countDown();
            }
        });
        try {
            assertTrue(ready.await(30, TimeUnit.SECONDS));
            assertNull(workerFailure.get());
            awaitPhase(reference.get(), RunPhase.PAUSED);
            worker.interrupt();
            worker.join(30_000);
            assertFalse(worker.isAlive());
            assertNull(workerFailure.get());
        } finally {
            TrainingRunner runner = reference.get();
            if (runner != null) runner.requestStop();
            worker.join(30_000);
        }
    }

    @Test
    void fatalFailureRethrowsAndSettlesPendingCommandsWithBoundedDetachedDiagnostic() throws Exception {
        var trace = new TraceStatistics();
        var pending = new AtomicReference<CompletableFuture<Path>>();
        var fatal = new AssertionError("native owner failure ".repeat(200));
        try (var runtime = XlaBackend.open(trace.context()); var source = source();
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                     RunOptions.epochs(1))) {
            source.onPeek = () -> {
                pending.set(runner.saveRun(directory.resolve("fatal.run")));
                throw fatal;
            };
            assertSame(fatal, assertThrows(AssertionError.class, runner::run));
            assertEquals(RunPhase.FAILED, runner.snapshot().phase());
            assertTrue(runner.snapshot().failure().orElseThrow().length() <= 1024);
            assertTrue(pending.get().isCompletedExceptionally());
            assertEquals(0, runner.checkpoint().progress().completedBatches());
            assertEquals(0, source.advances);
        }
    }

    @Test
    void sequentialCloseMayMoveThreadsAfterRunWithoutClosingBorrowedOwners() throws Exception {
        var trace = new TraceStatistics();
        var failure = new AtomicReference<Throwable>();
        try (var runtime = XlaBackend.open(trace.context()); var source = source()) {
            var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), artifact(runtime, PrecisionPolicy.FLOAT64), source, null,
                    RunOptions.epochs(1));
            try {
                runner.run();
                Thread closer = Thread.ofPlatform().start(() -> {
                    try { runner.close(); }
                    catch (Throwable error) { failure.set(error); }
                });
                closer.join(30_000);
                assertFalse(closer.isAlive());
                assertNull(failure.get());
                assertEquals(RunPhase.CLOSED, runner.snapshot().phase());
                assertFalse(runtime.isClosed());
                assertFalse(source.closed);
                assertEquals(3, source.position);
            } finally {
                runner.close();
            }
        }
    }

    private static Tensor squaredError(Tensor prediction, Tensor target) {
        Tensor error = prediction.sub(target);
        return error.mul(error);
    }

    private static RunCheckpoint initialCheckpoint(DeviceRuntime runtime, BatchSource source) {
        return new RunCheckpoint(artifact(runtime, PrecisionPolicy.FLOAT64), RunOptions.epochs(1), source.snapshot(),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0));
    }

    private static ModelArtifact artifact(DeviceRuntime runtime, PrecisionPolicy precision) {
        Model model = model(precision);
        try (var session = Execution.on(runtime).training(model).objective(model.outputDescriptor(), (prediction, target) -> {
            Tensor error = prediction.sub(target);
            return error.mul(error);
        }).optimizer(new Sgd(RATE)).compile()) {
            return session.artifact();
        }
    }

    private static ModelArtifact adamArtifact(DeviceRuntime runtime) {
        Model model = model(PrecisionPolicy.FLOAT64);
        try (var session = Execution.on(runtime).training(model).objective(SCALAR, (prediction, target) -> {
            Tensor error = prediction.sub(target);
            return error.mul(error);
        }).optimizer(new AdamW(.05, .7, .8, .01, .1))
                .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile()) {
            return session.artifact();
        }
    }

    private static Model model(PrecisionPolicy precision) {
        var descriptor = new TensorDescriptor(precision.parameterType(), Shape.scalar());
        Tensor p = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, descriptor)));
        return Model.define(precision, List.of(descriptor), schema, Map.of(WEIGHT, p),
                StateSnapshot.of(schema, Map.of(WEIGHT, encode(precision.parameterType(), 2))),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get(WEIGHT))));
    }

    private static MemorySource source() {
        return new MemorySource(List.of(batch(1, 0, 2), batch(.5, 1, 3), batch(1.5, -.5, 5)));
    }

    private static TrainingBatch batch(double x, double y, long examples) {
        return new TrainingBatch(List.of(HostValue.doubles(Shape.scalar(), x), HostValue.doubles(Shape.scalar(), y)), examples);
    }

    private record Oracle(double weight, double lastLoss, double lastEpochSum) {}
    private static Oracle oracle(int epochs) {
        double weight = 2;
        double loss = 0;
        double sum = 0;
        double[] xs = {1, .5, 1.5};
        double[] ys = {0, 1, -.5};
        for (int epoch = 0; epoch < epochs; epoch++) {
            sum = 0;
            for (int i = 0; i < xs.length; i++) {
                double error = weight * xs[i] - ys[i];
                loss = error * error;
                sum += loss;
                weight -= RATE * 2 * error * xs[i];
            }
        }
        return new Oracle(weight, loss, sum);
    }

    private static void awaitPhase(TrainingRunner runner, RunPhase expected) throws InterruptedException {
        awaitProgress(runner, -1, expected);
    }

    private static void awaitProgress(TrainingRunner runner, long batches, RunPhase phase) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
        for (;;) {
            RunSnapshot snapshot = runner.snapshot();
            if (snapshot.phase() == phase && (batches < 0 || snapshot.progress().completedBatches() == batches)) return;
            if (snapshot.phase() == RunPhase.FAILED || System.nanoTime() >= deadline) {
                fail("Expected " + phase + " at " + batches + " batches, got " + snapshot);
            }
            Thread.sleep(1);
        }
    }

    private static TraceStatistics.PhaseStats stats(TraceStatistics trace, TracePhase phase) {
        return trace.snapshot().stream().filter(stats -> stats.phase() == phase).findFirst().orElseThrow();
    }

    private static HostValue host(TensorDescriptor descriptor, double value) {
        return HostValue.copyOf(descriptor, encode(descriptor.dataType(), value));
    }

    private static byte[] encode(DataType type, double value) {
        var bytes = ByteBuffer.allocate(type.bitWidth() / Byte.SIZE).order(ByteOrder.nativeOrder());
        switch (type) {
            case FLOAT64 -> bytes.putDouble(value);
            case FLOAT32 -> bytes.putFloat((float) value);
            case FLOAT16 -> bytes.putShort(Float16Bits.fromDouble(value));
            case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
            default -> throw new IllegalArgumentException("Unsupported test dtype");
        }
        return bytes.array();
    }

    private static double read(byte[] bytes, DataType type) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        return switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            default -> throw new IllegalArgumentException("Unsupported test dtype");
        };
    }

    private static double scalar(StateSnapshot state, String key) {
        return read(state.data(key).toArray(JAVA_BYTE), DataType.FLOAT64);
    }

    private static long counter(StateSnapshot state, String key) {
        return ByteBuffer.wrap(state.data(key).toArray(JAVA_BYTE)).order(ByteOrder.nativeOrder()).getLong();
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }

    /** Real deterministic owner-confined source, with test-only boundary fault/control injection. */
    private static final class MemorySource implements BatchSource {
        private final Thread owner = Thread.currentThread();
        private final List<TensorDescriptor> descriptors;
        private final long examples;
        private List<TrainingBatch> batches;
        private long epoch;
        private long position;
        private int advances;
        private int signatureReads;
        private int peeks;
        private int restores;
        private boolean closed;
        private boolean failAdvance;
        private Runnable onAdvance = () -> {};
        private Runnable onPeek = () -> {};

        private MemorySource(List<TrainingBatch> batches) {
            this.batches = List.copyOf(batches);
            descriptors = batches.getFirst().inputs().stream().map(HostValue::descriptor).toList();
            examples = batches.stream().mapToLong(TrainingBatch::examples).sum();
        }

        private void access() {
            assertSame(owner, Thread.currentThread(), "Source methods must stay on the numerical owner");
            if (closed) throw new IllegalStateException("Source closed");
        }

        @Override public List<List<TensorDescriptor>> inputSignatures() { access(); signatureReads++; return List.of(descriptors); }
        @Override public long batchesPerEpoch() { access(); return batches.size(); }
        @Override public long examplesPerEpoch() { access(); return examples; }
        @Override public TrainingBatch peek() {
            access();
            peeks++;
            onPeek.run();
            return position == batches.size() ? null : batches.get(Math.toIntExact(position));
        }
        @Override public void advance() {
            access();
            if (failAdvance) throw new IllegalStateException("Injected provider acknowledgement failure");
            if (position == batches.size()) throw new IllegalStateException("No current batch");
            position++;
            advances++;
            onAdvance.run();
        }
        @Override public void nextEpoch() {
            access();
            if (position != batches.size()) throw new IllegalStateException("Epoch incomplete");
            epoch++;
            position = 0;
        }
        @Override public BatchSourceState snapshot() {
            access();
            return new BatchSourceState("runner-test/v1", "fixed-regression-dataset", epoch, position, new byte[]{1});
        }
        @Override public Runnable prepareRestore(BatchSourceState state) {
            access();
            if (!state.kind().equals("runner-test/v1") || !state.identity().equals("fixed-regression-dataset")
                    || state.payload().length != 1 || state.payload()[0] != 1 || state.position() > batches.size()) {
                throw new IllegalArgumentException("Wrong test source state");
            }
            return () -> {
                restores++;
                epoch = state.epoch();
                position = state.position();
            };
        }
        @Override public void close() {
            assertSame(owner, Thread.currentThread());
            closed = true;
        }
    }
}
