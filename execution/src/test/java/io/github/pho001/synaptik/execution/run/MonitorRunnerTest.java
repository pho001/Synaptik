package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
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
        Path bestPath = directory.resolve("best.synmodel");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(2).saveBest(bestPath));
        ModelArtifact initial;
        RunCheckpoint last;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation())) {
            initial = initial(runtime);
            try (var runner = TrainingRunner.create(Execution.on(runtime), initial, train, val, options)) {
                runner.run();
                last = runner.checkpoint();
                assertStopped(last, runner.snapshot(), 2, .84375);
            }
        }
        var best = RunFiles.load(bestPath);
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
             var runner = TrainingRunner.resume(Execution.on(runtime), best, train, val)) {
            runner.run();
            var resumed = runner.checkpoint();
            assertStopped(resumed, runner.snapshot(), 2, .84375);
            assertState(last.model().state(), resumed.model().state());
            assertEquals(last.source(), resumed.source());
            assertEquals(last.validationSource(), resumed.validationSource());
            assertEquals(last.metrics().monitor(), resumed.metrics().monitor());
        }
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), last, train, val)) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            assertEquals(last.progress().completedBatches(), runner.snapshot().progress().completedBatches());
        }
    }

    @Test
    void minDeltaComparesAgainstBestAndOnlyRealImprovementResetsPatience() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("threshold-best.synmodel");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.minimize("score").minDelta(.8).patience(2).saveBest(bestPath));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, options)) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 4, .474609375);
            var best = RunFiles.load(bestPath);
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
            Path saved = directory.resolve("pending-" + position + ".synmodel");
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train());
                 var val = new HookSource(BatchFiles.open(data.validation()));
                 var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, options)) {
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
                RunFiles.save(saved, pending);
            }
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(saved), train, val)) {
                runner.run();
                assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            }
        }
    }

    @Test
    void failedBestPublicationSurvivesSavingLatestBeforeClosing() throws Exception {
        Data data = data();
        Path parent = directory.resolve("not-a-directory");
        Files.writeString(parent, "keep existing data");
        Path bestPath = parent.resolve("best.synmodel"), latest = directory.resolve("latest.synmodel");
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(2).saveBest(bestPath));
        RunCheckpoint pending;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, options)) {
            assertThrows(IOException.class, runner::run);
            assertEquals(RunPhase.FAILED, runner.snapshot().phase());
            pending = runner.checkpoint();
            assertEquals(0, pending.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
            assertEquals(0, pending.metrics().lastEpoch().orElseThrow().epoch());
            assertEquals(1, pending.progress().completedBatches());
            assertEquals(1.5, weight(pending.model().state()));
            assertEquals("keep existing data", Files.readString(parent));
            RunFiles.save(latest, pending);
        }
        Files.delete(parent);
        Files.createDirectory(parent);
        assertFalse(Files.exists(bestPath));

        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(latest), train, val)) {
            runner.run();
            assertStopped(runner.checkpoint(), runner.snapshot(), 2, .84375);
            var best = RunFiles.load(bestPath);
            assertEquals(pending.source(), best.source());
            assertEquals(pending.validationSource(), best.validationSource());
            assertEquals(pending.metrics(), best.metrics());
            assertEquals(pending.progress(), best.progress());
            assertEquals(1.5, weight(best.model().state()));
            assertTrue(best.publication().pendingBestSave().isEmpty());
            assertTrue(runner.checkpoint().publication().pendingBestSave().isEmpty());
        }
    }

    @Test
    void savedPendingBestCopyCannotRetryOverAnAdvancedOriginal() throws Exception {
        var data = data();
        var best = Files.createDirectory(directory.resolve("best.synmodel"));
        var policy = ValidationMonitor.minimize("score").saveBest(best);
        var plan = RunOptions.epochs(1).monitor(policy);
        try (var runtime = XlaBackend.open()) {
            RunCheckpoint pending;
            try (var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, plan)) {
                assertThrows(IOException.class, runner::run);
                pending = runner.checkpoint();
            }
            assertTrue(pending.publication().pendingBestSave().orElseThrow().expectedVersion().isEmpty());
            Files.delete(best);
            RunFiles.save(best, pending);
            var opening = RunFiles.load(best);
            var expected = Artifacts.versionToken(best);
            var sibling = directory.resolve("pending-copy.synmodel");
            RunFiles.save(sibling, opening);
            var copy = RunFiles.load(sibling);
            assertEquals(expected, copy.publication().pendingBestSave().orElseThrow().expectedVersion().orElseThrow());

            try (var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.resume(Execution.on(runtime), opening, train, val)) {
                runner.retryBestSave();
            }
            var winner = Artifacts.versionToken(best);
            assertNotEquals(expected, winner);
            try (var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.resume(Execution.on(runtime), copy, train, val)) {
                var conflict = assertThrows(IOException.class, runner::retryBestSave);
                assertTrue(conflict.getMessage().contains("changed on disk"), conflict::getMessage);
            }
            assertEquals(winner, Artifacts.versionToken(best));
        }
    }

    @Test
    void pathLoadedContendersCannotReplaceAnAdvancedBest() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("best.synmodel");
        var firstPlan = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("score").saveBest(bestPath));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, firstPlan)) {
            runner.run();
        }

        String initialVersion = Artifacts.versionToken(bestPath);
        Path alias = Files.createLink(directory.resolve("alias.synmodel"), bestPath);
        var plan = RunOptions.epochs(3).monitor(firstPlan.monitor().orElseThrow());
        var first = RunFiles.load(bestPath).withOptions(plan);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), first, train, val)) {
            runner.run();
            // The second improvement must use the token issued for the first improvement.
            assertEquals(2, RunFiles.load(bestPath).metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
            assertTrue(runner.checkpoint().publication().pendingBestSave().isEmpty());
        }

        String winner = Artifacts.versionToken(bestPath);
        assertEquals(initialVersion, Artifacts.versionToken(alias));
        // A later reader sees only the old inode. Files.isSameFile can no longer identify the opened best.
        var detached = RunFiles.decode(Artifacts.load(alias)).orElseThrow().withOptions(plan);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), detached, train, val)) {
            var before = train.snapshot();
            var exportFailure = assertThrows(IllegalStateException.class, runner::checkpoint);
            assertTrue(exportFailure.getMessage().contains("exact document version"), exportFailure::getMessage);
            var failure = assertThrows(IllegalStateException.class, runner::run);
            assertTrue(failure.getMessage().contains("exact document version"), failure::getMessage);
            assertEquals(before, train.snapshot());
        }
        var second = RunFiles.load(alias, RunCheckpointLimits.defaults()).withOptions(plan);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), second, train, val)) {
            var failure = assertThrows(IOException.class, runner::run);
            assertTrue(failure.getMessage().contains("changed on disk"), failure::getMessage);
            var pending = runner.checkpoint();
            assertEquals(2, pending.progress().completedBatches());
            assertEquals(initialVersion, pending.publication().pendingBestSave().orElseThrow().expectedVersion().orElseThrow());
            var monitor = pending.options().monitor().orElseThrow();
            var moved = pending.withOptions(pending.options().monitor(monitor.saveBest(directory.resolve("other.synmodel"))));
            assertTrue(moved.publication().pendingBestSave().orElseThrow().expectedVersion().isEmpty());
        }
        assertEquals(winner, Artifacts.versionToken(bestPath));
    }

    @Test
    void ordinaryLatestRetainsTheLastPublishedBestVersionAcrossResume() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("best.synmodel");
        Path latestPath = Files.createDirectory(directory.resolve("latest")).resolve("latest.synmodel");
        var policy = ValidationMonitor.minimize("score").saveBest(bestPath);
        var firstPlan = RunOptions.epochs(1).monitor(policy);
        String firstVersion;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, firstPlan)) {
            runner.configuration(Map.of("policy.best-checkpoint", "@/best.synmodel"), bestPath);
            runner.run();
            firstVersion = Artifacts.versionToken(bestPath);
            assertTrue(RunFiles.load(bestPath).publication().bestDestinationVersion().isEmpty());
            RunFiles.save(latestPath, runner.checkpoint());
        }

        var extended = RunOptions.epochs(2).monitor(policy);
        var latest = RunFiles.load(latestPath).withOptions(extended);
        assertFalse(latest.publication().publishedBest());
        assertTrue(latest.publication().pendingBestSave().isEmpty());
        assertEquals(firstVersion, latest.publication().bestDestinationVersion().orElseThrow());

        var contender = RunFiles.load(bestPath).withOptions(extended);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), contender, train, val)) {
            runner.configuration(Map.of("owner", "contender"));
            runner.run();
        }
        String winner = Artifacts.versionToken(bestPath);
        assertNotEquals(firstVersion, winner);
        assertEquals(1, RunFiles.load(bestPath).metrics().monitor().orElseThrow().bestEpoch().orElseThrow());

        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), latest, train, val)) {
            var failure = assertThrows(IOException.class, runner::run);
            assertTrue(failure.getMessage().contains("changed on disk"), failure::getMessage);
            assertEquals(firstVersion, runner.checkpoint().publication().pendingBestSave().orElseThrow().expectedVersion().orElseThrow());
        }
        assertEquals(winner, Artifacts.versionToken(bestPath));
    }

    @Test
    void copiesOfPublishedBestCompareTheOriginalVersionEvenAfterRebasing() throws Exception {
        Data data = data();
        Path bestPath = Files.createDirectory(directory.resolve("origin")).resolve("best.synmodel");
        Path copyPath = Files.createDirectories(directory.resolve("copy/deeper")).resolve("copy.synmodel");
        var firstPlan = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("score").saveBest(bestPath));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, firstPlan)) {
            runner.configuration(Map.of("training.data", "@/../" + data.train().getFileName()), bestPath);
            runner.run();
        }

        String original = Artifacts.versionToken(bestPath);
        RunFiles.save(copyPath, RunFiles.load(bestPath));
        var copy = RunFiles.load(copyPath);
        assertNotEquals(original, Artifacts.versionToken(copyPath));
        assertEquals(original, copy.publication().bestDestinationVersion().orElseThrow());
        assertEquals("@/../../" + data.train().getFileName(), copy.configuration().get("training.data"));
        assertTrue(Files.isSameFile(data.train(), RunFiles.resolvePath(copy.configuration(), "training.data", copyPath)));

        var plan = RunOptions.epochs(2).monitor(firstPlan.monitor().orElseThrow());
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), copy.withOptions(plan), train, val)) {
            runner.run();
            assertEquals(1, RunFiles.load(bestPath).metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
        }

        String winner = Artifacts.versionToken(bestPath);
        assertNotEquals(original, winner);
        RunCheckpoint pending;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(copyPath).withOptions(plan), train, val)) {
            var failure = assertThrows(IOException.class, runner::run);
            assertTrue(failure.getMessage().contains("changed on disk"), failure::getMessage);
            pending = runner.checkpoint();
        }
        assertEquals(winner, Artifacts.versionToken(bestPath));

        var retryPath = directory.resolve("retargeted-pending-best.synmodel");
        var redirected = pending.withOptions(plan.monitor(plan.monitor().orElseThrow().saveBest(retryPath)));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), redirected, train, val)) {
            runner.retryBestSave();
            var retried = RunFiles.load(retryPath);
            assertEquals(pending.source(), retried.source());
            assertEquals(pending.metrics(), retried.metrics());
        }
        assertEquals(winner, Artifacts.versionToken(bestPath));
    }

    @Test
    void retargetsTheBestOutputWithoutUsingOrOverwritingItsOldVersion() throws Exception {
        Data data = data();
        Path oldBest = directory.resolve("old-best.synmodel");
        Path newBest = directory.resolve("new-best.synmodel");
        var firstPlan = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("score").saveBest(oldBest));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, firstPlan)) {
            runner.configuration(Map.of("policy.best-checkpoint", "@/old-best.synmodel"), oldBest);
            runner.run();
        }

        String previousVersion = Artifacts.versionToken(oldBest);
        var nextPlan = RunOptions.epochs(2).monitor(firstPlan.monitor().orElseThrow().saveBest(newBest));
        var retained = RunFiles.load(oldBest).withOptions(nextPlan);
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), retained, train, val)) {
            runner.run();
        }
        var best = RunFiles.load(newBest);
        assertTrue(Files.isSameFile(newBest, best.options().monitor().orElseThrow().bestCheckpoint().orElseThrow()));
        assertEquals(1, best.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
        assertEquals(previousVersion, Artifacts.versionToken(oldBest));
    }

    @Test
    void openedBestUsesWholeDocumentCasAndRetainsAuthorizationAcrossItsOwnReplacements() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("best.synmodel"), latest = directory.resolve("stale-latest.synmodel");
        var firstPlan = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("score").saveBest(bestPath));
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, firstPlan)) {
            runner.run();
        }

        var stale = Artifacts.open(bestPath);
        var checkpoint = RunFiles.decode(stale.artifact()).orElseThrow();
        var plan = RunOptions.epochs(3).monitor(firstPlan.monitor().orElseThrow());
        // A second editor changes only the reopen recipe, not the weights, selected programs or cursors.
        String current = Artifacts.replace(bestPath, stale.version(),
                RunFiles.encode(checkpoint.withConfiguration(Map.of("owner", "newer editor"))));
        RunCheckpoint pending;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), checkpoint.withOptions(plan), train, val)) {
            runner.authorizeBestReplacement(stale);
            assertThrows(IOException.class, runner::run);
            pending = runner.checkpoint();
            assertEquals(2, pending.progress().completedBatches());
            assertEquals(1, pending.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
            assertEquals(stale.version(), pending.publication().pendingBestSave().orElseThrow().expectedVersion().orElseThrow());
            RunFiles.save(latest, pending);
        }
        assertEquals(current, Artifacts.open(bestPath).version());

        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(latest), train, val)) {
            assertThrows(IOException.class, runner::run);
            assertEquals(pending.progress(), runner.checkpoint().progress());
            assertEquals(pending.validationSource(), runner.checkpoint().validationSource());
        }
        var opened = Artifacts.open(bestPath);
        assertEquals(current, opened.version());

        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.decode(opened.artifact()).orElseThrow().withOptions(plan),
                     train, val)) {
            runner.authorizeBestReplacement(opened);
            runner.run(); // Both epochs improve, so the second save must use the first save's new token.
            var best = RunFiles.load(bestPath);
            assertEquals(2, best.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
            assertEquals(3, best.progress().completedBatches());
            assertEquals(.84375, weight(best.model().state()));
            assertEquals("newer editor", best.configuration().get("owner"));
            assertTrue(best.publication().pendingBestSave().isEmpty());
        }
    }

    @Test
    void emptyMetricsDoNotConsumePatienceAndNonfiniteMetricsNeverBecomeBest() throws Exception {
        Path trainPath = directory.resolve("finite-train.batches");
        BatchFiles.save(trainPath, List.of(batch(1, 0)));
        for (double input : new double[]{Double.NaN, Double.POSITIVE_INFINITY, 99}) {
            boolean empty = input == 99;
            String name = empty ? "empty" : Double.isNaN(input) ? "nan" : "infinity";
            Path valPath = directory.resolve(name + ".batches"), bestPath = directory.resolve(name + ".synmodel");
            BatchFiles.save(valPath, List.of(batch(input, empty ? 0 : 1)));
            var policy = ValidationMonitor.minimize("score").patience(2).saveBest(bestPath);
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(trainPath); var val = BatchFiles.open(valPath);
                 var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime), train, val, RunOptions.epochs(3).monitor(policy))) {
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
        Path bestPath = directory.resolve("reserved.synmodel");
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation())) {
            var session = Execution.on(runtime).load(initial(runtime)).compileTraining();
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(session, train, null,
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
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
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
