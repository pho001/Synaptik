package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.execution.run.RunStage;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static org.junit.jupiter.api.Assertions.*;

public class ProductionRuntimeRegressionTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor VECTOR = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
    private static final DynamicDimension N = new DynamicDimension("N");
    @TempDir Path directory;

    @Test
    void evalOnlySymbolicReadyAndProgressedCheckpointsPreserveTrajectoryAndMetrics() throws Exception {
        Path trainingFile = trainingFile();
        Path validationFile = validationFile();
        Path ready = directory.resolve("ready.synrun");
        Path progressed = directory.resolve("progressed.synrun");
        Fixture fixture = fixture(false, true);
        StateSnapshot expectedState;
        RunSnapshot expected;
        BatchSourceState expectedTraining, expectedValidation;
        try (var runtime = XlaBackend.open(); var training = BatchFiles.open(trainingFile, 31, true);
             var validation = BatchFiles.open(validationFile, 47, true);
             var runner = fixture.builder(Execution.on(runtime)).batches(training).validation(validation)
                     .epochs(3).compileRunner()) {
            assertEquals(RunPhase.READY, runner.snapshot().phase());
            RunCheckpoints.save(ready, runner.checkpoint());
            runner.run();
            expectedState = runner.modelArtifact().state();
            expected = runner.snapshot();
            expectedTraining = training.snapshot();
            expectedValidation = validation.snapshot();
            assertEquals(-.25, expectedState.data("p").get(JAVA_DOUBLE_UNALIGNED, 0));
            assertEquals(-.75, expected.metrics().lastEpoch().orElseThrow().validation().orElseThrow()
                    .totals().getFirst().value().orElseThrow());
        }
        try (var runtime = XlaBackend.open(); var training = BatchFiles.open(trainingFile, 31, true);
             var validation = new HookSource(BatchFiles.open(validationFile, 47, true));
             var runner = fixture.builder(Execution.on(runtime)).batches(training).validation(validation)
                     .epochs(3).compileRunner()) {
            validation.onAdvance = runner::requestStop;
            runner.run();
            assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
            assertEquals(RunStage.VALIDATION, runner.snapshot().metrics().stage());
            assertEquals(1, runner.snapshot().metrics().validation().orElseThrow().metrics().observedBatches());
            RunCheckpoints.save(progressed, runner.checkpoint());
        }
        for (Path saved : List.of(ready, progressed)) {
            var checkpoint = RunCheckpoints.load(saved);
            var trace = new RunTrace();
            try (var runtime = XlaBackend.open(trace.context()); var training = BatchFiles.open(trainingFile, -1, false);
                 var validation = BatchFiles.open(validationFile, -2, false);
                 var runner = TrainingRunner.resume(runtime, checkpoint, training, validation, trace)) {
                assertState(checkpoint.model().state(), runner.modelArtifact().state());
                assertEquals(checkpoint.progress(), runner.snapshot().progress());
                assertEquals(checkpoint.metrics(), runner.snapshot().metrics());
                runner.run();
                assertTrajectory(expectedState, expected, expectedTraining, expectedValidation,
                        runner, training, validation);
                assertEquals(0, count(trace, TracePhase.CAPTURE), "Resume must use frozen graphs, not recapture");
            }
        }
        // Artifact-backed fresh runners must use the same admission policy as checkpoint resume.
        try (var runtime = XlaBackend.open(); var training = BatchFiles.open(trainingFile, 31, true);
             var validation = BatchFiles.open(validationFile, 47, true);
             var runner = TrainingRunner.create(runtime, RunCheckpoints.load(ready).model(), training, validation,
                     RunOptions.epochs(3), new RunTrace())) {
            runner.run();
            assertTrajectory(expectedState, expected, expectedTraining, expectedValidation,
                    runner, training, validation);
        }
    }

    @Test
    void inferenceOnlySymbolicGraphsAreAdmittedAndResumableWithOneSourceSignature() throws Exception {
        Path data = trainingFile();
        Path saved = directory.resolve("inference-only.synrun");
        Fixture fixture = fixture(true, false);
        StateSnapshot expected;
        try (var runtime = XlaBackend.open(); var training = BatchFiles.open(data);
             var runner = fixture.builder(Execution.on(runtime)).batches(training).epochs(1).compileRunner()) {
            RunCheckpoints.save(saved, runner.checkpoint());
            runner.run();
            expected = runner.modelArtifact().state();
        }
        try (var runtime = XlaBackend.open(); var training = BatchFiles.open(data);
             var runner = TrainingRunner.resume(runtime, RunCheckpoints.load(saved), training, new RunTrace())) {
            runner.run();
            assertState(expected, runner.modelArtifact().state());
            try (var inference = Execution.on(runtime).load(runner.inferenceArtifact()).polymorphic().compileInference()) {
                assertArrayEquals(new double[]{2.5, 5}, inference.run(List.of(HostValue.doubles(Shape.of(2), 2, 4)))
                        .getFirst().data().toArray(JAVA_DOUBLE_UNALIGNED));
            }
        }
    }

    @Test
    void explicitBindingsAndStaticGraphsKeepEagerCompilationAndNeverRetrace() throws Exception {
        Path trainingFile = trainingFile();
        Path validationFile = validationFile();
        for (boolean symbolic : new boolean[]{false, true}) {
            var trace = new RunTrace();
            Path saved = directory.resolve("fixed-" + symbolic + ".synrun");
            Fixture fixture = fixture(symbolic, symbolic);
            try (var runtime = XlaBackend.open(trace.context()); var training = BatchFiles.open(trainingFile);
                 var validation = BatchFiles.open(validationFile);
                 var runner = fixture.builder(Execution.on(runtime, trace.context()))
                         .shapes(symbolic ? new ShapeBindings(Map.of(N, 1L)) : ShapeBindings.empty())
                         .batches(training).validation(validation).epochs(1).compileRunner()) {
                long compiled = count(trace, TracePhase.COMPILE);
                assertTrue(compiled > 0, "Fully bound runners must retain eager compilation");
                long captures = count(trace, TracePhase.CAPTURE);
                RunCheckpoints.save(saved, runner.checkpoint());
                runner.run();
                assertEquals(compiled, count(trace, TracePhase.COMPILE));
                assertEquals(captures, count(trace, TracePhase.CAPTURE));
            }
            var resumedTrace = new RunTrace();
            try (var runtime = XlaBackend.open(resumedTrace.context()); var training = BatchFiles.open(trainingFile);
                 var validation = BatchFiles.open(validationFile);
                 var runner = TrainingRunner.resume(runtime, RunCheckpoints.load(saved), training, validation, resumedTrace)) {
                long compiled = count(resumedTrace, TracePhase.COMPILE);
                assertTrue(compiled > 0);
                runner.run();
                assertEquals(compiled, count(resumedTrace, TracePhase.COMPILE));
                assertEquals(0, count(resumedTrace, TracePhase.CAPTURE));
            }
        }
    }

    @Test
    void crossedRuntimeInputsAreRejectedWithoutDeadlockingOrPoisoningOwnedResources() throws Exception {
        Path log = directory.resolve("crossed-runtime.log");
        Process process = new ProcessBuilder(Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "--enable-native-access=ALL-UNNAMED", "-cp", subprocessClassPath(), CrossedRuntimeProbe.class.getName())
                .redirectErrorStream(true).redirectOutput(log.toFile()).start();
        try {
            assertTrue(process.waitFor(180, TimeUnit.SECONDS), "Crossed-runtime probe timed out");
            assertEquals(0, process.exitValue(), () -> {
                try { return Files.readString(log); }
                catch (IOException failure) { return failure.toString(); }
            });
        } finally {
            if (process.isAlive()) {
                process.destroyForcibly();
                assertTrue(process.waitFor(10, TimeUnit.SECONDS), "Could not terminate isolated probe");
            }
        }
    }

    private static String subprocessClassPath() throws Exception {
        var paths = new LinkedHashSet<>(Arrays.asList(System.getProperty("java.class.path").split(File.pathSeparator)));
        // Gradle's worker puts the actual test runtime on its context class loader, not java.class.path.
        for (ClassLoader loader = ProductionRuntimeRegressionTest.class.getClassLoader(); loader != null; loader = loader.getParent()) {
            if (loader instanceof URLClassLoader urls) {
                for (var url : urls.getURLs()) if (url.getProtocol().equals("file")) paths.add(Path.of(url.toURI()).toString());
            }
        }
        return String.join(File.pathSeparator, paths);
    }

    private Path trainingFile() throws IOException {
        Path file = directory.resolve("training.batches");
        BatchFiles.save(file, List.of(batch(1), batch(3), batch(2)));
        return file;
    }

    private Path validationFile() throws IOException {
        Path file = directory.resolve("validation.batches");
        BatchFiles.save(file, List.of(batch(2), batch(4)));
        return file;
    }

    private static TrainingBatch batch(double value) {
        return new TrainingBatch(List.of(HostValue.doubles(Shape.of(1), value)), 1);
    }

    private static Fixture fixture(boolean dynamicInference, boolean dynamicEvaluation) {
        Tensor p = Tensor.input(SCALAR);
        Tensor x = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, SCALAR)));
        var request = new TrainingRequest(p.mul(x.sum()), List.of(x), schema, Map.of("p", p), List.of("p"))
                .withMetrics(Map.of("prediction", MetricValue.mean(p.mul(x))));
        var step = TrainingStep.sgd(request, new Sgd(.125));
        Tensor inferenceInput = dynamicInference ? Tensor.input(DataType.FLOAT64, Shape.ofDimensions(N)) : x;
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(p.mul(inferenceInput)))
                .withInputs(List.of(inferenceInput, p)), schema, Map.of("p", p), Map.of());
        Tensor evaluationInput = Tensor.input(DataType.FLOAT64,
                dynamicEvaluation ? Shape.ofDimensions(N) : Shape.of(1));
        var metric = MetricValue.mean(p.mul(evaluationInput));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(metric.total(), metric.count()))
                .withInputs(List.of(evaluationInput, p)), schema, Map.of("p", p), Map.of());
        return new Fixture(step, inference, new EvaluationProgram(graph, List.of("prediction")),
                StateSnapshot.of(schema, Map.of("p", HostValue.doubles(Shape.scalar(), 2).data().toArray(JAVA_BYTE))));
    }

    private record Fixture(TrainingStep step, StatefulGraph inference, EvaluationProgram evaluation, StateSnapshot initial) {
        TrainingBuilder builder(Execution execution) {
            return execution.training(step).initialState(initial).inference(inference).evaluation(evaluation);
        }
    }

    private static long count(RunTrace trace, TracePhase phase) {
        return trace.snapshot().stream().filter(stats -> stats.phase() == phase).findFirst().orElseThrow().count();
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }

    private static void assertTrajectory(StateSnapshot expectedState, RunSnapshot expected,
                                         BatchSourceState expectedTraining, BatchSourceState expectedValidation,
                                         TrainingRunner runner, BatchSource training, BatchSource validation) {
        assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
        assertState(expectedState, runner.modelArtifact().state());
        assertEquals(expectedTraining, training.snapshot());
        assertEquals(expectedValidation, validation.snapshot());
        assertEquals(expected.progress().completedBatches(), runner.snapshot().progress().completedBatches());
        assertEquals(expected.progress().completedExamples(), runner.snapshot().progress().completedExamples());
        assertEquals(expected.progress().lastLoss(), runner.snapshot().progress().lastLoss());
        assertEquals(expected.progress().epochLossSum(), runner.snapshot().progress().epochLossSum());
        assertEquals(expected.progress().epochLossCount(), runner.snapshot().progress().epochLossCount());
        assertEquals(expected.metrics().training(), runner.snapshot().metrics().training());
        assertEquals(expected.metrics().validation().orElseThrow().metrics(),
                runner.snapshot().metrics().validation().orElseThrow().metrics());
        assertEquals(expected.metrics().lastEpoch(), runner.snapshot().metrics().lastEpoch());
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

    /** A regression must terminate its own JVM, never strand deadlocked threads in the suite worker. */
    public static final class CrossedRuntimeProbe {
        public static void main(String[] args) throws Exception {
            for (boolean polymorphic : new boolean[]{false, true}) {
                Fixture fixture = fixture(false, false);
                try (var firstRuntime = XlaBackend.open(); var secondRuntime = XlaBackend.open();
                     var first = configured(fixture, firstRuntime, polymorphic).compile();
                     var second = configured(fixture, secondRuntime, polymorphic).compile();
                     var firstInput = firstRuntime.upload(VECTOR, HostValue.doubles(Shape.of(1), 1).data());
                     var secondInput = secondRuntime.upload(VECTOR, HostValue.doubles(Shape.of(1), 1).data());
                     var firstInference = configuredInference(first, polymorphic).compileInference();
                     var secondInference = configuredInference(second, polymorphic).compileInference()) {
                    StateSnapshot firstState = first.snapshot(), secondState = second.snapshot();
                    crossed(firstRuntime, secondRuntime,
                            () -> { try (var ignored = first.step(List.of(secondInput))) {} },
                            () -> { try (var ignored = second.step(List.of(firstInput))) {} });
                    crossed(firstRuntime, secondRuntime,
                            () -> { try (var ignored = first.evaluate(List.of(secondInput))) {} },
                            () -> { try (var ignored = second.evaluate(List.of(firstInput))) {} });
                    crossed(firstRuntime, secondRuntime,
                            () -> { try (var ignored = first.infer(List.of(secondInput))) {} },
                            () -> { try (var ignored = second.infer(List.of(firstInput))) {} });
                    crossed(firstRuntime, secondRuntime,
                            () -> { try (var ignored = firstInference.infer(List.of(secondInput))) {} },
                            () -> { try (var ignored = secondInference.infer(List.of(firstInput))) {} });
                    assertState(firstState, first.snapshot());
                    assertState(secondState, second.snapshot());
                    assertEquals(0, first.stateVersion());
                    assertEquals(0, second.stateVersion());
                    try (var closed = firstRuntime.upload(VECTOR, HostValue.doubles(Shape.of(1), 1).data())) {
                        closed.close();
                        assertThrows(IllegalStateException.class, () -> first.step(List.of(closed)));
                        assertThrows(IllegalStateException.class, () -> first.evaluate(List.of(closed)));
                        assertThrows(IllegalStateException.class, () -> first.infer(List.of(closed)));
                        assertThrows(IllegalStateException.class, () -> firstInference.infer(List.of(closed)));
                    }
                    try (var prediction = firstInference.infer(List.of(firstInput));
                         var evaluation = first.evaluate(List.of(firstInput));
                         var firstStep = first.step(List.of(firstInput));
                         var secondStep = second.step(List.of(secondInput))) {
                        assertEquals(2, java.lang.foreign.MemorySegment.ofArray(prediction.outputs().getFirst().toHost())
                                .get(JAVA_DOUBLE_UNALIGNED, 0));
                        assertEquals(2, java.lang.foreign.MemorySegment.ofArray(evaluation.outputs().getFirst().toHost())
                                .get(JAVA_DOUBLE_UNALIGNED, 0));
                        assertEquals(2, java.lang.foreign.MemorySegment.ofArray(firstStep.loss().toHost()).get(JAVA_DOUBLE_UNALIGNED, 0));
                        assertEquals(2, java.lang.foreign.MemorySegment.ofArray(secondStep.loss().toHost()).get(JAVA_DOUBLE_UNALIGNED, 0));
                    }
                    assertEquals(1.875, first.modelSnapshot().data("p").get(JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(1.875, second.modelSnapshot().data("p").get(JAVA_DOUBLE_UNALIGNED, 0));
                }
            }
        }

        private static TrainingBuilder configured(Fixture fixture, DeviceRuntime runtime, boolean polymorphic) {
            var builder = fixture.builder(Execution.on(runtime));
            return polymorphic ? builder.polymorphic() : builder;
        }

        private static ArtifactBuilder configuredInference(TrainingSession session, boolean polymorphic) {
            var builder = Execution.on(session.runtime()).load(session.inferenceArtifact());
            return polymorphic ? builder.polymorphic() : builder;
        }

        private static void crossed(DeviceRuntime firstRuntime, DeviceRuntime secondRuntime, Runnable first, Runnable second)
                throws InterruptedException {
            var barrier = new CyclicBarrier(2);
            var rejected = new AtomicInteger();
            var failure = new AtomicReference<Throwable>();
            Thread left = worker(firstRuntime, barrier, first, rejected, failure);
            Thread right = worker(secondRuntime, barrier, second, rejected, failure);
            left.start(); right.start();
            left.join(10_000); right.join(10_000);
            if (left.isAlive() || right.isAlive()) {
                System.err.println("Crossed-runtime admission stalled; monitor cycle: "
                        + Arrays.toString(ManagementFactory.getThreadMXBean().findDeadlockedThreads()));
                // Closing a runtime could itself block on the stuck monitors. Terminate this isolated JVM instead.
                Runtime.getRuntime().halt(2);
            }
            if (failure.get() != null) throw new AssertionError("Unexpected admission failure", failure.get());
            assertEquals(2, rejected.get(), "Both foreign buffers must be rejected");
        }

        private static Thread worker(DeviceRuntime runtime, CyclicBarrier barrier, Runnable action,
                                     AtomicInteger rejected, AtomicReference<Throwable> failure) {
            return Thread.ofPlatform().daemon(true).unstarted(() -> {
                try {
                    synchronized (runtime) {
                        // Neither call can reach foreign-buffer liveness until both own monitors are held.
                        barrier.await(5, TimeUnit.SECONDS);
                        try {
                            action.run();
                            throw new AssertionError("Foreign input was accepted");
                        } catch (IllegalArgumentException expected) {
                            rejected.incrementAndGet();
                        }
                    }
                } catch (Throwable unexpected) {
                    failure.compareAndSet(null, unexpected);
                }
            });
        }
    }
}
