package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.trace.TraceStatistics;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.*;
import static org.junit.jupiter.api.Assertions.*;

class AccumulationRunnerTest {
    @TempDir Path directory;

    @Test
    void sumsMicrobatchGradientsFlushesShortTailAndCachesNativeControls() throws Exception {
        Path data = file("tail", List.of(batch(DataType.FLOAT64, DataType.FLOAT64, 1),
                batch(DataType.FLOAT64, DataType.FLOAT64, 1), batch(DataType.FLOAT64, DataType.FLOAT64, 1),
                batch(DataType.FLOAT64, DataType.FLOAT64, 1), batch(DataType.FLOAT64, DataType.FLOAT64, 1)));
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var source = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), scalar(runtime, PrecisionPolicy.FLOAT64, false), source, null,
                     RunOptions.epochs(1).accumulationSteps(2))) {
            long compiled = stats(trace, TracePhase.COMPILE).count();
            long uploaded = stats(trace, TracePhase.HOST_TO_DEVICE).bytes();
            long downloaded = stats(trace, TracePhase.DEVICE_TO_HOST).bytes();
            runner.run();
            double thirdRate = .125 * (.2 + .8 * .5 * (1 + Math.cos(Math.PI / 18)));
            assertEquals(new AccumulationState(3, 0), runner.snapshot().metrics().accumulation().orElseThrow());
            assertEquals(3, runner.snapshot().metrics().learningRate().orElseThrow().updates());
            assertEquals(5, runner.snapshot().progress().completedBatches());
            assertEquals(compiled, stats(trace, TracePhase.COMPILE).count());
            assertEquals(5 * 16 + 2 * 4, stats(trace, TracePhase.HOST_TO_DEVICE).bytes() - uploaded);
            assertEquals(5 * 4 * 8, stats(trace, TracePhase.DEVICE_TO_HOST).bytes() - downloaded);
            assertEquals(.75 - 1.5 * thirdRate, scalar(runner.modelArtifact().state(), "layers/0/weight"), 1e-13);
        }
    }

    @Test
    void groupedSgdAndCoupledAdamApplyDecayOncePerWindowAndShareScheduledClock() throws Exception {
        var b = batch(DataType.FLOAT64, DataType.FLOAT64, 1);
        Path data = file("groups", List.of(b, b, b, b));
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data)) {
            var model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64).linear(1).build();
            var groups = List.of(new ParameterGroup(List.of("layers/0/weight"), new Sgd(.125, .5, .01, .2, false)),
                    new ParameterGroup(List.of("layers/0/bias"), new Adam(.01, .5, .75, .2, .1)));
            var session = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                    .initialState(model.initialState(Map.of("layers/0/weight", host(DataType.FLOAT64, 2).data().toArray(JAVA_BYTE),
                            "layers/0/bias", host(DataType.FLOAT64, 1).data().toArray(JAVA_BYTE))))
                    .optimizer(new AdamW(.02, .5, .75, .2, .1)).parameterGroups(groups).gradientAccumulation()
                    .learningRate(LearningRateSchedule.warmupCosine(2, 20).minRatio(.2)).compile();
            try (var runner = TrainingRunner.create(session, source, null, RunOptions.epochs(1).accumulationSteps(2))) {
                runner.run();
                double w = 2, bias = 1, momentum = 0, first = 0, second = 0;
                for (int step = 1; step <= 2; step++) {
                    double gradient = 4 * (w + bias);
                    double direction = gradient + .01 * w;
                    momentum = step == 1 ? direction : .5 * momentum + .8 * direction;
                    double coupled = gradient + .1 * bias;
                    first = .5 * first + .5 * coupled;
                    second = .75 * second + .25 * coupled * coupled;
                    double factor = step == 1 ? .5 : 1;
                    w -= .125 * factor * momentum;
                    bias -= .01 * factor * (first / (1 - Math.pow(.5, step)))
                            / (Math.sqrt(second / (1 - Math.pow(.75, step))) + .2);
                }
                var checkpoint = runner.checkpoint();
                assertEquals(w, scalar(checkpoint.model().state(), "layers/0/weight"), 1e-13);
                assertEquals(bias, scalar(checkpoint.model().state(), "layers/0/bias"), 1e-13);
                assertEquals(groups, checkpoint.model().program().training().orElseThrow().parameterGroups());
                assertEquals(new AccumulationState(2, 0), checkpoint.metrics().accumulation().orElseThrow());
                assertEquals(2, checkpoint.metrics().learningRate().orElseThrow().updates());
            }
        }
    }

    @Test
    void pendingCheckpointResumesEveryGroupedOptimizerModelAndRngSlotExactly() throws Exception {
        resumeAfterPartialWindow(3, 5, 3, 6);
    }

    @Test
    void firstMicrobatchAndCompletedPairSurviveTwoReopens() throws Exception {
        resumeAfterPartialWindow(1, 2, 2, 1);
    }

    private void resumeAfterPartialWindow(int epochs, int batches, int window, int updates) throws Exception {
        var b = new TrainingBatch(List.of(HostValue.doubles(Shape.of(2, 1), 1, 3),
                HostValue.doubles(Shape.of(2, 1), 1, 0)), 2);
        Path data = file("pending", java.util.Collections.nCopies(batches, b));
        ModelArtifact initial;
        RunCheckpoint expected;
        var options = RunOptions.epochs(epochs).accumulationSteps(window);
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data, 31, true)) {
            var model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64)
                    .seed(17).linear(1).batchNorm(1, .25, 1).dropout(.25).build();
            try (var session = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                    .optimizer(new AdamW(.02, .5, .75, .2, .1))
                    .parameterGroups(List.of(new ParameterGroup(List.of("layers/0/weight"), new Sgd(.125, .5, .01, .2, false)),
                            new ParameterGroup(List.of("layers/0/bias"), new Adam(.01, .5, .75, .2, .1))))
                    .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).gradientAccumulation()
                    .learningRate(LearningRateSchedule.warmupCosine(3, 12).minRatio(.2)).compile()) {
                initial = session.artifact();
            }
            try (var runner = TrainingRunner.create(Execution.on(runtime), initial, source, null, options)) {
                runner.run();
                expected = runner.checkpoint();
            }
        }
        Path saved = directory.resolve("pending.synmodel");
        try (var runtime = XlaBackend.open(); var source = new Hook(BatchFiles.open(data, 31, true));
             var runner = TrainingRunner.create(Execution.on(runtime), initial, source, null, options)) {
            source.onAdvance = () -> { if (source.snapshot().position() == window - 1) runner.requestStop(); };
            runner.run();
            var checkpoint = runner.checkpoint();
            assertEquals(new AccumulationState(0, window - 1), checkpoint.metrics().accumulation().orElseThrow());
            assertEquals(window - 1, checkpoint.progress().completedBatches());
            RunFiles.save(saved, checkpoint);
        }
        var partial = RunFiles.load(saved);
        assertEquals(new AccumulationState(0, window - 1), partial.metrics().accumulation().orElseThrow());
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data, -19, false);
             var runner = TrainingRunner.resume(Execution.on(runtime), partial, source, null)) {
            runner.run();
            RunFiles.save(saved, runner.checkpoint());
            var actual = RunFiles.load(saved);
            assertState(expected.model().state(), actual.model().state());
            assertEquals(expected.source(), actual.source());
            assertEquals(new AccumulationState(updates, 0), actual.metrics().accumulation().orElseThrow());
            assertEquals(expected.metrics().learningRate(), actual.metrics().learningRate());
        }
    }

    @Test
    void invalidTailPreservesPendingAndDefaultNextRunConsumesItInEveryPrecisionPolicy() throws Exception {
        for (var precision : PrecisionPolicy.values()) {
            DataType input = switch (precision) {
                case FLOAT64 -> DataType.FLOAT64;
                case FLOAT16 -> DataType.FLOAT16;
                case BFLOAT16 -> DataType.BFLOAT16;
                default -> DataType.FLOAT32;
            };
            DataType target = precision.computeType();
            double overflow = target == DataType.FLOAT16 ? 256 : target == DataType.FLOAT64 ? 1e200 : 1e20;
            Path data = file(precision.name(), List.of(batch(input, target, 1), batch(input, target, overflow)));
            Path valid = file(precision.name() + "-valid", List.of(batch(input, target, 1)));
            ModelArtifact pending;
            try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data);
                 var runner = TrainingRunner.create(Execution.on(runtime), scalar(runtime, precision, true), source, null,
                         RunOptions.epochs(1).accumulationSteps(2))) {
                runner.run();
                pending = runner.checkpoint().model();
                assertEquals(new AccumulationState(0, 1), runner.snapshot().metrics().accumulation().orElseThrow(), precision.toString());
                assertEquals(0, runner.snapshot().metrics().learningRate().orElseThrow().updates());
                assertEquals(2, scalar(pending.state(), "layers/0/weight"));
                assertEquals(4, scalar(pending.state(), AccumulationState.gradientState("layers/0/weight")));
                assertEquals(4, scalar(pending.state(), "training/loss_scale/scale"));
                assertEquals(0, pending.state().data("training/loss_scale/finite_steps").get(JAVA_LONG_UNALIGNED, 0));
            }
            try (var runtime = XlaBackend.open(); var source = BatchFiles.open(valid);
                 var runner = TrainingRunner.create(Execution.on(runtime), pending, source, null, RunOptions.epochs(1))) {
                runner.run();
                var state = runner.checkpoint().model().state();
                assertEquals(1.5, scalar(state, "layers/0/weight"), precision.toString());
                assertEquals(new AccumulationState(1, 0), runner.snapshot().metrics().accumulation().orElseThrow());
                assertEquals(4, scalar(state, "training/loss_scale/scale"));
                assertEquals(1, state.data("training/loss_scale/finite_steps").get(JAVA_LONG_UNALIGNED, 0));
            }
        }
    }

    @Test
    void failedPendingTelemetryStillCheckpointsAuthoritativeNativeProgress() throws Exception {
        var b = batch(DataType.FLOAT64, DataType.FLOAT64, 1);
        Path data = file("telemetry", List.of(b, b, b));
        var armed = new AtomicBoolean();
        var downloads = new AtomicInteger();
        var fault = new AssertionError("Injected pending transfer failure");
        TraceContext context = TraceContext.of(event -> {
            if (armed.get() && event.phase() == TracePhase.DEVICE_TO_HOST && downloads.incrementAndGet() == 4) throw fault;
        });
        RunCheckpoint checkpoint;
        try (var runtime = XlaBackend.open(context); var source = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime), scalar(runtime, PrecisionPolicy.FLOAT64, false), source, null,
                     RunOptions.epochs(1).accumulationSteps(3))) {
            armed.set(true);
            assertSame(fault, assertThrows(AssertionError.class, runner::run));
            armed.set(false);
            assertEquals(1, runner.snapshot().progress().completedBatches());
            assertEquals(new AccumulationState(0, 0), runner.snapshot().metrics().accumulation().orElseThrow());
            checkpoint = runner.checkpoint();
            assertEquals(new AccumulationState(0, 1), checkpoint.metrics().accumulation().orElseThrow());
            assertEquals(new LearningRateState(0, .125, .5), checkpoint.metrics().learningRate().orElseThrow());
        }
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data);
             var runner = TrainingRunner.resume(Execution.on(runtime), checkpoint, source, null)) {
            runner.run();
            assertEquals(new AccumulationState(1, 0), runner.snapshot().metrics().accumulation().orElseThrow());
            assertEquals(1.25, scalar(runner.modelArtifact().state(), "layers/0/weight"));
        }
    }

    @Test
    void validationAndBestCheckpointDoNotConsumeGradientsLeftByRejectedTail() throws Exception {
        Path train = file("best-train", List.of(batch(DataType.FLOAT64, DataType.FLOAT64, 1),
                batch(DataType.FLOAT64, DataType.FLOAT64, 1e200)));
        Path validation = file("best-val", List.of(new TrainingBatch(List.of(host(DataType.FLOAT64, 1), host(DataType.FLOAT64, 1)), 1)));
        Path best = directory.resolve("best.synmodel");
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(train); var val = BatchFiles.open(validation)) {
            var model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64).linear(1, false).build();
            var session = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                    .metric("loss", (p, y) -> { var e = p.sub(y); return MetricValue.mean(e.mul(e), y.cast(DataType.BOOL)); })
                    .initialState(model.initialState(Map.of("layers/0/weight", host(DataType.FLOAT64, 2).data().toArray(JAVA_BYTE))))
                    .optimizer(new Sgd(.125)).gradientAccumulation().lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64))
                    .learningRate(LearningRateSchedule.warmupCosine(2, 20).minRatio(.2)).compile();
            try (var runner = TrainingRunner.create(session, source, val, RunOptions.epochs(1).accumulationSteps(2)
                    .monitor(ValidationMonitor.minimize("loss").saveBest(best)))) {
                runner.run();
                var saved = RunFiles.load(best);
                assertEquals(new AccumulationState(0, 1), saved.metrics().accumulation().orElseThrow());
                assertEquals(1, saved.metrics().monitor().orElseThrow().bestValue().orElseThrow());
                assertState(runner.modelArtifact().state(), saved.model().state());
            }
        }
    }

    private static ModelArtifact scalar(DeviceRuntime runtime, PrecisionPolicy precision, boolean scaling) {
        DataType type = switch (precision) {
            case FLOAT64 -> DataType.FLOAT64;
            case FLOAT16 -> DataType.FLOAT16;
            case BFLOAT16 -> DataType.BFLOAT16;
            default -> DataType.FLOAT32;
        };
        var model = Model.builder().input(type, 1, 1).precision(precision).linear(1, false).build();
        var builder = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                .initialState(model.initialState(Map.of("layers/0/weight", host(type, 2).data().toArray(JAVA_BYTE))))
                .optimizer(new Sgd(.125)).gradientAccumulation()
                .learningRate(LearningRateSchedule.warmupCosine(2, 20).minRatio(.2));
        if (scaling) builder.lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64));
        try (var session = builder.compile()) { return session.artifact(); }
    }

    private Path file(String name, List<TrainingBatch> batches) throws IOException {
        Path path = directory.resolve(name + ".batches");
        BatchFiles.save(path, batches);
        return path;
    }
    private static TrainingBatch batch(DataType input, DataType target, double x) {
        return new TrainingBatch(List.of(host(input, x), host(target, 0)), 1);
    }
    private static HostValue host(DataType type, double x) {
        return HostValue.fromNestedArray(type, new double[][]{{x}});
    }
    private static double scalar(StateSnapshot state, String name) {
        var bytes = state.data(name);
        return switch (state.schema().entry(name).descriptor().dataType()) {
            case FLOAT64 -> bytes.get(JAVA_DOUBLE_UNALIGNED, 0);
            case FLOAT32 -> bytes.get(JAVA_FLOAT_UNALIGNED, 0);
            case FLOAT16 -> Float16Bits.toFloat(bytes.get(JAVA_SHORT_UNALIGNED, 0));
            case BFLOAT16 -> BFloat16Bits.toFloat(bytes.get(JAVA_SHORT_UNALIGNED, 0));
            default -> throw new AssertionError(name);
        };
    }
    private static TraceStatistics.PhaseStats stats(TraceStatistics trace, TracePhase phase) {
        return trace.snapshot().stream().filter(s -> s.phase() == phase).findFirst().orElseThrow();
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
    private static final class Hook implements BatchSource {
        private final BatchSource delegate;
        private Runnable onAdvance = () -> {};
        private Hook(BatchSource delegate) { this.delegate = delegate; }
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
