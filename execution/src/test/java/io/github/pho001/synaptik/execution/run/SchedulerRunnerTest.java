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
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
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
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class SchedulerRunnerTest {
    @TempDir Path directory;

    @Test
    void warmupCosineUsesAcceptedUpdateClockWithoutRecompilationOrPerStepRateUploads() throws Exception {
        Path data = file("one", List.of(batch(DataType.FLOAT64, 1, 0)));
        var schedule = LearningRateSchedule.warmupCosine(2, 6).minRatio(.2);
        var rates = new ArrayList<Double>();
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var source = new HookSource(BatchFiles.open(data));
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), initial(runtime, DataType.FLOAT64, schedule, false), source, null,
                     RunOptions.epochs(8))) {
            source.onPeek = () -> rates.add(runner.snapshot().metrics().learningRate().orElseThrow().rate());
            long compilations = stats(trace, TracePhase.COMPILE).count();
            long uploads = stats(trace, TracePhase.HOST_TO_DEVICE).bytes();
            long downloads = stats(trace, TracePhase.DEVICE_TO_HOST).bytes();
            runner.run();
            assertEquals(compilations, stats(trace, TracePhase.COMPILE).count());
            assertEquals(8 * 2 * 8, stats(trace, TracePhase.HOST_TO_DEVICE).bytes() - uploads);
            assertEquals(8 * 5 * 8, stats(trace, TracePhase.DEVICE_TO_HOST).bytes() - downloads);
            double expectedWeight = 2;
            for (int i = 0; i < 8; i++) {
                double rate = .125 * factor(i, 2, 6, .2);
                assertEquals(rate, rates.get(i), 1e-14, "rate before update " + (i + 1));
                expectedWeight *= 1 - 2 * rate;
            }
            assertEquals(8, rates.size());
            var state = runner.snapshot().metrics().learningRate().orElseThrow();
            assertEquals(8, state.updates());
            assertEquals(.2, state.factor());
            assertEquals(.025, state.rate());
            assertEquals(expectedWeight, weight(runner.modelArtifact().state(), DataType.FLOAT64), 1e-13);
        }
    }

    @Test
    void lossScalingSkipsDoNotAdvanceTheScheduleInPureF16Bf16F32OrF64() throws Exception {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
            double overflow = type == DataType.FLOAT16 ? 256 : type == DataType.FLOAT64 ? 1e200 : 1e20;
            Path data = file(type.name(), List.of(batch(type, 1, 0), batch(type, overflow, 0), batch(type, 1, 0)));
            var observed = new ArrayList<LearningRateState>();
            try (var runtime = XlaBackend.open(); var source = new HookSource(BatchFiles.open(data));
                 var runner = TrainingRunner.create(Execution.on(runtime),
                         initial(runtime, type, LearningRateSchedule.warmupCosine(2, 6).minRatio(.2), true), source, null,
                         RunOptions.epochs(1))) {
                source.onPeek = () -> observed.add(runner.snapshot().metrics().learningRate().orElseThrow());
                runner.run();
                assertEquals(List.of(0L, 1L, 1L), observed.stream().map(LearningRateState::updates).toList(), type.toString());
                assertEquals(.0625, observed.get(0).rate(), type.toString());
                assertEquals(.125, observed.get(1).rate(), type.toString());
                assertEquals(observed.get(1), observed.get(2), type.toString());
                assertEquals(2, runner.snapshot().metrics().learningRate().orElseThrow().updates(), type.toString());
                assertEquals(3, runner.snapshot().progress().completedBatches());
                var values = runner.modelArtifact().state();
                assertEquals(1.3125, weight(values, type), type.toString());
                assertEquals(4, values.data("training/loss_scale/scale").get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
            }
        }
    }

    @Test
    void plateauHasIndependentPatienceAndChangesOnlyBaseBeforeBestOrEarlyStopDecisions() throws Exception {
        Data data = data();
        Path bestPath = directory.resolve("best.synmodel");
        var options = RunOptions.epochs(20)
                .monitor(ValidationMonitor.maximize("score").patience(3).saveBest(bestPath))
                .reduceOnPlateau(ReduceLROnPlateau.maximize("score").patience(1).factor(.5).minRate(.015625));
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context()); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()), initial(runtime, DataType.FLOAT64, LearningRateSchedule.constant(), false),
                     train, val, options)) {
            long before = stats(trace, TracePhase.HOST_TO_DEVICE).bytes();
            long compiled = stats(trace, TracePhase.COMPILE).count();
            runner.run();
            assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
            assertEquals(4 * 3 * 2 * 8 + 3 * 8, stats(trace, TracePhase.HOST_TO_DEVICE).bytes() - before);
            assertEquals(compiled, stats(trace, TracePhase.COMPILE).count());
            var last = runner.checkpoint();
            assertEquals(3, last.metrics().monitor().orElseThrow().badEpochs());
            assertEquals(0, last.metrics().plateau().orElseThrow().history().badEpochs());
            assertEquals(3, last.metrics().plateau().orElseThrow().reductions());
            assertEquals(new LearningRateState(4, .015625, 1), last.metrics().learningRate().orElseThrow());
            assertEquals(.9228515625, weight(last.model().state(), DataType.FLOAT64));
            var best = RunFiles.load(bestPath);
            assertEquals(1.5, weight(best.model().state(), DataType.FLOAT64));
            assertEquals(new LearningRateState(1, .125, 1), best.metrics().learningRate().orElseThrow());
        }
    }

    @Test
    void midValidationAndEofResumeKeepSchedulerAndBothControllerHistories() throws Exception {
        Data data = data();
        var options = RunOptions.epochs(20).monitor(ValidationMonitor.maximize("score").patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.maximize("score").patience(1));
        for (int stopAt : new int[]{1, 2}) {
            Path saved = directory.resolve("partial-" + stopAt + ".synmodel");
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = new HookSource(BatchFiles.open(data.validation()));
                 var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime, DataType.FLOAT64, LearningRateSchedule.constant(), false),
                         train, val, options)) {
                val.onAdvance = () -> { var cursor = val.snapshot(); if (cursor.epoch() == 2 && cursor.position() == stopAt) runner.requestStop(); };
                runner.run();
                var partial = runner.checkpoint();
                assertEquals(1, partial.metrics().monitor().orElseThrow().badEpochs());
                assertEquals(1, partial.metrics().plateau().orElseThrow().reductions());
                assertEquals(new LearningRateState(3, .0625, 1), partial.metrics().learningRate().orElseThrow());
                RunFiles.save(saved, partial);
            }
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
                 var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(saved), train, val)) {
                runner.run();
                assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                var last = runner.checkpoint();
                assertEquals(4, last.progress().completedBatches());
                assertEquals(.9228515625, weight(last.model().state(), DataType.FLOAT64));
                assertEquals(new LearningRateState(4, .015625, 1), last.metrics().learningRate().orElseThrow());
                assertEquals(3, last.metrics().plateau().orElseThrow().reductions());
            }
        }
    }

    @Test
    void resumeBetweenDecisionsAppliesOnlyTheRemainingMonitorDecision() throws Exception {
        Data data = data();
        var options = RunOptions.epochs(2).monitor(ValidationMonitor.maximize("score").patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.maximize("score").patience(1));
        Path file = directory.resolve("between.synmodel");
        RunCheckpoint completed;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train());
             var val = new HookSource(BatchFiles.open(data.validation()));
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime, DataType.FLOAT64,
                     LearningRateSchedule.constant(), false), train, val, options)) {
            var prior = new AtomicReference<MonitorState>();
            val.onAdvance = () -> {
                if (val.snapshot().epoch() == 1) prior.set(runner.snapshot().metrics().monitor().orElseThrow());
            };
            runner.run();
            completed = runner.checkpoint();
            assertEquals(0, prior.get().lastEvaluatedEpoch());
            var m = completed.metrics();
            var between = new RunMetrics(m.stage(), m.training(), m.validation(), m.lastEpoch(), Optional.of(prior.get()),
                    m.learningRate(), m.plateau(), m.accumulation(), m.lossHistory());
            RunFiles.save(file, new RunCheckpoint(completed.model(), options, completed.source(), completed.progress(),
                    between, completed.validationSource(), completed.configuration(), completed.publication()));
            assertThrows(IllegalArgumentException.class, () -> new RunSnapshot(RunPhase.FAILED, options, 1, 0, 1, 1,
                    completed.progress(), Optional.of("incomplete training"), between));
        }
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(file), train, val)) {
            runner.run();
            var restored = runner.checkpoint();
            assertEquals(1, restored.metrics().plateau().orElseThrow().reductions());
            assertEquals(completed.metrics(), restored.metrics());
            assertEquals(completed.progress().completedBatches(), restored.progress().completedBatches());
            assertState(completed.model().state(), restored.model().state());
        }
    }

    @Test
    void failedBestSaveDoesNotRepeatAnAlreadyCommittedPlateauReduction() throws Exception {
        Data data = data();
        Path parent = Files.createDirectory(directory.resolve("best-directory"));
        Path bestPath = parent.resolve("best.synmodel");
        var options = RunOptions.epochs(3).monitor(ValidationMonitor.minimize("score").saveBest(bestPath))
                .reduceOnPlateau(ReduceLROnPlateau.maximize("score").patience(1));
        Path pendingPath = directory.resolve("pending-controller.synmodel");
        Path previous = directory.resolve("prior-best-directory");
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = new HookSource(BatchFiles.open(data.validation()));
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime, DataType.FLOAT64, LearningRateSchedule.constant(), false),
                     train, val, options)) {
            val.onAdvance = () -> {
                var cursor = val.snapshot();
                if (cursor.epoch() == 1 && cursor.position() == 2) {
                    try {
                        Files.move(parent, previous);
                        Files.writeString(parent, "external blocker");
                    } catch (IOException error) { throw new java.io.UncheckedIOException(error); }
                }
            };
            assertThrows(IOException.class, runner::run);
            var pending = runner.checkpoint();
            assertEquals(1, pending.metrics().plateau().orElseThrow().history().lastEvaluatedEpoch());
            assertEquals(1, pending.metrics().plateau().orElseThrow().reductions());
            assertEquals(1, pending.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
            assertEquals(new LearningRateState(2, .0625, 1), pending.metrics().learningRate().orElseThrow());
            assertEquals(0, RunFiles.load(previous.resolve(bestPath.getFileName())).metrics()
                    .monitor().orElseThrow().bestEpoch().orElseThrow());
            Files.delete(parent);
            Files.move(previous, parent);
            runner.retryBestSave();
            var best = RunFiles.load(bestPath);
            assertEquals(pending.metrics(), best.metrics());
            assertState(pending.model().state(), best.model().state());
            RunFiles.save(pendingPath, runner.checkpoint());
        }
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data.train()); var val = BatchFiles.open(data.validation());
             var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(pendingPath), train, val)) {
            runner.run();
            var last = runner.checkpoint();
            assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            assertEquals(new LearningRateState(3, .03125, 1), last.metrics().learningRate().orElseThrow());
            assertEquals(2, last.metrics().plateau().orElseThrow().reductions());
            assertEquals(.984375, weight(last.model().state(), DataType.FLOAT64));
            assertState(last.model().state(), RunFiles.load(bestPath).model().state());
        }
    }

    @Test
    void telemetryFailureCheckpointsTheAuthoritativeDeviceScheduleRatherThanStaleObservation() throws Exception {
        Path data = file("telemetry", List.of(batch(DataType.FLOAT64, 1, 0)));
        var armed = new AtomicBoolean();
        var downloads = new AtomicInteger();
        var fault = new AssertionError("Injected factor transfer failure");
        TraceContext context = TraceContext.of(event -> {
            if (armed.get() && event.phase() == TracePhase.DEVICE_TO_HOST && downloads.incrementAndGet() == 4) throw fault;
        });
        RunCheckpoint pending;
        try (var runtime = XlaBackend.open(context); var source = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime), initial(runtime, DataType.FLOAT64,
                     LearningRateSchedule.warmupCosine(2, 6), false), source, null, RunOptions.epochs(2))) {
            armed.set(true);
            assertSame(fault, assertThrows(AssertionError.class, runner::run));
            armed.set(false);
            assertEquals(1, runner.snapshot().progress().completedBatches());
            assertEquals(0, runner.snapshot().metrics().learningRate().orElseThrow().updates());
            pending = runner.checkpoint();
            assertEquals(new LearningRateState(1, .125, 1), pending.metrics().learningRate().orElseThrow());
            assertEquals(1.75, weight(pending.model().state(), DataType.FLOAT64));
        }
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(data);
             var runner = TrainingRunner.resume(Execution.on(runtime), pending, source, null)) {
            runner.run();
            assertEquals(2, runner.snapshot().metrics().learningRate().orElseThrow().updates());
            assertEquals(1.3125, weight(runner.modelArtifact().state(), DataType.FLOAT64));
        }
    }

    private record Data(Path train, Path validation) {}
    private Data data() throws IOException {
        return new Data(file("train", List.of(batch(DataType.FLOAT64, 1, 0))),
                file("validation", List.of(batch(DataType.FLOAT64, 1, 1), batch(DataType.FLOAT64, 3, 1))));
    }
    private Path file(String name, List<TrainingBatch> batches) throws IOException {
        Path path = directory.resolve(name + ".batches");
        BatchFiles.save(path, batches);
        return path;
    }
    private static TrainingBatch batch(DataType type, double x, double y) {
        return new TrainingBatch(List.of(host(type, x), host(type, y)), 1);
    }
    private static HostValue host(DataType type, double value) {
        var bytes = ByteBuffer.allocate(type.bitWidth() / 8).order(ByteOrder.nativeOrder());
        switch (type) {
            case FLOAT64 -> bytes.putDouble(value);
            case FLOAT32 -> bytes.putFloat((float) value);
            case FLOAT16 -> bytes.putShort(Float16Bits.fromDouble(value));
            case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
            default -> throw new AssertionError(type);
        }
        return HostValue.copyOf(new TensorDescriptor(type, Shape.of(1, 1)), bytes.array());
    }
    private static ModelArtifact initial(DeviceRuntime runtime, DataType type, LearningRateSchedule schedule, boolean scaling) {
        var precision = switch (type) {
            case FLOAT64 -> PrecisionPolicy.FLOAT64;
            case FLOAT32 -> PrecisionPolicy.FLOAT32;
            case FLOAT16 -> PrecisionPolicy.FLOAT16;
            case BFLOAT16 -> PrecisionPolicy.BFLOAT16;
            default -> throw new AssertionError(type);
        };
        var model = Model.builder().input(type, 1, 1).precision(precision).linear(1, false).build();
        var builder = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                .metric("score", (p, y) -> MetricValue.mean(p, y.cast(DataType.BOOL)))
                .initialState(model.initialState(Map.of("layers/0/weight", host(type, 2).data().toArray(JAVA_BYTE))))
                .optimizer(new Sgd(.125)).learningRate(schedule);
        if (scaling) builder.lossScaling(new LossScaling(8, 100, 2, .5f, 1, 64));
        try (var session = builder.compile()) { return session.artifact(); }
    }
    private static double factor(long updates, long warmup, long total, double minimum) {
        if (updates >= total - 1) return minimum;
        if (warmup > 0 && updates < warmup) return (updates + 1.0) / warmup;
        double phase = warmup > 0 ? (updates - warmup + 1.0) / (total - warmup) : (double) updates / (total - 1);
        return minimum + (1 - minimum) * .5 * (1 + Math.cos(Math.PI * phase));
    }
    private static double weight(StateSnapshot state, DataType type) {
        var bytes = state.data("layers/0/weight");
        return switch (type) {
            case FLOAT64 -> bytes.get(java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED, 0);
            case FLOAT32 -> bytes.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0);
            case FLOAT16 -> Float16Bits.toFloat(bytes.get(java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED, 0));
            case BFLOAT16 -> BFloat16Bits.toFloat(bytes.get(java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED, 0));
            default -> throw new AssertionError(type);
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
    private static final class HookSource implements BatchSource {
        private final BatchSource delegate;
        private Runnable onPeek = () -> {};
        private Runnable onAdvance = () -> {};
        private HookSource(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException {
            if (delegate.snapshot().position() < delegate.batchesPerEpoch()) onPeek.run();
            return delegate.peek();
        }
        @Override public void advance() { delegate.advance(); onAdvance.run(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public Runnable prepareRestore(BatchSourceState state) { return delegate.prepareRestore(state); }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
