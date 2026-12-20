package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.trace.TraceStatistics;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ValidationRunnerTest {
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void sessionAndRunnerEvaluateFirstRowForEachRequestedShape(String provider) throws IOException {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var firstRow = RuntimeShapeOps.reshape(values, sizes, false).select(0, 0).sum();
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(firstRow, Tensor.scalar(ScalarValue.int64(1))))
                .withInputs(List.of(values, sizes)), new StateSchema(List.of()), Map.of(), Map.of());
        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var shapes = List.of(HostValue.longs(Shape.of(2), 2, 2), HostValue.longs(Shape.of(2), 1, 4));
        var training = directory.resolve("train.batches");
        var validation = directory.resolve("validation.batches");
        BatchFiles.save(training, List.of(batch(new double[]{1, 2}, new double[]{1, 1})));
        BatchFiles.save(validation, shapes.stream().map(shape -> new TrainingBatch(List.of(data, shape), 1)).toList());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var base = artifact(runtime);
            var model = new ModelArtifact(new ModelProgram(base.program().inference(), base.program().training(),
                    Map.of(), Optional.of(new EvaluationProgram(graph, List.of("firstRow")))), base.state());
            try (var session = Execution.on(runtime).load(model).compileTraining();
                 var input = runtime.upload(data.descriptor(), data.data())) {
                var totals = new ArrayList<Float>();
                for (var shape : shapes) {
                    try (var target = runtime.upload(shape.descriptor(), shape.data());
                         var result = session.evaluate(List.of(input, target))) {
                        var total = result.outputs().getFirst();
                        totals.add(HostValue.copyOf(total.descriptor(), total.toHost()).toFloatArray()[0]);
                    }
                }
                assertEquals(List.of(3f, 10f), totals);
            }
            try (var train = BatchFiles.open(training); var valid = new HookSource(BatchFiles.open(validation));
                 var runner = TrainingRunner.create(Execution.on(runtime), model, train, valid, RunOptions.epochs(1))) {
                // At acknowledgement the published total still belongs to the previous batch.
                var beforeBatch = new ArrayList<Double>();
                valid.onAdvance = () -> beforeBatch.add(runner.snapshot().metrics().validation().orElseThrow()
                        .metrics().totals().getFirst().total());
                runner.run();
                var metric = runner.snapshot().metrics().lastEpoch().orElseThrow().validation().orElseThrow().totals().getFirst();
                assertEquals(List.of(0d, 3d), beforeBatch);
                assertEquals(2, metric.count());
                assertEquals(10d, metric.total() - beforeBatch.getLast());
            }
        }
    }

    @Test
    void rejectsReorderedMetricNamesAtCheckpointAndRestorePreflight() throws Exception {
        Path data = directory.resolve("ordered.batches");
        BatchFiles.save(data, List.of(batch(new double[]{1, 2}, new double[]{1, 1})));
        var model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64).linear(1).build();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime).training(model)
                     .objective(model.outputDescriptor(), (p, y) -> p.sub(y).sum())
                     .metric("a", (p, y) -> MetricValue.mean(p, y.cast(DataType.BOOL)))
                     .metric("b", (p, y) -> MetricValue.mean(y, y.cast(DataType.BOOL)))
                     .optimizer(new Sgd(.125)), train, null, RunOptions.epochs(1))) {
            var saved = runner.checkpoint();
            var names = saved.model().program().training().orElseThrow().metrics();
            assertEquals(List.of("a", "b"), names);
            var metrics = saved.metrics();
            var reversed = new RunMetrics(metrics.stage(), MetricProgress.empty(List.of("b", "a")),
                    metrics.validation(), metrics.lastEpoch(), metrics.monitor(), metrics.learningRate(),
                    metrics.plateau(), metrics.accumulation(), metrics.lossHistory());
            RunValidation.validateMetrics(names, List.of(), saved.source(), null, train, null, metrics);
            assertThrows(IllegalArgumentException.class, () -> RunValidation.validateMetrics(
                    names, List.of(), saved.source(), null, train, null, reversed));
            assertThrows(IllegalArgumentException.class, () -> new RunCheckpoint(saved.model(), saved.options(),
                    saved.source(), saved.progress(), reversed, saved.validationSource(), Map.of(), RunPublication.empty()));
            assertEquals(saved.source(), train.snapshot());
        }
    }

    @Test
    void aggregatesValidElementsRatherThanBatchMeansAndDownloadsOnlyScalarPublications() throws Exception {
        Path data = directory.resolve("weighted.batches");
        BatchFiles.save(data, List.of(batch(new double[]{1, 999, 999, 999}, new double[]{1, 0, 0, 0}),
                batch(new double[]{2, 3, 4, 999}, new double[]{1, 1, 1, 0}),
                batch(new double[]{999, 999, 999, 999}, new double[]{0, 0, 0, 0})));
        var model = Model.builder().input(DataType.FLOAT64, 4, 1).precision(PrecisionPolicy.FLOAT64).linear(1, false).build();
        var trace = new TraceStatistics();
        try (var runtime = XlaBackend.open(trace.context());
             var train = BatchFiles.open(data); var validation = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime, trace.context()).training(model)
                     .objective(model.outputDescriptor(), (p, y) -> p.sub(p).sum())
                     .metric("loss", (p, y) -> MetricValue.mean(p, y.cast(DataType.BOOL)))
                     .initialState(model.initialState(Map.of("layers/0/weight", HostValue.doubles(Shape.scalar(), 2).data().toArray(JAVA_BYTE))))
                     .optimizer(new Sgd(.125)), train, validation, RunOptions.epochs(1))) {
            long before = downloadBytes(trace);
            runner.run();
            var report = runner.snapshot();
            assertEquals(RunPhase.COMPLETED, report.phase());
            assertEquals(RunStage.VALIDATION, report.metrics().stage());
            var epoch = report.metrics().lastEpoch().orElseThrow();
            var training = epoch.training().totals().getFirst();
            var evaluated = epoch.validation().orElseThrow().totals().getFirst();
            assertEquals(4, training.count());
            assertEquals(20, training.total());
            assertEquals(5, training.value().orElseThrow());
            assertEquals(training, evaluated);
            assertEquals(3, epoch.training().observedBatches());
            assertEquals(0, epoch.trainingBatchMean().orElseThrow());
            assertEquals(List.of(new LossPoint(0, java.util.OptionalDouble.of(5), java.util.OptionalDouble.of(5))), report.metrics().lossHistory());
            assertEquals(3 * (8 + 8 + 8) + 3 * (8 + 8), downloadBytes(trace) - before);
        }
    }

    @Test
    void appendingAtTheHistoryLimitDoesNotChangeThePublishedSnapshot() {
        var input = new java.util.ArrayList<LossPoint>();
        for (int epoch = 0; epoch < RunMetrics.MAX_LOSS_HISTORY; epoch++) {
            input.add(new LossPoint(epoch, java.util.OptionalDouble.of(epoch), java.util.OptionalDouble.empty()));
        }
        var published = trainingWithHistory(input);
        input.clear();
        var addition = new LossPoint(RunMetrics.MAX_LOSS_HISTORY,
                java.util.OptionalDouble.of(0.5), java.util.OptionalDouble.empty());
        var next = trainingWithHistory(LossHistory.snapshot(published.lossHistory()).append(addition));
        assertEquals(0, published.lossHistory().getFirst().epoch());
        assertEquals(RunMetrics.MAX_LOSS_HISTORY - 1, published.lossHistory().getLast().epoch());
        assertEquals(RunMetrics.MAX_LOSS_HISTORY, next.lossHistory().size());
        assertEquals(published.lossHistory().subList(1, RunMetrics.MAX_LOSS_HISTORY),
                next.lossHistory().subList(0, RunMetrics.MAX_LOSS_HISTORY - 1));
        assertEquals(addition, next.lossHistory().getLast());
        assertThrows(UnsupportedOperationException.class, () -> published.lossHistory().removeFirst());
    }

    @Test
    void validatesHistoryAgainstTheListSnapshotRatherThanAnEarlierSize() {
        var history = new java.util.concurrent.CopyOnWriteArrayList<LossPoint>() {
            @Override
            public <T> T[] toArray(T[] destination) {
                add(new LossPoint(RunMetrics.MAX_LOSS_HISTORY,
                        java.util.OptionalDouble.of(0.5), java.util.OptionalDouble.empty()));
                return super.toArray(destination);
            }
        };
        history.addAll(java.util.stream.IntStream.range(0, RunMetrics.MAX_LOSS_HISTORY)
                .mapToObj(epoch -> new LossPoint(epoch, java.util.OptionalDouble.of(0.5), java.util.OptionalDouble.empty()))
                .toList());
        assertThrows(IllegalArgumentException.class, () -> trainingWithHistory(history));
    }

    @Test
    void historyDoesNotShareStorageWithCallerSuppliedList() {
        var retained = new java.util.concurrent.atomic.AtomicReference<LossPoint[]>();
        var first = new LossPoint(0, java.util.OptionalDouble.of(2), java.util.OptionalDouble.empty());
        var history = new java.util.AbstractList<LossPoint>() {
            @Override public int size() { return 1; }
            @Override public LossPoint get(int index) {
                java.util.Objects.checkIndex(index, size());
                return first;
            }
            @Override public <T> T[] toArray(T[] destination) {
                var copy = super.toArray(destination);
                retained.set(LossPoint[].class.cast(copy));
                return copy;
            }
        };
        var published = trainingWithHistory(history);
        retained.get()[0] = new LossPoint(1, java.util.OptionalDouble.of(4), java.util.OptionalDouble.empty());
        assertEquals(List.of(first), published.lossHistory());
    }

    @Test
    void extendingCompletedCheckpointPreservesHistoryWithoutDuplicatingLastEpoch() throws Exception {
        Path data = directory.resolve("extend.batches"), saved = directory.resolve("extend.synmodel");
        BatchFiles.save(data, List.of(batch(new double[]{1, 2}, new double[]{1, 1})));
        RunCheckpoint completed;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data); var validation = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime), artifact(runtime), train, validation, RunOptions.epochs(2))) {
            runner.run(); completed = runner.checkpoint();
        }
        RunFiles.save(saved, completed);
        var loaded = RunFiles.load(saved);
        var extended = new RunCheckpoint(loaded.model(), RunOptions.epochs(4), loaded.source(), loaded.progress(),
                loaded.metrics(), loaded.validationSource(), loaded.configuration(), RunPublication.empty());
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data); var validation = BatchFiles.open(data);
             var runner = TrainingRunner.resume(Execution.on(runtime), extended, train, validation)) {
            runner.run();
            var history = runner.snapshot().metrics().lossHistory();
            assertEquals(4, history.size());
            assertEquals(List.of(0L, 1L, 2L, 3L), history.stream().map(LossPoint::epoch).toList());
            assertEquals(completed.metrics().lossHistory(), history.subList(0, 2));
            RunFiles.save(saved, runner.checkpoint());
            assertEquals(history, RunFiles.load(saved).metrics().lossHistory());
            assertEquals(4, runner.snapshot().progress().completedBatches());
        }
    }

    @Test
    void stopAfterEpochFinishesValidationAndResumesFromTheNextEpoch() throws Exception {
        Path data = directory.resolve("stop-after-epoch.batches");
        BatchFiles.save(data, List.of(batch(new double[]{1, 3}, new double[]{1, 0}),
                batch(new double[]{2, 4}, new double[]{1, 1}), batch(new double[]{3, 6}, new double[]{0, 0})));
        try (var runtime = XlaBackend.open()) {
            var initial = artifact(runtime);
            var options = RunOptions.epochs(3);
            RunCheckpoint stopped;
            try (var train = BatchFiles.open(data); var validation = new HookSource(BatchFiles.open(data));
                 var runner = TrainingRunner.create(Execution.on(runtime), initial, train, validation, options)) {
                validation.onAdvance = () -> {
                    if (validation.snapshot().position() == 1) runner.requestStopAfterEpoch();
                };
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                stopped = runner.checkpoint();
                assertEquals(1, stopped.source().epoch());
                assertEquals(0, stopped.source().position());
                assertEquals(3, stopped.progress().completedBatches());
                assertEquals(3, stopped.validationSource().orElseThrow().position());
                assertEquals(1, stopped.metrics().lossHistory().size());
            }
            RunCheckpoint resumed;
            try (var train = BatchFiles.open(data); var validation = BatchFiles.open(data);
                 var runner = TrainingRunner.resume(Execution.on(runtime), stopped, train, validation)) {
                runner.run();
                resumed = runner.checkpoint();
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            }
            try (var train = BatchFiles.open(data); var validation = BatchFiles.open(data);
                 var runner = TrainingRunner.create(Execution.on(runtime), initial, train, validation, options)) {
                runner.run();
                assertEquals(runner.snapshot().metrics().lossHistory(), resumed.metrics().lossHistory());
                assertState(runner.modelArtifact().state(), resumed.model().state());
            }
        }
    }

    @Test
    void midValidationAndValidationEofResumePreserveEveryStateSlotAndBothSamplerTrajectories() throws Exception {
        Path data = directory.resolve("state.batches");
        BatchFiles.save(data, List.of(batch(new double[]{1, 3}, new double[]{1, 0}),
                batch(new double[]{2, 4}, new double[]{1, 1}), batch(new double[]{3, 6}, new double[]{0, 0})));
        ModelArtifact initial;
        StateSnapshot expected;
        RunSnapshot expectedReport;
        BatchSourceState expectedTrain, expectedValidation;
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data, 31, true);
             var validation = BatchFiles.open(data, 47, true)) {
            initial = artifact(runtime);
            try (var runner = TrainingRunner.create(Execution.on(runtime), initial, train, validation, RunOptions.epochs(3))) {
                runner.run();
                expected = runner.modelArtifact().state();
                expectedReport = runner.snapshot();
                expectedTrain = train.snapshot();
                expectedValidation = validation.snapshot();
            }
        }
        // A run without validation must follow the identical optimizer/BN/RNG/scaler trajectory.
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data, 31, true);
             var runner = TrainingRunner.create(Execution.on(runtime), initial, train, null, RunOptions.epochs(3))) {
            runner.run();
            assertState(expected, runner.modelArtifact().state());
        }
        for (int stopAt : new int[]{1, 3}) {
            Path saved = directory.resolve("partial-" + stopAt + ".synmodel");
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data, 31, true);
                 var validation = new HookSource(BatchFiles.open(data, 47, true));
                 var runner = TrainingRunner.create(Execution.on(runtime), initial, train, validation, RunOptions.epochs(3))) {
                validation.onAdvance = () -> { if (validation.snapshot().position() == stopAt) runner.requestStop(); };
                runner.run();
                var checkpoint = runner.checkpoint();
                assertEquals(RunStage.VALIDATION, checkpoint.metrics().stage());
                assertEquals(stopAt, checkpoint.validationSource().orElseThrow().position());
                assertEquals(stopAt, checkpoint.metrics().validation().orElseThrow().metrics().observedBatches());
                assertTrue(checkpoint.metrics().lastEpoch().isEmpty());
                RunFiles.save(saved, checkpoint);
            }
            if (stopAt == 1) {
                try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data, -1, false);
                     var validation = new HookSource(BatchFiles.open(data, -2, false))) {
                    var before = train.snapshot();
                    var current = train.peek();
                    var validationBefore = validation.snapshot();
                    validation.rejectRestore = true;
                    assertThrows(UnsupportedOperationException.class, () ->
                            RunValidation.validateResume(RunFiles.load(saved), train, validation));
                    assertEquals(before, train.snapshot());
                    assertSame(current, train.peek());
                    assertEquals(validationBefore, validation.snapshot());
                    assertThrows(UnsupportedOperationException.class, () ->
                            TrainingRunner.resume(Execution.on(runtime), RunFiles.load(saved), train, validation));
                    assertEquals(before, train.snapshot());
                    assertSame(current, train.peek());
                    assertEquals(validationBefore, validation.snapshot());
                }
            }
            try (var runtime = XlaBackend.open(); var train = BatchFiles.open(data, -1, false);
                 var validation = BatchFiles.open(data, -2, false); var oracle = BatchFiles.open(data, 47, true);
                 var runner = TrainingRunner.resume(Execution.on(runtime), RunFiles.load(saved), train, validation)) {
                for (int consumed = 0; consumed < stopAt; consumed++) {
                    oracle.peek();
                    oracle.advance();
                }
                var next = oracle.peek();
                var restoredNext = validation.peek();
                if (next == null) {
                    assertNull(restoredNext);
                } else {
                    assertNotNull(restoredNext);
                    for (int input = 0; input < next.inputs().size(); input++) {
                        assertArrayEquals(next.inputs().get(input).toByteArray(), restoredNext.inputs().get(input).toByteArray());
                    }
                }
                runner.run();
                assertState(expected, runner.modelArtifact().state());
                assertEquals(expectedTrain, train.snapshot());
                assertEquals(expectedValidation, validation.snapshot());
                assertEquals(expectedReport.metrics().lastEpoch(), runner.snapshot().metrics().lastEpoch());
                assertEquals(expectedReport.metrics().lossHistory(), runner.snapshot().metrics().lossHistory());
                assertEquals(expectedReport.progress().lastLoss(), runner.snapshot().progress().lastLoss());
                assertEquals(expectedReport.progress().epochLossSum(), runner.snapshot().progress().epochLossSum());
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            }
        }
    }

    @Test
    void validationCountOverflowDoesNotConsumeTheRejectedBatchOrChangeTrainingState() throws Exception {
        Path trainData = directory.resolve("one.batches"), valData = directory.resolve("two.batches");
        var batch = batch(new double[]{1}, new double[]{0});
        BatchFiles.save(trainData, List.of(batch));
        BatchFiles.save(valData, List.of(batch, batch));
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64).linear(1, false).build();
        try (var runtime = XlaBackend.open(); var train = BatchFiles.open(trainData); var validation = BatchFiles.open(valData)) {
            var session = Execution.on(runtime).training(model).objective(model.outputDescriptor(), (p, y) -> p.sum())
                    .metric("huge", (p, y) -> new MetricValue(p.sum(), Tensor.scalar(ScalarValue.int64(Long.MAX_VALUE))))
                    .optimizer(new Sgd(.125)).compile();
            try (var runner = TrainingRunner.create(session, train, validation, RunOptions.epochs(1))) {
                assertThrows(ArithmeticException.class, runner::run);
                assertEquals(1, session.stateVersion());
                assertEquals(1, validation.snapshot().position());
                var checkpoint = runner.checkpoint();
                assertEquals(1, checkpoint.metrics().validation().orElseThrow().metrics().observedBatches());
                assertEquals(Long.MAX_VALUE, checkpoint.metrics().validation().orElseThrow().metrics().totals().getFirst().count());
                assertEquals(RunPhase.FAILED, runner.snapshot().phase());
                assertThrows(IllegalArgumentException.class,
                        () -> TrainingRunner.resume(Execution.on(runtime), checkpoint, train, null));
            }
        }
    }

    private static RunMetrics trainingWithHistory(List<LossPoint> history) {
        return new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), history);
    }

    private static TrainingBatch batch(double[] x, double[] y) {
        Shape shape = Shape.of(x.length, 1);
        return new TrainingBatch(List.of(HostValue.doubles(shape, x), HostValue.doubles(shape, y)), x.length);
    }

    private static ModelArtifact artifact(DeviceRuntime runtime) {
        var model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64).seed(17)
                .linear(1).batchNorm(1, .25, 1).dropout(.25).build();
        try (var session = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                .metric("loss", (p, y) -> { var e = p.sub(y); return MetricValue.mean(e.mul(e), y.cast(DataType.BOOL)); })
                .optimizer(new AdamW(.02, .5, .75, .2, .1))
                .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile()) {
            return session.artifact();
        }
    }

    private static long downloadBytes(TraceStatistics trace) {
        return trace.snapshot().stream().filter(s -> s.phase() == TracePhase.DEVICE_TO_HOST).findFirst().orElseThrow().bytes();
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
        private boolean rejectRestore;
        private HookSource(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); onAdvance.run(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public Runnable prepareRestore(BatchSourceState state) {
            if (rejectRestore) return BatchSource.super.prepareRestore(state);
            return delegate.prepareRestore(state);
        }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
