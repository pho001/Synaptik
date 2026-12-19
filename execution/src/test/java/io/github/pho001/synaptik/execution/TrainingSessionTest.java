package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class TrainingSessionTest {
    private static final String WEIGHT = "model/weight";
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    @TempDir Path directory;

    @Test void staticTrainingStepCompilesOnceForTwoBatches() {
        var core = core(new Sgd(.125));
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = Execution.on(runtime).training(core.step()).initialState(core.initial()).compile()) {
            assertFalse(session.isPolymorphic());
            assertEquals(1, count(events, TracePhase.COMPILE));
            var inputs = List.of(HostValue.doubles(Shape.scalar(), 1));
            assertEquals(2, session.run(inputs).toDoubleArray()[0]);
            assertEquals(1.875, session.run(inputs).toDoubleArray()[0]);
            assertEquals(1, count(events, TracePhase.COMPILE));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void freshAndRestoredSessionsPreserveMomentumAndEvaluationIsReadOnly(String backend) throws Exception {
        var path = directory.resolve("momentum.synmodel");
        var data = HostValue.doubles(Shape.scalar(), 1);
        var target = HostValue.doubles(Shape.scalar(), 0);
        var inputs = List.of(data, target);
        String momentum = "optimizer/sgd/momentum/" + WEIGHT;
        StateSnapshot saved;
        StateSnapshot uninterrupted;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var fresh = withEvaluation(Execution.on(runtime)).compile()) {
            assertEquals(4, fresh.run(inputs).toDoubleArray()[0]);
            saved = fresh.snapshot();
            assertEquals(1.5, scalar(bytes(saved, WEIGHT)));
            assertEquals(4, scalar(bytes(saved, momentum)));
            fresh.save(path);
            assertEquals(2.25, fresh.run(inputs).toDoubleArray()[0]);
            uninterrupted = fresh.snapshot();
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var restored = Execution.on(runtime).load(path).compileTraining();
             var x = runtime.upload(SCALAR, data.data());
             var y = runtime.upload(SCALAR, target.data())) {
            assertSnapshot(saved, restored.snapshot());
            try (var evaluation = restored.evaluate(List.of(x, y))) {
                assertEquals(1.5, scalar(evaluation.outputs().getFirst().toHost()));
                assertArrayEquals(new long[]{1}, HostValue.adopt(evaluation.outputs().getLast().descriptor(),
                        evaluation.outputs().getLast().toHost()).toLongArray());
            }
            assertSnapshot(saved, restored.snapshot());
            assertEquals(2.25, restored.run(inputs).toDoubleArray()[0]);
            assertSnapshot(uninterrupted, restored.snapshot());
            assertEquals(.875, scalar(bytes(uninterrupted, WEIGHT)));
            assertEquals(5, scalar(bytes(uninterrupted, momentum)));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void shapeValueEvictionPreservesCurrentWeightsAndMomentum(String backend) {
        var parameter = Tensor.input(SCALAR);
        var values = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var firstRow = RuntimeShapeOps.reshape(values, sizes, false).select(0, 0).sum();
        var schema = schema(parameter);
        var request = new TrainingRequest(parameter.mul(firstRow), List.of(values, sizes), schema,
                Map.of(WEIGHT, parameter), List.of(WEIGHT));
        var step = TrainingStep.capture(request, new Sgd(.125, .5, 0));
        var initial = StateSnapshot.of(schema, Map.of(WEIGHT, doubles(2)));
        var data = HostValue.doubles(Shape.of(4), 1, 2, 3, 4);
        var a = List.of(data, HostValue.longs(Shape.of(2), 2, 2));
        var b = List.of(data, HostValue.longs(Shape.of(2), 1, 4));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace)) {
            var builder = Execution.on(runtime, trace).training(step).initialState(initial);
            StateSnapshot evicted;
            try (var session = builder.specializationLimit(1).compile()) {
                assertEquals(6, session.run(a).toDoubleArray()[0]);
                assertEquals(16.25, session.run(b).toDoubleArray()[0]);
                assertEquals(.5625, session.run(a).toDoubleArray()[0]);
                evicted = session.snapshot();
            }
            assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.MISS, TraceCacheStatus.MISS), compileStatuses(events));
            events.clear();
            try (var session = builder.specializationLimit(2).compile()) {
                for (var batch : List.of(a, b, a)) session.run(batch);
                assertSnapshot(evicted, session.snapshot());
            }
            assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.MISS), compileStatuses(events));
            assertEquals(-.90625, scalar(bytes(evicted, WEIGHT)));
            assertEquals(8.75, scalar(bytes(evicted, "optimizer/sgd/momentum/" + WEIGHT)));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void failedOpeningReleasesAlreadyAcquiredCodeOnBothBuilderPaths(String backend) {
        var events = new ArrayList<TraceEvent>();
        var phaseToFail = new AtomicReference<TracePhase>();
        var compileCount = new AtomicInteger();
        var sentinel = new AssertionError("opening interrupted");
        var trace = TraceContext.of(event -> {
            events.add(event);
            if (event.phase() == TracePhase.COMPILE) compileCount.incrementAndGet();
            if (event.phase() == phaseToFail.get() && compileCount.get() == 3) throw sentinel;
        });
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace)) {
            var execution = Execution.on(runtime, trace);
            var fresh = withEvaluation(execution);
            var restored = execution.load(freshArtifact(fresh));
            assertOpeningReleasesCode(fresh::compile, events, phaseToFail, compileCount, sentinel, TracePhase.COMPILE);
            assertOpeningReleasesCode(restored::compileTraining, events, phaseToFail, compileCount, sentinel, TracePhase.HOST_TO_DEVICE);
            assertFalse(runtime.isClosed());
        }
    }

    private static void assertOpeningReleasesCode(Supplier<TrainingSession> open, List<TraceEvent> events,
                                                  AtomicReference<TracePhase> phaseToFail, AtomicInteger count,
                                                  AssertionError sentinel, TracePhase failAt) {
        count.set(0);
        phaseToFail.set(failAt);
        assertSame(sentinel, assertThrows(AssertionError.class, open::get));
        phaseToFail.set(null);
        events.clear();
        try (var reopened = open.get()) {
            assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.MISS, TraceCacheStatus.MISS), compileStatuses(events));
            assertEquals(4, reopened.run(List.of(HostValue.doubles(Shape.scalar(), 1),
                    HostValue.doubles(Shape.scalar(), 0))).toDoubleArray()[0]);
        }
    }

    private static ModelArtifact freshArtifact(TrainingBuilder builder) {
        try (var session = builder.compile()) {
            return session.artifact();
        }
    }

    private static TrainingBuilder withEvaluation(Execution execution) {
        return regression(execution, model(), new Sgd(.125, .5, 0))
                .metric("mae", (prediction, target) -> MetricValue.mean(prediction.sub(target).abs()));
    }

    @Test
    void standaloneTrainingStepCanEvaluateWithoutAnInferenceGraph() {
        var core = core(new Sgd(.125));
        var input = Tensor.input(SCALAR);
        var weight = Tensor.input(SCALAR);
        var request = CaptureRequest.forward(List.of(input.mul(weight), Tensor.scalar(ScalarValue.int64(1))))
                .withInputs(List.of(input, weight));
        var evaluation = new EvaluationProgram(StateCapture.capture(request, core.step().modelSchema(),
                Map.of(WEIGHT, weight), Map.of()), List.of("value"));
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(core.step()).initialState(core.initial())
                     .evaluation(evaluation).compile();
             var sample = runtime.upload(SCALAR, doubles(1))) {
            assertEquals(2, session.run(List.of(HostValue.doubles(Shape.scalar(), 1))).toDoubleArray()[0]);
            try (var metrics = session.evaluate(List.of(sample))) {
                assertEquals(1.875, scalar(metrics.outputs().getFirst().toHost()));
            }
            assertThrows(IllegalStateException.class, () -> session.infer(List.of(sample)));
        }
    }

    @Test
    void sgdCommitsUpdatedWeightsWithoutTransfersOrRecompilationAndBorrowsInputs() {
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = regression(Execution.on(runtime), model(), new Sgd(.125)).compile();
             var x = runtime.upload(SCALAR, doubles(3));
             var y = runtime.upload(SCALAR, doubles(0))) {
            long compilations = count(events, TracePhase.COMPILE);
            long downloads = count(events, TracePhase.DEVICE_TO_HOST);
            long uploads = count(events, TracePhase.HOST_TO_DEVICE);
            TrainingResult publication = session.step(List.of(x, y));
            assertEquals(downloads, count(events, TracePhase.DEVICE_TO_HOST));
            assertEquals(uploads, count(events, TracePhase.HOST_TO_DEVICE));
            StatefulResult prediction = session.infer(List.of(x));
            assertEquals(downloads, count(events, TracePhase.DEVICE_TO_HOST));
            assertEquals(uploads, count(events, TracePhase.HOST_TO_DEVICE));
            assertEquals(compilations, count(events, TracePhase.COMPILE));
            try (publication; prediction) {
                assertEquals(36, scalar(publication.loss().toHost()));
                assertEquals(-7.5, scalar(prediction.outputs().getFirst().toHost()));
                assertEquals(1, publication.outputs().size());
                try (var ignored = session.step(List.of(x, y))) {
                    assertEquals(56.25, scalar(ignored.loss().toHost()));
                }
                assertEquals(-2.5, scalar(bytes(prediction.nextState().snapshot(), WEIGHT)),
                        "Inference result independently owns its carried state version");
                session.close();
                assertFalse(runtime.isClosed());
                assertFalse(x.isClosed());
                assertFalse(y.isClosed());
                assertEquals(36, scalar(publication.loss().toHost()));
                assertEquals(-7.5, scalar(prediction.outputs().getFirst().toHost()));
            }
            assertTrue(publication.isClosed());
            assertThrows(IllegalStateException.class, publication::loss);
            assertThrows(IllegalStateException.class, () -> session.step(List.of(x, y)));
        }
    }

    @Test
    void adamWCoreStepMatchesNumericOracleAndOptionalInferenceUsesCurrentSubset() {
        var optimizer = new AdamW(.125, .5, .75, .2, .3);
        Core core = core(optimizer);
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(core.step()).initialState(core.initial())
                     .inference(core.inference()).compile()) {
            assertEquals(List.of(SCALAR), session.inputDescriptors());
            assertEquals(List.of(SCALAR), session.inferenceInputDescriptors());
            double weight = 2;
            double first = 0;
            double second = 0;
            double beta1Power = 1;
            double beta2Power = 1;
            int iteration = 0;
            for (double gradient : new double[]{2, -.5, 1}) {
                double loss = weight * gradient;
                first = first * .5 + gradient * .5;
                second = second * .75 + (gradient * .25) * gradient;
                beta1Power *= .5;
                beta2Power *= .75;
                double direction = (first / (1 - beta1Power)) / (Math.sqrt(second / (1 - beta2Power)) + .2);
                weight = weight * (1 - .125 * .3) - .125 * direction;
                HostValue actualLoss = session.run(List.of(HostValue.doubles(Shape.scalar(), gradient)));
                assertEquals(loss, actualLoss.toDoubleArray()[0], 1e-12);
                assertEquals(weight, scalar(bytes(session.modelSnapshot(), WEIGHT)), 1e-12);
                try (var input = runtime.upload(SCALAR, doubles(3)); var result = session.infer(List.of(input))) {
                    assertEquals(weight * 3, scalar(result.outputs().getFirst().toHost()), 1e-12);
                }
                assertEquals(++iteration, ByteBuffer.wrap(bytes(session.snapshot(), "optimizer/adamw/step"))
                        .order(ByteOrder.nativeOrder()).getLong());
            }
        }
    }

    @Test
    void checkpointsResumeAcrossRebuiltRuntimesAndRestoreExactlyForBothOptimizers() throws Exception {
        for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1), new AdamW(.05, .7, .8, .01, .1))) {
            StateSnapshot saved;
            StateSnapshot expected;
            byte[] expectedLoss;
            var inputs = List.of(HostValue.doubles(Shape.scalar(), .5), HostValue.doubles(Shape.scalar(), 1));
            try (var runtime = XlaBackend.open();
                 var session = regression(Execution.on(runtime), model(), optimizer)
                         .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile()) {
                session.run(inputs);
                session.run(inputs);
                saved = session.snapshot();
                session.run(inputs);
                expectedLoss = session.run(inputs).toByteArray();
                expected = session.snapshot();
            }
            Path path = directory.resolve(optimizer.getClass().getSimpleName() + ".synstate");
            Checkpoint.save(path, saved);
            StateSnapshot loaded = Checkpoint.load(path, saved.schema());
            assertSnapshot(saved, loaded);
            try (var runtime = XlaBackend.open();
                 var resumed = regression(Execution.on(runtime), model(), optimizer)
                         .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).resume(loaded).compile()) {
                assertSnapshot(saved, resumed.snapshot());
                resumed.run(inputs);
                assertArrayEquals(expectedLoss, resumed.run(inputs).toByteArray());
                assertSnapshot(expected, resumed.snapshot());
                resumed.restore(loaded);
                assertSnapshot(saved, resumed.snapshot());
                resumed.run(inputs);
                assertArrayEquals(expectedLoss, resumed.run(inputs).toByteArray());
                assertSnapshot(expected, resumed.snapshot());
                try (var fresh = regression(Execution.on(runtime), model(), optimizer)
                        .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64))
                        .initialState(resumed.modelSnapshot()).compile()) {
                    assertSnapshot(resumed.modelSnapshot(), fresh.modelSnapshot());
                    assertFalse(java.util.Arrays.equals(bytes(expected, counter(optimizer)),
                            bytes(fresh.snapshot(), counter(optimizer))), "Fresh initialization must reset slots");
                }
            }
        }
    }

    @Test
    void rejectedShapeTypeRuntimeRestoreAndClosedInputPreserveCurrentState() {
        try (var runtime = XlaBackend.open(); var other = XlaBackend.open();
             var session = regression(Execution.on(runtime), model(), new Sgd(.125)).compile();
             var x = runtime.upload(SCALAR, doubles(3));
             var y = runtime.upload(SCALAR, doubles(0));
             var wrongShape = runtime.upload(new TensorDescriptor(DataType.FLOAT64, Shape.of(1)), doubles(3));
             var wrongType = runtime.upload(new TensorDescriptor(DataType.FLOAT32, Shape.scalar()), floats(3));
             var foreign = other.upload(SCALAR, doubles(3))) {
            StateSnapshot old = session.snapshot();
            assertThrows(IllegalArgumentException.class, () -> session.step(List.of(wrongShape, y)));
            assertThrows(IllegalArgumentException.class, () -> session.step(List.of(wrongType, y)));
            assertThrows(IllegalArgumentException.class, () -> session.step(List.of(foreign, y)));
            assertThrows(IllegalArgumentException.class, () -> session.step(List.of(x)));
            assertThrows(IllegalArgumentException.class, () -> session.restore(session.modelSnapshot()));
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(HostValue.floats(Shape.scalar(), 3), HostValue.doubles(Shape.scalar(), 0))));
            DeviceBuffer closed = runtime.upload(SCALAR, doubles(3));
            closed.close();
            assertThrows(IllegalStateException.class, () -> session.step(List.of(closed, y)));
            assertSnapshot(old, session.snapshot());
            try (var result = session.step(List.of(x, y))) { assertEquals(36, scalar(result.loss().toHost())); }
        }
    }

    @Test
    void coreSourceRequiresValuesAndValidReadOnlyInferenceWithoutFallback() {
        Core core = core(new Sgd(.125));
        Tensor p = Tensor.input(SCALAR);
        Tensor x = Tensor.input(SCALAR);
        var writable = StateCapture.capture(CaptureRequest.forward(List.of(p.mul(x))).withInputs(List.of(x, p)),
                core.initial().schema(), Map.of(WEIGHT, p), Map.of(WEIGHT, p.add(x)));
        var wrongSchema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.BUFFER, SCALAR)));
        var wrongRole = StateCapture.capture(CaptureRequest.forward(List.of(p.mul(x))).withInputs(List.of(x, p)),
                wrongSchema, Map.of(WEIGHT, p), Map.of());
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            assertThrows(IllegalStateException.class, () -> execution.training(core.step()).compile());
            assertThrows(IllegalArgumentException.class, () -> execution.training(core.step())
                    .initialState(core.initial()).inference(writable).compile());
            assertThrows(IllegalArgumentException.class, () -> execution.training(core.step())
                    .initialState(core.initial()).inference(wrongRole).compile());
            assertThrows(IllegalStateException.class, () -> execution.training(core.step()).initialState(core.initial())
                    .resume(core.step().initialState(core.initial())));
            assertThrows(IllegalStateException.class, () -> execution.training(core.step())
                    .resume(core.step().initialState(core.initial())).initialState(core.initial()));
            try (var session = execution.training(core.step()).initialState(core.initial()).compile()) {
                assertThrows(IllegalStateException.class, session::inferenceInputDescriptors);
                assertThrows(IllegalStateException.class, () -> session.infer(List.of()));
                assertEquals(4, session.run(List.of(HostValue.doubles(Shape.scalar(), 2))).toDoubleArray()[0]);
            }
        }
    }

    @Test
    void mixedModelDefaultsInitializeOnlyAtCompileAndObjectiveSuspendsAmbientAutocast() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        Model model = Model.builder().input(DataType.FLOAT32, 1, 1).precision(PrecisionPolicy.MIXED_FLOAT16)
                .linear(weight).build();
        try (var runtime = XlaBackend.open()) {
            TrainingBuilder builder = Execution.on(runtime).training(model)
                    .objective(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1)), (prediction, target) -> {
                        Tensor error = prediction.cast(DataType.FLOAT32).sub(target);
                        Tensor gain = Tensor.full(Shape.of(1, 1), ScalarValue.float32(100000));
                        return error.mul(error).matmul(gain).sum().mul(ScalarValue.float32(.00001f));
                    }).optimizer(new Sgd(.125));
            // The supplied frontend weight carries no data; an explicit detached value is required.
            assertThrows(IllegalStateException.class, builder::compile);
            StateSnapshot initial = model.initialState(Map.of(model.parameters().getFirst(), floats(2)));
            try (var session = Autocast.to(DataType.BFLOAT16).call(() -> builder.initialState(initial).compile());
                 var input = runtime.upload(model.inputDescriptor(), floats(1))) {
                assertEquals(4, session.run(List.of(HostValue.floats(Shape.of(1, 1), 1),
                        HostValue.floats(Shape.of(1, 1), 0))).toFloatArray()[0]);
                assertEquals(1.5f, ByteBuffer.wrap(bytes(session.modelSnapshot(), model.parameters().getFirst()))
                        .order(ByteOrder.nativeOrder()).getFloat());
                try (var inference = session.infer(List.of(input))) {
                    short bits = ByteBuffer.wrap(inference.outputs().getFirst().toHost()).order(ByteOrder.nativeOrder()).getShort();
                    assertEquals(1.5f, Float.float16ToFloat(bits));
                }
            }
            Model automatic = Model.builder().input(DataType.FLOAT32, 1, 1).linear(1, false).build();
            StateSnapshot expected = automatic.initialState();
            try (var session = Execution.on(runtime).training(automatic)
                    .objective(automatic.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                    .optimizer(new Sgd(.125)).compile()) {
                assertSnapshot(expected, session.modelSnapshot());
            }
        }
    }

    @Test
    void multiInputModelOrdersDataThenTargetAndRejectsSimpleMultiOutputObjective() {
        Tensor p = Tensor.input(SCALAR);
        var schema = schema(p);
        var initial = StateSnapshot.of(schema, Map.of(WEIGHT, doubles(2)));
        Model multi = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR, SCALAR), schema,
                Map.of(WEIGHT, p), initial,
                (inputs, state, mode) -> ForwardResult.of(inputs.get(0).mul(state.get(WEIGHT)).add(inputs.get(1))));
        Model outputs = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), schema,
                Map.of(WEIGHT, p), initial, (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst(), state.get(WEIGHT))));
        try (var runtime = XlaBackend.open();
             var session = regression(Execution.on(runtime), multi, new Sgd(.125)).compile()) {
            assertEquals(List.of(SCALAR, SCALAR, SCALAR), session.inputDescriptors());
            assertEquals(49, session.run(List.of(HostValue.doubles(Shape.scalar(), 3),
                    HostValue.doubles(Shape.scalar(), 1), HostValue.doubles(Shape.scalar(), 0))).toDoubleArray()[0]);
            assertEquals(-3.25, scalar(bytes(session.modelSnapshot(), WEIGHT)));
            assertThrows(IllegalArgumentException.class, () -> Execution.on(runtime).training(outputs)
                    .objective(SCALAR, Tensor::mul));
        }
    }

    @Test
    void reentrantNativeTraceMutationRejectsWithoutPoisoningSessionAndRuntimeClosureIsBorrowed() {
        var reference = new AtomicReference<TrainingSession>();
        var saved = new AtomicReference<StateSnapshot>();
        var rejections = new AtomicInteger();
        TraceContext trace = TraceContext.of(event -> {
            TrainingSession session = reference.get();
            if (session == null || event.phase() != TracePhase.EXECUTE) return;
            assertThrows(IllegalStateException.class, session::close);
            assertThrows(IllegalStateException.class, () -> session.restore(saved.get()));
            assertThrows(IllegalStateException.class, session::snapshot);
            assertFalse(session.isClosed());
            rejections.incrementAndGet();
        });
        DeviceRuntime runtime = XlaBackend.open(trace);
        TrainingSession session = regression(Execution.on(runtime), model(), new Sgd(.125)).compile();
        try {
            reference.set(session);
            saved.set(session.snapshot());
            assertEquals(4, session.run(List.of(HostValue.doubles(Shape.scalar(), 1),
                    HostValue.doubles(Shape.scalar(), 0))).toDoubleArray()[0]);
            assertTrue(rejections.get() > 0);
            assertEquals(1.5, scalar(bytes(session.modelSnapshot(), WEIGHT)));
            runtime.close();
            assertTrue(session.isClosed());
            assertThrows(IllegalStateException.class, session::snapshot);
            session.close();
            session.close();
        } finally {
            session.close();
            runtime.close();
        }
    }

    private static TrainingBuilder regression(Execution execution, Model model, Optimizer optimizer) {
        return execution.training(model).objective(SCALAR, (prediction, target) -> {
            Tensor error = prediction.sub(target);
            return error.mul(error);
        }).optimizer(optimizer);
    }

    private static Model model() {
        Tensor p = Tensor.input(SCALAR);
        StateSchema schema = schema(p);
        return Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), schema, Map.of(WEIGHT, p),
                StateSnapshot.of(schema, Map.of(WEIGHT, doubles(2))),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get(WEIGHT))));
    }

    private static Core core(Optimizer optimizer) {
        Tensor p = Tensor.input(SCALAR);
        Tensor x = Tensor.input(SCALAR);
        StateSchema schema = schema(p);
        TrainingRequest request = new TrainingRequest(p.mul(x), List.of(x), schema, Map.of(WEIGHT, p), List.of(WEIGHT));
        var step = TrainingStep.capture(request, optimizer);
        StatefulGraph inference = StateCapture.capture(CaptureRequest.forward(List.of(p.mul(x))).withInputs(List.of(x, p)),
                schema, Map.of(WEIGHT, p), Map.of());
        return new Core(step, inference, StateSnapshot.of(schema, Map.of(WEIGHT, doubles(2))));
    }

    private record Core(TrainingStep step, StatefulGraph inference, StateSnapshot initial) {}

    private static StateSchema schema(Tensor parameter) {
        return new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, parameter.descriptor())));
    }

    private static String counter(Optimizer optimizer) {
        return optimizer instanceof Sgd ? "optimizer/sgd/step" : "optimizer/adamw/step";
    }

    private static List<TraceCacheStatus> compileStatuses(List<TraceEvent> events) {
        return events.stream().filter(event -> event.phase() == TracePhase.COMPILE)
                .map(event -> ((TracePayload.Compilation) event.payload().orElseThrow()).cacheStatus()).toList();
    }

    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(event -> event.phase() == phase).count();
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
        }
    }

    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }
    private static double scalar(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getDouble(); }
    private static byte[] doubles(double value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array(); }
    private static byte[] floats(float value) { return ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putFloat(value).array(); }
}
