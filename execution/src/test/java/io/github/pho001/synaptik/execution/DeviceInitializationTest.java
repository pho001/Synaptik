package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.xla.XlaBackend;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.junit.jupiter.api.Assertions.*;

class DeviceInitializationTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final StateSchema SCHEMA = new StateSchema(List.of(
            new StateEntry("weight", StateRole.PARAMETER, SCALAR),
            new StateEntry("offset", StateRole.BUFFER, SCALAR)));
    @TempDir Path directory;

    @Test void inferenceRunsDualRecipesOnDeviceAndImportsHostOnlyValuesOnce() {
        for (boolean polymorphic : List.of(false, true)) {
            var spy = new Spy();
            var descriptor = polymorphic
                    ? new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("batch"))) : SCALAR;
            Model model = model(descriptor, spy);
            try (var runtime = XlaBackend.open()) {
                try (var session = Execution.on(runtime).inference(model).initializeOnDevice().specializationLimit(1).compile()) {
                    for (int size : new int[]{1, 2, 1}) {
                        Shape shape = polymorphic ? Shape.of(size) : Shape.scalar();
                        double[] values = new double[polymorphic ? size : 1];
                        java.util.Arrays.fill(values, 1);
                        for (double value : session.run(List.of(HostValue.doubles(shape, values))).getFirst().toDoubleArray()) {
                            assertEquals(3, value);
                        }
                    }
                    assertEquals(1, spy.symbolic.get());
                    assertEquals(1, spy.hostOnly.get());
                    assertState(values(2, 1), session.snapshot());
                }
            }
        }
    }

    @Test void trainingInitializesOncePersistsSgdUpdatesAndSavedValuesOverrideRecipes() throws Exception {
        for (boolean polymorphic : List.of(false, true)) {
            var spy = new Spy();
            var events = new ArrayList<TraceEvent>();
            var descriptor = polymorphic
                    ? new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("batch"))) : SCALAR;
            Model model = model(descriptor, spy);
            var input = HostValue.doubles(polymorphic ? Shape.of(1) : Shape.scalar(), 1);
            var batch = List.of(input, input);
            Path saved = directory.resolve("training-" + polymorphic + ".synmodel");
            StateSnapshot checkpoint;
            try (var runtime = XlaBackend.open(TraceContext.of(events::add))) {
                try (var session = training(Execution.on(runtime), model).initializeOnDevice().specializationLimit(1).compile()) {
                    assertEquals(4, session.run(batch).toDoubleArray()[0]);
                    long compiled = count(events, TracePhase.COMPILE);
                    assertEquals(2.25, session.run(batch).toDoubleArray()[0]);
                    assertEquals(compiled, count(events, TracePhase.COMPILE));
                    assertState(values(1.125, 1), session.modelSnapshot());
                    checkpoint = session.snapshot();
                    session.save(saved);
                    session.restore(checkpoint);
                    assertState(checkpoint, session.snapshot());
                }
                assertEquals(1, spy.symbolic.get());
                try (var resumed = training(Execution.on(runtime), model).initializeOnDevice().resume(checkpoint).compile();
                     var restored = Execution.on(runtime).load(saved).compileTraining();
                     var supplied = training(Execution.on(runtime), model).initializeOnDevice().initialState(values(7, 5)).compile();
                     var inference = Execution.on(runtime).inference(model).initializeOnDevice().initialState(values(7, 5)).compile()) {
                    assertState(checkpoint, resumed.snapshot());
                    assertState(checkpoint, restored.snapshot());
                    assertState(values(7, 5), supplied.modelSnapshot());
                    assertEquals(12, inference.run(List.of(input)).getFirst().toDoubleArray()[0]);
                    assertArrayEquals(resumed.run(batch).toByteArray(), restored.run(batch).toByteArray());
                    assertState(resumed.snapshot(), restored.snapshot());
                }
                assertEquals(1, spy.symbolic.get(), "Restored and explicitly supplied values must bypass recipes");
                assertEquals(1, spy.hostOnly.get());
            }
        }
    }

    @Test void freshAndRestoredTrainingKeepInferenceOnlyCalibrationButUseDifferentOptimizerHistory() throws Exception {
        var weight = new StateEntry("weight", StateRole.PARAMETER, SCALAR);
        var calibration = new StateEntry("calibration", StateRole.BUFFER, SCALAR);
        var schema = new StateSchema(List.of(weight, calibration));
        var values = StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.scalar(), 2).toByteArray(),
                "calibration", HostValue.doubles(Shape.scalar(), 3).toByteArray()));
        var model = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), schema,
                Map.of("weight", Tensor.input(SCALAR), "calibration", Tensor.input(SCALAR)),
                (inputs, state, mode) -> {
                    var linear = inputs.getFirst().mul(state.get("weight"));
                    return ForwardResult.of(mode == ForwardMode.INFERENCE ? linear.add(state.get("calibration")) : linear);
                });
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var x = runtime.upload(SCALAR, HostValue.doubles(Shape.scalar(), 1).data());
                 var host = training(Execution.on(runtime), model).initialState(values).compile();
                 var device = training(Execution.on(runtime), model).initialState(values).initializeOnDevice().compile()) {
                for (var session : List.of(host, device)) {
                    assertState(values, session.modelSnapshot());
                    try (var prediction = session.infer(List.of(x))) {
                        assertEquals(5, HostValue.copyOf(SCALAR, prediction.outputs().getFirst().toHost()).toDoubleArray()[0]);
                    }
                }
                device.run(batch());
                var trained = device.artifact();
                var capture = trained.program().training().orElseThrow();
                var metadata = new TrainingStep(capture.graph(),
                        new StateSchema(List.of(weight)), capture.optimizer(), capture.parameters(), capture.lossScaling(),
                        capture.metrics(), capture.learningRate(), capture.parameterGroups(), capture.accumulationClear());
                var program = new ModelProgram(trained.program().inference(), Optional.of(metadata), Map.of());
                var path = directory.resolve("calibrated-" + provider + ".synmodel");
                Artifacts.save(path, new ModelArtifact(program, trained.state()));
                var saved = Artifacts.load(path);
                assertEquals(1, saved.state().data("optimizer/sgd/step").get(JAVA_LONG_UNALIGNED, 0));
                var fresh = saved.resetTrainingState();
                var loadedStep = saved.program().training().orElseThrow();
                var retained = saved.state().project(schema);
                assertThrows(IllegalArgumentException.class,
                        () -> loadedStep.initialState(retained.project(loadedStep.modelSchema())));
                assertState(fresh.state(), loadedStep.initialState(retained));
                var execution = Execution.on(runtime);
                try (var hostRestart = execution.training(loadedStep).initialState(retained).compile();
                     var deviceRestart = execution.training(loadedStep).initialState(retained).initializeOnDevice().compile()) {
                    assertState(fresh.state(), hostRestart.snapshot());
                    assertState(fresh.state(), deviceRestart.snapshot());
                }
                try (var resumed = execution.load(saved).compileTraining();
                     var restarted = Execution.on(runtime).load(fresh).compileTraining();
                     var exactPrediction = resumed.infer(List.of(x));
                     var freshPrediction = restarted.infer(List.of(x))) {
                    assertState(trained.state(), resumed.snapshot());
                    assertEquals(3, restarted.snapshot().data("calibration").get(JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(0, restarted.snapshot().data("optimizer/sgd/step").get(JAVA_LONG_UNALIGNED, 0));
                    var expectedPrediction = 3 + trained.state().data("weight").get(JAVA_DOUBLE_UNALIGNED, 0);
                    assertEquals(expectedPrediction,
                            HostValue.copyOf(SCALAR, exactPrediction.outputs().getFirst().toHost()).toDoubleArray()[0]);
                    assertArrayEquals(exactPrediction.outputs().getFirst().toHost(), freshPrediction.outputs().getFirst().toHost());
                    assertArrayEquals(device.run(batch()).toByteArray(), resumed.run(batch()).toByteArray());
                    assertState(device.snapshot(), resumed.snapshot());
                }
            }
        }
    }

    @Test void deviceAuxiliaryInitializationMatchesHostAndPendingResumePreservesEverySlot() {
        var spy = new Spy();
        Model model = model(SCALAR, spy);
        try (var runtime = XlaBackend.open();
             var device = accumulated(Execution.on(runtime), model).initializeOnDevice().compile();
             var host = accumulated(Execution.on(runtime), model).initialState(values(2, 1)).compile();
             var x = runtime.upload(SCALAR, HostValue.doubles(Shape.scalar(), 1).toByteArray());
             var y = runtime.upload(SCALAR, HostValue.doubles(Shape.scalar(), 1).toByteArray())) {
            assertState(host.snapshot(), device.snapshot());
            assertEquals(new AccumulationState(0, 0), device.accumulationState());
            assertEquals(.125, device.learningRateState().baseRate());
            try (var a = device.step(List.of(x, y), GradientMode.ACCUMULATE);
                 var b = host.step(List.of(x, y), GradientMode.ACCUMULATE)) {
                assertArrayEquals(a.loss().toHost(), b.loss().toHost());
            }
            assertEquals(new AccumulationState(0, 1), device.accumulationState());
            StateSnapshot pending = device.snapshot();
            assertState(host.snapshot(), pending);
            try (var resumed = accumulated(Execution.on(runtime), model).initializeOnDevice().resume(pending).compile();
                 var a = resumed.step(List.of(x, y), GradientMode.ACCUMULATE_AND_STEP);
                 var b = host.step(List.of(x, y), GradientMode.ACCUMULATE_AND_STEP)) {
                assertArrayEquals(a.loss().toHost(), b.loss().toHost());
                assertEquals(new AccumulationState(1, 0), resumed.accumulationState());
                assertState(host.snapshot(), resumed.snapshot());
            }
            assertEquals(1, spy.symbolic.get());
        }
    }

    @Test void runnerInitializesOnceBeforeMicrobatchesAndRetainsUpdates() throws Exception {
        var spy = new Spy();
        Path path = directory.resolve("batches.synbatch");
        BatchFiles.save(path, List.of(new TrainingBatch(batch(), 1), new TrainingBatch(batch(), 1)));
        try (var runtime = XlaBackend.open(); var source = BatchFiles.open(path);
             var runner = TrainingRunner.create(training(Execution.on(runtime), model(SCALAR, spy)).initializeOnDevice(),
                     source, null, RunOptions.epochs(1))) {
            runner.run();
            StateSnapshot expectedModel = values(1.125, 1);
            var expectedSchema = new StateSchema(List.of(SCHEMA.entry("offset"), SCHEMA.entry("weight"),
                    new StateEntry("optimizer/sgd/step", StateRole.BUFFER,
                            new TensorDescriptor(DataType.INT64, Shape.scalar()))));
            assertState(StateSnapshot.of(expectedSchema, Map.of(
                    "offset", expectedModel.data("offset").toArray(JAVA_BYTE),
                    "weight", expectedModel.data("weight").toArray(JAVA_BYTE),
                    "optimizer/sgd/step", HostValue.longs(Shape.scalar(), 2).toByteArray())),
                    runner.modelArtifact().state());
            assertEquals(1, spy.symbolic.get());
            assertEquals(1, spy.hostOnly.get());
        }
    }

    @Test void initializerCodeLeaseIsReleasedWhileInferenceStateRemainsAlive() {
        var spy = new Spy();
        var events = new ArrayList<TraceEvent>();
        Model model = model(SCALAR, spy);
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var first = Execution.on(runtime).inference(model).initializeOnDevice().compile()) {
            events.clear();
            try (var second = Execution.on(runtime).inference(model).initializeOnDevice().compile()) {
                var compilations = events.stream().filter(e -> e.phase() == TracePhase.COMPILE)
                        .map(e -> (TracePayload.Compilation) e.payload().orElseThrow()).toList();
                assertEquals(2, compilations.size());
                assertEquals(TraceCacheStatus.HIT, compilations.getFirst().cacheStatus());
                assertEquals(TraceCacheStatus.MISS, compilations.getLast().cacheStatus(), "Initialization code must not leak a lease");
                assertState(first.snapshot(), second.snapshot());
            }
            assertEquals(3, first.run(List.of(HostValue.doubles(Shape.scalar(), 1))).getFirst().toDoubleArray()[0]);
        }
    }

    private static TrainingBuilder training(Execution execution, Model model) {
        return execution.training(model).objective(model.outputDescriptor(), (p, y) -> {
            var error = p.sub(y);
            return error.mul(error).sum();
        }).optimizer(new Sgd(.125));
    }

    private static TrainingBuilder accumulated(Execution execution, Model model) {
        return training(execution, model).optimizer(new AdamW(.125, .5, .75, .01, .1))
                .gradientAccumulation().lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64))
                .learningRate(LearningRateSchedule.warmupCosine(2, 10));
    }

    private static Model model(TensorDescriptor input, Spy spy) {
        return Model.define(PrecisionPolicy.FLOAT64, List.of(input), SCHEMA,
                Map.of("weight", Tensor.input(SCALAR), "offset", Tensor.input(SCALAR)),
                Map.of("weight", new Model.Initialization(spy, 23),
                        "offset", new Model.Initialization((entry, seed) -> {
                            spy.hostOnly.incrementAndGet();
                            return HostValue.doubles(Shape.scalar(), 1).toByteArray();
                        }, 0)),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight")).add(state.get("offset"))));
    }

    private static final class Spy implements Initializer {
        final AtomicInteger symbolic = new AtomicInteger();
        final AtomicInteger hostOnly = new AtomicInteger();
        @Override public Tensor initialize(Shape shape, DataType type, long seed) {
            assertEquals(23, seed);
            symbolic.incrementAndGet();
            return Tensor.full(shape, ScalarValue.float64(2));
        }
        @Override public byte[] initialize(StateEntry entry, long seed) {
            throw new AssertionError("Device initialization must never call the dual initializer's host method");
        }
    }

    private static StateSnapshot values(double weight, double offset) {
        return StateSnapshot.of(SCHEMA, Map.of("weight", HostValue.doubles(Shape.scalar(), weight).toByteArray(),
                "offset", HostValue.doubles(Shape.scalar(), offset).toByteArray()));
    }
    private static List<HostValue> batch() {
        return List.of(HostValue.doubles(Shape.scalar(), 1), HostValue.doubles(Shape.scalar(), 1));
    }
    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(e -> e.phase() == phase).count();
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }
}
