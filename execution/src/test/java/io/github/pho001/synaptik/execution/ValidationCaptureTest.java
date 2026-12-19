package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ValidationCaptureTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void hostPreparationKeepsSuppliedWeightsAndMintsIndependentEvaluationAbi(String backend) {
        var shape = Shape.of(2, 1);
        var descriptor = new TensorDescriptor(DataType.FLOAT64, shape);
        var mask = new TensorDescriptor(DataType.BOOL, shape);
        var model = Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64)
                .named("projection").linear(1, false).build();
        var values = model.initialState(Map.of("projection/weight", doubles(2)));
        var training = new ModelPreparation.Objective(0, descriptor, (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var evaluation = new ModelPreparation.Evaluation(0, mask, Map.of("kept", MetricValue::mean));
        var prepared = ModelPreparation.training(model, values, training, Optional.of(evaluation),
                new Sgd(.125), false, Optional.empty());
        Execution.validateInputs(prepared.program(), Execution.Phase.TRAINING, List.of(descriptor, descriptor));
        Execution.validateInputs(prepared.program(), Execution.Phase.EVALUATION, List.of(descriptor, mask));
        assertThrows(IllegalArgumentException.class, () -> Execution.validateInputs(prepared.program(),
                Execution.Phase.EVALUATION, List.of(descriptor, descriptor)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(prepared).compileTraining();
             var input = runtime.upload(descriptor, doubles(1, 2));
             var first = runtime.upload(mask, new byte[]{1, 0});
             var both = runtime.upload(mask, new byte[]{1, 1})) {
            assertEquals(10, session.run(List.of(HostValue.doubles(shape, 1, 2), HostValue.doubles(shape, 0, 0)))
                    .toDoubleArray()[0]);
            assertEquals(.75, number(session.snapshot().data("projection/weight").toArray(JAVA_BYTE)));
            for (var selection : List.of(first, both)) {
                try (var result = session.evaluate(List.of(input, selection))) {
                    assertEquals(selection == first ? .75 : 2.25, number(result.outputs().get(0).toHost()));
                    assertEquals(selection == first ? 1 : 2, integer(result.outputs().get(1).toHost()));
                }
            }
        }
    }

    @Test
    void maskedScalarBackendPublicationsSurviveStoredProgramCompilationWithoutCallbacks() {
        var callbacks = new AtomicInteger();
        var shape = Shape.of(2, 1);
        Tensor weight = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
        Model model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64).linear(weight).build();
        var maskDescriptor = new TensorDescriptor(DataType.BOOL, shape);
        try (var runtime = XlaBackend.open();
             var original = Execution.on(runtime).training(model)
                     .objective(maskDescriptor, (prediction, ignored) -> prediction.sum())
                     .metric("masked", (prediction, mask) -> {
                         callbacks.incrementAndGet();
                         return MetricValue.mean(prediction, mask);
                     }).metric("all", (prediction, ignored) -> MetricValue.mean(prediction))
                     .optimizer(new Sgd(.125))
                     .initialState(model.initialState(Map.of("layers/0/weight", doubles(2)))).compile();
             var x = runtime.upload(model.inputDescriptor(), doubles(1, Double.NaN));
             var mask = runtime.upload(maskDescriptor, new byte[]{1, 0});
             var none = runtime.upload(maskDescriptor, new byte[]{0, 0})) {
            assertEquals(2, callbacks.get(), "One callback per mode for masked metric");
            var artifact = original.artifact();
            try (var loaded = Execution.on(runtime).load(artifact).compileTraining();
                 var inference = Execution.on(runtime).load(artifact).compileInference()) {
                assertEquals(List.of("masked", "all"), loaded.metricNames());
                assertEquals(List.of("masked", "all"), loaded.evaluationMetricNames());
                assertTrue(inference.program().training().isEmpty());
                assertTrue(inference.program().evaluation().isEmpty());
                for (var session : List.of(original, loaded)) {
                    StateSnapshot before = session.snapshot();
                    try (var result = session.evaluate(List.of(x, mask))) {
                        assertEquals(4, result.outputs().size());
                        assertEquals(2, number(result.outputs().get(0).toHost()));
                        assertEquals(1, integer(result.outputs().get(1).toHost()));
                        assertTrue(Double.isNaN(number(result.outputs().get(2).toHost())));
                        assertEquals(2, integer(result.outputs().get(3).toHost()));
                    }
                    try (var result = session.evaluate(List.of(x, none))) {
                        assertEquals(0, number(result.outputs().get(0).toHost()));
                        assertEquals(0, integer(result.outputs().get(1).toHost()));
                    }
                    for (var entry : before.schema().entries()) {
                        assertArrayEquals(before.data(entry.name()).toArray(JAVA_BYTE),
                                session.snapshot().data(entry.name()).toArray(JAVA_BYTE));
                    }
                    assertEquals(0, session.stateVersion());
                }
                assertEquals(2, callbacks.get(), "Stored graph compilation and execution never call frontend metrics");
            }
        }
    }

    @Test
    void aliasedLossTotalsAndSharedInt64CountsKeepTheirTrainingAndEvaluationSlots() {
        Model model = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64)
                .linear(1, false).build().then(Tensor::sum);
        Tensor count = Tensor.scalar(io.github.pho001.synaptik.tensor.dtype.ScalarValue.int64(9007199254740993L));
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(model)
                     .objective(model.outputDescriptor(), (prediction, ignored) -> prediction)
                     .metric("first", (prediction, ignored) -> new MetricValue(prediction, count))
                     .metric("second", (prediction, ignored) -> new MetricValue(prediction, count))
                     .optimizer(new Sgd(.25))
                     .initialState(model.initialState(Map.of("layers/0/weight", doubles(2)))).compile();
             var x = runtime.upload(model.inputDescriptor(), doubles(3));
             var target = runtime.upload(model.outputDescriptor(), doubles(0))) {
            try (var result = session.step(List.of(x, target))) {
                assertEquals(5, result.outputs().size());
                for (int index : List.of(0, 1, 3)) assertEquals(6, number(result.outputs().get(index).toHost()));
                for (int index : List.of(2, 4)) {
                    assertEquals(9007199254740993L, integer(result.outputs().get(index).toHost()));
                }
            }
            assertEquals(1.25, number(session.modelSnapshot().data("layers/0/weight").toArray(JAVA_BYTE)));
            try (var loaded = Execution.on(runtime).load(session.artifact()).compileTraining();
                 var result = loaded.evaluate(List.of(x, target))) {
                assertEquals(List.of("first", "second"), loaded.evaluationMetricNames());
                assertEquals(4, result.outputs().size());
                for (int index : List.of(0, 2)) assertEquals(3.75, number(result.outputs().get(index).toHost()));
                for (int index : List.of(1, 3)) {
                    assertEquals(9007199254740993L, integer(result.outputs().get(index).toHost()));
                }
                assertEquals(0, loaded.stateVersion());
            }
        }
    }

    @Test
    void validationIsExplicitRunnerOnlyAndSourcesRemainBorrowed() throws Exception {
        Model model = Model.builder().input(DataType.FLOAT32, 1, 1).linear(1, false).build();
        var rows = List.of(List.of(HostValue.floats(Shape.of(1), 1), HostValue.floats(Shape.of(1), 0)));
        var dataset = Datasets.memory(rows);
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                    .optimizer(new Sgd(.125));
            assertThrows(IllegalArgumentException.class, () -> builder.metric(" ", MetricValue::mean));
            var options = RunOptions.epochs(1);
            var pristineTrain = train.snapshot();
            var pristineValidation = validation.snapshot();
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation, options),
                    "No implicit average-of-batch-loss metric");
            builder.metric("loss", (prediction, target) -> MetricValue.mean(prediction.sub(target)));
            assertThrows(IllegalArgumentException.class,
                    () -> builder.metric("loss", (prediction, target) -> MetricValue.mean(prediction)));
            try (var runner = TrainingRunner.create(builder, train, validation, options)) {
                assertEquals(pristineTrain, train.snapshot());
                assertEquals(pristineValidation, validation.snapshot());
            }
            assertEquals(pristineTrain, train.snapshot());
            assertEquals(pristineValidation, validation.snapshot());
            assertNotNull(train.peek());
            assertNotNull(validation.peek());
            assertFalse(runtime.isClosed());
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, train, options));
        }
    }

    @Test
    void evaluationRetainsNativeReentryGuardsAndDoesNotCommitDuringTraceCallbacks() {
        var reference = new AtomicReference<TrainingSession>();
        var rejections = new AtomicInteger();
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).linear(1, false).build();
        var runtime = XlaBackend.open(TraceContext.of(event -> {
            TrainingSession session = reference.get();
            if (session == null || event.phase() != TracePhase.EXECUTE) return;
            assertEquals(0, session.stateVersion());
            assertThrows(IllegalStateException.class, () -> session.evaluate(List.of()));
            assertThrows(IllegalStateException.class, session::snapshot);
            assertThrows(IllegalStateException.class, session::close);
            rejections.incrementAndGet();
        }));
        try (runtime;
             var session = Autocast.to(DataType.BFLOAT16).call(() -> Execution.on(runtime).training(model)
                     .objective(model.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                     .metric("value", (prediction, ignored) -> MetricValue.mean(prediction))
                     .optimizer(new Sgd(.125)).compile());
             var input = runtime.upload(model.inputDescriptor(), floats(1))) {
            reference.set(session);
            try (var result = session.evaluate(List.of(input, input))) {
                assertEquals(2, result.outputs().size());
            }
            assertTrue(rejections.get() > 0);
            assertEquals(0, session.stateVersion());
        }
    }

    private static byte[] doubles(double... values) {
        var buffer = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
    private static byte[] floats(float value) {
        return ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putFloat(value).array();
    }
    private static double number(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getDouble(); }
    private static long integer(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getLong(); }
}
