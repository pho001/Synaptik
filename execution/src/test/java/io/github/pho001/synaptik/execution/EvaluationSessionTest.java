package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class EvaluationSessionTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());

    @Test
    void capturesMetricsWithOriginalForwardAndLossOnlyGradientAndReusesBackendGraphs() {
        var trainingCalls = new AtomicInteger();
        var inferenceCalls = new AtomicInteger();
        var metricCalls = new AtomicInteger();
        Tensor p = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, SCALAR)));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), schema, Map.of("p", p),
                StateSnapshot.of(schema, Map.of("p", doubles(2))), (inputs, state, mode) -> {
                    (mode == ForwardMode.TRAINING ? trainingCalls : inferenceCalls).incrementAndGet();
                    return ForwardResult.of(inputs.getFirst().mul(state.get("p")));
                });
        trainingCalls.set(0);
        inferenceCalls.set(0);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = Autocast.to(DataType.FLOAT16).call(() -> Execution.on(runtime).training(model)
                     .objective(SCALAR, (prediction, target) -> prediction.sub(target).sum())
                     .metric("square", (prediction, target) -> {
                         assertFalse(Autocast.isEnabled());
                         metricCalls.incrementAndGet();
                         return MetricValue.mean(prediction.mul(prediction));
                     }).optimizer(new Sgd(.25)).compile());
             var x = runtime.upload(SCALAR, doubles(3));
             var y = runtime.upload(SCALAR, doubles(0))) {
            assertEquals(1, trainingCalls.get());
            assertEquals(1, inferenceCalls.get());
            assertEquals(2, metricCalls.get());
            assertEquals(List.of("square"), session.metricNames());
            assertEquals(List.of("square"), session.evaluationMetricNames());
            assertEquals(List.of(SCALAR, SCALAR), session.evaluationInputDescriptors(), "Ignored target remains declared");
            assertEquals(List.of(SCALAR), session.inferenceInputDescriptors());
            long compilations = count(events, TracePhase.COMPILE);
            long downloads = count(events, TracePhase.DEVICE_TO_HOST);
            try (var result = session.step(List.of(x, y))) {
                assertEquals(downloads, count(events, TracePhase.DEVICE_TO_HOST));
                assertEquals(3, result.outputs().size());
                assertEquals(6, number(result.loss().toHost()));
                assertEquals(36, number(result.outputs().get(1).toHost()));
                assertEquals(1, integer(result.outputs().get(2).toHost()));
            }
            assertEquals(1.25, number(session.modelSnapshot().data("p").toArray(JAVA_BYTE)),
                    "Only objective gradient 3 is applied, not square metric gradient 36");
            var saved = session.snapshot();
            long version = session.stateVersion();
            events.clear();
            var evaluation = session.evaluate(List.of(x, y));
            assertEquals(0, count(events, TracePhase.DEVICE_TO_HOST));
            assertEquals(0, count(events, TracePhase.HOST_TO_DEVICE));
            try (evaluation) {
                assertEquals(2, evaluation.outputs().size());
                assertEquals(14.0625, number(evaluation.outputs().get(0).toHost()));
                assertEquals(1, integer(evaluation.outputs().get(1).toHost()));
                assertEquals(16, events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_HOST)
                        .map(e -> (TracePayload.Transfer) e.payload().orElseThrow())
                        .mapToLong(TracePayload.Transfer::byteCount).sum());
                assertEquals(version, session.stateVersion());
                assertSnapshot(saved, session.snapshot());
                try (var ignored = session.step(List.of(x, y))) {}
                session.close();
                assertFalse(runtime.isClosed());
                assertFalse(x.isClosed());
                assertFalse(y.isClosed());
                assertEquals(14.0625, number(evaluation.outputs().getFirst().toHost()));
                assertEquals(1.25, number(evaluation.nextState().snapshot().data("p").toArray(JAVA_BYTE)));
            }
            assertTrue(evaluation.isClosed());
            assertThrows(IllegalStateException.class, () -> session.evaluate(List.of(x, y)));
            assertEquals(0, count(events, TracePhase.COMPILE));
            assertTrue(compilations > 0);
            assertEquals(1, trainingCalls.get());
            assertEquals(1, inferenceCalls.get());
            assertEquals(2, metricCalls.get());
        }
    }

    @Test
    void inferenceEvaluationPreservesAdamScalerBatchNormAndDropoutStateForPureAndMixedDtypes() {
        for (var policy : List.of(PrecisionPolicy.FLOAT64, PrecisionPolicy.FLOAT32,
                PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            DataType type = policy.parameterType();
            Model model = Model.builder().input(type, 2, 1).precision(policy).seed(17)
                    .batchNorm(1, .25, 1).dropout(.5).build();
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).training(model)
                         .objective(model.outputDescriptor(), (prediction, target) -> prediction.mul(target).sum())
                         .metric("prediction", (prediction, ignored) -> MetricValue.mean(prediction.cast(type)))
                         .optimizer(new AdamW(.05, .5, .75, .2, .1))
                         .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile();
                 var x = runtime.upload(model.inputDescriptor(), encode(type, 1, 3));
                 var target = runtime.upload(model.outputDescriptor(), encode(model.outputDescriptor().dataType(), 1, 1))) {
                try (var training = session.step(List.of(x, target))) {
                    // Sum comes from the same stochastic predictions as the objective.
                    assertEquals(number(training.loss().toHost(), model.outputDescriptor().dataType()),
                            number(training.outputs().get(1).toHost(), type), .02);
                }
                StateSnapshot before = session.snapshot();
                long version = session.stateVersion();
                double mean = number(before.data("layers/0/runningMean").toArray(JAVA_BYTE), type);
                double variance = number(before.data("layers/0/runningVariance").toArray(JAVA_BYTE), type);
                double scale = number(before.data("layers/0/scale").toArray(JAVA_BYTE), type);
                double bias = number(before.data("layers/0/bias").toArray(JAVA_BYTE), type);
                double expected = ((1 - mean) + (3 - mean)) / Math.sqrt(variance + 1) * scale + 2 * bias;
                for (int i = 0; i < 3; i++) {
                    try (var result = session.evaluate(List.of(x, target)); var inference = session.infer(List.of(x))) {
                        double actual = number(result.outputs().get(0).toHost(), type);
                        assertEquals(expected, actual, type == DataType.FLOAT64 ? 1e-12 : .02, policy.name());
                        assertEquals(2, integer(result.outputs().get(1).toHost()));
                        assertEquals(Shape.scalar(), result.outputs().get(0).descriptor().shape());
                        assertEquals(type, result.outputs().get(0).descriptor().dataType());
                        assertEquals(2, result.outputs().size());
                        assertEquals(1, inference.outputs().size());
                    }
                }
                assertEquals(version, session.stateVersion());
                assertSnapshot(before, session.snapshot());
            }
        }
    }

    @Test
    void advancedEvaluationWorksWithoutInferenceAndRejectsBadInputsWithoutChangingState() {
        Tensor p = Tensor.input(SCALAR), x = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, SCALAR)));
        var step = TrainingStep.capture(new TrainingRequest(p.mul(x), List.of(x), schema,
                Map.of("p", p), List.of("p")), new Sgd(.25));
        var metric = new MetricValue(p.mul(x), Tensor.scalar(ScalarValue.int64(9007199254740993L)));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(metric.total(), metric.count()))
                .withInputs(List.of(x, p)), schema, Map.of("p", p), Map.of());
        var evaluation = new EvaluationProgram(graph, List.of("exact"));
        var initial = StateSnapshot.of(schema, Map.of("p", doubles(2)));
        try (var runtime = XlaBackend.open(); var foreignRuntime = XlaBackend.open();
             var session = Execution.on(runtime).training(step).initialState(initial).evaluation(evaluation).compile();
             var input = runtime.upload(SCALAR, doubles(3));
             var wrongShape = runtime.upload(new TensorDescriptor(DataType.FLOAT64, Shape.of(1)), doubles(3));
             var wrongType = runtime.upload(new TensorDescriptor(DataType.INT64, Shape.scalar()), doubles(3));
             var closed = runtime.upload(SCALAR, doubles(3));
             var foreign = foreignRuntime.upload(SCALAR, doubles(3))) {
            assertTrue(session.hasEvaluation());
            assertTrue(session.metricNames().isEmpty());
            assertThrows(IllegalStateException.class, session::program);
            var saved = session.snapshot();
            assertThrows(IllegalArgumentException.class, () -> session.evaluate(List.of()));
            assertThrows(IllegalArgumentException.class, () -> session.evaluate(List.of(wrongShape)));
            assertThrows(IllegalArgumentException.class, () -> session.evaluate(List.of(wrongType)));
            assertThrows(IllegalArgumentException.class, () -> session.evaluate(List.of(foreign)));
            closed.close();
            assertThrows(IllegalStateException.class, () -> session.evaluate(List.of(closed)));
            assertEquals(0, session.stateVersion());
            assertSnapshot(saved, session.snapshot());
            try (var result = session.evaluate(List.of(input))) {
                assertEquals(6, number(result.outputs().get(0).toHost()));
                assertEquals(9007199254740993L, integer(result.outputs().get(1).toHost()));
            }
            var incompatible = new StateSchema(List.of(new StateEntry("p", StateRole.BUFFER, SCALAR)));
            var wrongGraph = StateCapture.capture(CaptureRequest.forward(List.of(metric.total(), metric.count()))
                    .withInputs(List.of(x, p)), incompatible, Map.of("p", p), Map.of());
            assertThrows(IllegalArgumentException.class, () -> Execution.on(runtime).training(step).initialState(initial)
                    .evaluation(new EvaluationProgram(wrongGraph, List.of("exact"))).compile());
            try (var plain = Execution.on(runtime).training(step).initialState(initial).compile()) {
                assertFalse(plain.hasEvaluation());
                assertThrows(IllegalStateException.class, plain::evaluationMetricNames);
                assertThrows(IllegalStateException.class, plain::evaluationInputDescriptors);
                assertThrows(IllegalStateException.class, () -> plain.evaluate(List.of(input)));
            }
        }
    }

    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(e -> e.phase() == phase).count();
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                    actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }

    private static byte[] encode(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float16Bits.fromDouble(value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException("Unsupported floating test dtype: " + type);
            }
        }
        return bytes.array();
    }

    private static byte[] doubles(double value) { return encode(DataType.FLOAT64, value); }
    private static double number(byte[] bytes) { return number(bytes, DataType.FLOAT64); }
    private static double number(byte[] bytes, DataType type) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        return switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            default -> throw new IllegalArgumentException("Unsupported floating test dtype: " + type);
        };
    }
    private static long integer(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getLong(); }
}
