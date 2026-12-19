package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.*;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import static org.junit.jupiter.api.Assertions.*;

class SchedulerSessionTest {
    @Test void nativeTelemetryAndBaseControlUseOnlyExplicitScalarTransfersAndFrozenMetadata() {
        var events = new ArrayList<TraceEvent>();
        var model = model();
        var schedule = LearningRateSchedule.warmupCosine(2, 4).minRatio(.25);
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = builder(Execution.on(runtime), model).learningRate(schedule).compile();
             var input = runtime.upload(model.inputDescriptor(), bytes(1));
             var target = runtime.upload(model.outputDescriptor(), bytes(0))) {
            assertEquals(schedule, session.learningRateSchedule().orElseThrow());
            events.clear();
            assertEquals(new LearningRateState(0, .2, .5), session.learningRateState());
            assertEquals(3, events.size());
            assertTrue(events.stream().allMatch(e -> e.phase() == TracePhase.DEVICE_TO_HOST
                    && ((TracePayload.Transfer)e.payload().orElseThrow()).byteCount() == 8));
            events.clear();
            try (var result = session.step(List.of(input, target))) {
                assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.DEVICE_TO_HOST || e.phase() == TracePhase.HOST_TO_DEVICE || e.phase() == TracePhase.COMPILE));
                assertTrue(result.hasLearningRate());
                assertEquals(5, result.outputs().size());
                assertSame(result.outputs().get(3), result.learningRateFactor());
                assertSame(result.outputs().get(4), result.optimizerUpdates());
                assertEquals(1, number(result.learningRateFactor().toHost()));
                assertEquals(1, integer(result.optimizerUpdates().toHost()));
            }
            var before = session.snapshot();
            long version = session.stateVersion();
            events.clear();
            session.setBaseLearningRate(.1);
            assertEquals(version + 1, session.stateVersion());
            assertEquals(1, events.size());
            assertEquals(TracePhase.HOST_TO_DEVICE, events.getFirst().phase());
            assertEquals(8, ((TracePayload.Transfer)events.getFirst().payload().orElseThrow()).byteCount());
            var after = session.snapshot();
            for (var entry : before.schema().entries()) {
                if (!entry.name().equals(LearningRateState.BASE_STATE)) assertEquals(-1, before.data(entry.name()).mismatch(after.data(entry.name())));
            }
            for (double invalid : new double[]{-1, Double.NaN, Double.POSITIVE_INFINITY}) {
                assertThrows(IllegalArgumentException.class, () -> session.setBaseLearningRate(invalid));
            }
            assertEquals(version + 1, session.stateVersion());
            try (var result = session.step(List.of(input, target))) {
                assertEquals(.625, number(result.learningRateFactor().toHost()), 1e-14);
                assertEquals(2, integer(result.optimizerUpdates().toHost()));
            }
            var artifact = session.artifact();
            try (var loaded = Execution.on(runtime).load(artifact).shapes(ShapeBindings.empty()).compileTraining();
                 var inference = Execution.on(runtime).load(artifact).compileInference()) {
                assertEquals(schedule, loaded.learningRateSchedule().orElseThrow());
                assertEquals(session.learningRateState(), loaded.learningRateState());
                assertTrue(inference.program().training().isEmpty());
                assertFalse(inference.program().schema().entries().stream().anyMatch(e -> e.name().startsWith("training/learning_rate/")));
                try (var a = session.step(List.of(input, target)); var b = loaded.step(List.of(input, target))) {
                    assertArrayEquals(a.loss().toHost(), b.loss().toHost());
                    assertEquals(.25, number(a.learningRateFactor().toHost()));
                }
                var expected = session.snapshot();
                var actual = loaded.snapshot();
                for (var entry : expected.schema().entries()) assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())));
            }
        }
    }

    @Test void skippedOptimizerUpdatesKeepScheduleAndControlRejectsReentryAndClosedSessions() {
        var reference = new AtomicReference<TrainingSession>();
        var model = model();
        try (var runtime = XlaBackend.open(TraceContext.of(event -> {
            var session = reference.get();
            if (session != null && event.phase() == TracePhase.HOST_TO_DEVICE) {
                assertThrows(IllegalStateException.class, () -> session.setBaseLearningRate(.3));
                assertThrows(IllegalStateException.class, session::learningRateState);
            }
        })); var session = builder(Execution.on(runtime), model).learningRate(LearningRateSchedule.warmupCosine(2, 4))
                .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile();
             var bad = runtime.upload(model.inputDescriptor(), bytes(Double.POSITIVE_INFINITY));
             var target = runtime.upload(model.outputDescriptor(), bytes(0))) {
            reference.set(session);
            var before = session.learningRateState();
            try (var result = session.step(List.of(bad, target))) {
                assertEquals(0, integer(result.optimizerUpdates().toHost()));
                assertEquals(.5, number(result.learningRateFactor().toHost()));
            }
            assertEquals(before, session.learningRateState());
            session.setBaseLearningRate(0);
            assertEquals(0, session.learningRateState().rate());
            session.close();
            assertThrows(IllegalStateException.class, session::learningRateState);
            assertThrows(IllegalStateException.class, () -> session.setBaseLearningRate(.1));
        }
    }

    @Test void unscheduledSessionsKeepOriginalOutputsAndRejectRuntimeControl() {
        var model = model();
        try (var runtime = XlaBackend.open(); var session = builder(Execution.on(runtime), model).compile();
             var input = runtime.upload(model.inputDescriptor(), bytes(1));
             var target = runtime.upload(model.outputDescriptor(), bytes(0));
             var result = session.step(List.of(input, target))) {
            assertTrue(session.learningRateSchedule().isEmpty());
            assertFalse(result.hasLearningRate());
            assertEquals(3, result.outputs().size());
            assertThrows(IllegalStateException.class, result::learningRateFactor);
            assertThrows(IllegalStateException.class, result::optimizerUpdates);
            assertThrows(IllegalStateException.class, session::learningRateState);
            assertThrows(IllegalStateException.class, () -> session.setBaseLearningRate(.1));
        }
    }

    static Model model() {
        return Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
    }
    static TrainingBuilder builder(Execution execution, Model model) {
        return execution.training(model).initialState(model.initialState(Map.of(model.parameters().getFirst(), bytes(2))))
                .objective(model.outputDescriptor(), (prediction, target) -> prediction.sum())
                .metric("loss", (prediction, target) -> MetricValue.mean(prediction)).optimizer(new Sgd(.2));
    }
    private static byte[] bytes(double value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array(); }
    private static double number(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getDouble(); }
    private static long integer(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getLong(); }
}
