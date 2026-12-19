package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class AccumulationSessionTest {
    @Test void modesSumRatherThanMeanAndCacheExactlyOneControlPerModeWithoutImplicitDownloads() {
        var events = new ArrayList<TraceEvent>();
        var model = SchedulerSessionTest.model();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = SchedulerSessionTest.builder(Execution.on(runtime), model).gradientAccumulation().compile();
             var one = runtime.upload(model.inputDescriptor(), bytes(1));
             var three = runtime.upload(model.inputDescriptor(), bytes(3));
             var target = runtime.upload(model.outputDescriptor(), bytes(0))) {
            assertTrue(session.hasGradientAccumulation());
            assertEquals(List.of(model.inputDescriptor(), model.outputDescriptor()), session.inputDescriptors());
            assertEquals(new AccumulationState(0, 0), session.accumulationState());
            step(session, List.of(one, target), GradientMode.ACCUMULATE, events, true, 0, 1);
            step(session, List.of(one, target), GradientMode.ACCUMULATE, events, false, 0, 2);
            assertWeight(session, 2);
            step(session, List.of(three, target), GradientMode.ACCUMULATE_AND_STEP, events, true, 1, 0);
            assertWeight(session, 1); // (1 + 1 + 3) * .2, not their mean.
            step(session, List.of(three, target), GradientMode.ACCUMULATE, events, false, 1, 1);
            step(session, List.of(one, target), GradientMode.RESET_AND_STEP, events, true, 2, 0);
            assertWeight(session, .8); // RESET discards the previously pending gradient of three.
            step(session, List.of(one, target), GradientMode.RESET_AND_STEP, events, false, 3, 0);
            step(session, List.of(one, target), GradientMode.ACCUMULATE_AND_STEP, events, false, 4, 0);
            assertWeight(session, .4);
            events.clear();
            assertEquals(new AccumulationState(4, 0), session.accumulationState());
            assertEquals(2, events.size());
            assertTrue(events.stream().allMatch(e -> e.phase() == TracePhase.DEVICE_TO_HOST
                    && ((TracePayload.Transfer)e.payload().orElseThrow()).byteCount() == Long.BYTES));
            session.close();
            assertThrows(IllegalStateException.class, session::accumulationState);
            assertThrows(IllegalStateException.class, session::zeroGrad);
            assertFalse(runtime.isClosed());
        }
    }

    @Test void zeroGradUsesOnlyFrozenStateCodeAndPreservesModelOptimizerScalerAndLearningRate() {
        var events = new ArrayList<TraceEvent>();
        var model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64)
                .seed(19).batchNorm(1, .25, 1).dropout(.5).build();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var session = Execution.on(runtime).training(model)
                     .objective(model.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                     .optimizer(new Sgd(.2, .5, .1)).gradientAccumulation()
                     .learningRate(LearningRateSchedule.warmupCosine(2, 4))
                     .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile();
             var input = runtime.upload(model.inputDescriptor(), bytes(-1, 1));
             var target = runtime.upload(model.outputDescriptor(), bytes(0, 1))) {
            try (var ignored = session.step(List.of(input, target))) { }
            try (var ignored = session.step(List.of(input, target), GradientMode.ACCUMULATE)) { }
            assertEquals(new AccumulationState(1, 1), session.accumulationState());
            var before = session.snapshot();
            long version = session.stateVersion();
            events.clear();
            session.zeroGrad();
            assertEquals(version + 1, session.stateVersion());
            assertEquals(1, events.stream().filter(e -> e.phase() == TracePhase.COMPILE).count());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.HOST_TO_DEVICE
                    || e.phase() == TracePhase.DEVICE_TO_HOST || e.phase() == TracePhase.CAPTURE));
            var after = session.snapshot();
            for (var entry : before.schema().entries()) {
                if (entry.name().startsWith("training/accumulation/")) {
                    assertArrayEquals(new byte[Math.toIntExact(after.data(entry.name()).byteSize())],
                            after.data(entry.name()).toArray(java.lang.foreign.ValueLayout.JAVA_BYTE), entry.name());
                } else {
                    assertEquals(-1, before.data(entry.name()).mismatch(after.data(entry.name())), entry.name());
                }
            }
            assertEquals(new AccumulationState(1, 0), session.accumulationState());
            events.clear();
            session.zeroGrad();
            assertEquals(version + 2, session.stateVersion());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE
                    || e.phase() == TracePhase.HOST_TO_DEVICE || e.phase() == TracePhase.DEVICE_TO_HOST));
        }
    }

    @Test void learningRateAndAccumulationShareOneTrailingClockAndFrozenGroupsSurviveLoading() {
        var events = new ArrayList<TraceEvent>();
        var model = groupedModel();
        var groups = List.of(new ParameterGroup(List.of("c", "a"), new Adam(.2, .5, .75, .1, .01)),
                new ParameterGroup(List.of("b"), new Sgd(.3, .5, .01).nesterov(true)));
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace);
             var session = Execution.on(runtime, trace).training(model)
                     .objective(model.outputDescriptor(), (prediction, target) -> prediction)
                     .optimizer(new Adam(.1, .5, .75, .1, .01)).parameterGroups(groups)
                     .gradientAccumulation().learningRate(LearningRateSchedule.warmupCosine(2, 4)).compile();
             var input = runtime.upload(model.inputDescriptor(), bytes(1));
             var target = runtime.upload(model.outputDescriptor(), bytes(0))) {
            assertEquals(groups, session.parameterGroups());
            assertThrows(UnsupportedOperationException.class, () -> session.parameterGroups().clear());
            try (var result = session.step(List.of(input, target), GradientMode.ACCUMULATE)) {
                assertTrue(result.hasLearningRate());
                assertTrue(result.hasAccumulation());
                assertTrue(result.hasOptimizerUpdates());
                assertEquals(4, result.outputs().size());
                assertSame(result.outputs().get(1), result.learningRateFactor());
                assertSame(result.outputs().get(2), result.optimizerUpdates());
                assertSame(result.outputs().get(3), result.pendingGradientBatches());
                assertEquals(0, integer(result.optimizerUpdates().toHost()));
                assertEquals(1, integer(result.pendingGradientBatches().toHost()));
            }
            var artifact = session.artifact();
            var metadata = artifact.program().training().orElseThrow();
            events.clear();
            try (var loaded = Execution.on(runtime, trace).load(artifact).shapes(ShapeBindings.empty()).compileTraining()) {
                assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.CAPTURE));
                assertSame(metadata.accumulationClear().orElseThrow(),
                        loaded.program().training().orElseThrow().accumulationClear().orElseThrow());
                assertEquals(groups, loaded.parameterGroups());
                assertEquals(List.of("c", "a"), loaded.parameterGroups().getFirst().paths());
                assertEquals(new AccumulationState(0, 1), loaded.accumulationState());
                try (var expected = session.step(List.of(input, target), GradientMode.ACCUMULATE_AND_STEP);
                     var actual = loaded.step(List.of(input, target), GradientMode.ACCUMULATE_AND_STEP)) {
                    assertArrayEquals(expected.loss().toHost(), actual.loss().toHost());
                }
                assertEquals(1, loaded.learningRateState().updates());
                assertEquals(new AccumulationState(1, 0), loaded.accumulationState());
                assertState(session.snapshot(), loaded.snapshot());
                events.clear();
                loaded.zeroGrad();
                assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.CAPTURE));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void whereSelectsBothInt64CandidatesAboveTheFloat64ExactRange(String backend) {
        var predicate = Tensor.input(DataType.BOOL, Shape.of(2));
        var candidate = Tensor.input(DataType.INT64, Shape.scalar());
        var previous = Tensor.input(candidate.descriptor());
        var select = Tensor.where(predicate, candidate, previous);
        long first = 9_007_199_254_740_993L;
        long second = 9_007_199_254_740_995L;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var function = Execution.on(runtime).function(select).inputs(predicate, candidate, previous).compilePolymorphic()) {
            var results = function.run(List.of(HostValue.copyOf(predicate.descriptor(), new byte[]{1, 0}),
                    HostValue.longs(Shape.scalar(), first), HostValue.longs(Shape.scalar(), second)));
            assertArrayEquals(new long[]{first, second}, results.getFirst().toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void invalidScaledStepPreservesPendingOptimizerAndScheduleUntilAValidSumCommits(String backend) {
        var model = SchedulerSessionTest.model();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = SchedulerSessionTest.builder(Execution.on(runtime), model).gradientAccumulation()
                     .learningRate(LearningRateSchedule.constant())
                     .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).compile();
             var one = runtime.upload(model.inputDescriptor(), bytes(1));
             var three = runtime.upload(model.inputDescriptor(), bytes(3));
             var invalid = runtime.upload(model.inputDescriptor(), bytes(Double.POSITIVE_INFINITY));
             var target = runtime.upload(model.outputDescriptor(), bytes(0))) {
            try (var result = session.step(List.of(one, target), GradientMode.ACCUMULATE)) {
                assertEquals(0, integer(result.optimizerUpdates().toHost()));
                assertEquals(1, integer(result.pendingGradientBatches().toHost()));
            }
            var before = session.snapshot();
            var rate = session.learningRateState();
            try (var result = session.step(List.of(invalid, target), GradientMode.ACCUMULATE_AND_STEP)) {
                assertEquals(0, integer(result.optimizerUpdates().toHost()));
                assertEquals(1, integer(result.pendingGradientBatches().toHost()));
            }
            assertEquals(new AccumulationState(0, 1), session.accumulationState());
            assertEquals(rate, session.learningRateState());
            var after = session.snapshot();
            String scaleName = "training/loss_scale/scale";
            assertEquals(8, before.data(scaleName).get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
            assertEquals(4, after.data(scaleName).get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
            for (var entry : before.schema().entries()) {
                if (!entry.name().equals(scaleName)) {
                    assertEquals(-1, before.data(entry.name()).mismatch(after.data(entry.name())), entry.name());
                }
            }
            try (var result = session.step(List.of(three, target), GradientMode.ACCUMULATE_AND_STEP)) {
                assertEquals(1, integer(result.optimizerUpdates().toHost()));
                assertEquals(0, integer(result.pendingGradientBatches().toHost()));
            }
            assertWeight(session, 1.2);
            assertEquals(new AccumulationState(1, 0), session.accumulationState());
        }
    }

    @Test void hostModeOverloadCommitsPendingWithoutChangingTheDefaultResetBehavior() {
        var model = SchedulerSessionTest.model();
        try (var runtime = XlaBackend.open();
             var session = SchedulerSessionTest.builder(Execution.on(runtime), model).gradientAccumulation().compile()) {
            var values = List.of(HostValue.doubles(Shape.of(1, 1), 1), HostValue.doubles(Shape.of(1, 1), 0));
            assertEquals(2, session.run(values, GradientMode.ACCUMULATE).toDoubleArray()[0]);
            assertEquals(new AccumulationState(0, 1), session.accumulationState());
            session.run(values, GradientMode.ACCUMULATE_AND_STEP);
            assertWeight(session, 1.6);
            session.run(values, GradientMode.ACCUMULATE);
            session.run(values);
            assertWeight(session, 1.4);
        }
    }

    @Test void publicAbiRejectionHappensBeforeAnyModeUploadAndOrdinaryGraphsAreUnchanged() {
        var events = new ArrayList<TraceEvent>();
        var model = SchedulerSessionTest.model();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var capable = SchedulerSessionTest.builder(Execution.on(runtime), model).gradientAccumulation().compile();
             var plain = SchedulerSessionTest.builder(Execution.on(runtime), model).compile();
             var input = runtime.upload(model.inputDescriptor(), bytes(1));
             var target = runtime.upload(model.outputDescriptor(), bytes(0));
             var wrongType = runtime.upload(new TensorDescriptor(DataType.INT64, Shape.of(1, 1)), new byte[8])) {
            events.clear();
            assertThrows(IllegalArgumentException.class, () -> capable.step(List.of(), GradientMode.ACCUMULATE));
            assertThrows(IllegalArgumentException.class, () -> capable.step(List.of(input, target, input), GradientMode.ACCUMULATE));
            assertThrows(IllegalArgumentException.class, () -> capable.step(List.of(wrongType, target), GradientMode.ACCUMULATE));
            assertThrows(IllegalArgumentException.class, () -> capable.run(List.of(HostValue.ints(Shape.scalar(), 1)), GradientMode.ACCUMULATE));
            assertThrows(IllegalArgumentException.class, () -> capable.run(List.of(HostValue.ints(Shape.of(1, 1), 1),
                    HostValue.doubles(Shape.of(1, 1), 0)), GradientMode.ACCUMULATE));
            assertThrows(NullPointerException.class, () -> capable.step(List.of(input, target), null));
            for (var mode : List.of(GradientMode.ACCUMULATE, GradientMode.ACCUMULATE_AND_STEP)) {
                assertThrows(IllegalStateException.class, () -> plain.step(List.of(input, target), mode));
                assertThrows(IllegalStateException.class, () -> plain.run(List.of(), mode));
            }
            assertThrows(IllegalStateException.class, plain::zeroGrad);
            assertThrows(IllegalStateException.class, plain::accumulationState);
            assertTrue(events.isEmpty());
            assertFalse(plain.hasGradientAccumulation());
            try (var result = plain.step(List.of(input, target))) {
                assertEquals(3, result.outputs().size());
                assertFalse(result.hasAccumulation());
                assertFalse(result.hasOptimizerUpdates());
                assertThrows(IllegalStateException.class, result::pendingGradientBatches);
                assertThrows(IllegalStateException.class, result::optimizerUpdates);
            }
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.HOST_TO_DEVICE
                    || e.phase() == TracePhase.DEVICE_TO_HOST || e.phase() == TracePhase.COMPILE));
        }
    }

    private static void step(TrainingSession session, List<DeviceBuffer> inputs, GradientMode mode,
                             List<TraceEvent> events, boolean first, long updates, long pending) {
        events.clear();
        try (var result = session.step(inputs, mode)) {
            var transfers = events.stream().filter(e -> e.phase() == TracePhase.HOST_TO_DEVICE).toList();
            assertEquals(first ? 1 : 0, transfers.size());
            if (first) assertEquals(Integer.BYTES, ((TracePayload.Transfer)transfers.getFirst().payload().orElseThrow()).byteCount());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.DEVICE_TO_HOST || e.phase() == TracePhase.COMPILE));
            assertFalse(result.hasLearningRate());
            assertTrue(result.hasAccumulation());
            assertTrue(result.hasOptimizerUpdates());
            assertEquals(5, result.outputs().size());
            assertSame(result.outputs().get(3), result.pendingGradientBatches());
            assertSame(result.outputs().get(4), result.optimizerUpdates());
            assertEquals(pending, integer(result.pendingGradientBatches().toHost()));
            assertEquals(updates, integer(result.optimizerUpdates().toHost()));
        }
    }

    static Model groupedModel() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("a", StateRole.PARAMETER, descriptor),
                new StateEntry("b", StateRole.PARAMETER, descriptor), new StateEntry("c", StateRole.PARAMETER, descriptor)));
        var states = Map.of("a", Tensor.input(descriptor), "b", Tensor.input(descriptor), "c", Tensor.input(descriptor));
        return Model.define(PrecisionPolicy.FLOAT64, List.of(descriptor), schema, states,
                StateSnapshot.of(schema, Map.of("a", bytes(1), "b", bytes(2), "c", bytes(3))),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("a").add(state.get("b")).add(state.get("c")))));
    }

    private static void assertWeight(TrainingSession session, double expected) {
        assertEquals(expected, session.modelSnapshot().data(session.parameters().getFirst())
                .get(java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED, 0), 1e-12);
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }
    private static byte[] bytes(double... values) {
        var buffer = ByteBuffer.allocate(Double.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
    private static long integer(byte[] value) { return ByteBuffer.wrap(value).order(ByteOrder.nativeOrder()).getLong(); }
}
