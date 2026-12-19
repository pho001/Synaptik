package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.*;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GroupedAccumulationTest {
    @Test void groupsAndRequestSnapshotsPreserveOrderAndEveryWithMethodPreservesCapabilities() {
        var paths = new ArrayList<>(List.of("b", "a"));
        var group = new ParameterGroup(paths, new Sgd(.25, .5, .1).nesterov(true));
        paths.clear();
        assertEquals(List.of("b", "a"), group.paths());
        assertThrows(UnsupportedOperationException.class, () -> group.paths().clear());
        var groups = new ArrayList<>(List.of(group));
        var request = pair(DataType.FLOAT64, DataType.FLOAT64).withParameterGroups(groups).withGradientAccumulation()
                .withLossScaling(LossScaling.dynamic()).withMetrics(Map.of()).withLearningRate(LearningRateSchedule.constant());
        groups.clear();
        assertEquals(List.of(group), request.parameterGroups());
        assertTrue(request.gradientAccumulation());
        assertThrows(UnsupportedOperationException.class, () -> request.parameterGroups().clear());
        assertThrows(IllegalArgumentException.class, () -> new ParameterGroup(List.of(), new Sgd(.1)));
        assertThrows(IllegalArgumentException.class, () -> new ParameterGroup(List.of(" "), new Sgd(.1)));
        assertThrows(IllegalArgumentException.class, () -> new ParameterGroup(List.of("a", "a"), new Sgd(.1)));
        assertThrows(IllegalArgumentException.class, () -> request.withParameterGroups(List.of(
                new ParameterGroup(List.of("missing"), new Sgd(.1)))));
        var overlapping = List.of(new ParameterGroup(List.of("a"), new Sgd(.1)),
                new ParameterGroup(List.of("a", "b"), new Sgd(.2)));
        assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(request.loss(), request.dataInputs(),
                request.schema(), request.stateInputs(), request.parameters(), request.updates(), request.lossScaling(),
                request.metrics(), request.learningRate(), overlapping, request.gradientAccumulation()));
    }

    @Test void frozenStepRejectsOverlappingOverridesIndependentlyOfCapture() {
        var step = TrainingStep.capture(pair(DataType.FLOAT64, DataType.FLOAT64), new Sgd(.1));
        var groups = List.of(new ParameterGroup(List.of("a"), new Sgd(.1)),
                new ParameterGroup(List.of("a", "b"), new Sgd(.2)));
        var error = assertThrows(IllegalArgumentException.class, () -> new TrainingStep(
                step.graph(), step.modelSchema(), step.optimizer(), step.parameters(), step.lossScaling(),
                step.metrics(), step.learningRate(), groups, step.accumulationClear()));
        assertTrue(error.getMessage().contains("overlapping parameter group: a"));
    }

    @Test void allAlgorithmsShareExactlyOneDefaultClockAndAssignedWorkingTypes() {
        var request = pair(DataType.FLOAT16, DataType.FLOAT64).withGradientAccumulation().withParameterGroups(List.of(
                new ParameterGroup(List.of("b"), new Adam(.125, .5, .75, 1e-8, .2))));
        var step = TrainingStep.capture(request, new Sgd(.25, .5, .1, .25, false));
        assertEquals(request.parameterGroups(), step.parameterGroups());
        assertEquals(List.of("optimizer/sgd/step"), step.schema().entries().stream().map(StateEntry::name)
                .filter(name -> name.endsWith("/step")).toList());
        assertEquals(DataType.FLOAT16, step.schema().entry("optimizer/sgd/momentum/a").descriptor().dataType());
        assertEquals(DataType.FLOAT64, step.schema().entry("optimizer/groups/0/adam/first/b").descriptor().dataType());
        assertEquals(DataType.FLOAT16, step.schema().entry(AccumulationState.gradientState("a")).descriptor().dataType());
        assertEquals(DataType.FLOAT64, step.schema().entry(AccumulationState.gradientState("b")).descriptor().dataType());
        assertFalse(step.schema().entries().stream().anyMatch(entry -> entry.name().contains("/master/")));
        assertEquals(3, step.graph().forwardOutputCount()); // loss, pending, accepted count
        assertModeAndClear(step, 0);
    }

    @Test void groupCoefficientsAreValidatedOnlyInTheirAssignedDtypes() {
        var request = pair(DataType.FLOAT64, DataType.FLOAT16).withParameterGroups(List.of(
                new ParameterGroup(List.of("b"), new Sgd(.25))));
        assertDoesNotThrow(() -> TrainingStep.capture(request, new Sgd(Double.MIN_VALUE)));
        var invalid = request.withParameterGroups(List.of(new ParameterGroup(List.of("b"), new Adam(.25, .9, .99, 1e-8, 0))));
        assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(invalid, new Sgd(.25)));
        assertThrows(IllegalArgumentException.class, () -> new Sgd(.1, .5, 0, .1, true));
        assertThrows(IllegalArgumentException.class, () -> new Sgd(.1, 0, 0).nesterov(true));
        assertThrows(IllegalArgumentException.class, () -> new Sgd(.1).dampening(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> new Sgd(.1).dampening(1.1));
        assertEquals(new Sgd(.1, .5, .2, 0, false), new Sgd(.1, .5, .2));
        assertEquals(new Sgd(.1, .5, .2, 0, true), new Sgd(.1, .5, .2).nesterov(true));
    }

    @Test void scheduledAccumulationAddsOnlyPendingAfterExistingLearningRateTelemetry() {
        var request = pair(DataType.FLOAT64, DataType.FLOAT64).withGradientAccumulation()
                .withLearningRate(LearningRateSchedule.warmupCosine(2, 10)).withParameterGroups(List.of(
                        new ParameterGroup(List.of("b"), new AdamW(.25, .9, .99, 1e-8, .1))));
        var step = TrainingStep.capture(request, new Adam(.125, .5, .75, 1e-8, .2));
        assertEquals(4, step.graph().forwardOutputCount()); // loss, factor, accepted count, pending
        assertEquals("optimizer/adam/step", LearningRateState.stepState(step.optimizer()));
        assertModeAndClear(step, 0);
        var ordinary = TrainingStep.capture(pair(DataType.FLOAT32, DataType.FLOAT32), new Sgd(.1));
        assertTrue(ordinary.accumulationClear().isEmpty());
        assertEquals(1, ordinary.graph().forwardOutputCount());
        assertEquals(ordinary.schema().entries().size(), ordinary.graph().graph().graph().inputs().size());
        assertEquals(List.of(0, 1, 2), Arrays.stream(GradientMode.values()).map(GradientMode::runtimeId).toList());
    }

    @Test void exactStateReadbackDoesNotImposeWindowOrZeroSumAssumptions() {
        var step = TrainingStep.capture(pair(DataType.FLOAT64, DataType.FLOAT64).withGradientAccumulation(), new Sgd(.25));
        var model = StateSnapshot.of(step.modelSchema(), Map.of("a", f64(2), "b", f64(3)));
        var initial = step.initialState(model);
        assertEquals(new AccumulationState(0, 0), AccumulationState.from(initial, step.optimizer()));
        var raw = new HashMap<String, byte[]>();
        for (var entry : initial.schema().entries()) raw.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        raw.put("optimizer/sgd/step", i64(9_007_199_254_740_993L));
        raw.put(AccumulationState.PENDING_STATE, i64(Long.MAX_VALUE));
        assertEquals(new AccumulationState(9_007_199_254_740_993L, Long.MAX_VALUE),
                AccumulationState.from(StateSnapshot.of(initial.schema(), raw), step.optimizer()));
        raw.put(AccumulationState.PENDING_STATE, i64(0));
        raw.put(AccumulationState.gradientState("a"), f64(17));
        assertEquals(0, AccumulationState.from(StateSnapshot.of(initial.schema(), raw), step.optimizer()).pendingBatches());
        raw.put(AccumulationState.PENDING_STATE, i64(-1));
        assertThrows(IllegalArgumentException.class, () -> AccumulationState.from(StateSnapshot.of(initial.schema(), raw), step.optimizer()));
        assertThrows(IllegalArgumentException.class, () -> new AccumulationState(-1, 0));
        var wrong = new StateSchema(List.of(new StateEntry("optimizer/sgd/step", StateRole.BUFFER,
                new TensorDescriptor(DataType.FLOAT64, Shape.scalar())), new StateEntry(AccumulationState.PENDING_STATE,
                StateRole.BUFFER, new TensorDescriptor(DataType.INT64, Shape.scalar()))));
        assertThrows(IllegalArgumentException.class, () -> AccumulationState.from(StateSnapshot.of(wrong,
                Map.of("optimizer/sgd/step", i64(0), AccumulationState.PENDING_STATE, i64(0))), step.optimizer()));
    }

    @Test void rejectsEveryNewReservedModelRoot() {
        for (String root : List.of("optimizer/adam", "optimizer/groups", "training/accumulation")) {
            for (String name : List.of(root, root + "/value")) {
                Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
                var schema = new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER, p.descriptor())));
                assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(p.mul(p), List.of(), schema,
                        Map.of(name, p), List.of(name)));
            }
        }
    }

    private static void assertModeAndClear(TrainingStep step, int publicInputs) {
        var logical = step.graph().graph().graph();
        assertEquals(publicInputs + 1 + step.schema().entries().size(), logical.inputs().size());
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.scalar()), logical.value(logical.inputs().get(publicInputs)).descriptor());
        StatefulGraph clear = step.accumulationClear().orElseThrow();
        assertEquals(step.schema(), clear.schema());
        assertEquals(0, clear.forwardOutputCount());
        assertTrue(clear.graph().gradients().isEmpty());
        assertEquals(clear.bindings().size(), clear.graph().graph().inputs().size());
        for (int i = 0; i < clear.bindings().size(); i++) {
            assertEquals(i, clear.bindings().get(i).inputIndex());
            assertEquals(clear.schema().entries().get(i).name().startsWith("training/accumulation/"),
                    clear.bindings().get(i).updateIndex().isPresent());
        }
        for (var node : clear.graph().graph().nodes()) {
            var primitive = assertInstanceOf(GraphOperation.Primitive.class, node.operation());
            var full = assertInstanceOf(Operation.Full.class, primitive.operation());
            assertEquals(ScalarValue.zero(full.value().dataType()), full.value());
        }
    }

    private static TrainingRequest pair(DataType aType, DataType bType) {
        Tensor a = Tensor.input(aType, Shape.scalar()), b = Tensor.input(bType, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("a", StateRole.PARAMETER, a.descriptor()),
                new StateEntry("b", StateRole.PARAMETER, b.descriptor())));
        Tensor loss = a.cast(DataType.FLOAT64).mul(a.cast(DataType.FLOAT64))
                .add(b.cast(DataType.FLOAT64).mul(b.cast(DataType.FLOAT64)));
        return new TrainingRequest(loss, List.of(), schema, Map.of("a", a, "b", b), List.of("a", "b"));
    }

    private static byte[] f64(double value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array(); }
    private static byte[] i64(long value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(value).array(); }
}
