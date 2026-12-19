package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LearningRateScheduleTest {
    @Test void validatesPoliciesAndState() {
        assertEquals(1, LearningRateSchedule.constant().initialFactor());
        assertEquals(.25, LearningRateSchedule.warmupCosine(4, 10).initialFactor());
        assertEquals(1, LearningRateSchedule.warmupCosine(0, 10).initialFactor());
        for (long[] bounds : List.of(new long[]{-1, 3}, new long[]{3, 3}, new long[]{0, 1})) {
            assertThrows(IllegalArgumentException.class, () -> LearningRateSchedule.warmupCosine(bounds[0], bounds[1]));
        }
        for (double invalid : new double[]{-1, 1.1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> LearningRateSchedule.warmupCosine(0, 3).minRatio(invalid));
            assertThrows(IllegalArgumentException.class, () -> new LearningRateState(0, 1, invalid));
        }
        assertThrows(IllegalArgumentException.class, () -> new LearningRateState(-1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new LearningRateState(0, Double.NaN, 1));
        assertThrows(IllegalArgumentException.class, () -> new LearningRateState(0, -1, 1));
        assertEquals(.125, new LearningRateState(4, .5, .25).rate());
    }

    @Test void copiesMetadataAndInitializesExactRuntimeSlotsForBothOptimizers() {
        var schedule = LearningRateSchedule.warmupCosine(4, 12).minRatio(.1);
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var plain = request(p);
        var metrics = Map.of("loss", MetricValue.mean(p.mul(p)));
        var configured = plain.withLearningRate(schedule).withMetrics(metrics).withLossScaling(LossScaling.dynamic());
        assertEquals(configured, plain.withLossScaling(LossScaling.dynamic()).withMetrics(metrics).withLearningRate(schedule));
        for (TrainingStep step : steps(configured)) {
            assertEquals(Optional.of(schedule), step.learningRate());
            assertEquals(5, step.graph().forwardOutputCount());
            var snapshot = step.initialState(StateSnapshot.of(plain.schema(), Map.of("p", f64(2))));
            assertEquals(new LearningRateState(0, .2, .25), LearningRateState.from(snapshot, step.optimizer()));
            assertEquals(1, step.schema().entries().stream().filter(e -> e.name().endsWith("/step")).count());
            assertEquals(1, cosines(step));
            var bindings = step.graph().bindings();
            assertTrue(bindings.get(step.schema().indexOf(LearningRateState.BASE_STATE)).updateIndex().isEmpty());
            for (String name : List.of(LearningRateState.FACTOR_STATE, LearningRateState.stepState(step.optimizer()))) {
                int telemetry = name.equals(LearningRateState.FACTOR_STATE) ? 3 : 4;
                int update = bindings.get(step.schema().indexOf(name)).updateIndex().orElseThrow();
                assertEquals(step.graph().graph().forwardOutputs().get(update),
                        step.graph().graph().forwardOutputs().get(telemetry));
            }
            Graph graph = step.graph().graph().graph();
            ValueId factor = step.graph().graph().forwardOutputs().get(3);
            var guard = graph.nodes().stream().filter(n -> n.outputs().contains(factor)).findFirst().orElseThrow();
            assertInstanceOf(ElementwiseOperation.Where.class, ((GraphOperation.Primitive) guard.operation()).operation());
        }
        assertTrue(plain.learningRate().isEmpty());
        for (TrainingStep step : steps(plain)) {
            assertEquals(1, step.graph().forwardOutputCount());
            assertEquals(0, cosines(step));
            assertFalse(step.schema().entries().stream().anyMatch(e -> e.name().startsWith("training/learning_rate")));
        }
        for (TrainingStep step : steps(plain.withLearningRate(LearningRateSchedule.constant()))) assertEquals(0, cosines(step));
    }

    @Test void symbolicCandidateFactorsHaveExactEndpointsAndHoldFloorWithoutIntegerOverflow() {
        for (var policy : List.of(LearningRateSchedule.warmupCosine(0, 5).minRatio(.2),
                LearningRateSchedule.warmupCosine(2, 6).minRatio(.2),
                LearningRateSchedule.warmupCosine(1, 2), LearningRateSchedule.warmupCosine(0, 2),
                LearningRateSchedule.warmupCosine(3, Long.MAX_VALUE).minRatio(.3))) {
            Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
            TrainingStep step = TrainingStep.capture(request(p).withLearningRate(policy), new Sgd(.2));
            for (long accepted : new long[]{0, 1, 2, 3, 4, 5, 6, 100, Long.MAX_VALUE - 1}) {
                double actual = candidateFactor(step, accepted);
                double nextIndex = (double) accepted + 2;
                double expected;
                if (accepted >= policy.totalSteps() - 2) expected = policy.minRatio();
                else if (policy.warmupSteps() > 0 && nextIndex <= policy.warmupSteps()) {
                    expected = (double) nextIndex / policy.warmupSteps();
                } else {
                    double phase = policy.warmupSteps() == 0 ? (double) (accepted + 1) / (policy.totalSteps() - 1)
                            : ((double) nextIndex - policy.warmupSteps()) / (policy.totalSteps() - policy.warmupSteps());
                    expected = policy.minRatio() + (1 - policy.minRatio()) * (1 + Math.cos(Math.PI * phase)) / 2;
                }
                assertEquals(expected, actual, 2e-15, policy + " accepted=" + accepted);
            }
        }
    }

    @Test void rejectsReservedModelNamesAndMalformedRawScalars() {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        for (String name : List.of("training/learning_rate", LearningRateState.BASE_STATE, "training/learning_rate/custom")) {
            var schema = new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER, p.descriptor())));
            assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(p.mul(p), List.of(), schema,
                    Map.of(name, p), List.of(name)));
        }
        var step = TrainingStep.capture(request(p).withLearningRate(LearningRateSchedule.constant()), new Sgd(.2));
        var state = step.initialState(StateSnapshot.of(request(p).schema(), Map.of("p", f64(2))));
        var raw = new HashMap<String, byte[]>();
        for (var entry : state.schema().entries()) raw.put(entry.name(), state.data(entry.name()).toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
        raw.put(LearningRateState.FACTOR_STATE, f64(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> LearningRateState.from(StateSnapshot.of(state.schema(), raw), step.optimizer()));
        raw.put(LearningRateState.FACTOR_STATE, f64(1));
        raw.put(LearningRateState.stepState(step.optimizer()), ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(-1).array());
        assertThrows(IllegalArgumentException.class, () -> LearningRateState.from(StateSnapshot.of(state.schema(), raw), step.optimizer()));
    }

    private static TrainingRequest request(Tensor p) {
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        return new TrainingRequest(p.mul(p), List.of(), schema, Map.of("p", p), List.of("p"));
    }

    private static List<TrainingStep> steps(TrainingRequest request) {
        return List.of(TrainingStep.capture(request, new Sgd(.2)),
                TrainingStep.capture(request, new AdamW(.2, .9, .99, 1e-8, .1)));
    }

    private static long cosines(TrainingStep step) {
        return step.graph().graph().graph().nodes().stream().filter(n -> n.operation() instanceof GraphOperation.Primitive p
                && p.operation() instanceof ElementwiseOperation.Cos).count();
    }

    private static byte[] f64(double value) {
        return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array();
    }

    // Interpret only the scalar factor dependency cone, not the optimizer or its differentiation.
    private static double candidateFactor(TrainingStep step, long accepted) {
        var stateful = step.graph();
        Graph graph = stateful.graph().graph();
        ValueId counter = graph.inputs().get(stateful.bindings().get(
                step.schema().indexOf(LearningRateState.stepState(step.optimizer()))).inputIndex());
        Map<ValueId, Object> values = new HashMap<>();
        values.put(counter, accepted);
        Map<ValueId, GraphNode> producers = new HashMap<>();
        for (GraphNode node : graph.nodes()) for (ValueId output : node.outputs()) producers.put(output, node);
        return ((Number) scalar(stateful.graph().forwardOutputs().get(1), producers, values)).doubleValue();
    }

    private static Object scalar(ValueId id, Map<ValueId, GraphNode> producers, Map<ValueId, Object> values) {
        if (values.containsKey(id)) return values.get(id);
        GraphNode node = producers.get(id);
        Operation op = ((GraphOperation.Primitive) node.operation()).operation();
        List<Object> args = node.inputs().stream().map(input -> scalar(input, producers, values)).toList();
        Object result;
        if (op instanceof Operation.Full full) {
            result = full.value().dataType() == DataType.INT64 ? (Object) full.value().int64Value() : full.value().float64Value();
        } else if (op instanceof Operation.Cast) result = ((Number) args.getFirst()).doubleValue();
        else if (op instanceof ElementwiseOperation.Where) result = (boolean) args.getFirst() ? args.get(1) : args.get(2);
        else if (op instanceof ElementwiseOperation.Cos) result = Math.cos(((Number) args.getFirst()).doubleValue());
        else {
            Number a = (Number) args.get(0), b = (Number) args.get(1);
            result = switch (op) {
                case Operation.Add ignored -> a instanceof Long && b instanceof Long ? (Object) (a.longValue() + b.longValue()) : a.doubleValue() + b.doubleValue();
                case Operation.Sub ignored -> a.doubleValue() - b.doubleValue();
                case Operation.Mul ignored -> a.doubleValue() * b.doubleValue();
                case Operation.Div ignored -> a.doubleValue() / b.doubleValue();
                case ElementwiseOperation.Minimum ignored -> Math.min(a.doubleValue(), b.doubleValue());
                case ElementwiseOperation.Maximum ignored -> Math.max(a.doubleValue(), b.doubleValue());
                case ElementwiseOperation.LessThan ignored -> a.longValue() < b.longValue();
                case ElementwiseOperation.GreaterOrEqual ignored -> a.longValue() >= b.longValue();
                default -> throw new AssertionError(op);
            };
        }
        values.put(id, result);
        return result;
    }
}
