package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class TrainingMetricsTest {
    @Test
    void orderedMetricsAreImmutableAndSurviveLossScalingInEitherOrder() {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var metrics = new LinkedHashMap<String, MetricValue>();
        metrics.put("squared", MetricValue.mean(p.mul(p)));
        metrics.put("prediction", MetricValue.mean(p));
        TrainingRequest plain = request(p);
        TrainingRequest request = plain.withMetrics(metrics);
        metrics.clear();
        assertTrue(plain.metrics().isEmpty());
        assertEquals(List.of("squared", "prediction"), List.copyOf(request.metrics().keySet()));
        assertThrows(UnsupportedOperationException.class, () -> request.metrics().clear());
        var scaling = LossScaling.dynamic();
        assertEquals(request.metrics(), request.withLossScaling(scaling).metrics());
        assertEquals(request.withLossScaling(scaling), plain.withLossScaling(scaling).withMetrics(request.metrics()));
        assertThrows(IllegalArgumentException.class, () -> plain.withMetrics(Map.of(" ", MetricValue.mean(p))));
        for (TrainingStep step : List.of(TrainingStep.sgd(request, new Sgd(.1)),
                TrainingStep.adamW(request, new AdamW(.1, .9, .999, 1e-8, 0)))) {
            assertEquals(List.of("squared", "prediction"), step.metrics());
            assertThrows(UnsupportedOperationException.class, () -> step.metrics().clear());
            assertEquals(5, step.graph().forwardOutputCount());
            var graph = step.graph().graph();
            for (int index : List.of(2, 4)) {
                assertEquals(DataType.INT64,
                        graph.graph().value(graph.forwardOutputs().get(index)).descriptor().dataType());
            }
        }
    }

    @Test
    void metricsCannotCaptureUndeclaredInputs() {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor foreign = Tensor.input(p.descriptor());
        assertThrows(IllegalArgumentException.class, () -> TrainingStep.sgd(
                request(p).withMetrics(Map.of("foreign", MetricValue.mean(foreign))), new Sgd(.1)));
    }

    @Test
    void lossAndRepeatedMetricRootsKeepEveryPublicationSlotWithoutDuplicatingTheForward() {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor loss = p.mul(p);
        Tensor count = Tensor.scalar(ScalarValue.int64(1));
        var metrics = new LinkedHashMap<String, MetricValue>();
        metrics.put("first", new MetricValue(loss, count));
        metrics.put("second", new MetricValue(loss, count));
        var base = request(p);
        var request = new TrainingRequest(loss, base.dataInputs(), base.schema(), base.stateInputs(), base.parameters())
                .withMetrics(metrics);
        var step = TrainingStep.sgd(request, new Sgd(.1));
        assertEquals(5, step.graph().forwardOutputCount());
        var captured = step.graph().graph();
        assertEquals(5, captured.forwardOutputs().subList(0, 5).stream().distinct().count());
        long multiplications = captured.graph().nodes().stream()
                .filter(node -> node.operation() instanceof io.github.pho001.synaptik.graph.ir.GraphOperation.Primitive primitive
                        && primitive.operation() instanceof io.github.pho001.synaptik.tensor.operation.Operation.Mul)
                .count();
        var plain = TrainingStep.sgd(new TrainingRequest(loss, base.dataInputs(), base.schema(), base.stateInputs(),
                base.parameters()), new Sgd(.1));
        assertEquals(plain.graph().graph().graph().nodes().stream()
                .filter(node -> node.operation() instanceof io.github.pho001.synaptik.graph.ir.GraphOperation.Primitive primitive
                        && primitive.operation() instanceof io.github.pho001.synaptik.tensor.operation.Operation.Mul)
                .count(), multiplications, "Aliases add no arithmetic or repeated model computation");
    }

    private static TrainingRequest request(Tensor p) {
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        return new TrainingRequest(p, List.of(), schema, Map.of("p", p), List.of("p"));
    }
}
