package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RecurrentOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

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
        for (TrainingStep step : List.of(TrainingStep.capture(request, new Sgd(.1)),
                TrainingStep.capture(request, new AdamW(.1, .9, .999, 1e-8, 0)))) {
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
        assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(request(p).withMetrics(Map.of("foreign", MetricValue.mean(foreign))), new Sgd(.1)));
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
        var step = TrainingStep.capture(request, new Sgd(.1));
        assertEquals(5, step.graph().forwardOutputCount());
        var captured = step.graph().graph();
        assertEquals(5, captured.forwardOutputs().subList(0, 5).stream().distinct().count());
        long multiplications = captured.graph().nodes().stream()
                .filter(node -> node.operation() instanceof io.github.pho001.synaptik.graph.ir.GraphOperation.Primitive primitive
                        && primitive.operation() instanceof io.github.pho001.synaptik.tensor.operation.Operation.Mul)
                .count();
        var plain = TrainingStep.capture(new TrainingRequest(loss, base.dataInputs(), base.schema(), base.stateInputs(),
                base.parameters()), new Sgd(.1));
        assertEquals(plain.graph().graph().graph().nodes().stream()
                .filter(node -> node.operation() instanceof io.github.pho001.synaptik.graph.ir.GraphOperation.Primitive primitive
                        && primitive.operation() instanceof io.github.pho001.synaptik.tensor.operation.Operation.Mul)
                .count(), multiplications, "Aliases add no arithmetic or repeated model computation");
    }

    @Test
    void recurrentTrainingSharesOneForwardAcrossLossMetricsGradientsAndStateOnBothCpus() {
        var networks = new ArrayList<List<List<RecurrentLayer>>>();
        for (Family family : Family.values()) {
            var forward = new RecurrentLayer(family, RecurrentDirection.FORWARD);
            var reverse = new RecurrentLayer(family, RecurrentDirection.REVERSE);
            networks.add(List.of(List.of(forward)));
            networks.add(List.of(List.of(reverse)));
            networks.add(List.of(List.of(forward), List.of(reverse)));
        }
        networks.add(List.of(List.of(new RecurrentLayer(Family.RNN, RecurrentDirection.FORWARD),
                new RecurrentLayer(Family.GRU, RecurrentDirection.REVERSE),
                new RecurrentLayer(Family.LSTM, RecurrentDirection.FORWARD))));

        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var network : networks) verifyRecurrentNetwork(runtime, network, provider + " " + network);
            }
        }
    }

    private static void verifyRecurrentNetwork(DeviceRuntime runtime, List<List<RecurrentLayer>> network, String context) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3, 2, 1));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor running = Tensor.input(weight.descriptor());
        Tensor hidden = null, history = null;
        int layers = 0;
        for (var branch : network) {
            Tensor sequence = x;
            TensorProducer result = null;
            for (var layer : branch) {
                result = layer.apply(sequence, lengths, weight);
                sequence = result.output(0);
                layers++;
            }
            Tensor last = result.output(1);
            hidden = hidden == null ? last : hidden.add(last);
            history = history == null ? sequence : history.add(sequence);
        }
        Tensor prediction = hidden.sum();
        Tensor error = prediction.sub(ScalarValue.float32(.25f));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor()),
                new StateEntry("running", StateRole.BUFFER, running.descriptor())));
        var request = new TrainingRequest(error.mul(error), List.of(x, lengths), schema,
                Map.of("weight", weight, "running", running), List.of("weight"),
                Map.of("running", running.add(prediction)), Optional.empty(),
                Map.of("sequence", MetricValue.mean(history)), Optional.empty(), List.of(), false);
        var step = TrainingStep.capture(request, new Sgd(.125));
        long forwardSweeps = step.graph().graph().graph().nodes().stream().map(node -> node.operation())
                .filter(op -> op instanceof GraphOperation.Scan scan && scan.activity().isEmpty()
                        || op instanceof GraphOperation.Primitive primitive
                        && (primitive.operation() instanceof StructuredOperation.Rnn
                        || primitive.operation() instanceof StructuredOperation.Gru
                        || primitive.operation() instanceof StructuredOperation.Lstm))
                .count();
        assertEquals(layers, forwardSweeps, context + ": a second forward would reprocess the whole sequence");

        var initialState = StateSnapshot.copyOf(schema, Map.of(
                "weight", MemorySegment.ofArray(new float[]{.5f}),
                "running", MemorySegment.ofArray(new float[]{.125f})));
        float nan = Float.NaN;
        float[][] batches = {{.25f, .75f, -.5f, 1, 1.25f, -.25f}, {.5f, nan, 1, nan, nan, nan}};
        long[][] validLengths = {{3, 3}, {2, 0}};
        double w = .5, sum = .125;
        try (var session = Execution.on(runtime).training(step).initialState(initialState).compile()) {
            for (int i = 0; i < batches.length; i++) {
                var expected = recurrentOracle(network, batches[i], validLengths[i], w);
                try (var input = runtime.upload(x.descriptor(), MemorySegment.ofArray(batches[i]));
                     var valid = runtime.upload(lengths.descriptor(), MemorySegment.ofArray(validLengths[i]));
                     var result = session.step(List.of(input, valid))) {
                    var outputs = result.outputs();
                    assertEquals(expected.loss(), readFloat(result.loss()), 2e-6, context);
                    assertEquals(expected.historySum(), readFloat(outputs.get(1)), 2e-6, context);
                    assertArrayEquals(new long[]{6},
                            HostValue.copyOf(outputs.get(2).descriptor(), outputs.get(2).toHost()).toLongArray(), context);
                }
                double epsilon = 1e-4;
                double plus = recurrentOracle(network, batches[i], validLengths[i], w + epsilon).loss();
                double minus = recurrentOracle(network, batches[i], validLengths[i], w - epsilon).loss();
                w -= .125 * (plus - minus) / (2 * epsilon);
                sum += expected.predictionSum();
                var state = session.modelSnapshot();
                assertEquals(w, HostValue.copyOf(weight.descriptor(), state.data("weight")).toFloatArray()[0], 2e-6, context);
                assertEquals(sum, HostValue.copyOf(running.descriptor(), state.data("running")).toFloatArray()[0], 2e-6, context);
            }
        }
    }

    private enum Family { RNN, GRU, LSTM }

    private record RecurrentLayer(Family family, RecurrentDirection direction) {
        TensorProducer apply(Tensor input, Tensor lengths, Tensor weight) {
            var zero = ScalarValue.float32(0);
            Tensor initialHidden = Tensor.full(Shape.of(2, 1), ScalarValue.float32(.125f));
            Tensor candidate = weight.reshape(1, 1);
            Tensor recurrence = Tensor.full(Shape.of(1, 1), ScalarValue.float32(.25f));
            if (family == Family.RNN) return RecurrentOps.rnn(
                    List.of(input, lengths, initialHidden, candidate, recurrence), direction);
            // The input, reset, update, forget and output gates have zero logits where present.
            Tensor prefix = Tensor.full(Shape.of(2, 1), zero);
            if (family == Family.GRU) return RecurrentOps.gru(List.of(input, lengths, initialHidden,
                    Tensor.concat(0, prefix, candidate), Tensor.concat(0, prefix, recurrence)), direction);
            Tensor suffix = Tensor.full(Shape.of(1, 1), zero);
            Tensor initialCell = Tensor.full(Shape.of(2, 1), ScalarValue.float32(.25f));
            return RecurrentOps.lstm(List.of(input, lengths, initialHidden, initialCell,
                    Tensor.concat(0, prefix, candidate, suffix), Tensor.concat(0, prefix, recurrence, suffix)), direction);
        }
    }

    private record RecurrentExpectation(double predictionSum, double historySum) {
        double loss() { return (predictionSum - .25) * (predictionSum - .25); }
    }

    private static RecurrentExpectation recurrentOracle(List<List<RecurrentLayer>> network, float[] batch,
                                                        long[] lengths, double weight) {
        double prediction = 0, history = 0;
        for (var branch : network) for (int row = 0; row < lengths.length; row++) {
            double[] sequence = {batch[row], batch[2 + row], batch[4 + row]};
            int length = (int) lengths[row];
            double hidden = 0;
            for (var layer : branch) {
                double cell = .25;
                hidden = .125;
                var outputs = new double[sequence.length];
                for (int i = 0; i < length; i++) {
                    int t = layer.direction() == RecurrentDirection.FORWARD ? i : length - 1 - i;
                    double projected = sequence[t] * weight;
                    switch (layer.family()) {
                        case RNN -> hidden = Math.tanh(projected + .25 * hidden);
                        case GRU -> hidden = .5 * (hidden + Math.tanh(projected + .125 * hidden));
                        case LSTM -> {
                            cell = .5 * (cell + Math.tanh(projected + .25 * hidden));
                            hidden = .5 * Math.tanh(cell);
                        }
                    }
                    outputs[t] = hidden;
                }
                sequence = outputs;
            }
            prediction += hidden;
            for (double value : sequence) history += value;
        }
        return new RecurrentExpectation(prediction, history);
    }

    private static float readFloat(DeviceBuffer value) {
        return HostValue.copyOf(value.descriptor(), value.toHost()).toFloatArray()[0];
    }

    private static TrainingRequest request(Tensor p) {
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        return new TrainingRequest(p, List.of(), schema, Map.of("p", p), List.of("p"));
    }
}
