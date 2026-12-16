package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.MonitorState;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class MonitorBuilderTest {
    @TempDir Path directory;

    @Test void epochsAndMonitorAreOrderIndependentAndKeepCurrentWeights() throws Exception {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).linear(1, false).build();
        var rows = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 1))));
        try (var runtime = XlaBackend.open()) {
            for (boolean monitorFirst : List.of(false, true)) {
                var policy = ValidationMonitor.minimize("loss").minDelta(1e-4).patience(5)
                        .saveBest(directory.resolve("best-" + monitorFirst + ".synrun"));
                try (var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
                     var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
                    var builder = Execution.on(runtime).training(model)
                            .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                            .metric("loss", (value, target) -> MetricValue.mean(value.sub(target).mul(value.sub(target))))
                            .optimizer(new Sgd(.1)).batches(train).validation(validation);
                    if (monitorFirst) builder.monitor(policy).epochs(2).epochs(50);
                    else builder.epochs(50).monitor(policy);
                    try (var runner = builder.compileRunner()) {
                        assertEquals(50, runner.snapshot().options().epochs());
                        assertEquals(policy, runner.snapshot().options().monitor().orElseThrow());
                        assertEquals(MonitorState.initial(), runner.snapshot().metrics().monitor().orElseThrow());
                        runner.run();
                        assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                        assertEquals(6, runner.snapshot().progress().completedBatches());
                        assertEquals(5, runner.snapshot().metrics().monitor().orElseThrow().badEpochs());
                        assertEquals(1, RunCheckpoints.load(policy.bestCheckpoint().orElseThrow()).progress().completedBatches());
                    }
                    assertEquals(5, train.snapshot().epoch());
                    assertFalse(runtime.isClosed());
                }
            }
        }
    }

    @Test void monitoringIsNeverSilentlyIgnoredAndAdmissionPrecedesCompilation() throws Exception {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).linear(1, false).build();
        var rows = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0))));
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            // Deliberately omit objective/optimizer: monitor admission must fail before model capture.
            var builder = Execution.on(runtime).training(model).monitor(ValidationMonitor.minimize("loss"));
            assertThrows(IllegalStateException.class, builder::compile);
            builder.batches(train).epochs(2);
            assertThrows(IllegalStateException.class, builder::compileRunner);
            builder.validation(validation);
            assertThrows(IllegalStateException.class, builder::compileRunner);
            builder.metric("loss", (value, target) -> MetricValue.mean(value));
            builder.monitor(ValidationMonitor.minimize("val_loss"));
            var failure = assertThrows(IllegalArgumentException.class, builder::compileRunner);
            assertTrue(failure.getMessage().contains("val_loss"));
            assertEquals(0, train.snapshot().position());
            assertEquals(0, validation.snapshot().position());
            builder.validation(train);
            assertThrows(IllegalArgumentException.class, builder::compileRunner);
        }
    }

    @Test void prebuiltTrainingStepAdmitsFrozenEvaluationMetricNames() throws Exception {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).linear(1, false).build();
        Tensor x = Tensor.input(model.inputDescriptors().getFirst());
        Tensor target = Tensor.input(model.outputDescriptor());
        Tensor weight = model.stateInputs().get(model.parameters().getFirst());
        Tensor error = x.mul(weight).sub(target);
        var metric = MetricValue.mean(error.mul(error));
        var request = new TrainingRequest(error.mul(error).sum(), List.of(x, target), model.schema(),
                model.stateInputs(), model.parameters()).withMetrics(Map.of("loss", metric));
        var step = TrainingStep.capture(request, new Sgd(.1));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(metric.total(), metric.count()))
                        .withInputs(List.of(x, target, weight)), model.schema(), model.stateInputs(), Map.of());
        var evaluation = new EvaluationProgram(graph, List.of("loss"));
        var rows = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 1))));
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(step).initialState(model.initialState()).evaluation(evaluation)
                    .batches(train).validation(validation).monitor(ValidationMonitor.minimize("unknown")).epochs(5);
            assertThrows(IllegalArgumentException.class, builder::compileRunner);
            builder.monitor(ValidationMonitor.minimize("loss").patience(1));
            try (var runner = builder.compileRunner()) {
                runner.run();
                assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                assertEquals(2, runner.snapshot().progress().completedBatches());
            }
        }
    }
}
