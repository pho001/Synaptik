package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class MonitorBuilderTest {
    @TempDir Path directory;

    @Test void monitorStopsAfterPatienceAndKeepsTheBestCheckpoint() throws Exception {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).linear(1, false).build();
        var rows = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 1))));
        var best = directory.resolve("best.synmodel");
        var policy = ValidationMonitor.minimize("loss").minDelta(1e-4).patience(5).saveBest(best);
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                    .metric("loss", (value, target) -> MetricValue.mean(value.sub(target).mul(value.sub(target))))
                    .optimizer(new Sgd(.1));
            try (var runner = TrainingRunner.create(builder, train, validation, RunOptions.epochs(50).monitor(policy))) {
                assertEquals(MonitorState.initial(), runner.snapshot().metrics().monitor().orElseThrow());
                runner.run();
                assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                assertEquals(6, runner.snapshot().progress().completedBatches());
                assertEquals(5, runner.snapshot().metrics().monitor().orElseThrow().badEpochs());
                assertEquals(1, RunFiles.load(best).progress().completedBatches());
            }
            assertEquals(5, train.snapshot().epoch());
            assertFalse(runtime.isClosed());
        }
    }

    @Test void monitoringIsNeverSilentlyIgnoredAndAdmissionPrecedesCompilation() throws Exception {
        var model = Model.builder().input(DataType.FLOAT64, 1, 1).linear(1, false).build();
        var rows = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0))));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace);
             var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime, trace).training(model)
                    .objective(model.outputDescriptor(), (value, target) -> value.sub(target).sum())
                    .optimizer(new Sgd(.1));
            var pristineTrain = train.snapshot();
            var pristineValidation = validation.snapshot();
            var options = RunOptions.epochs(2).monitor(ValidationMonitor.minimize("loss"));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, null, options));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation, options));
            builder.metric("loss", (value, target) -> MetricValue.mean(value));
            var failure = assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation,
                    options.monitor(ValidationMonitor.minimize("val_loss"))));
            assertTrue(failure.getMessage().contains("val_loss"));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, train, options));
            assertEquals(pristineTrain, train.snapshot());
            assertEquals(pristineValidation, validation.snapshot());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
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
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var train = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(rows).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(step).initialState(model.initialState()).evaluation(evaluation);
            var options = RunOptions.epochs(5);
            var pristineTrain = train.snapshot();
            var pristineValidation = validation.snapshot();
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation,
                    options.monitor(ValidationMonitor.minimize("unknown"))));
            var monitor = ValidationMonitor.minimize("loss").patience(1);
            var failure = assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation,
                    options.monitor(monitor.saveBest(directory.resolve("best.synmodel")))));
            assertTrue(failure.getMessage().contains("inference graph"));
            assertEquals(pristineTrain, train.snapshot());
            assertEquals(pristineValidation, validation.snapshot());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
            try (var runner = TrainingRunner.create(builder, train, validation, options.monitor(monitor))) {
                runner.run();
                assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                assertEquals(2, runner.snapshot().progress().completedBatches());
            }
        }
    }
}
