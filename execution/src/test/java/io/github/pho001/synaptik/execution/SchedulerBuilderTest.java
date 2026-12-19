package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import org.junit.jupiter.api.Test;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;

class SchedulerBuilderTest {
    @Test void plateauReductionChangesTheEffectiveUpdateInTheFollowingEpoch() throws Exception {
        var model = SchedulerSessionTest.model();
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0))));
        var options = RunOptions.epochs(3).reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(1).minDelta(1));
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = SchedulerSessionTest.builder(Execution.on(runtime), model);
            var firstBatch = train.peek();
            try (var runner = TrainingRunner.create(builder, train, validation, options)) {
                runner.run();
                var report = runner.snapshot();
                assertEquals(RunPhase.COMPLETED, report.phase());
                assertEquals(3, report.progress().completedBatches());
                assertEquals(3, report.metrics().learningRate().orElseThrow().updates());
                assertEquals(.05, report.metrics().learningRate().orElseThrow().baseRate());
                assertEquals(2, report.metrics().plateau().orElseThrow().reductions());
                assertEquals(0, report.metrics().plateau().orElseThrow().history().badEpochs());
                // Gradient 1 in every epoch: two updates at .2, then one at .1.
                assertEquals(1.6, report.progress().lastLoss().orElseThrow(), 1e-12);
                String weight = model.parameters().getFirst();
                var state = runner.modelArtifact().state();
                assertEquals(1.5, weight(state, weight), 1e-12);
            }
            try (var session = builder.compile()) {
                assertTrue(session.learningRateSchedule().isEmpty());
                assertEquals(2, session.run(firstBatch.inputs()).toDoubleArray()[0]);
                assertEquals(1.8, weight(session.modelSnapshot(), model.parameters().getFirst()), 1e-12);
            }
            assertFalse(runtime.isClosed());
        }
    }

    @Test void invalidPlateauPlansRejectBeforeNativeCompilation() throws Exception {
        var events = new ArrayList<TraceEvent>();
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 0))));
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = SchedulerSessionTest.builder(Execution.on(runtime), SchedulerSessionTest.model());
            var options = RunOptions.epochs(2);
            var pristineTrain = train.snapshot();
            var pristineValidation = validation.snapshot();
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, null,
                    options.reduceOnPlateau(ReduceLROnPlateau.minimize("loss"))));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation,
                    options.reduceOnPlateau(ReduceLROnPlateau.minimize("missing"))));
            assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation,
                    options.reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minRate(.3))));
            assertEquals(pristineTrain, train.snapshot());
            assertEquals(pristineValidation, validation.snapshot());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
        }
    }

    @Test void prebuiltStepWithoutRuntimeRateRejectsPlateauBeforeNativeWork() throws Exception {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor input = Tensor.input(parameter.descriptor());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, parameter.descriptor())));
        var request = new TrainingRequest(parameter.mul(input).sum(), List.of(input), schema, Map.of("weight", parameter), List.of("weight"));
        var step = TrainingStep.capture(request, new Sgd(.1));
        var metric = MetricValue.mean(parameter.mul(input));
        var evaluation = new EvaluationProgram(StateCapture.capture(
                CaptureRequest.forward(List.of(metric.total(), metric.count())).withInputs(List.of(input, parameter)),
                schema, Map.of("weight", parameter), Map.of()), List.of("loss"));
        var initial = StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.of(1), 2).toByteArray()));
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.scalar(), 1))));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace);
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime, trace).training(step).initialState(initial).evaluation(evaluation);
            assertThrows(IllegalStateException.class, () -> builder.learningRate(LearningRateSchedule.constant()));
            var pristineTrain = train.snapshot();
            var pristineValidation = validation.snapshot();
            var options = RunOptions.epochs(2).reduceOnPlateau(ReduceLROnPlateau.minimize("loss"));
            var failure = assertThrows(IllegalArgumentException.class, () -> TrainingRunner.create(builder, train, validation, options));
            assertTrue(failure.getMessage().contains("prebuilt step with runtime learning rate support"));
            assertEquals(pristineTrain, train.snapshot());
            assertEquals(pristineValidation, validation.snapshot());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
        }
    }

    private static double weight(StateSnapshot snapshot, String name) {
        return HostValue.copyOf(snapshot.schema().entry(name).descriptor(), snapshot.data(name)).toDoubleArray()[0];
    }
}
