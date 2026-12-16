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
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import org.junit.jupiter.api.Test;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;

class SchedulerBuilderTest {
    @Test void modelPlateauAutoEnablesConstantScheduleAndOptionsAreOrderIndependent() throws Exception {
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 0))));
        for (boolean epochsFirst : List.of(false, true)) {
            try (var runtime = XlaBackend.open();
                 var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
                 var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
                var builder = SchedulerSessionTest.builder(Execution.on(runtime), SchedulerSessionTest.model())
                        .batches(train).validation(validation);
                if (epochsFirst) builder.epochs(3);
                builder.reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(1))
                        .monitor(ValidationMonitor.minimize("loss").patience(2));
                if (!epochsFirst) builder.epochs(3);
                try (var runner = builder.compileRunner()) {
                    assertEquals(LearningRateSchedule.constant(), runner.checkpoint().model().program().training().orElseThrow().learningRate().orElseThrow());
                    runner.run();
                    assertEquals(RunPhase.EARLY_STOPPED, runner.snapshot().phase());
                    assertEquals(3, runner.snapshot().metrics().learningRate().orElseThrow().updates());
                    assertEquals(.05, runner.snapshot().metrics().learningRate().orElseThrow().baseRate());
                    assertEquals(2, runner.snapshot().metrics().plateau().orElseThrow().reductions());
                    assertEquals(0, runner.snapshot().metrics().plateau().orElseThrow().history().badEpochs());
                    assertEquals(2, runner.snapshot().metrics().monitor().orElseThrow().badEpochs());
                }
                assertFalse(runtime.isClosed());
            }
        }
    }

    @Test void plateauValidationRejectsBeforeNativeCompilationAndCompileRejectsRunControls() throws Exception {
        var events = new ArrayList<TraceEvent>();
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), 0))));
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = SchedulerSessionTest.builder(Execution.on(runtime), SchedulerSessionTest.model())
                    .reduceOnPlateau(ReduceLROnPlateau.minimize("loss"));
            assertThrows(IllegalStateException.class, builder::compile);
            builder.batches(train).epochs(2);
            assertThrows(IllegalStateException.class, builder::compileRunner);
            builder.validation(validation).reduceOnPlateau(ReduceLROnPlateau.minimize("missing"));
            assertThrows(IllegalArgumentException.class, builder::compileRunner);
            builder.reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minRate(.3));
            assertThrows(IllegalArgumentException.class, builder::compileRunner);
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
        }
    }

    @Test void prebuiltStepCannotBeRetrofittedWithASchedule() throws Exception {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor input = Tensor.input(parameter.descriptor());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, parameter.descriptor())));
        var request = new TrainingRequest(parameter.mul(input), List.of(input), schema, Map.of("weight", parameter), List.of("weight"));
        var step = TrainingStep.capture(request, new Sgd(.1));
        var metric = MetricValue.mean(parameter.mul(input));
        var evaluation = new EvaluationProgram(StateCapture.capture(
                CaptureRequest.forward(List.of(metric.total(), metric.count())).withInputs(List.of(input, parameter)),
                schema, Map.of("weight", parameter), Map.of()), List.of("loss"));
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 0))));
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(step);
            assertThrows(IllegalStateException.class, () -> builder.learningRate(LearningRateSchedule.constant()));
            builder.reduceOnPlateau(ReduceLROnPlateau.minimize("loss"));
            assertThrows(IllegalStateException.class, builder::compile);
            builder.evaluation(evaluation).batches(train).validation(validation).epochs(2);
            var failure = assertThrows(IllegalStateException.class, builder::compileRunner);
            assertTrue(failure.getMessage().contains("prebuilt step with runtime learning rate support"));
        }
    }
}
