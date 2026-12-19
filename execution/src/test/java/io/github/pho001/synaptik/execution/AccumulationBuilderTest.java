package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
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
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class AccumulationBuilderTest {
    @Test void runnerSumsTwoMicrobatchesIntoOneUpdateWithoutChangingTheBuilder() throws Exception {
        Model model = SchedulerSessionTest.model();
        String weight = model.parameters().getFirst();
        var rows = List.of(
                List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0)),
                List.of(HostValue.doubles(Shape.of(1), 2), HostValue.doubles(Shape.of(1), 0)));
        var dataset = Datasets.memory(rows);
        try (var runtime = XlaBackend.open();
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime).training(model)
                    .initialState(model.initialState(Map.of(weight, HostValue.doubles(Shape.of(1, 1), 2).data().toArray(JAVA_BYTE))))
                    .objective(model.outputDescriptor(), (prediction, target) -> {
                        var error = prediction.sub(target);
                        return error.mul(error).sum();
                    }).optimizer(new Sgd(.0625));
            var firstBatch = train.peek();
            try (var runner = TrainingRunner.create(builder, train, null, RunOptions.epochs(1).accumulationSteps(2))) {
                runner.run();
                var checkpoint = runner.checkpoint();
                assertEquals(2, checkpoint.progress().completedBatches());
                assertEquals(2, checkpoint.progress().completedExamples());
                assertEquals(2, train.snapshot().position());
                assertEquals(new AccumulationState(1, 0), checkpoint.metrics().accumulation().orElseThrow());
                // Both gradients are evaluated at weight 2: 4 + 16, not their mean.
                assertEquals(.75, weight(checkpoint.model().state(), weight));
            }
            try (var session = builder.compile()) {
                assertFalse(session.hasGradientAccumulation());
                assertEquals(4, session.run(firstBatch.inputs()).toDoubleArray()[0]);
                assertEquals(1.75, weight(session.modelSnapshot(), weight));
            }
        }
    }

    @Test void invalidSelectionsRejectBeforeObjectiveOrNativeWork() {
        var events = new ArrayList<TraceEvent>();
        var model = AccumulationSessionTest.groupedModel();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add))) {
            var execution = Execution.on(runtime);
            java.util.function.BiFunction<Tensor, Tensor, Tensor> loss = (prediction, target) -> fail("loss called");
            var normalized = Model.builder().input(DataType.FLOAT64, 2, 1).batchNorm(1, .5, 1).build();
            var buffer = normalized.schema().entries().stream().filter(entry -> entry.role() == StateRole.BUFFER)
                    .findFirst().orElseThrow().name();
            var weight = normalized.parameters().getFirst();
            for (var paths : List.of(List.<String>of(), List.of("unknown"), List.of(weight, weight), List.of(buffer))) {
                var invalid = execution.training(normalized).objective(normalized.outputDescriptor(), loss)
                        .optimizer(new Sgd(.1)).parameters(paths);
                assertThrows(IllegalArgumentException.class, invalid::compile);
            }
            for (var groups : List.of(
                    List.of(new ParameterGroup(List.of("unknown"), new Sgd(.2))),
                    List.of(new ParameterGroup(List.of("a"), new Sgd(.2)), new ParameterGroup(List.of("a"), new Sgd(.3))))) {
                var invalid = execution.training(model).objective(model.outputDescriptor(), loss)
                        .optimizer(new Sgd(.1)).parameterGroups(groups);
                assertThrows(IllegalArgumentException.class, invalid::compile);
            }
            var frozen = execution.training(model).objective(model.outputDescriptor(), loss)
                    .optimizer(new Sgd(.1)).parameters(List.of("b", "c"))
                    .parameterGroup(new ParameterGroup(List.of("a"), new Sgd(.2)));
            assertThrows(IllegalArgumentException.class, frozen::compile);
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
        }
    }

    @Test void modelConfigurationFreezesDefensiveOrderedGroupsAndParameterSelection() {
        var model = AccumulationSessionTest.groupedModel();
        var first = new ParameterGroup(List.of("c", "a"), new Adam(.2, .5, .75, .1, .01));
        var second = new ParameterGroup(List.of("b"), new Sgd(.3));
        var mutable = new ArrayList<>(List.of(first));
        try (var runtime = XlaBackend.open()) {
            var builder = Execution.on(runtime).training(model).objective(model.outputDescriptor(), (prediction, target) -> prediction)
                    .optimizer(new Sgd(.1)).parameterGroups(mutable).parameterGroup(second)
                    .parameters(List.of("c", "a", "b")).gradientAccumulation();
            mutable.clear();
            try (var session = builder.compile()) {
                assertEquals(List.of("c", "a", "b"), session.parameters());
                assertEquals(List.of(first, second), session.parameterGroups());
                var metadata = session.program().training().orElseThrow();
                assertEquals(session.parameters(), metadata.parameters());
                assertEquals(session.parameterGroups(), metadata.parameterGroups());
                assertTrue(metadata.accumulationClear().isPresent());
            }
        }
    }

    @Test void prebuiltStepsKeepFrozenGroupsAndRejectMissingAccumulationBeforeNativeWork() throws Exception {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor parameter = Tensor.input(descriptor);
        Tensor input = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var group = new ParameterGroup(List.of("weight"), new Adam(.2, .5, .75, .1, .01));
        var request = new TrainingRequest(parameter.mul(input).sum(), List.of(input), schema, Map.of("weight", parameter), List.of("weight"))
                .withParameterGroups(List.of(group));
        var ordinary = TrainingStep.capture(request, new Sgd(.1));
        var capable = TrainingStep.capture(request.withGradientAccumulation(), new Sgd(.1));
        var initial = StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.of(1), 2).toByteArray()));
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.scalar(), 1))));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace);
             var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var builder = Execution.on(runtime, trace).training(ordinary).initialState(initial);
            assertThrows(IllegalStateException.class, builder::gradientAccumulation);
            assertThrows(IllegalStateException.class, () -> builder.parameterGroups(List.of()));
            assertThrows(IllegalStateException.class, () -> builder.parameterGroup(group));
            var pristine = train.snapshot();
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> TrainingRunner.create(builder, train, null, RunOptions.epochs(1).accumulationSteps(2)));
            assertTrue(failure.getMessage().contains("gradient accumulation support"));
            assertEquals(pristine, train.snapshot());
            assertTrue(events.stream().noneMatch(e -> e.phase() == TracePhase.COMPILE || e.phase() == TracePhase.HOST_TO_DEVICE));
            try (var session = Execution.on(runtime).training(capable).initialState(initial).compile()) {
                assertTrue(session.hasGradientAccumulation());
                assertEquals(List.of(group), session.parameterGroups());
                assertEquals(List.of(descriptor), session.inputDescriptors());
            }
        }
    }

    private static double weight(StateSnapshot snapshot, String name) {
        return HostValue.copyOf(snapshot.schema().entry(name).descriptor(), snapshot.data(name)).toDoubleArray()[0];
    }
}
