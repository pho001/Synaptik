package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.*;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class AccumulationBuilderTest {
    @Test void accumulationStepsSurvivesRunOptionOrderingAndOneStillCapturesTheCapability() throws Exception {
        var dataset = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0))));
        for (boolean epochsFirst : List.of(false, true)) {
            for (int steps : List.of(1, 3)) {
                try (var runtime = XlaBackend.open();
                     var train = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
                     var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
                    var builder = SchedulerSessionTest.builder(Execution.on(runtime), SchedulerSessionTest.model())
                            .batches(train).validation(validation);
                    if (epochsFirst) builder.epochs(2);
                    builder.accumulationSteps(steps).monitor(ValidationMonitor.minimize("loss").patience(2))
                            .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(1));
                    if (!epochsFirst) builder.epochs(2);
                    try (var runner = builder.compileRunner()) {
                        var checkpoint = runner.checkpoint();
                        assertEquals(steps, checkpoint.options().accumulationSteps());
                        assertTrue(checkpoint.options().monitor().isPresent());
                        assertTrue(checkpoint.options().plateau().isPresent());
                        assertTrue(checkpoint.model().program().training().orElseThrow().accumulationClear().isPresent());
                    }
                }
            }
        }
    }

    @Test void accumulationRunControlsAndInvalidGroupsRejectBeforeNativeWork() {
        var events = new ArrayList<TraceEvent>();
        var model = AccumulationSessionTest.groupedModel();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add))) {
            var execution = Execution.on(runtime);
            var builder = execution.training(model).objective(model.outputDescriptor(), (prediction, target) -> prediction)
                    .optimizer(new Sgd(.1));
            for (int invalid : new int[]{0, -1, Integer.MIN_VALUE}) {
                assertThrows(IllegalArgumentException.class, () -> builder.accumulationSteps(invalid));
            }
            builder.accumulationSteps(1);
            assertThrows(IllegalStateException.class, builder::compile);
            assertThrows(IllegalStateException.class, builder::compileRunner);
            for (var groups : List.of(
                    List.of(new ParameterGroup(List.of("unknown"), new Sgd(.2))),
                    List.of(new ParameterGroup(List.of("a"), new Sgd(.2)), new ParameterGroup(List.of("a"), new Sgd(.3))))) {
                var invalid = execution.training(model).objective(model.outputDescriptor(), (prediction, target) -> prediction)
                        .optimizer(new Sgd(.1)).parameterGroups(groups);
                assertThrows(IllegalArgumentException.class, invalid::compile);
            }
            var frozen = execution.training(model).objective(model.outputDescriptor(), (prediction, target) -> prediction)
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

    @Test void prebuiltStepsKeepFrozenGroupsAndRejectRetrofittingAnyCapability() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        Tensor parameter = Tensor.input(descriptor);
        Tensor input = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var group = new ParameterGroup(List.of("weight"), new Adam(.2, .5, .75, .1, .01));
        var request = new TrainingRequest(parameter.mul(input), List.of(input), schema, Map.of("weight", parameter), List.of("weight"))
                .withParameterGroups(List.of(group));
        var ordinary = TrainingStep.capture(request, new Sgd(.1));
        var capable = TrainingStep.capture(request.withGradientAccumulation(), new Sgd(.1));
        var initial = StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.scalar(), 2).toByteArray()));
        try (var runtime = XlaBackend.open()) {
            var builder = Execution.on(runtime).training(ordinary);
            assertThrows(IllegalStateException.class, builder::gradientAccumulation);
            assertThrows(IllegalStateException.class, () -> builder.parameterGroups(List.of()));
            assertThrows(IllegalStateException.class, () -> builder.parameterGroup(group));
            assertThrows(IllegalStateException.class, () -> builder.accumulationSteps(1));
            assertThrows(IllegalStateException.class, () -> builder.accumulationSteps(2));
            try (var session = Execution.on(runtime).training(capable).initialState(initial).compile()) {
                assertTrue(session.hasGradientAccumulation());
                assertEquals(List.of(group), session.parameterGroups());
                assertEquals(List.of(descriptor), session.inputDescriptors());
            }
            var runOnly = Execution.on(runtime).training(capable).initialState(initial).accumulationSteps(2);
            assertThrows(IllegalStateException.class, runOnly::compile);
        }
    }
}
