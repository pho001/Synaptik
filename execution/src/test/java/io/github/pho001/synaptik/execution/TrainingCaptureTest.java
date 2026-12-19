package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertEquals;

class TrainingCaptureTest {
    private static final String WEIGHT = "projection/weight";
    private static final Shape MATRIX = Shape.of(1, 1);
    private static final TensorDescriptor MATRIX_F64 = new TensorDescriptor(DataType.FLOAT64, MATRIX);
    private static final TensorDescriptor COUNTER = new TensorDescriptor(DataType.INT64, Shape.scalar());

    @TempDir
    Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void builderAndReopenedRevisionMatchEachFirstOptimizerUpdate(String backend) throws Exception {
        var model = Model.builder().inputExact(MATRIX_F64).precision(PrecisionPolicy.FLOAT64)
                .named("projection").linear(1, false).build();
        var initial = StateSnapshot.of(model.schema(), Map.of(WEIGHT, HostValue.doubles(MATRIX, 2).toByteArray()));
        var inputs = List.of(HostValue.doubles(MATRIX, 1), HostValue.doubles(MATRIX, 0));
        var template = directory.resolve("model.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.inference(model).initialState(initial).compile()) {
                inference.save(template);
            }
            var revision = ModelRevision.open(Artifacts.load(template)).build(true);
            for (var optimizer : List.of(new Sgd(.125, .5, 0), new Adam(.125, .5, .75, .5, .25),
                    new AdamW(.125, .5, .75, .5, .25))) {
                var expected = expectedUpdate(optimizer);
                try (var fresh = execution.training(model).initialState(initial)
                        .objective(MATRIX_F64, (prediction, target) -> squaredError(prediction, target).mean())
                        .metric("loss", (prediction, target) -> MetricValue.mean(squaredError(prediction, target)))
                        .optimizer(optimizer).compile()) {
                    assertFirstUpdate(fresh, inputs, expected);
                }
                var training = revision.prepareTraining(0, MATRIX_F64, TrainingCaptureTest::squaredError, optimizer);
                var path = directory.resolve("training.synmodel");
                Artifacts.save(path, training);
                try (var reopened = execution.load(path).compileTraining()) {
                    assertFirstUpdate(reopened, inputs, expected);
                }
            }
        }
    }

    @Test
    void capturingOnlyTheTrainingStepEmitsOneCaptureSpan() {
        var weight = Tensor.input(MATRIX_F64);
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, MATRIX_F64)));
        var request = new TrainingRequest(weight.sum(), List.of(), schema, Map.of(WEIGHT, weight), List.of(WEIGHT));
        var events = new ArrayList<TraceEvent>();
        TrainingStep.capture(request, new Sgd(.125), TraceContext.of(events::add));
        assertEquals(List.of(TracePhase.CAPTURE), events.stream().map(TraceEvent::phase).toList());
        assertEquals(TraceOutcome.SUCCESS, events.getFirst().outcome());
    }

    private static Tensor squaredError(Tensor prediction, Tensor target) {
        var error = prediction.sub(target);
        return error.mul(error);
    }

    private record Update(String root, double weight, Map<String, Double> moments) {}

    private static Update expectedUpdate(Optimizer optimizer) {
        // At x=1, y=0 and w=2, loss is 4 and its gradient is 4 before weight decay.
        return switch (optimizer) {
            case Sgd ignored -> new Update("optimizer/sgd/", 1.5, Map.of("momentum/", 4.0));
            // Adam adds .25 * 2 to the gradient; m=2.25 and v=5.0625. Corrected direction is 4.5 / (4.5+.5).
            case Adam ignored -> new Update("optimizer/adam/", 1.8875, Map.of("first/", 2.25, "second/", 5.0625));
            // AdamW decays the old weight by .125 * .25 * 2 separately from .125 * 4 / (4+.5).
            case AdamW ignored -> new Update("optimizer/adamw/", 2 - .0625 - 1.0 / 9,
                    Map.of("first/", 2.0, "second/", 4.0));
        };
    }

    private static void assertFirstUpdate(TrainingSession session, List<HostValue> inputs, Update expected) {
        var entries = new ArrayList<StateEntry>();
        entries.add(new StateEntry(WEIGHT, StateRole.PARAMETER, MATRIX_F64));
        var step = expected.root() + "step";
        entries.add(new StateEntry(step, StateRole.BUFFER, COUNTER));
        expected.moments().keySet().forEach(slot -> entries.add(new StateEntry(expected.root() + slot + WEIGHT,
                StateRole.BUFFER, MATRIX_F64)));
        assertEquals(new StateSchema(entries), session.schema());
        assertEquals(4, session.run(inputs).toDoubleArray()[0]);
        var state = session.snapshot();
        assertEquals(expected.weight(), state.data(WEIGHT).get(JAVA_DOUBLE_UNALIGNED, 0), 1e-12);
        assertEquals(1L, state.data(step).get(JAVA_LONG_UNALIGNED, 0));
        expected.moments().forEach((slot, value) -> assertEquals(value.doubleValue(),
                state.data(expected.root() + slot + WEIGHT).get(JAVA_DOUBLE_UNALIGNED, 0), 1e-12));
    }
}
