package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class AuthoredRecurrentFactoriesExecutionTest {
    private static final InitializationOptions ZEROS = new InitializationOptions(17, (in, out) -> Initializers.zeros(), Initializers.zeros());

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void lstmCellKeepsItsOrderedHiddenAndCellOutputsAfterReopening(String provider, @TempDir Path temp) throws IOException {
        var shape = Shape.of(1, 1);
        var x = HostValue.floats(shape, .5f);
        var h = HostValue.floats(shape, -.25f);
        var c = HostValue.floats(shape, .8f);
        var cell = Recurrent.lstmCell("step", x.descriptor(), 1, PrecisionPolicy.FLOAT32, ZEROS);
        var weights = Shape.of(4, 1);
        var state = cell.initialState(Map.of(
                "step/inputWeight", HostValue.floats(weights, 0, 0, .75f, 0).toByteArray(),
                "step/hiddenWeight", HostValue.floats(weights, 0, 0, .25f, 0).toByteArray()));
        var path = temp.resolve("cell.synmodel");
        Artifacts.save(path, ModelPreparation.inference(cell, state));
        var saved = Artifacts.load(path);
        var source = saved.program().source().orElseThrow();
        assertInputRoles(source, "x", "h", "c");
        assertEquals(List.of("nextHidden", "nextCell"), source.outputNames());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var results = inference.run(List.of(x, h, c));
            float nextCell = .4f + halfTanh(.3125f);
            assertEquals(2, results.size());
            assertValues(results.get(0), shape, halfTanh(nextCell));
            assertValues(results.get(1), shape, nextCell);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void bidirectionalLstmKeepsOrderedStatesAndTheirDirectionSpecificGradients(String provider, @TempDir Path temp) throws IOException {
        var data = HostValue.floats(Shape.of(3, 2, 1), 1, Float.NaN, 2, Float.NaN, Float.NaN, Float.NaN);
        var hidden = Shape.of(2, 1);
        var inputs = List.of(data, HostValue.longs(Shape.of(2), 2, 0),
                HostValue.floats(hidden, .6f, .7f), HostValue.floats(hidden, .8f, -.6f),
                HostValue.floats(hidden, -.4f, -.9f), HostValue.floats(hidden, .4f, -.8f));
        var model = Recurrent.bidirectionalLstm("encoder", data.descriptor(), 1, RecurrentInitialState.INPUT,
                SequenceLengths.SHARED_INPUT, PrecisionPolicy.FLOAT32, ZEROS);
        var initial = model.initialState();
        var path = temp.resolve("bidirectional.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        var saved = Artifacts.load(path);
        var source = saved.program().source().orElseThrow();
        assertInputRoles(source, "x", "lengths", "initialHiddenForward", "initialCellForward",
                "initialHiddenReverse", "initialCellReverse");
        assertEquals(List.of("sequence", "finalHiddenForward", "finalCellForward", "finalHiddenReverse", "finalCellReverse"),
                source.outputNames());
        var revision = ModelRevision.open(saved);
        var built = revision.build(true);
        var forwardCell = source.graph().inputs().get(source.inputs().get(3).graphInputIndex());
        var edited = revision.withOperand(source.structure().useId().orElseThrow(), 5,
                new ModelStructure.Anchor(List.of(), forwardCell)).build(true).artifact();
        var editedPath = temp.resolve("reconnected.synmodel");
        Artifacts.save(editedPath, edited);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.load(saved).compileInference()) {
                var results = inference.run(inputs);
                assertEquals(5, results.size());
                assertValues(results.get(0), Shape.of(3, 2, 2),
                        halfTanh(.4f), halfTanh(.1f), 0, 0, halfTanh(.2f), halfTanh(.2f), 0, 0, 0, 0, 0, 0);
                assertValues(results.get(1), hidden, halfTanh(.2f), .7f);
                assertValues(results.get(2), hidden, .2f, -.6f);
                assertValues(results.get(3), hidden, halfTanh(.1f), -.9f);
                assertValues(results.get(4), hidden, .1f, -.8f);
            }
            try (var inference = execution.load(editedPath).compileInference()) {
                var results = inference.run(inputs);
                assertValues(results.get(2), hidden, .2f, -.6f);
                assertValues(results.get(3), hidden, halfTanh(.2f), -.9f);
                assertValues(results.get(4), hidden, .2f, -.6f);
            }
            for (boolean forward : new boolean[]{true, false}) {
                var target = HostValue.floats(hidden, 0, forward ? -.6f : -.8f);
                var batch = new ArrayList<>(inputs);
                batch.add(target);
                var trainable = built.prepareTraining(forward ? 2 : 4, target.descriptor(), (prediction, truth) -> {
                    var error = prediction.sub(truth);
                    return error.mul(error);
                }, new Sgd(.25));
                var trainingPath = temp.resolve((forward ? "forward" : "reverse") + ".synmodel");
                Artifacts.save(trainingPath, trainable);
                try (var training = execution.load(trainingPath).compileTraining()) {
                    assertEquals(forward ? .02f : .005f, training.run(batch).toFloatArray()[0], 1e-6f);
                    var state = training.modelSnapshot();
                    // Two valid steps give d(cFinal)/d(candidate bias) = 1/2 + 1/4 at zero parameters.
                    var active = "encoder/" + (forward ? "forward" : "reverse");
                    var idle = "encoder/" + (forward ? "reverse" : "forward") + "/";
                    assertEquals(forward ? -.0375f : -.01875f,
                            state.data(active + "/bias").getAtIndex(JAVA_FLOAT_UNALIGNED, 2), 1e-6f);
                    for (var entry : initial.schema().entries()) if (entry.name().startsWith(idle))
                        assertEquals(-1L, initial.data(entry.name()).mismatch(state.data(entry.name())), entry.name());
                }
            }
        }
    }

    private static void assertInputRoles(Model.Source source, String... names) {
        assertEquals(List.of(names), source.inputs().stream().map(Model.DataInput::name).toList());
        assertEquals(List.of(Model.InputPolicy.EXACT), source.inputs().stream().map(Model.DataInput::policy).distinct().toList());
    }

    private static float halfTanh(float value) {
        return .5f * (float) Math.tanh(value);
    }

    private static void assertValues(HostValue actual, Shape shape, float... values) {
        assertEquals(DataType.FLOAT32, actual.descriptor().dataType());
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(values, actual.toFloatArray(), 1e-6f);
    }
}
