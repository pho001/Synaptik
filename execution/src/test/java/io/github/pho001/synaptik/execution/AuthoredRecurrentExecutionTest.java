package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredRecurrentExecutionTest {
    private static final Shape DATA = Shape.of(3, 2, 1);
    private static final Shape HIDDEN = Shape.of(2, 1);
    private static final Shape LENGTHS = Shape.of(2);
    private static final TensorDescriptor OUTPUT = new TensorDescriptor(DataType.FLOAT32, HIDDEN);

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void persistedFinalHiddenFollowsTraversalAndPreservesEmptyPrefixInitialState(
            String backend, @TempDir Path temp) throws Exception {
        var x = HostValue.floats(DATA, .25f, -.5f, .5f, 4, -.75f, -3);
        var initial = HostValue.floats(HIDDEN, .125f, -.375f);
        var prefixOne = List.of(x, HostValue.longs(LENGTHS, 3, 1), initial);
        var prefixZero = List.of(x, HostValue.longs(LENGTHS, 3, 0), initial);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var direction : RecurrentDirection.values()) {
                var shortFinal = temp.resolve(direction + "-prefix-final.synmodel");
                var shortLast = temp.resolve(direction + "-prefix-last.synmodel");
                var fullFinal = temp.resolve(direction + "-full-final.synmodel");
                var masked = saveRnn(shortFinal, rnn(direction, SequenceLengths.SHARED_INPUT).finalHidden().build());
                var full = saveRnn(fullFinal, rnn(direction, SequenceLengths.FULL).finalHidden().build());
                var last = saveRnn(shortLast, rnn(direction, SequenceLengths.SHARED_INPUT).lastTimeStep().build());
                assertTerminalPublication(masked, List.of("input", "lengths", "recurrence/initialHidden"));
                assertTerminalPublication(full, List.of("input", "recurrence/initialHidden"));
                assertEquals(List.of(result(named(last.structure(), "layers/1"))),
                        last.computation().graph().forwardOutputs());

                boolean forward = direction == RecurrentDirection.FORWARD;
                float first = traverse(.125f, forward ? .25f : -.75f, .5f, forward ? -.75f : .25f);
                float second = traverse(-.375f, forward ? -.5f : -3, 4, forward ? -3 : -.5f);
                try (var terminal = execution.load(shortFinal).compileInference();
                     var dense = execution.load(fullFinal).compileInference();
                     var lastTime = execution.load(shortLast).compileInference()) {
                    assertHidden(new float[]{first, second}, dense.run(List.of(x, initial)).getFirst());
                    assertHidden(new float[]{first, step(-.375f, -.5f)}, terminal.run(prefixOne).getFirst());
                    assertHidden(new float[]{first, -.375f}, terminal.run(prefixZero).getFirst());
                    // Reverse scan writes its first emission at the last physical position of the full row.
                    float atLastTime = forward ? first : step(.125f, -.75f);
                    assertHidden(new float[]{atLastTime, 0}, lastTime.run(prefixOne).getFirst());
                    assertHidden(new float[]{atLastTime, 0}, lastTime.run(prefixZero).getFirst());
                }
            }
        }
    }

    @Test
    void lstmClassifierConsumesTheNamedFinalHiddenPortAfterReopening(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 1)
                .named("encoder").lstm(128).finalHidden().named("classifier").linear(10).build();
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, DATA)), model.inputDescriptors());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 10)), model.outputDescriptor());
        var path = temp.resolve("classifier.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var source = Artifacts.load(path).program().source().orElseThrow();
        assertEquals(List.of("input"), inputNames(source));
        var encoder = named(source.structure(), "encoder");
        var hidden = named(encoder, "encoder/finalHidden");
        var cell = named(encoder, "encoder/finalCell");
        var selection = named(source.structure(), "layers/1");
        var classifier = named(source.structure(), "classifier");
        var ports = new AuthoredPorts(source.graph());
        assertEquals("finalHidden", hidden.attributes().get("outputRole"));
        assertEquals("finalCell", cell.attributes().get("outputRole"));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 128))), hidden.layer().outputs());
        assertSame(ports.producer(result(encoder)), ports.producer(result(hidden)));
        assertSame(ports.producer(result(encoder)), ports.producer(result(cell)));
        assertNotEquals(result(cell), result(hidden));
        assertEquals(List.of(result(hidden)), ports.inputs(selection));
        assertEquals(List.of(result(selection)), ports.inputs(classifier));
        assertEquals(List.of(result(classifier)), source.computation().graph().forwardOutputs());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void twoLstmLayersShareLengthsAndPublishFinalHiddenAfterTheSecondOpen(String backend, @TempDir Path temp) throws Exception {
        var prefix = new RecurrentOptions(1, SequenceLengths.SHARED_INPUT);
        var tail = new RecurrentOptions(1, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 1)
                .weights((fanIn, fanOut) -> Initializers.zeros())
                .named("encoder").lstm(prefix).named("tail").lstm(tail).finalHidden().build();
        var original = savedRevision(temp.resolve("stack.synmodel"), model);
        var copy = temp.resolve("stack-copy.synmodel");
        Artifacts.save(copy, original.build(true).artifact());
        var saved = Artifacts.load(copy);
        var source = saved.program().source().orElseThrow();
        assertEquals(List.of("input", "lengths", "tail/initialHidden", "tail/initialCell"), inputNames(source));
        var ports = new AuthoredPorts(source.graph());
        for (String name : List.of("encoder", "tail"))
            assertEquals(input(source, "lengths"), ports.inputs(named(source.structure(), name)).get(1));
        var selection = named(source.structure(), "layers/2");
        assertEquals(List.of(result(named(source.structure(), "tail/finalHidden"))), ports.inputs(selection));
        assertEquals(List.of(result(selection)), source.computation().graph().forwardOutputs());

        var batch = List.of(HostValue.floats(DATA, 1, Float.NaN, 2, Float.NaN, Float.NaN, Float.NaN),
                HostValue.longs(LENGTHS, 2, 0), HostValue.floats(HIDDEN, .6f, .7f), HostValue.floats(HIDDEN, .8f, -.6f));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(saved).compileInference()) {
            assertHidden(new float[]{(float) (.5 * Math.tanh(.2)), .7f}, session.run(batch).getFirst());
        }
    }

    @Test
    void fullRecurrenceRejectsChangingTheTimeExtentThroughAnUpstreamConnection(@TempDir Path temp) throws Exception {
        var shortInput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 1));
        var longInput = shortInput.withShape(Shape.of(3, 1, 1));
        var model = Model.builder().inputExact(shortInput).input("longer", longInput).named("entry").identity()
                .named("memory").rnn(1).finalHidden().build();
        var revision = savedRevision(temp.resolve("full.synmodel"), model);
        var failure = assertThrows(IllegalArgumentException.class, () -> reconnect(revision, "longer"));
        assertTrue(failure.getMessage().contains("time extent of FULL recurrence memory"), failure::getMessage);
    }

    @Test
    void sharedLengthsKeepTheTimeAxisPositiveAfterReconnection(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 1));
        var empty = input.withShape(Shape.of(0, 1, 1));
        var longer = input.withShape(Shape.of(3, 1, 1));
        var shared = new RecurrentOptions(1, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().inputExact(input).input("empty", empty).input("longer", longer)
                .named("entry").identity().named("memory").rnn(shared).finalHidden().build();
        var revision = savedRevision(temp.resolve("shared-time.synmodel"), model);
        var failure = assertThrows(IllegalArgumentException.class, () -> reconnect(revision, "empty"));
        assertTrue(failure.getMessage().contains("positive static time"), failure::getMessage);

        var path = temp.resolve("shared-longer.synmodel");
        Artifacts.save(path, reconnect(revision, "longer").build(true).artifact());
        var opened = Artifacts.load(path).program().source().orElseThrow();
        assertEquals(longer, named(opened.structure(), "memory").layer().inputs().getFirst());
        assertEquals(List.of(result(named(opened.structure(), "entry")), input(opened, "lengths")),
                new AuthoredPorts(opened.graph()).inputs(named(opened.structure(), "memory")));
    }

    @Test
    void reconnectingGatherCannotSeparateTimeExtentsOfRecurrencesWithTheSameLengths(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 1, 1));
        var all = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var fewer = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var shared = new RecurrentOptions(1, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().inputExact(input).input("all", all).input("fewer", fewer)
                .named("rnn").rnn(shared).named("take").gather("all", 0).named("gru").gru(shared).finalHidden().build();
        var revision = savedRevision(temp.resolve("shared-lengths.synmodel"), model);
        var source = revision.authoredSource().orElseThrow();
        var gather = named(source.structure(), "take").useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(gather, 1,
                new ModelStructure.Anchor(List.of(), input(source, "fewer"))));
        assertTrue(failure.getMessage().contains("share time and batch extents"), failure::getMessage);
    }

    @Test
    void logicalMixedPrecisionInputCannotBeReplacedByItsAutocastResult(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 1));
        var half = new TensorDescriptor(DataType.FLOAT16, input.shape());
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_FLOAT16)
                .input("peer", input).input("half", half).named("entry").identity().named("memory").lstm(1).finalHidden().build();
        var revision = savedRevision(temp.resolve("mixed.synmodel"), model);
        var failure = assertThrows(IllegalArgumentException.class, () -> reconnect(revision, "half"));
        assertTrue(failure.getMessage().contains("input dtype of recurrence memory"), failure::getMessage);

        var path = temp.resolve("mixed-reconnected.synmodel");
        Artifacts.save(path, reconnect(revision, "peer").build(true).artifact());
        var source = Artifacts.load(path).program().source().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var entry = named(source.structure(), "entry");
        var memory = named(source.structure(), "memory");
        assertEquals(List.of(input(source, "peer")), ports.inputs(entry));
        assertEquals(List.of(result(entry)), ports.inputs(memory));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void lastTimeStepStillSelectsTheLastEmissionAfterExtendingTheInput(String backend, @TempDir Path temp) throws Exception {
        var shortInput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 1));
        var longInput = shortInput.withShape(Shape.of(3, 1, 1));
        var matrix = shortInput.withShape(Shape.of(1, 1));
        var model = Model.builder().inputExact(shortInput).input("longer", longInput).input("matrix", matrix)
                .named("entry").identity().lastTimeStep().build();
        var revision = savedRevision(temp.resolve("sequences.synmodel"), model);
        var failure = assertThrows(IllegalArgumentException.class, () -> reconnect(revision, "matrix"));
        assertTrue(failure.getMessage().contains("LastTimeStep requires a time-major input"), failure::getMessage);
        var path = temp.resolve("longer.synmodel");
        Artifacts.save(path, reconnect(revision, "longer").build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var inference = Execution.on(runtime).load(path).compileInference()) {
            assertArrayEquals(new float[]{9}, inference.run(List.of(HostValue.floats(shortInput.shape(), 3, 4),
                    HostValue.floats(longInput.shape(), 1, 2, 9), HostValue.floats(matrix.shape(), 17))).getFirst().toFloatArray());
        }
    }

    private static ModelRevision savedRevision(Path path, Model model) throws Exception {
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        return ModelRevision.open(Artifacts.load(path));
    }

    private static ModelRevision reconnect(ModelRevision revision, String name) {
        var source = revision.authoredSource().orElseThrow();
        return revision.withOperand(named(source.structure(), "entry").useId().orElseThrow(), 0,
                new ModelStructure.Anchor(List.of(), input(source, name)));
    }

    private static ValueId input(Model.Source source, String name) {
        var port = source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow();
        return source.graph().inputs().get(port.graphInputIndex());
    }

    private static ModelBuilder rnn(RecurrentDirection direction, SequenceLengths lengths) {
        return Model.builder().input(DataType.FLOAT32, 3, 2, 1).named("recurrence")
                .rnn(new RecurrentOptions(1, direction, RecurrentInitialState.INPUT, lengths));
    }

    private static Model.Source saveRnn(Path path, Model model) throws Exception {
        var initial = model.initialState(Map.of(
                "recurrence/inputWeight", HostValue.floats(Shape.of(1, 1), .75f).toByteArray(),
                "recurrence/hiddenWeight", HostValue.floats(Shape.of(1, 1), .5f).toByteArray(),
                "recurrence/bias", HostValue.floats(Shape.of(1), .0625f).toByteArray()));
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        return Artifacts.load(path).program().source().orElseThrow();
    }

    private static void assertTerminalPublication(Model.Source source, List<String> names) {
        assertEquals(names, inputNames(source));
        var recurrent = named(source.structure(), "recurrence");
        var terminal = named(recurrent, "recurrence/finalHidden");
        assertEquals("sequence", recurrent.attributes().get("outputRole"));
        assertEquals("finalHidden", terminal.attributes().get("outputRole"));
        assertEquals(List.of(OUTPUT), terminal.layer().outputs());
        var ports = new AuthoredPorts(source.graph());
        assertEquals(source.inputs().stream().map(input -> source.graph().inputs().get(input.graphInputIndex())).toList(),
                ports.inputs(recurrent));
        assertNotEquals(result(recurrent), result(terminal));
        assertSame(ports.producer(result(recurrent)), ports.producer(result(terminal)));
        var selection = named(source.structure(), "layers/1");
        assertEquals(List.of(result(terminal)), ports.inputs(selection));
        assertEquals(List.of(result(selection)), source.computation().graph().forwardOutputs());
    }

    private static List<String> inputNames(Model.Source source) {
        return source.inputs().stream().map(Model.DataInput::name).toList();
    }

    private static ModelStructure named(ModelStructure root, String name) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var node = pending.removeFirst();
            if (node.layer().name().equals(name)) return node;
            pending.addAll(node.children());
        }
        throw new AssertionError("Missing authored use: " + name);
    }

    private static ValueId result(ModelStructure use) {
        return use.anchor().orElseThrow().result();
    }

    private static float traverse(float state, float... inputs) {
        for (float input : inputs) state = step(state, input);
        return state;
    }

    private static float step(float state, float input) {
        return (float) Math.tanh(.75 * input + .5 * state + .0625);
    }

    private static void assertHidden(float[] expected, HostValue actual) {
        assertEquals(OUTPUT, actual.descriptor());
        assertArrayEquals(expected, actual.toFloatArray(), 3e-6f);
    }
}
