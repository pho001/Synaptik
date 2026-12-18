package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredZeroRepeatExecutionTest {
    private static final Shape SHAPE = Shape.of(2);
    private static final TensorDescriptor VECTOR = new TensorDescriptor(DataType.FLOAT32, SHAPE);
    private static final List<HostValue> INPUTS = List.of(HostValue.floats(SHAPE, 2, 3),
            HostValue.floats(SHAPE, 7, 11), HostValue.floats(SHAPE, 17, 19));

    @Test
    void standaloneRepeatPublishesBothIdentityPortsWithoutAnyBodyState(@TempDir Path temp) throws Exception {
        var model = ControlFlow.repeat("skipped", 0, body());
        var left = Tensor.input(VECTOR);
        var right = Tensor.input(VECTOR);
        for (var mode : ForwardMode.values()) {
            var forward = model.forward(List.of(left, right), mode);
            assertSame(left, forward.outputs().getFirst());
            assertSame(right, forward.outputs().getLast());
            assertTrue(forward.updates().isEmpty());
        }
        var file = temp.resolve("standalone.synmodel");
        var revision = save(file, model);
        var source = revision.authoredSource().orElseThrow();
        var repeat = source.structure();
        assertEquals("skipped", repeat.layer().name());
        assertEquals(ids(model.source().orElseThrow().structure()), ids(repeat));
        assertEquals(List.of("skipped/output/0", "skipped/output/1"),
                repeat.children().stream().map(port -> port.layer().name()).toList());
        assertRepeat(source, repeat, formal(source, source.inputs().getFirst()), formal(source, source.inputs().getLast()));
        assertEquals(List.of(result(repeat.children().getFirst()), result(repeat.children().getLast())),
                source.computation().graph().forwardOutputs());
        var reopenedFile = temp.resolve("standalone-reopened.synmodel");
        var reopened = save(reopenedFile, revision.withUseName(id(repeat), "reviewed-repeat"));
        var edited = reopened.authoredSource().orElseThrow();
        assertEquals("reviewed-repeat", edited.structure().layer().name());
        assertEquals(ids(repeat), ids(edited.structure()));
        assertEquals(source.inputs(), edited.inputs());
        assertEquals(source.outputNames(), edited.outputNames());
        assertRepeat(edited, edited.structure(), formal(edited, edited.inputs().getFirst()),
                formal(edited, edited.inputs().getLast()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (var path : List.of(file, reopenedFile)) {
                try (var session = execution.load(path).compileInference()) {
                    var outputs = session.run(INPUTS.subList(0, 2));
                    assertEquals(2, outputs.size());
                    assertArrayEquals(new float[]{2, 3}, outputs.getFirst().toFloatArray());
                    assertArrayEquals(new float[]{7, 11}, outputs.getLast().toFloatArray());
                }
            }
        }
    }

    @ParameterizedTest
    @CsvSource({"xla,true", "iree,true", "xla,false", "iree,false"})
    void reconnectsAnUnselectedPortThenSelectsItAfterReopening(String backend, boolean fluent, @TempDir Path temp)
            throws Exception {
        var builder = Model.builder().inputExact(VECTOR).input("side", VECTOR).input("spare", VECTOR);
        var block = body();
        var model = (fluent ? builder.repeat("scope", 0, block, 1, "side")
                : builder.then("scope", ControlFlow.repeat("skipped", 0, block), 1, "side")).build();
        var originalFile = temp.resolve("original.synmodel");
        var original = save(originalFile, model);
        var source = original.authoredSource().orElseThrow();
        var projection = projection(source.structure());
        var repeat = projection.children().getFirst();
        var firstPort = repeat.children().getFirst();
        var primary = formal(source, source.inputs().getFirst());
        var side = formal(source, "side");
        var spare = formal(source, "spare");
        assertNotEquals(primary, spare);
        assertNotEquals(side, spare);
        assertNotEquals(id(projection), id(repeat));
        assertEquals(ids(projection(model.source().orElseThrow().structure())), ids(projection));
        assertProjection(original, ids(projection), repeat.layer().name(), 1, primary);

        var reconnectedFile = temp.resolve("reconnected.synmodel");
        var reconnected = save(reconnectedFile, original.withDefinition(rename(original.definition(), id(repeat)))
                .withOperand(id(firstPort), 0, new ModelStructure.Anchor(List.of(), spare)));
        assertProjection(reconnected, ids(projection), "renamed-repeat", 1, formal(reconnected.authoredSource().orElseThrow(), "spare"));

        var selectedFile = temp.resolve("selected.synmodel");
        var selected = save(selectedFile, reconnected.withOutputSelection(id(projection), 0));
        assertProjection(selected, ids(projection), "renamed-repeat", 0, formal(selected.authoredSource().orElseThrow(), "spare"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertPrediction(execution, originalFile, new float[]{7, 11});
            assertPrediction(execution, reconnectedFile, new float[]{7, 11});
            assertPrediction(execution, selectedFile, new float[]{17, 19});
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void convertsArchivedV22RepeatAndEditsItsRealPortsAfterReopening(String backend, @TempDir Path temp) throws Exception {
        // Frozen V22 export: shared Repeat(0), projects output 1 from named input side, and has a distinct spare.
        var archive = Path.of("../artifact/src/test/resources/legacy/projected-zero-repeat-v22.synmodel");
        var input = Files.copy(archive, temp.resolve("historical.synmodel"));
        var old = ArtifactMigration.load(input);
        assertTrue(old.program().source().isEmpty());
        assertEquals("Sequential", old.program().structure().orElseThrow().layer().kind());
        var migrationRequired = assertThrows(IllegalArgumentException.class, () -> ModelRevision.open(old));
        assertTrue(migrationRequired.getMessage().contains("ArtifactMigration"), migrationRequired::getMessage);

        var converted = temp.resolve("converted.synmodel");
        ArtifactMigration.migrate(input, converted);
        var reopened = Artifacts.load(converted);
        assertTrue(reopened.program().structure().isEmpty());
        assertEquals(old.program().inference(), reopened.program().inference());
        assertEquals(List.of("input_0", "side", "spare"), reopened.program().inputNames());
        assertEquals(List.of("picked"), reopened.program().outputNames());
        assertEquals(-1L, Files.mismatch(archive, input));

        var revision = ModelRevision.open(reopened);
        var source = revision.authoredSource().orElseThrow();
        var projection = projection(source.structure());
        var repeat = projection.children().getFirst();
        assertRepeat(source, repeat, formal(source, "input_0"), formal(source, "side"));
        var spare = new ModelStructure.Anchor(List.of(), formal(source, "spare"));
        var rewired = temp.resolve("second.synmodel");
        var wired = save(rewired, revision.withOperand(id(repeat.children().getFirst()), 0, spare));
        var selected = temp.resolve("selected.synmodel");
        var finalRevision = save(selected, wired.withOutputSelection(id(projection), 0));
        var finalSource = finalRevision.authoredSource().orElseThrow();
        var finalProjection = projection(finalSource.structure());
        assertEquals(ids(projection), ids(finalProjection));
        assertRepeat(finalSource, finalProjection.children().getFirst(), formal(finalSource, "spare"),
                formal(finalSource, "side"));
        assertEquals(List.of("picked"), finalSource.outputNames());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var refusal = assertThrows(IOException.class, () -> execution.load(input));
            assertTrue(refusal.getMessage().contains("ArtifactMigration"), refusal::getMessage);
            assertPrediction(execution.load(old), new float[]{7, 11});
            assertPrediction(execution, converted, new float[]{7, 11});
            assertPrediction(execution, rewired, new float[]{7, 11});
            assertPrediction(execution, selected, new float[]{17, 19});
        }
    }

    private static Model body() {
        var weight = new StateEntry("weight", StateRole.PARAMETER, VECTOR);
        return Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR, VECTOR), new StateSchema(List.of(weight)),
                Map.of("weight", Tensor.input(VECTOR)), (inputs, state, mode) ->
                        ForwardResult.of(List.of(inputs.getLast().add(state.get("weight")), inputs.getFirst())));
    }

    private static ModelRevision save(Path file, Model model) throws Exception {
        Artifacts.save(file, ModelPreparation.inference(model, model.initialState()));
        return ModelRevision.open(Artifacts.load(file));
    }

    private static ModelRevision save(Path file, ModelRevision revision) throws Exception {
        Artifacts.save(file, revision.build(true).artifact());
        return ModelRevision.open(Artifacts.load(file));
    }

    private static ModelStructure projection(ModelStructure node) {
        if (node.layer().kind().equals("Projection")) return node;
        return node.children().stream().filter(child -> child.layer().kind().equals("Projection")).findFirst().orElseThrow();
    }

    private static void assertProjection(ModelRevision revision, List<UUID> expectedIds, String repeatName,
                                         int selected, ValueId firstInput) {
        var source = revision.authoredSource().orElseThrow();
        var projection = projection(source.structure());
        assertEquals(expectedIds, ids(projection));
        assertEquals(Integer.toString(selected), projection.attributes().get("outputIndex"));
        assertEquals(List.of(VECTOR), projection.layer().inputs());
        var repeat = projection.children().getFirst();
        assertEquals(repeatName, repeat.layer().name());
        assertRepeat(source, repeat, firstInput, formal(source, "side"));
        assertAlias(source, projection, result(repeat.children().get(selected)));
        assertEquals(List.of(result(projection)), source.computation().graph().forwardOutputs());
    }

    private static void assertRepeat(Model.Source source, ModelStructure repeat, ValueId first, ValueId second) {
        assertTrue(source.computation().schema().entries().isEmpty());
        assertEquals("Repeat", repeat.layer().kind());
        assertEquals("0", repeat.attributes().get("count"));
        assertEquals("shared", repeat.attributes().get("sharing"));
        assertTrue(repeat.stateUses().isEmpty());
        assertEquals(2, repeat.children().size());
        assertNotEquals(result(repeat.children().getFirst()), result(repeat.children().getLast()));
        for (int i = 0; i < 2; i++) {
            var port = repeat.children().get(i);
            assertEquals("RepeatPort", port.layer().kind());
            assertEquals(Integer.toString(i), port.attributes().get("outputIndex"));
            assertTrue(port.children().isEmpty());
            assertTrue(port.stateUses().isEmpty());
            assertAlias(source, port, i == 0 ? first : second);
        }
    }

    private static void assertAlias(Model.Source source, ModelStructure use, ValueId operand) {
        var node = new AuthoredPorts(source.graph()).producer(result(use));
        assertInstanceOf(GraphOperation.Alias.class, node.operation());
        assertEquals(List.of(operand), node.inputs());
    }

    private static ValueId formal(Model.Source source, String name) {
        return formal(source, source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow());
    }

    private static ValueId formal(Model.Source source, Model.DataInput input) {
        return source.graph().inputs().get(input.graphInputIndex());
    }

    private static ValueId result(ModelStructure use) { return use.anchor().orElseThrow().result(); }

    private static UUID id(ModelStructure use) { return use.useId().orElseThrow(); }

    private static List<UUID> ids(ModelStructure use) {
        return uses(use).map(AuthoredZeroRepeatExecutionTest::id).toList();
    }

    private static Stream<ModelStructure> uses(ModelStructure use) {
        return Stream.concat(Stream.of(use), use.children().stream().flatMap(AuthoredZeroRepeatExecutionTest::uses));
    }

    private static ModelStructure rename(ModelStructure use, UUID id) {
        var layer = use.layer();
        if (use.useId().filter(id::equals).isPresent()) {
            layer = new LayerInfo("renamed-repeat", layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
        }
        return new ModelStructure(layer, use.children().stream().map(child -> rename(child, id)).toList(),
                use.attributes(), use.useId(), use.stateUses(), use.anchor());
    }

    private static void assertPrediction(Execution execution, Path file, float[] expected) throws IOException {
        assertPrediction(execution.load(file), expected);
    }

    private static void assertPrediction(ArtifactBuilder model, float[] expected) {
        try (var session = model.compileInference()) {
            var outputs = session.run(INPUTS);
            assertEquals(1, outputs.size());
            assertArrayEquals(expected, outputs.getFirst().toFloatArray());
        }
    }
}
