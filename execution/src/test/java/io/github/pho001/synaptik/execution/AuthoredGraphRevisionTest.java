package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredGraphRevisionTest {
    private static final Shape DATA = Shape.of(2, 8, 128);
    private static final Shape INDICES = Shape.of(3);
    private static final long[] IDS = {0, 1, 0};

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void changesGatherAxisAndDataThroughDiskAndReconnectsTheDetachedGelu(String backend, @TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, INDICES)).seed(42)
                .named("encoder").linear(64).named("activation").gelu()
                .named("selected/pick").gather("ids", 1).named("head").linear(10).build();
        var initial = model.initialState(Map.of("encoder/weight", diagonal(64, 128), "encoder/bias", new byte[64 * Float.BYTES],
                "head/weight", diagonal(10, 64), "head/bias", new byte[10 * Float.BYTES]));
        var trained = ModelPreparation.training(model, initial,
                new ModelPreparation.Objective(0, model.outputDescriptor(), (prediction, desired) -> {
                    var error = prediction.sub(desired);
                    return error.mul(error).mean();
                }, Map.of()), Optional.empty(), new Sgd(.05, .5, 0), false, Optional.empty());
        var original = temp.resolve("initial.synmodel");
        RunFiles.save(original, new RunCheckpoint(trained, RunOptions.epochs(1),
                new BatchSourceState("sample", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        var bytes = Files.readAllBytes(original);
        var before = open(original);
        var uses = source(before).structure();
        var gather = id(uses, "selected/pick");
        var encoder = id(uses, "encoder");
        var gelu = id(uses, "activation");
        assertEquals("1", use(before.definition(), gather).attributes().get("axis"));
        var originalIndices = input(before, "ids").result();
        assertEquals(List.of(anchor(before, gelu).result(), originalIndices), operands(before, gather));
        var invalid = assertThrows(IllegalArgumentException.class,
                () -> before.withOperand(gather, 1, anchor(before, encoder)));
        assertTrue(invalid.getMessage().contains("selected/pick.indices"), invalid::getMessage);
        assertTrue(assertThrows(IllegalArgumentException.class, () -> before.withGatherAxis(gather, 3))
                .getMessage().contains("selected/pick.axis"));

        var axisFile = temp.resolve("moved-axis.synmodel");
        var moved = saveAndOpen(axisFile, before.withGatherAxis(gather, 0));
        assertEquals("0", use(moved.definition(), gather).attributes().get("axis"));
        assertEquals(List.of(anchor(moved, gelu).result(), originalIndices), operands(moved, gather));
        assertEquals(Shape.of(3, 8, 64), use(moved.definition(), gather).layer().outputs().getFirst().shape());
        assertEquals(Shape.of(3, 8, 10), use(moved.definition(), id(uses, "head")).layer().outputs().getFirst().shape());
        var bypassFile = temp.resolve("bypass.synmodel");
        var bypass = saveAndOpen(bypassFile, moved.withOperand(gather, 0, anchor(moved, encoder)));
        assertEquals(List.of(anchor(bypass, encoder).result(), originalIndices), operands(bypass, gather));
        assertEquals(anchor(moved, gelu), anchor(bypass, gelu));
        assertFalse(source(bypass).graph().nodes().stream().anyMatch(node -> node.inputs().contains(anchor(bypass, gelu).result())));
        var restoredFile = temp.resolve("restored.synmodel");
        var restored = saveAndOpen(restoredFile, bypass.withOperand(gather, 0, anchor(bypass, gelu)).withGatherAxis(gather, -3));
        assertEquals("-3", use(restored.definition(), gather).attributes().get("axis"));
        assertEquals(List.of(anchor(restored, gelu).result(), originalIndices), operands(restored, gather));
        for (var file : List.of(axisFile, bypassFile, restoredFile)) {
            var artifact = Artifacts.load(file);
            assertTrue(artifact.runSection().isEmpty());
            assertTrue(artifact.program().training().isEmpty());
            assertEquals(initial.schema(), artifact.state().schema());
            for (var entry : initial.schema().entries())
                assertEquals(-1L, initial.data(entry.name()).mismatch(artifact.state().data(entry.name())), entry.name());
            assertEquals(model.source().orElseThrow().stateSlots(), artifact.program().source().orElseThrow().stateSlots());
        }
        assertArrayEquals(bytes, Files.readAllBytes(original));

        var data = new float[Math.toIntExact(DATA.elementCount())];
        for (int batch = 0; batch < 2; batch++)
            for (int time = 0; time < 8; time++)
                for (int feature = 0; feature < 128; feature++)
                    data[(batch * 8 + time) * 128 + feature] = -1 + batch + time / 8f + feature / 128f;
        var input = List.of(HostValue.floats(DATA, data), HostValue.longs(INDICES, IDS));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            prediction(execution, original, input, Shape.of(2, 3, 10), reference(data, false, true));
            prediction(execution, axisFile, input, Shape.of(3, 8, 10), reference(data, true, true));
            prediction(execution, bypassFile, input, Shape.of(3, 8, 10), reference(data, true, false));
            prediction(execution, restoredFile, input, Shape.of(3, 8, 10), reference(data, true, true));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensBothAliasOrdersAndPersistsEditsEvenWhenNumbersAreUnchanged(String backend, @TempDir Path temp) throws Exception {
        var vector = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var model = Model.builder().inputExact(vector).input("y", vector).fork("join")
                .branch("a", branch -> branch.identity()).branch("b", branch -> branch.identity()).concat(0).build();
        var file = temp.resolve("ab.synmodel");
        Artifacts.save(file, ModelPreparation.inference(model, model.initialState()));
        var ab = open(file);
        var root = ab.definition();
        var a = id(root, "join/a");
        var b = id(root, "join/b");
        var merge = id(root, "join/merge");
        var ax = anchor(ab, a);
        var bx = anchor(ab, b);
        var y = input(ab, "y");
        assertNotEquals(ax, bx);
        var flippedFile = temp.resolve("ba.synmodel");
        var ba = saveAndOpen(flippedFile, ab.withOperand(merge, 0, bx).withOperand(merge, 1, ax));
        var input = List.of(HostValue.floats(Shape.of(2), 2, 3), HostValue.floats(Shape.of(2), 7, 11));
        var output = Shape.of(4);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            assertEquals(List.of(ax.result(), bx.result()), operands(ab, merge));
            assertEquals(List.of(bx.result(), ax.result()), operands(ba, merge));
            prediction(execution, file, input, output, new float[]{2, 3, 2, 3});
            prediction(execution, flippedFile, input, output, new float[]{2, 3, 2, 3});

            var abY = temp.resolve("ab-y.synmodel");
            var changedAb = saveAndOpen(abY, ab.withDefinition(rename(ab.definition(), b, "join/other")).withOperand(b, 0, y));
            var baY = temp.resolve("ba-y.synmodel");
            var changedBa = saveAndOpen(baY, ba.withOperand(b, 0, y));
            assertEquals(List.of(ax.result(), bx.result()), operands(changedAb, merge));
            assertEquals(List.of(bx.result(), ax.result()), operands(changedBa, merge));
            assertEquals(List.of(y.result()), operands(changedAb, b));
            assertEquals(List.of(y.result()), operands(changedBa, b));
            assertEquals("join/other", use(changedAb.definition(), b).layer().name());
            prediction(execution, abY, input, output, new float[]{2, 3, 7, 11});
            prediction(execution, baY, input, output, new float[]{7, 11, 2, 3});

            var direct = temp.resolve("direct.synmodel");
            var ay = saveAndOpen(direct, ab.withOperand(merge, 1, y));
            assertEquals(List.of(ax.result(), y.result()), operands(ay, merge));
            prediction(execution, direct, input, output, new float[]{2, 3, 7, 11});

            var repeated = temp.resolve("aa.synmodel");
            var aa = saveAndOpen(repeated, ab.withOperand(merge, 1, ax));
            assertEquals(List.of(ax.result(), ax.result()), operands(aa, merge));
            assertEquals(bx, anchor(aa, b));
            assertEquals(operands(ab, b), operands(aa, b));
            prediction(execution, repeated, input, output, new float[]{2, 3, 2, 3});
            assertEquals(1, countConcat(Artifacts.load(repeated)));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void roundTripsDistinctForkResultsAndResidualOperands(String backend, @TempDir Path temp) throws Exception {
        var shape = Shape.of(1);
        var vector = new TensorDescriptor(DataType.FLOAT32, shape);
        var weight = HostValue.floats(Shape.of(1, 1), 2).toByteArray();
        var values = List.of(HostValue.floats(shape, 2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (boolean concatenate : new boolean[]{false, true}) {
                var fork = Model.builder().inputExact(vector).fork("join")
                        .branch("identity", branch -> branch.named("pass").identity())
                        .branch("scaled", branch -> branch.named("twice").linear(1, false));
                var model = (concatenate ? fork.concat(0) : fork.add()).build();
                var file = temp.resolve(concatenate ? "concat.synmodel" : "add.synmodel");
                Artifacts.save(file, ModelPreparation.inference(model,
                        model.initialState(Map.of("join/scaled/twice/weight", weight))));
                var revision = open(file);
                var identity = id(revision.definition(), "join/identity/pass");
                var scaled = id(revision.definition(), "join/scaled/twice");
                var merge = id(revision.definition(), "join/merge");
                var x = input(revision, "input").result();
                var pass = anchor(revision, identity);
                var twice = anchor(revision, scaled);
                assertEquals(List.of(x), operands(revision, identity));
                assertEquals(List.of(x), dataOperands(revision, scaled));
                assertNotEquals(pass.result(), twice.result());
                assertEquals(List.of(pass.result(), twice.result()), operands(revision, merge));

                var operation = assertInstanceOf(GraphOperation.Primitive.class, producer(revision, merge).operation());
                if (concatenate) {
                    assertEquals(0, assertInstanceOf(IndexOperation.Concat.class, operation.operation()).axis());
                    prediction(execution, file, values, Shape.of(2), new float[]{2, 4});

                    var swappedFile = temp.resolve("concat-swapped.synmodel");
                    var swapped = saveAndOpen(swappedFile, revision.withOperand(merge, 0, twice).withOperand(merge, 1, pass));
                    assertEquals(pass, anchor(swapped, identity));
                    assertEquals(twice, anchor(swapped, scaled));
                    assertEquals(anchor(revision, merge), anchor(swapped, merge));
                    assertEquals(List.of(twice.result(), pass.result()), operands(swapped, merge));
                    prediction(execution, swappedFile, values, Shape.of(2), new float[]{4, 2});
                } else {
                    assertInstanceOf(Operation.Add.class, operation.operation());
                    prediction(execution, file, values, shape, new float[]{6});
                }
            }

            var twice = Model.builder().inputExact(vector).named("twice").linear(1, false).build();
            var model = Model.builder().inputExact(vector).residual("skip", twice).build();
            var file = temp.resolve("residual.synmodel");
            Artifacts.save(file, ModelPreparation.inference(model, model.initialState(Map.of("skip/twice/weight", weight))));
            var revision = open(file);
            var wrapper = use(revision.definition(), id(revision.definition(), "skip"));
            assertTrue(wrapper.anchor().isEmpty());
            assertEquals("0", wrapper.attributes().get("skipInput"));
            var addition = wrapper.children().stream().filter(child -> child.layer().name().equals("skip/add"))
                    .findFirst().orElseThrow();
            assertEquals("ResidualAdd", addition.layer().kind());
            var scaled = id(revision.definition(), "skip/twice");
            var x = input(revision, "input").result();
            var result = anchor(revision, scaled).result();
            assertEquals(List.of(x), dataOperands(revision, scaled));
            assertNotEquals(x, result);
            assertEquals(List.of(x, result), operands(revision, addition.useId().orElseThrow()));
            prediction(execution, file, values, shape, new float[]{6});
        }
    }

    @Test void appendsVacatedAuthoredPortNamesAndPreservesAliasedPredictionLanes(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2);
        var descriptor = new TensorDescriptor(DataType.FLOAT32, shape);
        var original = ModelRevision.createNative(List.of(descriptor), List.of("feature"), PrecisionPolicy.FLOAT32)
                .build(true).artifact();
        var aliased = temp.resolve("aliased.synmodel");
        Artifacts.save(aliased, new ModelArtifact(
                original.program().withPortNames(List.of("samples"), List.of("scores")), original.state()));
        var opened = open(aliased);
        var feature = input(opened, "feature");
        assertThrows(IllegalArgumentException.class, () -> opened.withDataInput("samples", descriptor));
        assertThrows(IllegalArgumentException.class, () -> opened.withOutput("scores", feature));
        var outputOnly = opened.withOutput("output_0", feature);
        assertEquals(source(opened).inputs(), source(outputOnly).inputs());

        var extended = opened.withDataInput("feature", descriptor);
        assertEquals(source(opened).outputNames(), source(extended).outputNames());
        assertEquals(feature, input(extended, "samples"));
        assertThrows(IllegalArgumentException.class, () -> extended.withDataInput("feature", descriptor));
        var inputs = extended.withDataInput("extra", descriptor);
        var output = inputs.withOutput("output_0", input(inputs, "feature"));
        assertThrows(IllegalArgumentException.class, () -> output.withOutput("output_0", feature));

        var edited = temp.resolve("extended.synmodel");
        var reopened = saveAndOpen(edited, output.withOutput("extra_scores", input(output, "extra")));
        var restored = Artifacts.load(edited);
        assertEquals(List.of("samples", "feature", "extra"), restored.program().inputNames());
        assertEquals(List.of("scores", "output_0", "extra_scores"), restored.program().outputNames());
        assertEquals(restored.program().inputNames(), source(reopened).inputs().stream().map(Model.DataInput::name).toList());
        assertEquals(restored.program().outputNames(), source(reopened).outputNames());
        assertEquals(source(opened).computation().graph().forwardOutputs().getFirst(),
                source(reopened).computation().graph().forwardOutputs().getFirst());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(restored).compileInference()) {
            var values = session.run(List.of(HostValue.floats(shape, 1, 2), HostValue.floats(shape, 3, 5),
                    HostValue.floats(shape, 7, 11)));
            assertArrayEquals(new float[]{1, 2}, values.get(0).toFloatArray());
            assertArrayEquals(new float[]{3, 5}, values.get(1).toFloatArray());
            assertArrayEquals(new float[]{7, 11}, values.get(2).toFloatArray());
        }
    }

    @Test void keepsTheDefaultedBufferAvailableByNameAfterAnUnrelatedAxisEdit(@TempDir Path temp) throws Exception {
        var dataType = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var offset = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("bias", StateRole.BUFFER, offset.descriptor())));
        var adjust = Model.define(PrecisionPolicy.FLOAT32, List.of(dataType), schema, Map.of("bias", offset),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(state.get("bias"))));
        var model = Model.builder().input(dataType).then("adjust", adjust)
                .named("select").gather("ids", 1).input("ids", new TensorDescriptor(DataType.INT64, Shape.of(2))).build();
        var bias = HostValue.floats(Shape.scalar(), 10);
        var artifact = ModelPreparation.inference(model, model.initialState(Map.of("adjust/bias", bias.toByteArray())));
        var defaults = List.of(new ModelProgram.InputDefault(1, "offset", "adjust/bias"));
        var original = temp.resolve("default.synmodel");
        var named = artifact.program().withPortNames(List.of("features", "ids"), artifact.program().outputNames());
        Artifacts.save(original, new ModelArtifact(named.withInputDefaults(defaults), artifact.state()));
        var opened = open(original);
        assertThrows(IllegalArgumentException.class, () -> opened.withDataInput("offset", dataType));
        var expanded = opened.withDataInput("auxiliary", dataType);
        var expandedSource = source(expanded);
        var primary = source(opened).inputs().getFirst();
        assertEquals(List.of(
                new Model.DataInput("features", primary.graphInputIndex(), Model.InputPolicy.MODEL_PRECISION),
                source(opened).inputs().getLast(),
                new Model.DataInput("auxiliary", source(opened).graph().inputs().size(), Model.InputPolicy.EXACT)),
                expandedSource.inputs());
        assertEquals(defaults, expanded.build(true).artifact().program().inputDefaults());
        var edited = temp.resolve("default-after-axis.synmodel");
        saveAndOpen(edited, opened.withGatherAxis(id(opened.definition(), "select"), 0));
        var restored = Artifacts.load(edited);
        assertEquals(defaults, restored.program().inputDefaults());
        assertEquals(List.of("features", "ids"), restored.program().inputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(restored).compileInference()) {
            var values = List.of(HostValue.floats(dataType.shape(), 1, 2, 3, 4, 5, 6), HostValue.longs(Shape.of(2), 1, 0));
            assertArrayEquals(new float[]{14, 15, 16, 11, 12, 13}, session.run(values).getFirst().toFloatArray());
            assertArrayEquals(new float[]{104, 105, 106, 101, 102, 103},
                    session.run(values, Map.of("offset", HostValue.floats(Shape.scalar(), 100))).getFirst().toFloatArray());
        }
    }

    private static ModelRevision open(Path file) throws Exception { return ModelRevision.open(Artifacts.load(file)); }

    private static ModelRevision saveAndOpen(Path file, ModelRevision revision) throws Exception {
        Artifacts.save(file, revision.build(true).artifact());
        return open(file);
    }

    private static Model.Source source(ModelRevision revision) { return revision.authoredSource().orElseThrow(); }

    private static Anchor input(ModelRevision revision, String name) {
        var source = source(revision);
        int index = source.inputs().stream().filter(port -> port.name().equals(name)).findFirst().orElseThrow().graphInputIndex();
        return new Anchor(List.of(), source.graph().inputs().get(index));
    }

    private static Anchor anchor(ModelRevision revision, UUID id) {
        return use(source(revision).structure(), id).anchor().orElseThrow();
    }

    private static GraphNode producer(ModelRevision revision, UUID id) {
        return new AuthoredPorts(source(revision).graph()).producer(anchor(revision, id).result());
    }

    private static List<ValueId> operands(ModelRevision revision, UUID id) {
        return producer(revision, id).inputs();
    }

    private static List<ValueId> dataOperands(ModelRevision revision, UUID id) {
        var source = source(revision);
        return new AuthoredPorts(source.graph()).inputs(use(source.structure(), id));
    }

    private static UUID id(ModelStructure root, String name) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.layer().name().equals(name)) return use.useId().orElseThrow();
            pending.addAll(use.children());
        }
        throw new AssertionError("Missing use: " + name);
    }

    private static ModelStructure use(ModelStructure root, UUID id) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.useId().filter(id::equals).isPresent()) return use;
            pending.addAll(use.children());
        }
        throw new AssertionError("Lost use: " + id);
    }

    private static ModelStructure rename(ModelStructure root, UUID id, String label) {
        var old = root.layer();
        var layer = root.useId().filter(id::equals).isPresent()
                ? new LayerInfo(label, old.kind(), old.inputs(), old.outputs(), old.stateNames()) : old;
        return new ModelStructure(layer, root.children().stream().map(child -> rename(child, id, label)).toList(),
                root.attributes(), root.useId(), root.stateUses(), root.anchor());
    }

    private static void prediction(Execution execution, Path file, List<HostValue> input, Shape output, float[] expected) throws Exception {
        try (var session = execution.load(file).compileInference()) {
            var result = session.run(input).getFirst();
            assertEquals(output, result.descriptor().shape(), file.toString());
            assertArrayEquals(expected, result.toFloatArray(), 3e-6f, file.toString());
        }
    }

    private static long countConcat(ModelArtifact artifact) {
        return artifact.program().inference().graph().graph().nodes().stream()
                .filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                        && primitive.operation() instanceof IndexOperation.Concat).count();
    }

    private static byte[] diagonal(int rows, int columns) {
        var matrix = new float[rows * columns];
        for (int row = 0; row < rows; row++) matrix[row * (columns + 1)] = 1;
        return HostValue.floats(Shape.of(rows, columns), matrix).toByteArray();
    }

    private static float[] reference(float[] data, boolean batchAxis, boolean activation) {
        var result = new float[(batchAxis ? 3 * 8 : 2 * 3) * 10];
        int next = 0;
        for (int i = 0; i < (batchAxis ? 3 : 2); i++)
            for (int j = 0; j < (batchAxis ? 8 : 3); j++)
                for (int feature = 0; feature < 10; feature++) {
                    int batch = batchAxis ? (int) IDS[i] : i;
                    int time = batchAxis ? j : (int) IDS[j];
                    float value = data[(batch * 8 + time) * 128 + feature];
                    result[next++] = activation ? gelu(value) : value;
                }
        return result;
    }

    private static float gelu(double input) {
        double z = input / Math.sqrt(2);
        double term = z, sum = z;
        for (int n = 1; n <= 14; n++) {
            term *= -z * z / n;
            sum += term / (2 * n + 1);
        }
        return (float) (.5 * input * (1 + 2 * sum / Math.sqrt(Math.PI)));
    }
}
