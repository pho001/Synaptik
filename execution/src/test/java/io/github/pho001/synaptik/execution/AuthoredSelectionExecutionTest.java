package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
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
import static org.junit.jupiter.api.Assertions.assertThrows;

class AuthoredSelectionExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void standaloneTopKAndBothProjectionsKeepTheirOrderedResultsAfterReopening(String backend, @TempDir Path temp)
            throws IOException {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2));
        var topK = Selection.topK("rank", data, 2, -2, PrecisionPolicy.FLOAT32);
        var valuesProjection = Model.builder().inputExact(data).then("values", topK, 0).build();
        var indicesProjection = Model.builder().inputExact(data).then("indices", topK, 1).build();
        var tuple = saveAndReopen(temp.resolve("rank.synmodel"), topK);
        var values = saveAndReopen(temp.resolve("values.synmodel"), valuesProjection);
        var indices = saveAndReopen(temp.resolve("indices.synmodel"), indicesProjection);
        var input = List.of(HostValue.floats(data.shape(), 2, 40, 9, 10, 5, 30));
        var revision = ModelRevision.open(tuple);
        var definition = revision.definition();
        var editedFile = temp.resolve("rank-edited.synmodel");
        Artifacts.save(editedFile, revision.withTopK(definition.useId().orElseThrow(), 1, -1).build(true).artifact());
        var edited = reopen(editedFile);
        var after = ModelRevision.open(edited).definition();
        assertEquals(definition.children().stream().map(ModelStructure::useId).toList(),
                after.children().stream().map(ModelStructure::useId).toList());
        assertEquals(List.of("values", "indices"), ModelRevision.open(edited).authoredSource().orElseThrow().outputNames());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var outputs = predict(execution, tuple, input);
            assertEquals(2, outputs.size());
            assertTopKValues(outputs.get(0));
            assertTopKIndices(outputs.get(1));
            assertTopKValues(predictSingle(execution, values, input));
            assertTopKIndices(predictSingle(execution, indices, input));
            var moved = predict(execution, edited, input);
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 1)), moved.getFirst().descriptor());
            assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(3, 1)), moved.getLast().descriptor());
            assertArrayEquals(new float[]{40, 10, 30}, moved.getFirst().toFloatArray());
            assertArrayEquals(new long[]{1, 1, 1}, moved.getLast().toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reconnectingGatherIndicesUsesTheOtherExactInputAfterReopening(String backend, @TempDir Path temp)
            throws IOException {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().inputExact(data).input("original", indices).input("replacement", indices)
                .named("pick").gather("original", 1).build();
        var initial = saveAndReopen(temp.resolve("gather.synmodel"), model);
        var before = ModelRevision.open(initial);
        var source = before.authoredSource().orElseThrow();
        var pick = gather(source);
        var oldInput = inputAnchor(source, "original");
        var newInput = inputAnchor(source, "replacement");
        assertNotEquals(oldInput, newInput);
        assertEquals("indices", AuthoredPorts.inputRole(pick, 1));
        assertEquals(List.of(data, indices), pick.layer().inputs());
        assertEquals(List.of(inputAnchor(source, "input").result(), oldInput.result()),
                new AuthoredPorts(source.graph()).inputs(pick));

        var editedFile = temp.resolve("reconnected.synmodel");
        var edited = before.withOperand(pick.useId().orElseThrow(), 1, newInput);
        Artifacts.save(editedFile, edited.build(true).artifact());
        var reconnected = reopen(editedFile);
        var restored = ModelRevision.open(reconnected).authoredSource().orElseThrow();
        var restoredPick = gather(restored);
        assertEquals(pick.useId(), restoredPick.useId());
        assertEquals(Map.of("axis", "1"), restoredPick.attributes());
        assertEquals(List.of(data, indices), restoredPick.layer().inputs());
        assertEquals(List.of(inputAnchor(restored, "input").result(), inputAnchor(restored, "replacement").result()),
                new AuthoredPorts(restored.graph()).inputs(restoredPick));

        var inputs = List.of(HostValue.floats(data.shape(), 10, 20, 30, 40, 50, 60, 70, 80),
                HostValue.longs(indices.shape(), 1, 3), HostValue.longs(indices.shape(), 2, 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var original = predictSingle(execution, initial, inputs);
            var revised = predictSingle(execution, reconnected, inputs);
            var output = data.withShape(Shape.of(2, 2));
            assertEquals(output, original.descriptor());
            assertEquals(output, revised.descriptor());
            assertArrayEquals(new float[]{20, 40, 60, 80}, original.toFloatArray());
            assertArrayEquals(new float[]{30, 10, 70, 50}, revised.toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void scalarInt64OneHotReopensAsABoolVector(String backend, @TempDir Path temp) throws IOException {
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var model = Model.builder().inputExact(scalar).named("classMask").oneHot(3).build();
        var artifact = saveAndReopen(temp.resolve("one-hot.synmodel"), model);
        var revision = ModelRevision.open(artifact);
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        var changed = temp.resolve("one-hot-edited.synmodel");
        Artifacts.save(changed, revision.withOneHotDepth(id, 4).build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var input = List.of(HostValue.longs(scalar.shape(), 1));
            var result = predictSingle(execution, artifact, input);
            assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(3)), result.descriptor());
            assertArrayEquals(new byte[]{0, 1, 0}, result.toByteArray());
            var reopened = predictSingle(execution, reopen(changed), input);
            assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(4)), reopened.descriptor());
            assertArrayEquals(new byte[]{0, 1, 0, 0}, reopened.toByteArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsGatherElementsConnectionAndGatherNdBatchGeometry(String backend, @TempDir Path temp) throws IOException {
        var data = HostValue.floats(Shape.of(2, 3), 10, 20, 30, 40, 50, 60);
        var original = HostValue.longs(Shape.of(2, 2), 0, 0, 1, 1);
        var replacement = HostValue.longs(Shape.of(2, 2), 2, 1, 0, 2);
        var elements = Model.builder().inputExact(data.descriptor())
                .input("old", original.descriptor()).input("new", replacement.descriptor())
                .named("pick").gatherElements("old", -1).build();
        var before = saveAndReopen(temp.resolve("elements.synmodel"), elements);
        var revision = ModelRevision.open(before);
        var source = revision.authoredSource().orElseThrow();
        var editedFile = temp.resolve("elements-edited.synmodel");
        Artifacts.save(editedFile, revision.withOperand(gather(source).useId().orElseThrow(), 1, inputAnchor(source, "new"))
                .build(true).artifact());

        var ndIndices = HostValue.longs(Shape.of(2, 1), 0, 1);
        var nd = Model.builder().inputExact(data.descriptor()).input("indices", ndIndices.descriptor())
                .named("pick").gatherNd("indices", 1).build();
        var embedded = Model.builder().inputExact(data.descriptor()).input("coordinates", ndIndices.descriptor())
                .then("lookup", nd, 0, "coordinates").build();
        var ndOriginal = saveAndReopen(temp.resolve("nd.synmodel"), embedded);
        var nRev = ModelRevision.open(ndOriginal);
        var nId = use(nRev.definition(), "gatherNd", "/pick").useId().orElseThrow();
        var ndFile = temp.resolve("nd-unbatched.synmodel");
        Artifacts.save(ndFile, nRev.withGatherBatchDimensions(nId, 0).build(true).artifact());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var in = List.of(data, original, replacement);
            assertArrayEquals(new float[]{10, 10, 50, 50}, predictSingle(execution, before, in).toFloatArray());
            assertArrayEquals(new float[]{30, 20, 40, 60}, predictSingle(execution, reopen(editedFile), in).toFloatArray());
            var ndInputs = List.of(data, ndIndices);
            assertArrayEquals(new float[]{10, 50}, predictSingle(execution, ndOriginal, ndInputs).toFloatArray());
            var unbatched = predictSingle(execution, reopen(ndFile), ndInputs);
            assertEquals(data.descriptor(), unbatched.descriptor());
            assertArrayEquals(data.toFloatArray(), unbatched.toFloatArray());
        }
    }

    @Test
    void editsASignedCoordinateAndExtremumAxisAfterOpening(@TempDir Path temp) throws IOException {
        var data = HostValue.floats(Shape.of(2, 3), 1, 8, 3, 5, 6, 9);
        var selection = Model.builder().inputExact(data.descriptor()).named("slice").select(-1, 0).build();
        var extremum = Model.builder().inputExact(data.descriptor()).named("largest").argMax(-1, false).build();
        var first = ModelRevision.open(saveAndReopen(temp.resolve("coordinate.synmodel"), selection));
        var last = ModelRevision.open(saveAndReopen(temp.resolve("extremum.synmodel"), extremum));
        var selectionId = first.definition().children().getFirst().useId().orElseThrow();
        var extremumId = last.definition().children().getFirst().useId().orElseThrow();
        var selectedFile = temp.resolve("coordinate-edited.synmodel");
        var maximumFile = temp.resolve("extremum-edited.synmodel");
        Artifacts.save(selectedFile, first.withIndexSelection(selectionId, 0, -1).build(true).artifact());
        Artifacts.save(maximumFile, last.withExtremumAxis(extremumId, 0, true).build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var selected = predictSingle(execution, reopen(selectedFile), List.of(data));
            var maxima = predictSingle(execution, reopen(maximumFile), List.of(data));
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3)), selected.descriptor());
            assertArrayEquals(new float[]{5, 6, 9}, selected.toFloatArray());
            assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(1, 3)), maxima.descriptor());
            assertArrayEquals(new long[]{1, 0, 1}, maxima.toLongArray());
        }
    }

    @Test
    void editingLaterTopKDoesNotRetypeAnotherTupleOfTheSameShape(@TempDir Path temp) throws IOException {
        var data = HostValue.floats(Shape.of(2, 4), 5, 1, 6, 2, 8, 3, 10, 4);
        var topK = Selection.topK("rank", data.descriptor(), 4, -1, PrecisionPolicy.FLOAT32);
        var model = Model.builder().inputExact(data.descriptor()).then("early", topK, 0).then("late", topK, 0).build();
        var revision = ModelRevision.open(saveAndReopen(temp.resolve("twice.synmodel"), model));
        var early = use(revision.definition(), "topK", "early/rank");
        var late = use(revision.definition(), "topK", "late/rank");
        var saved = temp.resolve("later-edited.synmodel");
        Artifacts.save(saved, revision.withTopK(late.useId().orElseThrow(), 2, -1).build(true).artifact());
        var reopened = reopen(saved);
        assertEquals(early, use(ModelRevision.open(reopened).definition(), "topK", "early/rank"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var values = predictSingle(Execution.on(runtime), reopened, List.of(data));
            assertEquals(Shape.of(2, 2), values.descriptor().shape());
            assertArrayEquals(new float[]{6, 5, 10, 8}, values.toFloatArray());
        }
    }

    @Test
    void linearWidthRetypesBothPortsOfAnEmbeddedTopK(@TempDir Path temp) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var topK = Selection.topK("rank", input.withShape(Shape.of(2, 3)), 1, -1, PrecisionPolicy.FLOAT32);
        var model = Model.builder().inputExact(input).named("projection").linear(3).then("select", topK, 0).build();
        var saved = saveAndReopen(temp.resolve("after-linear.synmodel"), model);
        var revision = ModelRevision.open(saved);
        var linear = use(revision.definition(), "Linear", "projection");
        var tuple = use(revision.definition(), "topK", "select/rank");
        var out = temp.resolve("retargeted-linear.synmodel");
        Artifacts.save(out, revision.withLinearWidth(linear.useId().orElseThrow(), 5).build(true).artifact());
        var changed = ModelRevision.open(reopen(out)).definition();
        var revisedTuple = use(changed, "topK", "select/rank");
        assertEquals(tuple.useId(), revisedTuple.useId());
        assertEquals(List.of(input.withShape(Shape.of(2, 5))), revisedTuple.layer().inputs());
        assertEquals(tuple.layer().outputs(), revisedTuple.layer().outputs());
    }

    @Test
    void changingTopKInScanKeepsBothEmissionPortsAndTheirHistory(@TempDir Path temp) throws IOException {
        var sequence = HostValue.floats(Shape.of(2, 3), 4, 1, 5, 8, 10, 3);
        var step = Selection.topK("rank", sequence.descriptor().withShape(Shape.of(3)), 2, -1, PrecisionPolicy.FLOAT32);
        var scan = ControlFlow.scan("frames", step, 0, List.of(sequence.descriptor()), 0, false);
        var revision = ModelRevision.open(saveAndReopen(temp.resolve("scan.synmodel"), scan));
        var topK = use(revision.definition(), "topK", "/rank");
        var path = temp.resolve("scan-edited.synmodel");
        Artifacts.save(path, revision.withTopK(topK.useId().orElseThrow(), 1, 0).build(true).artifact());
        var reopened = reopen(path);
        assertEquals(topK.children().stream().map(ModelStructure::useId).toList(),
                use(ModelRevision.open(reopened).definition(), "topK", "/rank").children().stream().map(ModelStructure::useId).toList());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var outputs = predict(Execution.on(runtime), reopened, List.of(sequence));
            assertEquals(Shape.of(2, 1), outputs.getFirst().descriptor().shape());
            assertArrayEquals(new float[]{5, 10}, outputs.getFirst().toFloatArray());
            assertArrayEquals(new long[]{2, 1}, outputs.getLast().toLongArray());
        }
    }

    @Test
    void retypingACastBeforeDirectTopKPreservesTheNewDtypeAndFractionalValues(@TempDir Path temp) throws IOException {
        var data = HostValue.floats(Shape.of(2, 3), 1.5f, 4.5f, 3.5f, 7.5f, 6.5f, 0.5f);
        var model = Model.builder().inputExact(data.descriptor())
                .named("convert").cast(DataType.INT32).named("take").topKValues(1, -1).build();
        var revision = ModelRevision.open(saveAndReopen(temp.resolve("cast-before.synmodel"), model));
        var convert = use(revision.definition(), "cast", "convert");
        var revised = temp.resolve("double-top-k.synmodel");
        Artifacts.save(revised, revision.withCastType(convert.useId().orElseThrow(), DataType.FLOAT64).build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var values = predictSingle(Execution.on(runtime), reopen(revised), List.of(data));
            assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 1)), values.descriptor());
            assertArrayEquals(new double[]{4.5, 7.5}, values.toDoubleArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void retypesTheEmbeddedTupleAfterChangingItsSource(boolean remove, @TempDir Path temp) throws IOException {
        var narrow = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var wide = HostValue.floats(Shape.of(2, 5), 1, 2, 3, 4, 100, 4, 5, 6, 8, 99);
        var topK = Selection.topK("rank", narrow.descriptor(), 1, -1, PrecisionPolicy.FLOAT32);
        var builder = Model.builder().inputExact(narrow.descriptor()).input("wide", wide.descriptor()).named("entry").identity();
        var model = (remove ? builder.then("pick", topK, 0) : builder.then("block",
                Model.builder().inputExact(narrow.descriptor()).then("pick", topK, 0).build())).build();
        var revision = ModelRevision.open(saveAndReopen(temp.resolve("tuple-after-entry.synmodel"), model));
        var entry = use(revision.definition(), "identity", "entry").useId().orElseThrow();
        var tuple = use(revision.definition(), "topK", "/rank");
        var replacement = inputAnchor(revision.authoredSource().orElseThrow(), "wide");
        var next = remove ? revision.withoutUse(entry, replacement) : revision.withOperand(entry, 0, replacement);
        var revised = temp.resolve("tuple-with-wider-source.synmodel");
        Artifacts.save(revised, next.build(true).artifact());
        var reopened = reopen(revised);
        var revisedTuple = use(ModelRevision.open(reopened).definition(), "topK", "/rank");
        assertEquals(tuple.useId(), revisedTuple.useId());
        assertEquals(List.of(wide.descriptor()), revisedTuple.layer().inputs());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var output = predictSingle(Execution.on(runtime), reopened, List.of(narrow, wide));
            assertArrayEquals(new float[]{100, 99}, output.toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void composedTopKReopensWithTwoAddressesAndTheSameLogicalInlet(boolean encoded, @TempDir Path temp) throws IOException {
        var shape = Shape.of(2, 4);
        var input = encoded ? new TensorDescriptor(EncodedDataType.UINT64, shape)
                : new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var model = Selection.topK("rank", input, 2, -1, PrecisionPolicy.FLOAT32);
        var before = model.source().orElseThrow();
        var saved = saveAndReopen(temp.resolve("composed-top-k.synmodel"), model);
        var revision = ModelRevision.open(saved);
        var after = revision.authoredSource().orElseThrow();
        var ports = new AuthoredPorts(after.graph());
        var outputs = after.structure().children();
        assertEquals(List.of("values", "indices"), after.outputNames());
        assertEquals(before.structure().children().stream().map(ModelStructure::useId).toList(),
                outputs.stream().map(ModelStructure::useId).toList());
        assertEquals(after.computation().graph().forwardOutputs(),
                outputs.stream().map(port -> port.anchor().orElseThrow().result()).toList());
        for (var output : outputs) assertEquals(List.of(inputAnchor(after, "input").result()), ports.inputs(output));
        assertEquals(input.encodedDataType(), outputs.getFirst().layer().outputs().getFirst().encodedDataType());
        assertEquals(DataType.INT64, outputs.getLast().layer().outputs().getFirst().dataType());

        if (encoded) {
            var encodedIndices = Model.builder().inputExact(input).named("take").topKIndices(2, -1).build();
            var unavailable = ModelRevision.open(saveAndReopen(temp.resolve("encoded-indices.synmodel"), encodedIndices));
            var encodedId = use(unavailable.definition(), "topKIndices", "take").useId().orElseThrow();
            assertThrows(IllegalArgumentException.class, () -> unavailable.withTopK(encodedId, 1, -1));
        }
    }

    @Test
    void editsOnlyTheNativeIndicesProjectionWithoutLosingItsRole(@TempDir Path temp) throws IOException {
        var data = HostValue.longs(Shape.of(2, 3), 9, 2, 5, 6, 8, 4);
        var model = Model.builder().inputExact(data.descriptor()).named("take").topKIndices(2, -1).build();
        var revision = ModelRevision.open(saveAndReopen(temp.resolve("direct-indices.synmodel"), model));
        var selection = use(revision.definition(), "topKIndices", "take");
        var edited = temp.resolve("direct-indices-edited.synmodel");
        Artifacts.save(edited, revision.withTopK(selection.useId().orElseThrow(), 1, -1).build(true).artifact());
        var reopened = reopen(edited);
        var restored = use(ModelRevision.open(reopened).definition(), "topKIndices", "take");
        assertEquals(selection.useId(), restored.useId());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var indices = predictSingle(Execution.on(runtime), reopened, List.of(data));
            assertEquals(Shape.of(2, 1), indices.descriptor().shape());
            assertArrayEquals(new long[]{0, 1}, indices.toLongArray());
        }
    }

    private static ModelStructure use(ModelStructure root, String kind, String suffix) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.layer().kind().equals(kind) && use.layer().name().endsWith(suffix)) return use;
            pending.addAll(use.children());
        }
        throw new AssertionError("Missing " + kind + " " + suffix);
    }

    private static void assertTopKValues(HostValue values) {
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2)), values.descriptor());
        assertArrayEquals(new float[]{9, 40, 5, 30}, values.toFloatArray());
    }

    private static void assertTopKIndices(HostValue indices) {
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 2)), indices.descriptor());
        assertArrayEquals(new long[]{1, 0, 2, 2}, indices.toLongArray());
    }

    private static ModelStructure gather(Model.Source source) {
        return source.structure().children().stream().filter(use -> use.layer().name().equals("pick"))
                .findFirst().orElseThrow();
    }

    private static Anchor inputAnchor(Model.Source source, String name) {
        var port = source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow();
        assertEquals(Model.InputPolicy.EXACT, port.policy());
        return new Anchor(List.of(), source.graph().inputs().get(port.graphInputIndex()));
    }

    private static ModelArtifact saveAndReopen(Path path, Model model) throws IOException {
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        return reopen(path);
    }

    private static ModelArtifact reopen(Path path) throws IOException {
        try (var header = new DataInputStream(Files.newInputStream(path))) {
            header.readLong();
            assertEquals(23, header.readInt());
        }
        return Artifacts.load(path);
    }

    private static HostValue predictSingle(Execution execution, ModelArtifact artifact, List<HostValue> input) {
        var outputs = predict(execution, artifact, input);
        assertEquals(1, outputs.size());
        return outputs.getFirst();
    }

    private static List<HostValue> predict(Execution execution, ModelArtifact artifact, List<HostValue> input) {
        try (var session = execution.load(artifact).compileInference()) {
            return session.run(input);
        }
    }
}
