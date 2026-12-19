package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.MapValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.*;

class OnnxExportProfileTest {
    private static final Onnx.ExportOptions ALLOW_DOMAIN = new Onnx.ExportOptions(true, false);
    private static final Onnx.ExportOptions INFERENCE_ONLY = new Onnx.ExportOptions(false, true);
    private static final Shape SCALAR = Shape.scalar();
    private static final ValueType.Associative MAP = new ValueType.Associative(ValueType.KeyType.INT64,
            new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR)));
    @TempDir Path directory;

    @Test void doesNotPublishAStandardScanWithSequenceEmissions() {
        var input = new StructuredGraph.Port("stream", new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.of(2))));
        var row = new StructuredGraph.Port("row", new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR)));
        var result = new StructuredGraph.Port("items", new ValueType.Sequence(row.type()));
        var body = new StructuredGraph.Block(List.of(row), List.of(), List.of(row));
        var scan = new StructuredGraph.Scan(Optional.empty(), false, List.of(input.name()), List.of(0), List.of(false),
                List.of(0), List.of(false), body, List.of(result));
        var root = new StructuredGraph.Block(List.of(input), List.of(scan), List.of(result));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var target = directory.resolve("sequence-scan.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(target, model));
        assertTrue(refusal.getMessage().contains("Scan output port items has no legal standard type"), refusal::getMessage);
        assertFalse(Files.exists(target));
    }

    @Test void doesNotPublishAStandardLoopWithSequenceEmissions() {
        var index = new ValueType.Tensor(OnnxTensor.INT64.descriptor(SCALAR));
        var input = new StructuredGraph.Port("limit", index);
        var iteration = new StructuredGraph.Port("iteration", index);
        var active = new StructuredGraph.Port("active", new ValueType.Tensor(OnnxTensor.BOOL.descriptor(SCALAR)));
        var result = new StructuredGraph.Port("items", new ValueType.Sequence(index));
        var body = new StructuredGraph.Block(List.of(iteration, active), List.of(), List.of(active, iteration));
        var loop = new StructuredGraph.Loop(Optional.of(input.name()), Optional.empty(), List.of(), body, List.of(result));
        var root = new StructuredGraph.Block(List.of(input), List.of(loop), List.of(result));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var target = directory.resolve("sequence-loop.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(target, model));
        assertTrue(refusal.getMessage().contains("Loop output port items has no legal standard type"), refusal::getMessage);
        assertFalse(Files.exists(target));
    }

    @Test void limitsLogicalOutputDeclarationsEvenWhenTheyShareOnePhysicalResult() throws IOException {
        var destination = directory.resolve("aliased-limit.onnx");
        var atLimit = aliasedOutputs(10_000);
        Onnx.write(destination, atLimit);
        assertEquals(atLimit.program().outputNames(), Onnx.read(destination).program().outputNames());
        var beyond = directory.resolve("too-many-aliased-outputs.onnx");
        var failure = assertThrows(IOException.class, () -> Onnx.write(beyond, aliasedOutputs(10_001)));
        assertTrue(failure.getMessage().contains("10,000-output limit"), failure::getMessage);
        assertFalse(Files.exists(beyond));
    }

    private static ModelArtifact aliasedOutputs(int count) {
        var input = Tensor.input(DataType.FLOAT32, SCALAR);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(Collections.nCopies(count, input)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var names = IntStream.range(0, count).mapToObj(i -> i == 0 ? "x" : "alias_" + i).toList();
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("x"), names),
                StateSnapshot.of(schema, Map.of()));
    }

    @Test void portableOptionalsRejectMapMembersAndUseTheSchemaThatAdmitsBfloat16() throws Exception {
        var destination = directory.resolve("optional.onnx");
        var failure = assertThrows(IOException.class,
                () -> Onnx.write(destination, nativeOptional(MAP), Onnx.WeightStorage.EMBEDDED, Onnx.ExportOptions.DEFAULT));
        assertTrue(failure.getMessage().contains("::Optional@1"), failure::getMessage);
        assertFalse(Files.exists(destination));
        Onnx.write(destination, nativeOptional(MAP), Onnx.WeightStorage.EMBEDDED, ALLOW_DOMAIN);
        assertExtension(proto(destination));
        assertEquals(new ValueType.OptionalValue(MAP),
                Onnx.read(destination).program().structuredInference().orElseThrow().root().outputs().getFirst().type());
        var type = new ValueType.Tensor(OnnxTensor.BFLOAT16.descriptor(SCALAR));
        Onnx.write(destination, nativeOptional(type));
        assertEquals(28, proto(destination).getOpsetImport(0).getVersion());
        assertEquals(new ValueType.OptionalValue(type),
                Onnx.read(destination).program().structuredInference().orElseThrow().root().outputs().getFirst().type());
    }

    @Test void collectionAliasesAndOperatorsMustBindTheActualLogicalTypes() throws Exception {
        var maps = new StructuredGraph.Port("maps", new ValueType.Sequence(MAP));
        var alias = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(maps.name()),
                List.of(new StructuredGraph.Port("aliased", maps.type())), 0, false);
        var count = StructuredOps.sequenceLength("count", maps);
        var target = directory.resolve("invalid-container.onnx");
        var mapModel = nativeStep(maps, alias);
        var identity = assertThrows(IOException.class, () -> Onnx.write(target, mapModel));
        assertTrue(identity.getMessage().contains("::ValueIdentity@1"), identity::getMessage);
        assertFalse(Files.exists(target));
        var length = assertThrows(IOException.class, () -> Onnx.write(target, nativeStep(maps, count)));
        assertTrue(length.getMessage().contains("::SequenceLength@1"), length::getMessage);
        assertFalse(Files.exists(target));
        Onnx.write(target, mapModel, Onnx.WeightStorage.AUTO, ALLOW_DOMAIN);
        assertExtension(proto(target));
        var mapCopy = Onnx.read(target);
        var selected = MapValue.of(MAP, Map.of(9L, HostValue.floats(SCALAR, -3)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(mapCopy).compileInference()) {
            var output = ((SequenceValue) session.runValues(List.of(SequenceValue.of(MAP, List.of(selected)))).getFirst()).elements();
            var entry = ((MapValue) output.getFirst()).entries().get(9L);
            assertArrayEquals(new float[]{-3}, ((HostValue) entry).toFloatArray());
        }

        var bf16 = new ValueType.Tensor(OnnxTensor.BFLOAT16.descriptor(SCALAR));
        var values = new StructuredGraph.Port("values", new ValueType.Sequence(bf16));
        var pass = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(values.name()),
                List.of(new StructuredGraph.Port("copy", values.type())), 0, false);
        var artifact = nativeStep(values, pass);
        var path = directory.resolve("valid-container.onnx");
        Onnx.write(path, artifact);
        var reimported = Onnx.read(path);
        byte[] bits = {1, 0};
        var sample = SequenceValue.of(bf16, List.of(HostValue.copyOf(bf16.descriptor(), bits)));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : List.of(artifact, reimported)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var output = (SequenceValue) session.runValues(List.of(sample)).getFirst();
                    assertEquals(bf16, output.type().element());
                    assertArrayEquals(bits, ((HostValue) output.elements().getFirst()).toByteArray());
                }
            }
    }

    @Test void explicitProfileKeepsMapSequenceEditsAndEmptyType() throws Exception {
        var member = new StructuredGraph.Port("map", MAP);
        var first = new StructuredGraph.Port("first", new ValueType.Tensor(OnnxTensor.INT64.descriptor(SCALAR)));
        var empty = StructuredOps.sequenceEmpty("empty", MAP);
        var single = StructuredOps.sequence("singleton", List.of(member));
        var inserted = StructuredOps.sequenceInsert("inserted", single.outputs().getFirst(), member, Optional.of(first));
        var erased = StructuredOps.sequenceErase("erased", inserted.outputs().getFirst(), Optional.empty());
        var count = StructuredOps.sequenceLength("count", erased.outputs().getFirst());
        var at = StructuredOps.sequenceAt("selected", erased.outputs().getFirst(), first);
        var result = List.of(empty.outputs().getFirst(), count.outputs().getFirst(), at.outputs().getFirst());
        var root = new StructuredGraph.Block(List.of(member, first), List.of(empty, single, inserted, erased, count, at), result);
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        var path = directory.resolve("sequence-of-maps.onnx");
        assertThrows(IOException.class, () -> Onnx.write(path, model));
        assertFalse(Files.exists(path));
        Onnx.write(path, model, Onnx.WeightStorage.EMBEDDED, ALLOW_DOMAIN);
        assertExtension(proto(path));
        var point = MapValue.of(MAP, Map.of(99L, HostValue.floats(SCALAR, 4)));
        var restored = Onnx.read(path);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                var outputs = session.runValues(List.of(point, HostValue.longs(SCALAR, 0)));
                var sequence = (SequenceValue) outputs.getFirst();
                assertEquals(new ValueType.Sequence(MAP), sequence.type());
                assertTrue(sequence.elements().isEmpty());
                assertArrayEquals(new long[]{1}, ((HostValue) outputs.get(1)).toLongArray());
                var map = (MapValue) outputs.getLast();
                assertEquals(Set.of(99L), map.entries().keySet());
                assertArrayEquals(new float[]{4}, ((HostValue) map.entries().get(99L)).toFloatArray());
            }
    }

    @Test void mainGraphRejectsUnrankedHostTensorPortsWithoutReplacingTheDestination() throws Exception {
        var unknown = new StructuredGraph.Port("unranked_text", new ValueType.Text(Shape.unranked()));
        var pass = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(unknown.name()),
                List.of(new StructuredGraph.Port("copied", unknown.type())), 0, false);
        var target = directory.resolve("unranked-text.onnx");
        var inputError = assertThrows(IOException.class, () -> Onnx.write(target, nativeStep(unknown, pass)));
        assertTrue(inputError.getMessage().contains("/input 'unranked_text' (STRING) requires a declared rank"),
                inputError::getMessage);
        assertFalse(Files.exists(target));

        var condition = new StructuredGraph.Port("flag", new ValueType.Tensor(OnnxTensor.BOOL.descriptor(SCALAR)));
        var scalar = new StructuredGraph.Port("scalar", new ValueType.Text(SCALAR));
        var vector = new StructuredGraph.Port("vector", new ValueType.Text(Shape.of(2)));
        var branch = StructuredOps.conditional(condition,
                new StructuredGraph.Block(List.of(), List.of(), List.of(scalar)),
                new StructuredGraph.Block(List.of(), List.of(), List.of(vector)), List.of("either"));
        var root = new StructuredGraph.Block(List.of(condition, scalar, vector), List.of(branch), branch.outputs());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
        Onnx.write(target, nativeOptional(new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR))));
        var original = Files.readAllBytes(target);
        var outputError = assertThrows(IOException.class, () -> Onnx.write(target, model, Onnx.WeightStorage.EXTERNAL, ALLOW_DOMAIN));
        assertTrue(outputError.getMessage().contains("/output 'either' (STRING) requires a declared rank"),
                outputError::getMessage);
        assertArrayEquals(original, Files.readAllBytes(target));
    }

    private static ModelArtifact nativeStep(StructuredGraph.Port input, StructuredGraph.Builtin step) {
        var root = new StructuredGraph.Block(List.of(input), List.of(step), step.outputs());
        var schema = new StateSchema(List.of());
        return new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
    }

    private static ModelArtifact nativeOptional(ValueType type) {
        var absent = StructuredOps.absent("result", type);
        var root = new StructuredGraph.Block(List.of(), List.of(absent), absent.outputs());
        var schema = new StateSchema(List.of());
        return new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of()));
    }

    @Test void legacyMapSelectionRequiresTheExplicitDomainEvenAfterProjection() throws Exception {
        var artifact = readSource(model(selection()));
        Path result = directory.resolve("selection.onnx");
        for (var storage : Onnx.WeightStorage.values()) {
            var failure = assertThrows(IOException.class, () -> Onnx.writeNew(result, artifact, storage));
            assertTrue(failure.getMessage().contains("inference/select/node[0]"), failure::getMessage);
            assertTrue(failure.getMessage().contains(OnnxMapAdjointOps.DOMAIN + "::SequenceAt@1 (input 0: seq(map))"),
                    failure::getMessage);
            assertThrows(IOException.class, () -> Onnx.write(result, artifact, storage, INFERENCE_ONLY));
            assertEquals(Set.of("source.onnx"), files());
        }
        assertEquals(List.of(), Onnx.writeNew(result, artifact, Onnx.WeightStorage.AUTO, ALLOW_DOMAIN).omittedPhases());
        var wire = proto(result);
        assertExtension(wire);
        assertEquals(OnnxMapAdjointOps.DOMAIN, wire.getGraph().getNode(0).getDomain());
        assertEquals("SequenceAt", wire.getGraph().getNode(0).getOpType());
        var first = MapValue.of(MAP, Map.of(3L, HostValue.floats(SCALAR, 2)));
        var last = MapValue.of(MAP, Map.of(-7L, HostValue.floats(SCALAR, 9)));
        var values = List.of(SequenceValue.of(MAP, List.of(first, last)), HostValue.longs(SCALAR, -1));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var variant : List.of(artifact, Onnx.read(result))) {
                try (var session = Execution.on(runtime).load(variant).compileInference()) {
                    var selected = (MapValue) session.runValues(values).getFirst();
                    assertEquals(Set.of(-7L), selected.entries().keySet());
                    assertArrayEquals(new float[]{9}, ((HostValue) selected.entries().get(-7L)).toFloatArray(), 0);
                }
            }
        }
    }

    @Test void nestedGraphUsesTheSameDomainProfileAsInferenceRoot() throws Exception {
        var row = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2));
        var thenBranch = GraphProto.newBuilder().setName("select_pair")
                .addNode(node("SequenceAt", "selected", "maps", "position"))
                .addNode(node("DictVectorizer", "vector", "selected").setDomain("ai.onnx.ml")
                        .addAttribute(AttributeProto.newBuilder().setName("int64_vocabulary").setType(AttributeType.INTS)
                                .addInts(3).addInts(-7)))
                .addOutput(valueInfo("vector", row));
        var elseBranch = GraphProto.newBuilder().setName("fallback")
                .addNode(node("Identity", "vector", "other")).addOutput(valueInfo("vector", row));
        var root = GraphProto.newBuilder().setName("conditional")
                .addInput(valueInfo("condition", OnnxTensor.BOOL.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("maps", new ValueType.Sequence(MAP)))
                .addInput(valueInfo("position", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(valueInfo("other", row))
                .addNode(node("If", "result", "condition")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(thenBranch))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(elseBranch)))
                .addOutput(valueInfo("result", row));
        var artifact = readSource(model(root).addOpsetImport(
                OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(1)));
        Path result = directory.resolve("conditional.onnx");
        var failure = assertThrows(IOException.class, () -> Onnx.write(result, artifact));
        assertTrue(failure.getMessage().contains("inference/conditional/node[0]/If/then_branch/node[0]"), failure::getMessage);
        assertFalse(Files.exists(result));
        assertEquals(List.of(), Onnx.write(result, artifact, Onnx.WeightStorage.EMBEDDED,
                new Onnx.ExportOptions(true, true)).omittedPhases());
        assertExtension(proto(result));
        assertEquals(artifact.program().portNames(), Onnx.read(result).program().portNames());
    }

    @Test void customTrainingOnlyCanBePreservedOrProjectedWithoutTouchingOldFilePairOnRefusal() throws Exception {
        var root = weightedRoot();
        var portable = readSource(model(root));
        Path destination = directory.resolve("existing.onnx");
        Onnx.write(destination, portable, Onnx.WeightStorage.EXTERNAL);
        var oldGraph = Files.readAllBytes(destination);
        var sidecarName = proto(destination).getGraph().getInitializer(0).getExternalDataList().stream()
                .filter(entry -> entry.getKey().equals("location")).findFirst().orElseThrow().getValue();
        var sidecar = directory.resolve(sidecarName);
        var oldWeights = Files.readAllBytes(sidecar);
        var training = readSource(model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(selection())));
        var originalFiles = files();

        var failure = assertThrows(IOException.class, () -> Onnx.write(destination, training, Onnx.WeightStorage.EXTERNAL));
        assertTrue(failure.getMessage().contains("TrainingInfo[0]/algorithm/select"), failure::getMessage);
        assertEquals(originalFiles, files());
        assertArrayEquals(oldGraph, Files.readAllBytes(destination));
        assertArrayEquals(oldWeights, Files.readAllBytes(sidecar));
        assertEquals(portable.program().portNames(), Onnx.read(destination).program().portNames());

        Path extended = directory.resolve("preserved.onnx");
        assertEquals(List.of(), Onnx.write(extended, training, Onnx.WeightStorage.AUTO, ALLOW_DOMAIN).omittedPhases());
        var wire = proto(extended);
        assertExtension(wire);
        assertTrue(wire.getTrainingInfo(0).getAlgorithm().getNodeList().stream()
                .anyMatch(operation -> operation.getOpType().equals("SequenceAt")
                        && operation.getDomain().equals(OnnxMapAdjointOps.DOMAIN)));
        assertEquals("select", Onnx.read(extended).program().statefulTraining().orElseThrow().algorithms().getFirst().name());

        Path projected = directory.resolve("projection.onnx");
        var result = Onnx.writeNew(projected, training, Onnx.WeightStorage.EXTERNAL, INFERENCE_ONLY);
        assertEquals(List.of("TrainingInfo 'select' update"), result.omittedPhases());
        assertEquals(0, proto(projected).getTrainingInfoCount());
        assertTrue(proto(projected).getOpsetImportList().stream().allMatch(opset -> opset.getDomain().isEmpty()));
        assertTrue(Onnx.read(projected).program().statefulTraining().isEmpty());
    }

    @Test void evaluationAloneRequiresProjectionAndIsReported() throws Exception {
        var portable = readSource(model(weightedRoot()));
        var metric = Tensor.input(DataType.FLOAT32, SCALAR);
        var evaluation = new EvaluationProgram(StateCapture.capture(CaptureRequest.forward(List.of(metric,
                Tensor.scalar(ScalarValue.int64(1)))).withInputs(List.of(metric)), new StateSchema(List.of()),
                Map.of(), Map.of()), List.of("total"));
        var source = portable.program();
        var artifact = new ModelArtifact(new ModelProgram(source.inference(), Optional.empty(), Map.of(), Optional.of(evaluation)),
                portable.state());
        var path = directory.resolve("evaluation.onnx");
        for (var options : List.of(Onnx.ExportOptions.DEFAULT, ALLOW_DOMAIN)) {
            var failure = assertThrows(IOException.class, () -> Onnx.write(path, artifact, Onnx.WeightStorage.EXTERNAL, options));
            assertTrue(failure.getMessage().contains("cannot preserve evaluation"), failure::getMessage);
            assertEquals(Set.of("source.onnx"), files());
        }
        var result = Onnx.write(path, artifact, Onnx.WeightStorage.AUTO, INFERENCE_ONLY);
        assertEquals(List.of("evaluation"), result.omittedPhases());
        assertTrue(artifact.program().evaluation().isPresent());
        assertTrue(Onnx.read(path).program().evaluation().isEmpty());
    }

    private static void assertExtension(ModelProto wire) {
        assertEquals(List.of((long) OnnxMapAdjointOps.VERSION), wire.getOpsetImportList().stream()
                .filter(opset -> opset.getDomain().equals(OnnxMapAdjointOps.DOMAIN)).map(OperatorSetIdProto::getVersion).toList());
    }

    private ModelArtifact readSource(ModelProto.Builder model) throws IOException {
        var path = directory.resolve("source.onnx");
        Files.write(path, model.build().toByteArray());
        return Onnx.read(path);
    }

    private Set<String> files() throws IOException {
        try (var stream = Files.list(directory)) {
            return stream.map(path -> path.getFileName().toString()).collect(Collectors.toSet());
        }
    }

    private static ModelProto proto(Path path) throws IOException {
        return ModelProto.parseFrom(Files.readAllBytes(path));
    }

    private static ModelProto.Builder model(GraphProto.Builder graph) {
        return ModelProto.newBuilder().setIrVersion(9).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19)).setGraph(graph);
    }

    private static GraphProto.Builder selection() {
        return GraphProto.newBuilder().setName("select").addInput(OnnxValueTypes.port("maps", new ValueType.Sequence(MAP)))
                .addInput(valueInfo("position", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SequenceAt", "selected", "maps", "position")).addOutput(OnnxValueTypes.port("selected", MAP));
    }

    private static GraphProto.Builder weightedRoot() {
        var number = OnnxTensor.FLOAT32.descriptor(SCALAR);
        return GraphProto.newBuilder().setName("weighted").addInput(valueInfo("x", number))
                .addInitializer(tensor("weight", OnnxTensor.FLOAT32, SCALAR).addFloatData(2))
                .addNode(node("Mul", "y", "x", "weight")).addOutput(valueInfo("y", number));
    }
}
