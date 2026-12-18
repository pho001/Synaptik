package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxDocumentTest {
    @TempDir Path directory;

    @Test void savesValidatedEditsWithoutChangingSharedOperandsOrTheSource() throws Exception {
        var graph = GraphProto.newBuilder().setName("shared_offset").addInput(vector("input")).addOutput(vector("result"))
                .addInitializer(TensorProto.newBuilder().setName("offset").setDataType(OnnxTensor.FLOAT32.number).addFloatData(1))
                .addNode(NodeProto.newBuilder().setName("a").setOpType("Add").addInput("input").addInput("offset").addOutput("middle"))
                .addNode(NodeProto.newBuilder().setName("b").setOpType("Add").addInput("middle").addInput("offset").addOutput("result"));
        var source = directory.resolve("source.onnx");
        var data = ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray();
        Files.write(source, data);

        var opened = OnnxDocument.open(source, false);
        assertEquals(2, opened.diagram(false).children().size());
        assertEquals("out:0:a", opened.diagram(false).children().getLast().attributes().get("input/0"));
        assertThrows(IOException.class, () -> opened.insertUnaryBefore(0, "Loop"));
        var inserted = opened.insertUnaryBefore(0, "Identity").insertUnaryBefore(1, "Identity");
        var children = inserted.diagram(false).children();
        assertEquals(4, children.size());
        assertEquals("in:0", children.getFirst().attributes().get("input/0"));
        assertEquals("out:0:inserted_Identity_2", children.get(2).attributes().get("input/0"));
        assertEquals("out:0:a", children.getLast().attributes().get("input/0"));
        assertThrows(IOException.class, () -> opened.edit(0, Map.of("input/1", "2, 3")));
        var edited = opened.edit(0, Map.of("input/1", "2.5")).edit(0, Map.of("input/1", "3.5"));
        assertEquals("3.5", edited.parameters(0).getFirst().value());
        assertEquals("1.0", edited.parameters(1).getFirst().value());
        var target = directory.resolve("edited.onnx");
        edited.save(target);
        var reopened = OnnxDocument.open(target, false);
        assertEquals("3.5", reopened.parameters(0).getFirst().value());
        assertEquals("1.0", reopened.parameters(1).getFirst().value());
        assertEquals(2, ModelProto.parseFrom(Files.readAllBytes(target)).getGraph().getInitializerCount());
        assertArrayEquals(data, Files.readAllBytes(source));
        assertTrue(reopened.model().program().tensorInference().isPresent());

        var nativePath = directory.resolve("edited.synmodel");
        var prepared = edited.prepareSynaptik(nativePath);
        Artifacts.replace(nativePath, null, prepared.artifact());
        var next = prepared.document().edit(0, Map.of("input/1", "4.5"));
        assertEquals("4.5", next.parameters(0).getFirst().value());
        assertEquals("1.0", next.parameters(1).getFirst().value());
        next.save(target);
        var after = ModelProto.parseFrom(Files.readAllBytes(target)).getGraph();
        assertEquals(2, after.getInitializerCount());
        assertEquals("offset_edit", after.getNode(0).getInput(1));
    }

    @Test void groupsLstmPreparationAndKeepsEveryPublicAndInternalConnection() throws Exception {
        var graph = GraphProto.newBuilder().setName("preparation")
                .addInput(tensor("features", 2, 1, 1)).addInput(vector("separate"))
                .addOutput(tensor("sequence", 2, 1, 1, 1)).addOutput(tensor("prepared", 2, 1, 1)).addOutput(vector("separate"))
                .addInitializer(recurrentWeight("W")).addInitializer(recurrentWeight("R"))
                .addNode(NodeProto.newBuilder().setName("prepare").setOpType("Identity").addInput("features").addOutput("prepared"))
                .addNode(NodeProto.newBuilder().setName("recurrent").setOpType("LSTM")
                        .addAttribute(AttributeProto.newBuilder().setName("hidden_size").setType(AttributeProto.AttributeType.INT).setI(1))
                        .addInput("prepared").addInput("W").addInput("R").addOutput("sequence"));
        var source = directory.resolve("preprocessing.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());

        var grouped = OnnxDocument.open(source, false).groupedDiagram();
        var group = grouped.children().getFirst();
        assertEquals("Group", group.kind());
        assertEquals(1, group.inputs().size());
        assertEquals(1, group.children().size());
        assertEquals("in:0", group.attributes().get("input/0"));
        assertEquals("in:0", group.children().getFirst().attributes().get("input/0"));
        assertEquals("out:0:prepare", group.attributes().get("output/0"));
        assertEquals("out:0:Preprocessing", grouped.children().getLast().attributes().get("input/0"));
        assertEquals("out:0:Preprocessing", grouped.attributes().get("output/1"));
        assertEquals("in:1", grouped.attributes().get("output/2"));
        assertFalse(group.attributes().containsKey("onnxOutputTarget/0"));
    }

    @Test void insertionRewiresOnlyTheSelectedInputEvenWhenConstantsAreHidden() throws Exception {
        var graph = GraphProto.newBuilder().setName("inputs")
                .addInput(vector("left")).addInput(vector("right")).addOutput(tensor("result", 4))
                .addInitializer(TensorProto.newBuilder().setName("offset").setDataType(OnnxTensor.FLOAT32.number).addFloatData(1))
                .addNode(NodeProto.newBuilder().setName("shift").setOpType("Add").addInput("offset").addInput("right").addOutput("shifted"))
                .addNode(NodeProto.newBuilder().setName("join").setOpType("Concat").addInput("left").addInput("shifted").addOutput("result")
                        .addAttribute(AttributeProto.newBuilder().setName("axis").setType(AttributeProto.AttributeType.INT).setI(0)));
        var source = directory.resolve("inputs.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var document = OnnxDocument.open(source, false);
        assertEquals("1", document.diagram(false).children().getFirst().attributes().get("onnxInput/0"));
        assertThrows(IOException.class, () -> document.insertUnaryBefore(0, 0, "Identity"));

        var edited = document.insertUnaryBefore(1, 1, "Identity").diagram(false);
        assertEquals("out:0:shift", edited.children().get(1).attributes().get("input/0"));
        assertEquals("in:0", edited.children().getLast().attributes().get("input/0"));
        assertEquals("out:0:inserted_Identity", edited.children().getLast().attributes().get("input/1"));
    }

    @Test void drawsSharedWeightsOnceAndKeepsSliceIndicesInParameters() throws Exception {
        var weights = TensorProto.newBuilder().setName("local.weight").setDataType(OnnxTensor.FLOAT32.number)
                .addDims(512).addDims(5);
        for (int i = 0; i < 512 * 5; i++) weights.addFloatData(i);
        var graph = GraphProto.newBuilder().setName("shared_weights").addOutput(tensor("result", 512, 5))
                .addInitializer(weights).addInitializer(index("zero", 0)).addInitializer(index("split", 256))
                .addInitializer(index("limit", 512))
                .addNode(NodeProto.newBuilder().setName("first").setOpType("Slice")
                        .addInput("local.weight").addInput("zero").addInput("split").addInput("zero").addOutput("head"))
                .addNode(NodeProto.newBuilder().setName("second").setOpType("Slice")
                        .addInput("local.weight").addInput("split").addInput("limit").addInput("zero").addOutput("tail"))
                .addNode(NodeProto.newBuilder().setName("join").setOpType("Concat").addInput("head").addInput("tail")
                        .addOutput("result").addAttribute(AttributeProto.newBuilder().setName("axis")
                                .setType(AttributeProto.AttributeType.INT).setI(0)));
        var source = directory.resolve("shared-weights.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var document = OnnxDocument.open(source, false);

        var blocks = document.groupedDiagram().children();
        assertEquals(4, blocks.size());
        var initializer = blocks.getFirst();
        assertEquals("Initializer", initializer.kind());
        assertEquals("local.weight", initializer.attributes().get("onnxInitializer"));
        assertTrue(initializer.inputs().isEmpty());
        assertEquals(io.github.pho001.synaptik.tensor.shape.Shape.of(512, 5), initializer.outputs().getFirst().shape());
        var preview = document.initializerPreview("local.weight");
        assertEquals("Rows 1–8 / 512 · columns 1–4 / 5", preview.caption());
        var rows = preview.values().lines().toList();
        assertEquals(8, rows.size());
        assertEquals("[0.0, 1.0, 2.0, 3.0]", rows.getFirst());
        assertEquals("[35.0, 36.0, 37.0, 38.0]", rows.getLast());
        assertEquals(new OnnxDocument.InitializerPreview("All values", "[0]"), document.initializerPreview("zero"));
        String reference = "out:0:" + initializer.name();
        for (var slice : blocks.subList(1, 3)) {
            assertEquals(1, slice.inputs().size());
            assertEquals(reference, slice.attributes().get("input/0"));
            assertEquals("local.weight", slice.attributes().get("onnxInitializerInput/0"));
            assertEquals("0", slice.attributes().get("onnxInput/0"));
        }
        assertEquals(List.of("Starts", "Ends", "Axes"), document.parameters(0).stream().map(OnnxDocument.Parameter::label).toList());

        var full = document.groupedDiagram(true).children();
        assertEquals(List.of("local.weight", "zero", "split", "limit"), full.stream().map(block ->
                block.attributes().get("onnxInitializer")).filter(java.util.Objects::nonNull).toList());
        var second = full.stream().filter(block -> block.name().equals("second")).findFirst().orElseThrow();
        assertEquals(4, second.inputs().size());
        assertEquals("2", second.attributes().get("onnxInput/2"));
        assertEquals("out:0:initializer/limit", second.attributes().get("input/2"));
        assertEquals("limit", second.attributes().get("onnxInitializerInput/2"));
        assertEquals(blocks, document.groupedDiagram(false).children());

        assertThrows(IOException.class, () -> document.group(null, Set.of(initializer.name(), "first"), "Bad group"));
        assertThrows(IOException.class, () -> document.insertUnaryBefore(0, 0, "Identity"));

        var sectioned = document.group(null, Set.of("first", "join"), "Assembly");
        var grouped = sectioned.groupedDiagram();
        var group = grouped.children().getFirst();
        assertEquals("Assembly", group.name());
        assertEquals(initializer, grouped.children().get(1));
        assertEquals(reference, group.attributes().get("input/0"));
        assertFalse(group.attributes().containsKey("onnxInputTarget/0"));
        var allGroup = sectioned.groupedDiagram(true).children().getFirst();
        assertEquals("Assembly", allGroup.name());
        var zero = allGroup.attributes().entrySet().stream()
                .filter(entry -> entry.getKey().startsWith("input/") && entry.getValue().equals("out:0:initializer/zero"))
                .findFirst().orElseThrow().getKey().substring("input/".length());
        assertEquals("zero", allGroup.attributes().get("inputName/" + zero));
        assertFalse(allGroup.attributes().containsKey("onnxInputTarget/" + zero));
    }

    private static TensorProto.Builder index(String name, long value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(value);
    }

    @Test void previewsSparseWeightsAtTheirStoredCoordinates() throws Exception {
        var initializer = SparseTensorProto.newBuilder().addDims(2).addDims(3)
                .setValues(TensorProto.newBuilder().setName("weights").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(2).addFloatData(1.25f).addFloatData(-2.5f))
                .setIndices(TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(2).addDims(2)
                        .addAllInt64Data(List.of(0L, 2L, 1L, 0L)));
        var graph = GraphProto.newBuilder().setName("sparse_weights").addSparseInitializer(initializer)
                .addOutput(tensor("weights", 2, 3));
        var path = Files.write(directory.resolve("sparse-weights.onnx"),
                ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                        .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var preview = OnnxDocument.open(path, false).initializerPreview("weights");
        assertEquals("Stored entries · zero-based indices", preview.caption());
        assertEquals("[0, 2]  1.25\n[1, 0]  -2.5", preview.values());
    }

    @Test void reconnectsAnOnnxDraftAndKeepsItsPublicOutputAndGroups() throws Exception {
        var graph = GraphProto.newBuilder().setName("draft").addInput(vector("input")).addOutput(vector("result"))
                .addValueInfo(vector("middle"))
                .addInitializer(TensorProto.newBuilder().setName("offset").setDataType(OnnxTensor.FLOAT32.number).addFloatData(1))
                .addNode(NodeProto.newBuilder().setName("first").setOpType("Add").addInput("offset").addInput("input").addOutput("middle"))
                .addNode(identity("second", "middle", "result"));
        var source = Files.write(directory.resolve("draft.onnx"), ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var document = OnnxDocument.open(source, false).group(null, Set.of("first", "second"), "Operations");
        var disconnected = document.wireInput(1, 0, null);
        var saved = directory.resolve("edited.onnx");
        assertTrue(disconnected.isDraft());
        assertTrue(assertThrows(IOException.class, () -> disconnected.save(saved)).getMessage().contains("second · input 1"));
        assertFalse(Files.exists(saved));

        var edited = disconnected.addUnary("Relu", "Operations").wireInput(2, 0, "middle")
                .wireInput(1, 0, "added_Relu");
        edited.save(saved);
        var reopened = OnnxDocument.open(saved, false);
        var scope = reopened.groupedDiagram();
        assertEquals("input", scope.attributes().get("inputName/0"));
        assertEquals("result", scope.attributes().get("outputName/0"));
        var group = scope.children().getFirst();
        assertEquals("Operations", group.name());
        assertEquals(List.of("first", "added_Relu", "second"), group.children().stream().map(OnnxDiagram::name).toList());
        var first = group.children().getFirst();
        assertEquals("1", first.attributes().get("onnxInput/0"));
        var relu = group.children().get(1);
        assertEquals("1", relu.attributes().get("onnxNode"));
        assertEquals("out:0:first", relu.attributes().get("input/0"));
        var second = group.children().getLast();
        assertEquals("2", second.attributes().get("onnxNode"));
        assertEquals("out:0:added_Relu", second.attributes().get("input/0"));
        assertEquals("offset", reopened.groupedDiagram(true).children().getLast().attributes().get("onnxInitializer"));
        assertTrue(assertThrows(IOException.class, () -> reopened.wireInput(0, 1, "result")).getMessage().contains("cycle"));
        var persisted = ModelProto.parseFrom(Files.readAllBytes(saved)).getGraph();
        assertEquals(graph.getValueInfoList(), persisted.getValueInfoList());
        assertEquals(graph.getInitializerList(), persisted.getInitializerList());
        var nativePath = directory.resolve("edited.synmodel");
        assertThrows(IOException.class, () -> disconnected.saveSynaptik(nativePath));
        assertFalse(Files.exists(nativePath));
        var prepared = edited.prepareSynaptik(nativePath);
        assertFalse(Files.exists(nativePath), "Preparing a native edit must not publish it");
        document.saveSynaptik(nativePath);
        var baseline = Artifacts.open(nativePath);
        var publishedVersion = Artifacts.replace(nativePath, baseline.version(), prepared.artifact());
        assertThrows(IOException.class, () -> Artifacts.replace(nativePath, baseline.version(), baseline.artifact()));
        var published = Artifacts.open(nativePath);
        assertEquals(publishedVersion, published.version());
        var artifact = published.artifact();
        var embedded = OnnxDocument.openEmbedded(nativePath, artifact).orElseThrow();
        assertTrue(prepared.document().sameSource(embedded));
        assertFalse(disconnected.sameSource(embedded));
        assertEquals(edited.groupedDiagram(true), embedded.groupedDiagram(true));
        var export = directory.resolve("export.onnx");
        Onnx.write(export, artifact);
        var exported = ModelProto.parseFrom(Files.readAllBytes(export));
        assertFalse(exported.getMetadataPropsList().stream().anyMatch(property -> EmbeddedOnnx.isContainerProperty(property.getKey())));

        var input = HostValue.floats(Shape.of(2), -4, 2);
        var editedModels = List.of(edited.validateDraft().model(), reopened.model(), artifact, Onnx.read(export));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                var execution = Execution.on(runtime);
                assertPrediction(execution, document.model(), input, -3, 3);
                for (var model : editedModels) assertPrediction(execution, model, input, 0, 3);
            }
        }

        var removed = edited.deleteOperation(2);
        assertTrue(assertThrows(IOException.class, () -> removed.save(saved)).getMessage().contains("Output result"));
        var restored = removed.wireOutput(0, "added_Relu").validateDraft();
        assertFalse(restored.isDraft());
        assertEquals(List.of("result"), restored.model().program().outputNames());
        var publicOutput = edited.wireOutput(0, null);
        assertTrue(assertThrows(IOException.class, publicOutput::validateDraft).getMessage().contains("Output result"));
        var republished = publicOutput.wireOutput(0, "middle").validateDraft();
        assertEquals(List.of("result"), republished.model().program().outputNames());
    }

    @Test void groupsOnlySelectionsWhosePathsStayInsideAndPersistsNestedGroups() throws Exception {
        var graph = GraphProto.newBuilder().setName("branches").addInput(vector("signal"))
                .addOutput(vector("result")).addOutput(vector("report")).addOutput(vector("other")).addOutput(vector("monitor"))
                .addNode(identity("A", "signal", "afterA"))
                .addNode(identity("B", "afterA", "afterB"))
                .addNode(identity("C", "afterB", "afterC"))
                .addNode(identity("D", "afterC", "result"))
                .addNode(identity("Diagnostics", "afterB", "report"))
                .addNode(identity("Independent", "signal", "other"))
                .addNode(identity("Monitor", "afterB", "monitor"));
        var source = directory.resolve("branches.onnx");
        var wire = ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build();
        Files.write(source, wire.toByteArray());
        var document = OnnxDocument.open(source, false);
        var scope = document.groupedDiagram();
        assertEquals(List.of("A", "B", "C"), OnnxDocument.groupingProblem(scope, Set.of("A", "C")).path());
        assertThrows(IOException.class, () -> document.group(null, Set.of("A", "C"), "Skip B"));
        var disconnected = OnnxDocument.groupingProblem(scope, Set.of("A", "Independent"));
        assertTrue(disconnected.path().isEmpty());
        assertEquals(Set.of("Independent"), disconnected.affectedBlocks());
        assertEquals(disconnected.message(), assertThrows(IOException.class,
                () -> document.group(null, Set.of("A", "Independent"), "Unrelated")).getMessage());
        assertThrows(IOException.class, () -> document.group(null, Set.of("C", "Diagnostics"), "Missing branch point"));
        assertNull(OnnxDocument.groupingProblem(scope, Set.of("B", "C", "Diagnostics", "Monitor")));
        assertEquals(4, document.group(null, Set.of("B", "C", "Diagnostics", "Monitor"), "Branched")
                .groupedDiagram().children().getFirst().children().size());

        var older = wire.toBuilder();
        OnnxGroups.write(older, List.of(new OnnxGroups.Group("Legacy overview", Set.of(0, 5))));
        var legacySource = directory.resolve("legacy.onnx");
        Files.write(legacySource, older.build().toByteArray());
        var legacy = OnnxDocument.open(legacySource, false).groupedDiagram();
        assertEquals("Legacy overview", legacy.children().getFirst().name());
        assertEquals(2, legacy.children().getFirst().children().size());

        var edited = document.group(null, Set.of("B", "C"), "Main path")
                .group("Main path", Set.of("B", "C"), "Stages");
        var diagram = edited.groupedDiagram();
        var group = diagram.children().getFirst();
        assertEquals("Main path", group.name());
        assertEquals("Stages", group.children().getFirst().name());
        assertEquals("afterA", group.attributes().get("inputName/0"));
        assertEquals(2, group.outputs().size());
        assertEquals("out:0:Main path", diagram.children().get(2).attributes().get("input/0"));
        assertEquals("out:1:Main path", diagram.children().get(3).attributes().get("input/0"));
        assertEquals("out:1:Main path", diagram.children().getLast().attributes().get("input/0"));

        var saved = directory.resolve("grouped.onnx");
        edited.save(saved);
        assertEquals(wire.getGraph(), ModelProto.parseFrom(Files.readAllBytes(saved)).getGraph());
        var reopened = OnnxDocument.open(saved, false);
        assertEquals(diagram, reopened.groupedDiagram());
        var inserted = reopened.insertUnaryBefore(1, 0, "Identity", "Main path").groupedDiagram().children().getFirst();
        assertEquals(List.of("Stages", "inserted_Identity"), inserted.children().stream().map(OnnxDiagram::name).toList());
        assertEquals(List.of("B", "C"), inserted.children().getFirst().children().stream().map(OnnxDiagram::name).toList());
        assertEquals(document.groupedDiagram(), reopened.ungroup("Main path").ungroup("Stages").groupedDiagram());
    }

    @Test void movesBlocksAcrossGroupBoundariesAndValidatesBothDirections() throws Exception {
        var graph = GraphProto.newBuilder().setName("moves").addInput(vector("signal"))
                .addOutput(vector("result")).addOutput(vector("side")).addOutput(vector("report"))
                .addNode(identity("A", "signal", "afterA"))
                .addNode(identity("B", "afterA", "afterB"))
                .addNode(identity("C", "afterB", "afterC"))
                .addNode(identity("D", "afterC", "result"))
                .addNode(identity("Side", "afterB", "side"))
                .addNode(identity("Independent", "signal", "report"));
        var wire = ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build();
        var source = directory.resolve("moves.onnx");
        Files.write(source, wire.toByteArray());
        var document = OnnxDocument.open(source, false);

        var head = document.group(null, Set.of("A", "B"), "Head");
        assertTrue(assertThrows(IOException.class, () -> head.moveGroupMembers(null, Set.of("D"), "Head"))
                .getMessage().contains("B → C → D"));
        assertTrue(assertThrows(IOException.class, () -> head.moveGroupMembers(null, Set.of("Independent"), "Head"))
                .getMessage().contains("No connection"));
        var added = head.moveGroupMembers(null, Set.of("C"), "Head");
        assertEquals(List.of("A", "B", "C"), added.groupedDiagram().children().getFirst().children().stream()
                .map(OnnxDiagram::name).toList());
        assertTrue(assertThrows(IOException.class, () -> added.moveGroupMembers("Head", Set.of("B"), null))
                .getMessage().contains("A → B → C"));
        assertEquals(head.groupedDiagram(), added.moveGroupMembers("Head", Set.of("C"), null).groupedDiagram());
        assertEquals(document.groupedDiagram(), head.moveGroupMembers("Head", Set.of("A", "B"), null).groupedDiagram());

        var fork = document.group(null, Set.of("B", "C", "Side"), "Fork");
        assertTrue(assertThrows(IOException.class, () -> fork.moveGroupMembers("Fork", Set.of("B"), null))
                .getMessage().contains("No connection"));

        var nested = head.group(null, Set.of("C", "D"), "Tail")
                .moveGroupMembers(null, Set.of("Tail"), "Head").moveGroupMembers("Head", Set.of("A", "B"), null);
        var outer = nested.groupedDiagram().children().getFirst();
        assertEquals("Head", outer.name());
        assertEquals("Tail", outer.children().getFirst().name());
        assertEquals("out:0:B", outer.attributes().get("input/0"));
        var target = directory.resolve("moved.onnx");
        nested.save(target);
        assertEquals(wire.getGraph(), ModelProto.parseFrom(Files.readAllBytes(target)).getGraph());
        assertEquals(nested.groupedDiagram(), OnnxDocument.open(target, false).groupedDiagram());
    }

    private static void assertPrediction(Execution execution, ModelArtifact model, HostValue input, float... expected) {
        try (var session = execution.load(model).compileInference()) {
            assertEquals(List.of("input"), session.program().inputNames());
            assertEquals(List.of("result"), session.program().outputNames());
            var outputs = session.run(List.of(input));
            assertEquals(1, outputs.size());
            var result = outputs.getFirst();
            assertEquals(input.descriptor(), result.descriptor());
            assertArrayEquals(expected, result.toFloatArray());
        }
    }

    private static NodeProto.Builder identity(String name, String input, String output) {
        return NodeProto.newBuilder().setName(name).setOpType("Identity").addInput(input).addOutput(output);
    }

    private static TensorProto.Builder recurrentWeight(String name) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.FLOAT32.number)
                .addDims(1).addDims(4).addDims(1).addFloatData(0).addFloatData(0).addFloatData(0).addFloatData(0);
    }

    private static ValueInfoProto.Builder vector(String name) {
        return tensor(name, 2);
    }

    private static ValueInfoProto.Builder tensor(String name, long... axes) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number).getShapeBuilder();
        for (long axis : axes) shape.addDimBuilder().setDimValue(axis);
        return value;
    }
}
