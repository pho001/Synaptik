package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardingSpecProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static org.junit.jupiter.api.Assertions.*;

class OnnxAuthoredImportTest {
    @TempDir Path directory;

    private static ModelProto.Builder relu() {
        var input = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        return ModelProto.newBuilder().setIrVersion(8).setDocString("test model")
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .setGraph(GraphProto.newBuilder().setName("single").addInput(valueInfo("features", input))
                        .addNode(node("Relu", "scores", "features").setName("activation").setDocString("clip negatives"))
                        .addOutput(valueInfo("scores", input)));
    }

    private ModelArtifact reopen(ModelArtifact artifact, String name) throws IOException {
        var path = directory.resolve(name + ".synmodel");
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name))
                .findFirst().orElseThrow();
    }

    @Test void importsEditsAndVerifiesNamedReluAcrossNativeSaves() throws Exception {
        var file = directory.resolve("relu.onnx");
        Files.write(file, relu().build().toByteArray());
        var imported = Onnx.read(file);
        for (var artifact : List.of(imported, Onnx.readWithBatchDiagnostics(file, true).model())) {
            var p = artifact.program();
            assertEquals(List.of("features"), p.inputNames());
            assertEquals(List.of("scores"), p.outputNames());
            assertEquals(Model.InputPolicy.EXACT, p.source().orElseThrow().inputs().getFirst().policy());
            assertEquals("test model", p.metadata().orElseThrow().document());
            assertEquals("activation", p.annotations().orElseThrow().nodes().values().iterator().next().name());
            assertTrue(p.phaseOrigins().isPresent());
        }
        Files.delete(file);
        var original = reopen(imported, "a");
        var revision = ModelRevision.open(original);
        var activation = use(revision, "activation");
        assertEquals("ReLU", activation.layer().kind());
        var id = activation.useId().orElseThrow();
        var tanh = Model.builder().inputExact(activation.layer().inputs().getFirst()).tanh().build();
        var changed = revision.withUseName(id, "rectify")
                .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of()).build(true).artifact();
        var edited = reopen(changed, "b");
        assertEquals(id, use(ModelRevision.open(edited), "rectify").useId().orElseThrow());
        assertEquals(original.program().metadata(), edited.program().metadata());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var inputs = List.of(HostValue.floats(Shape.of(2), -2, 1));
            for (var artifact : List.of(imported, original, edited)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    assertArrayEquals(new float[]{0, artifact == edited ? (float) Math.tanh(1) : 1},
                            session.run(inputs).getFirst().toFloatArray(), 1e-6f);
                }
            }
        }
        var p = original.program();
        var swapped = new ModelProgram(edited.program().tensorInference(), p.training(), p.dimensions(), p.evaluation(),
                p.portNames(), p.metadata(), p.inputDefaults(), p.annotations(), p.structuredInference(),
                p.statefulTraining(), p.source(), p.phaseOrigins());
        var bad = directory.resolve("bad.synmodel");
        var error = assertThrows(IOException.class, () -> Artifacts.save(bad, new ModelArtifact(swapped, original.state())));
        assertTrue(error.getMessage().contains("inference"), error::getMessage);
        assertFalse(Files.exists(bad));
    }

    private ModelArtifact read(GraphProto.Builder graph) throws IOException {
        var file = directory.resolve("test.onnx");
        var model = ModelProto.newBuilder().setIrVersion(10).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20))
                .setGraph(graph.setName("test")).build();
        Files.write(file, model.toByteArray());
        var artifact = Onnx.read(file);
        Files.delete(file);
        return reopen(artifact, "original");
    }

    @Test void identitiesSharingAnInputKeepIndependentAnchorsAndPublications() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", type)).addInput(valueInfo("y", type))
                .addNode(node("Identity", "a", "x").setName("first"))
                .addNode(node("Identity", "b", "x").setName("second"))
                .addOutput(valueInfo("b", type)).addOutput(valueInfo("a", type)));
        var revision = ModelRevision.open(original);
        var first = use(revision, "first");
        var second = use(revision, "second");
        assertEquals("identity", second.layer().kind());
        assertNotEquals(first.useId(), second.useId());
        assertNotEquals(first.anchor(), second.anchor());
        var changed = reopen(revision.withOperand(second.useId().orElseThrow(), 0, input(revision, 1))
                .build(true).artifact(), "rewired");
        assertEquals(List.of("b", "a"), changed.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var results = session.run(List.of(HostValue.floats(Shape.scalar(), 3), HostValue.floats(Shape.scalar(), 7)));
            assertEquals(7, results.getFirst().toFloatArray()[0]);
            assertEquals(3, results.getLast().toFloatArray()[0]);
        }
    }

    @Test void rewireOnlyTheSecondOperandOfTwoIdenticalBranches() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1));
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", type)).addInput(valueInfo("y", type))
                .addNode(node("Identity", "a", "x").setName("same"))
                .addNode(node("Identity", "b", "x").setName("same"))
                .addNode(node("Concat", "z", "a", "b").setName("join").addAttribute(OnnxExport.integer("axis", 0)))
                .addOutput(valueInfo("z", OnnxTensor.FLOAT32.descriptor(Shape.of(2)))));
        var revision = ModelRevision.open(original);
        var join = use(revision, "join");
        var id = join.useId().orElseThrow();
        var children = revision.definition().children();
        assertNotEquals(children.get(0).anchor(), children.get(1).anchor());
        assertThrows(IllegalArgumentException.class, () -> revision.withOperand(id, 1, join.anchor().orElseThrow()));
        var edited = reopen(revision.withOperand(id, 1, input(revision, 1)).build(true).artifact(), "joined");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, edited)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var out = session.run(List.of(HostValue.floats(Shape.of(1), 3), HostValue.floats(Shape.of(1), 7)));
                    assertArrayEquals(new float[]{3, artifact == edited ? 7 : 3}, out.getFirst().toFloatArray());
                }
            }
        }
    }

    @Test void gatherIndicesKeepTheirPositionAfterAHiddenTable() throws IOException {
        var ids = OnnxTensor.INT64.descriptor(Shape.of(1));
        var original = read(GraphProto.newBuilder().addInput(valueInfo("ids", ids)).addInput(valueInfo("other", ids))
                .addInitializer(OnnxQuantizedTest.tensor("table", OnnxTensor.FLOAT32, Shape.of(2, 2))
                        .addAllFloatData(List.of(2f, 3f, 4f, 5f)))
                .addNode(node("Gather", "z", "table", "ids").setName("pick").addAttribute(OnnxExport.integer("axis", -1)))
                .addOutput(valueInfo("z", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1)))));
        var revision = ModelRevision.open(original);
        var gather = use(revision, "pick");
        assertEquals("-1", gather.attributes().get("axis"));
        assertEquals("data", gather.stateUses().getFirst().role());
        assertEquals(Map.of("role", "indices", "operand", "1"), gather.children().getFirst().attributes());
        var edited = reopen(revision.withOperand(gather.useId().orElseThrow(), 0, input(revision, 1))
                .build(true).artifact(), "indexed");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, edited)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var out = session.run(List.of(HostValue.longs(Shape.of(1), 0), HostValue.longs(Shape.of(1), -1)));
                    assertArrayEquals(artifact == edited ? new float[]{3, 5} : new float[]{2, 4}, out.getFirst().toFloatArray());
                }
            }
        }
    }

    @ParameterizedTest @ValueSource(booleans = {false, true})
    void changingTheGatherAxisAlsoChangesTheOriginOfNegativeIndices(boolean hidden) throws IOException {
        var table = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 3));
        var graph = GraphProto.newBuilder();
        if (hidden) graph.addInitializer(OnnxQuantizedTest.tensor("table", OnnxTensor.FLOAT32, table.shape())
                .addAllFloatData(List.of(1f, 2f, 3f, 4f, 5f, 6f)));
        else graph.addInput(valueInfo("table", table));
        var original = read(graph.addInput(valueInfo("ids", OnnxTensor.INT32.descriptor(Shape.of(1))))
                .addNode(node("Gather", "z", "table", "ids").setName("pick").addAttribute(OnnxExport.integer("axis", 0)))
                .addOutput(valueInfo("z", OnnxTensor.FLOAT32.descriptor(Shape.of(1, 3)))));
        var revision = ModelRevision.open(original);
        var id = use(revision, "pick").useId().orElseThrow();
        for (int invalid : List.of(-3, 2)) {
            var failure = assertThrows(IllegalArgumentException.class, () -> revision.withGatherAxis(id, invalid));
            assertTrue(failure.getMessage().contains("pick.axis"), failure::getMessage);
        }
        var changed = reopen(revision.withGatherAxis(id, -1).build(true).artifact(), "changed");
        var again = ModelRevision.open(changed);
        assertEquals("-1", use(again, "pick").attributes().get("axis"));
        var restored = again.withGatherAxis(id, 0).build(true).artifact();
        assertEquals(original.program().inference(), restored.program().inference());
        var ids = HostValue.ints(Shape.of(1), -1);
        var inputs = hidden ? List.of(ids) : List.of(HostValue.floats(table.shape(), 1, 2, 3, 4, 5, 6), ids);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, changed, restored)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var out = session.run(inputs).getFirst();
                    assertEquals(artifact == changed ? Shape.of(2, 1) : Shape.of(1, 3), out.descriptor().shape());
                    assertArrayEquals(artifact == changed ? new float[]{3, 6} : new float[]{4, 5, 6}, out.toFloatArray());
                }
            }
        }
    }

    @Test void changedGatherUsesTheRuntimeExtentAndPreservesStoredIndices() throws IOException {
        var table = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 3));
        var graph = GraphProto.newBuilder().addInput(valueInfo("table", table))
                .addInitializer(OnnxQuantizedTest.tensor("coords", OnnxTensor.INT64, Shape.of(1, 1)).addInt64Data(-1))
                .addNode(node("Gather", "z", "table", "coords").setName("pick").addAttribute(OnnxExport.integer("axis", 1)))
                .addOutput(valueInfo("z", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1, 1))));
        graph.getInputBuilder(0).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        graph.getOutputBuilder(0).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var revision = ModelRevision.open(read(graph));
        var id = use(revision, "pick").useId().orElseThrow();
        var edited = reopen(revision.withGatherAxis(id, 0).build(true).artifact(), "runtime-gather");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(edited).compileInference()) {
            for (int rows : List.of(2, 4)) {
                var data = new float[rows * 3];
                data[data.length - 1] = rows;
                var out = session.run(List.of(HostValue.floats(Shape.of(rows, 3), data))).getFirst();
                assertArrayEquals(new float[]{0, 0, rows}, out.toFloatArray());
            }
        }
    }

    @ParameterizedTest @ValueSource(booleans = {false, true})
    void topKPublishesIndicesBeforeOptionalValues(boolean both) throws IOException {
        var scores = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var values = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var indices = OnnxTensor.INT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("scores", scores))
                .addInitializer(OnnxQuantizedTest.tensor("k", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("TopK", "values", "scores", "k").addOutput("ids").setName("rank"))
                .addOutput(valueInfo("ids", indices));
        if (both) graph.addOutput(valueInfo("values", values));
        var revision = ModelRevision.open(read(graph));
        var layer = use(revision, "rank");
        assertEquals(List.of(values, indices), layer.layer().outputs());
        var edited = reopen(revision.withUseName(layer.useId().orElseThrow(), "best").build(true).artifact(), "ranked");
        assertEquals(layer.useId(), use(ModelRevision.open(edited), "best").useId());
        checkExportedName(edited, "best");
        assertEquals("best", edited.program().annotations().orElseThrow().nodes().values().iterator().next().name());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(edited).compileInference()) {
            var out = session.run(List.of(HostValue.floats(scores.shape(), 4, 8, 2, 7)));
            assertEquals(both ? 2 : 1, out.size());
            assertEquals(indices, out.getFirst().descriptor());
            assertArrayEquals(new long[]{1, 3}, out.getFirst().toLongArray());
            if (both) {
                assertEquals(values, out.getLast().descriptor());
                assertArrayEquals(new float[]{8, 7}, out.getLast().toFloatArray());
            }
        }
    }

    private void checkExportedName(ModelArtifact edited, String name) throws IOException {
        var file = directory.resolve("renamed.onnx");
        Onnx.write(file, edited);
        var graph = ModelProto.parseFrom(Files.readAllBytes(file)).getGraph();
        assertEquals(1, graph.getNodeList().stream().filter(n -> n.getName().equals(name)).count());
        assertTrue(graph.getNodeList().stream().noneMatch(n -> n.getName().equals("rank")));
    }

    @ParameterizedTest @ValueSource(ints = {0, 1, 2})
    void privateTupleResultsFollowAllDeclarationsIncludingUnusedAnnotatedLayers(int depth) throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var ids = OnnxTensor.INT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("a", type)).addInput(valueInfo("b", type))
                .addInitializer(OnnxQuantizedTest.tensor("k", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(depth > 0 ? node("Relu", "inactive", "a").setName(depth == 1 ? "dormant" : "")
                        : node("TopK", "first", "a", "k").addOutput("i"))
                .addNode(node("TopK", "second", "b", "k").addOutput("j").setName("rank"))
                .addOutput(depth > 0 ? valueInfo("a", type) : valueInfo("i", ids)).addOutput(valueInfo("j", ids));
        if (depth == 2) graph.addNode(node("Tanh", "unused", "inactive").setName("dormant"));
        var revision = ModelRevision.open(read(graph));
        var renamed = revision.withUseName(use(revision, "rank").useId().orElseThrow(), "best").build(true).artifact();
        var annotations = reopen(renamed, "private").program().annotations().orElseThrow();
        assertTrue(annotations.nodes().values().stream().anyMatch(node -> node.name().equals("best")));
        assertEquals(depth > 0 ? 2 : 1, annotations.nodes().size());
    }

    @Test void integralTopKHasOneOwnerAndCanPlaceItsSecondPort() throws IOException {
        var scores = OnnxTensor.INT32.descriptor(Shape.of(4));
        var graph = GraphProto.newBuilder().setName("scores").addInput(valueInfo("x", scores))
                .addInitializer(OnnxQuantizedTest.tensor("k", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("TopK", "values", "x", "k").addOutput("ids").setName("rank")
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("cpu")
                                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("ids").addDevice(0))))
                .addOutput(valueInfo("ids", OnnxTensor.INT64.descriptor(Shape.of(2))))
                .addOutput(valueInfo("values", OnnxTensor.INT32.descriptor(Shape.of(2))));
        var file = directory.resolve("placed.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(11).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20))
                .addConfiguration(DeviceConfigurationProto.newBuilder().setName("cpu").setNumDevices(1))
                .setGraph(graph).build().toByteArray());
        var revision = ModelRevision.open(Onnx.read(file));
        var edited = revision.withUseName(use(revision, "rank").useId().orElseThrow(), "best").build(true).artifact();
        checkExportedName(edited, "best");
        var saved = reopen(edited, "placed").program();
        var description = saved.annotations().orElseThrow().nodes().values().iterator().next();
        assertEquals("best", description.name());
        assertEquals(saved.inference().graph().forwardOutputs().getFirst().value(),
                description.placements().getFirst().tensors().getFirst().valueIndex());
    }

    @Test void unnamedTopKRequiresNeitherAnnotationsNorDormantWeights() throws IOException {
        var scores = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var graph = GraphProto.newBuilder().addInput(valueInfo("scores", scores))
                .addInitializer(OnnxQuantizedTest.tensor("k", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("TopK", "values", "scores", "k").addOutput("ids"))
                .addOutput(valueInfo("ids", OnnxTensor.INT64.descriptor(Shape.of(2))));
        var live = read(graph);
        assertTrue(live.program().source().isPresent());
        assertTrue(live.program().annotations().isEmpty());
        graph.getNodeBuilder(0).setInput(0, "weight");
        graph.addInitializer(OnnxQuantizedTest.tensor("weight", OnnxTensor.FLOAT32, Shape.of(4))
                .addAllFloatData(List.of(1f, 4f, 2f, 3f))).clearOutput().addOutput(valueInfo("scores", scores));
        var unused = read(graph);
        assertEquals(List.of("scores"), unused.program().outputNames());
        assertTrue(unused.state().schema().entries().isEmpty());
    }

    @Test void editFixedReshapeAndSliceAfterRejectedChanges() throws IOException {
        var vector = OnnxTensor.FLOAT32.descriptor(Shape.of(6));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", vector))
                .addInitializer(OnnxQuantizedTest.tensor("shape", OnnxTensor.INT64, Shape.of(2)).addInt64Data(2).addInt64Data(3))
                .addInitializer(OnnxQuantizedTest.tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(OnnxQuantizedTest.tensor("end", OnnxTensor.INT64, Shape.of(1)).addInt64Data(6))
                .addInitializer(OnnxQuantizedTest.tensor("step", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("Reshape", "matrix", "x", "shape").setName("view"))
                .addNode(node("Slice", "evens", "x", "start", "end", "", "step").setName("pick"))
                .addOutput(valueInfo("matrix", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 3))))
                .addOutput(valueInfo("evens", OnnxTensor.FLOAT32.descriptor(Shape.of(3))));
        var revision = ModelRevision.open(read(graph));
        var slice = use(revision, "pick").useId().orElseThrow();
        var view = use(revision, "view").useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withTransformShape(view, Shape.of(2, 2)));
        assertThrows(IllegalArgumentException.class, () -> revision.withSliceRange(slice, 0, 0, 6, 0));
        var bound = Long.parseLong(use(revision, "pick").attributes().get("end"));
        assertEquals(6, bound);
        assertEquals(Shape.of(6), use(revision.withSliceRange(slice, 0, 0, bound, 1), "pick").layer().outputs().getFirst().shape());
        var edited = reopen(revision.withUseName(view, "matrix view").withTransformShape(view, Shape.of(3, 2))
                .withSliceRange(slice, -1, 5, Long.MIN_VALUE, -2).build(true).artifact(), "transformed");
        assertEquals("-2", use(ModelRevision.open(edited), "pick").attributes().get("step"));
        assertTrue(edited.program().annotations().orElseThrow().nodes().values().stream()
                .anyMatch(node -> node.name().equals("matrix view")));
        var data = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(edited).compileInference()) {
            var results = session.run(List.of(data));
            assertEquals(Shape.of(3, 2), results.getFirst().descriptor().shape());
            assertArrayEquals(data.toByteArray(), results.getFirst().toByteArray());
            assertArrayEquals(new float[]{6, 4, 2}, results.getLast().toFloatArray());
        }
    }

    @Test void signedSingletonAxisRejectsAnUpstreamEditThatWouldReinterpretIt() throws IOException {
        var vector = OnnxTensor.FLOAT32.descriptor(Shape.of(6));
        var revision = ModelRevision.open(read(GraphProto.newBuilder().addInput(valueInfo("x", vector))
                .addInitializer(OnnxQuantizedTest.tensor("shape", OnnxTensor.INT64, Shape.of(1)).addInt64Data(6))
                .addInitializer(OnnxQuantizedTest.tensor("axis", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "v", "x", "shape").setName("view"))
                .addNode(node("Unsqueeze", "y", "v", "axis").setName("insert"))
                .addOutput(valueInfo("y", OnnxTensor.FLOAT32.descriptor(Shape.of(6, 1))))));
        var view = use(revision, "view").useId().orElseThrow();
        assertEquals("-1", use(revision, "insert").attributes().get("axis"));
        assertThrows(IllegalArgumentException.class, () -> revision.withTransformShape(view, Shape.of(2, 3)));
        assertEquals(Shape.of(6, 1), use(revision, "insert").layer().outputs().getFirst().shape());
    }

    @Test void editingOneSingletonAxisLeavesTheSharedAxisOfItsSiblingAlone() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2, 1));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addInitializer(OnnxQuantizedTest.tensor("axis", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addNode(node("Squeeze", "smaller", "x", "axis").setName("remove"))
                .addNode(node("Unsqueeze", "larger", "x", "axis").setName("insert"))
                .addOutput(valueInfo("smaller", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1))))
                .addOutput(valueInfo("larger", OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 2, 1))));
        var revision = ModelRevision.open(read(graph));
        var remove = use(revision, "remove").useId().orElseThrow();
        var insert = use(revision, "insert").useId().orElseThrow();
        var first = revision.withTransformAxes(remove, -1);
        assertEquals("0", use(first, "insert").attributes().get("axis"));
        var result = ModelRevision.open(reopen(first.withTransformAxes(insert, -1).build(true).artifact(), "axes"));
        assertEquals(Shape.of(1, 2), use(result, "remove").layer().outputs().getFirst().shape());
        assertEquals(Shape.of(1, 2, 1, 1), use(result, "insert").layer().outputs().getFirst().shape());
    }

    @Test void changingTheFirstOfTwoOperandsInOneNodeLeavesItsOtherUseAlone() throws IOException {
        var scalar = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", scalar))
                .addInitializer(OnnxQuantizedTest.tensor("c", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Sub", "y", "c", "c").setName("subtract")).addOutput(valueInfo("y", scalar));
        var revision = ModelRevision.open(read(graph));
        var id = use(revision, "subtract").useId().orElseThrow();
        var changed = reopen(revision.withScalarOperand(id, "left", 3).build(true).artifact(), "twice");
        var roles = use(ModelRevision.open(changed), "subtract").stateUses();
        assertNotEquals(roles.getFirst().slot(), roles.getLast().slot());
        assertEquals(1f, changed.state().data(roles.getLast().slot()).get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
        assertEquals(2, changed.state().schema().entries().size());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            assertArrayEquals(new float[]{2}, session.run(List.of(HostValue.floats(Shape.scalar(), 7)))
                    .getFirst().toFloatArray());
        }
    }

    @Test void cannotEditTwoDeclarationsOnTheSameScalarConsumer() throws IOException {
        var scalar = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", scalar))
                .addInitializer(OnnxQuantizedTest.tensor("c", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Sub", "y", "x", "c").setName("subtract")).addOutput(valueInfo("y", scalar)));
        var source = original.program().source().orElseThrow();
        var root = source.structure();
        var use = root.children().getFirst();
        var children = new ArrayList<>(root.children());
        children.add(new ModelStructure(use.layer(), List.of(), use.attributes(), Optional.of(java.util.UUID.randomUUID()),
                use.stateUses(), use.anchor()));
        var tree = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var ambiguous = new Model.Source(source.computation(), tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        var model = Model.fromSource(ambiguous, original.state());
        var revision = ModelRevision.open(ModelPreparation.inference(model, original.state()));
        var id = use.useId().orElseThrow();
        assertFalse(revision.canChangeScalarOperand(id, "right"));
        assertThrows(IllegalArgumentException.class, () -> revision.withScalarOperand(id, "right", 3));
    }

    @Test void clipCanSplitTwoIdenticalBounds() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addInitializer(OnnxQuantizedTest.tensor("c", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Clip", "y", "x", "c", "c").setName("bounds")).addOutput(valueInfo("y", type));
        var revision = ModelRevision.open(read(graph));
        var id = use(revision, "bounds").useId().orElseThrow();
        var changed = reopen(revision.withScalarOperand(id, "upper", 3).build(true).artifact(), "limits");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            assertArrayEquals(new float[]{1, 3}, session.run(List.of(HostValue.floats(type.shape(), -7, 8)))
                    .getFirst().toFloatArray());
        }
    }

    @Test void mixedPrecisionPowerRetainsTheExponentDtype() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addInitializer(OnnxQuantizedTest.tensor("p", OnnxTensor.FLOAT64, Shape.scalar()).addDoubleData(1))
                .addNode(node("Pow", "y", "x", "p").setName("power")).addOutput(valueInfo("y", type));
        var revision = ModelRevision.open(read(graph));
        var id = use(revision, "power").useId().orElseThrow();
        assertTrue(revision.canChangeScalarOperand(id, "right"));
        var changed = reopen(revision.withScalarOperand(id, "right", 2).build(true).artifact(), "power");
        assertEquals(DataType.FLOAT64, changed.state().schema().entries().getFirst().descriptor().dataType());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            assertArrayEquals(new float[]{4, 9}, session.run(List.of(HostValue.floats(type.shape(), 2, 3)))
                    .getFirst().toFloatArray());
        }
    }

    @Test void changingOneScalarSplitsOnlyItsOwnUseAndPreservesTheOtherBytes() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addInitializer(OnnxQuantizedTest.tensor("offset", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Add", "a", "x", "offset").setName("first"))
                .addNode(node("Add", "b", "x", "offset").setName("second"))
                .addOutput(valueInfo("a", type)).addOutput(valueInfo("b", type));
        var original = read(graph);
        var revision = ModelRevision.open(original);
        var id = use(revision, "first").useId().orElseThrow();
        var shared = use(revision, "second").stateUses().getFirst().slot();
        assertEquals(1, original.state().schema().entries().size());
        assertTrue(revision.canChangeScalarOperand(id, "right"));
        assertFalse(revision.canChangeScalarOperand(id, "left"));
        assertThrows(IllegalArgumentException.class, () -> revision.withScalarOperand(id, "right", Double.NaN));
        var changed = reopen(revision.withScalarOperand(id, "right", 3.5).build(true).artifact(), "split");
        assertEquals(2, changed.state().schema().entries().size());
        assertEquals(-1L, original.state().data(shared).mismatch(changed.state().data(shared)));
        var edited = ModelRevision.open(changed);
        assertNotEquals(shared, use(edited, "first").stateUses().getFirst().slot());
        assertEquals(shared, use(edited, "second").stateUses().getFirst().slot());
        var next = reopen(edited.withScalarOperand(id, "right", 4).build(true).artifact(), "scalar");
        assertEquals(2, next.state().schema().entries().size());
        assertEquals(-1L, original.state().data(shared).mismatch(next.state().data(shared)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, changed, next)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var out = session.run(List.of(HostValue.floats(Shape.of(2), -1, 1)));
                    float value = artifact == original ? 1 : artifact == changed ? 3.5f : 4;
                    assertArrayEquals(new float[]{value - 1, value + 1}, out.getFirst().toFloatArray());
                    assertArrayEquals(new float[]{0, 2}, out.getLast().toFloatArray());
                }
            }
        }
        var publicInput = read(graph.addInput(valueInfo("offset", OnnxTensor.FLOAT32.descriptor(Shape.scalar()))));
        var defaults = ModelRevision.open(publicInput);
        var other = use(defaults, "first").useId().orElseThrow();
        assertFalse(defaults.canChangeScalarOperand(other, "right"));
        assertThrows(IllegalArgumentException.class, () -> defaults.withScalarOperand(other, "right", 1));
    }

    @ParameterizedTest @ValueSource(booleans = {false, true})
    void clipRetainsTheUpperOperandEvenWithTheLowerSlotOmitted(boolean lower) throws IOException {
        var type = OnnxTensor.FLOAT64.descriptor(Shape.of(3));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addInitializer(OnnxQuantizedTest.tensor("max", OnnxTensor.FLOAT64, Shape.scalar()).addDoubleData(5))
                .addNode(node("Clip", "y", "x", lower ? "min" : "", "max").setName("bounds"))
                .addOutput(valueInfo("y", type));
        if (lower) graph.addInitializer(OnnxQuantizedTest.tensor("min", OnnxTensor.FLOAT64, Shape.scalar()).addDoubleData(-4));
        var original = ModelRevision.open(read(graph));
        var id = use(original, "bounds").useId().orElseThrow();
        assertEquals(lower, original.canChangeScalarOperand(id, "lower"));
        assertTrue(original.canChangeScalarOperand(id, "upper"));
        double end = 2.00000000001;
        var edited = original.withScalarOperand(id, "upper", end);
        if (lower) edited = edited.withScalarOperand(id, "lower", -1.5);
        var changed = reopen(edited.build(true).artifact(), "clipped");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var out = session.run(List.of(HostValue.doubles(type.shape(), -7, 0, 10)));
            assertArrayEquals(new double[]{lower ? -1.5 : -7, 0, end}, out.getFirst().toDoubleArray());
        }
    }

    private static AttributeProto.Builder vector(String name, Long... values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INTS)
                .addAllInts(List.of(values));
    }

    @Test void imageRearrangementAndScanExposeOnlyTheirOuterPorts() throws Exception {
        var input = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 4, 1, 1));
        var image = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 2, 2));
        var row = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2, 2));
        var body = GraphProto.newBuilder().setName("body")
                .addInput(valueInfo("slice", row)).addOutput(valueInfo("next", row))
                .addNode(node("Add", "next", "slice", "offset"));
        var model = read(GraphProto.newBuilder().addInput(valueInfo("channels", input))
                .addInput(valueInfo("offset", row))
                .addNode(node("DepthToSpace", "image", "channels").setName("unpack")
                        .addAttribute(OnnxExport.integer("blocksize", 2)))
                .addNode(node("Scan", "pixels", "image").setName("rows")
                        .addAttribute(OnnxExport.integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setType(AttributeProto.AttributeType.GRAPH)
                                .setName("body").setG(body)))
                .addOutput(valueInfo("pixels", image)));
        var revision = ModelRevision.open(model);
        var unpack = use(revision, "unpack");
        assertEquals("2", unpack.attributes().get("blockSize"));
        assertEquals("BLOCK_FIRST", unpack.attributes().get("packing"));
        var rows = use(revision, "rows");
        assertEquals("RegionScan", rows.layer().kind());
        assertEquals(List.of("input/0", "capture/0"),
                rows.children().stream().map(child -> child.attributes().get("role")).toList());
        var saved = reopen(revision.withUseName(unpack.useId().orElseThrow(), "pixels").build(true).artifact(), "image");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(saved).compileInference()) {
            var out = session.run(List.of(HostValue.floats(input.shape(), 1, 2, 3, 4),
                    HostValue.floats(row.shape(), 10, 20, 30, 40)));
            assertArrayEquals(new float[]{11, 22, 33, 44}, out.getFirst().toFloatArray());
        }
    }

    @ParameterizedTest @ValueSource(strings = {"Conv", "ConvTranspose"})
    void groupedConvolutionsKeepTheirActualGeometryAndIndependentDataPorts(String kind) throws IOException {
        var input = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2, 4));
        var output = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2, kind.equals("Conv") ? 3 : 5));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", input)).addInput(valueInfo("y", input))
                .addInitializer(OnnxQuantizedTest.tensor("kernel", OnnxTensor.FLOAT32, Shape.of(2, 1, 2))
                        .addAllFloatData(List.of(1f, 2f, 3f, 4f)));
        for (String name : List.of("first", "second")) {
            graph.addNode(node(kind, name, "x", "kernel").setName(name).addAttribute(OnnxExport.integer("group", 2))
                    .addAttribute(vector("pads", 1L, 0L)).addAttribute(vector("dilations", 2L)))
                    .addOutput(valueInfo(name, output));
        }
        var original = read(graph);
        var revision = ModelRevision.open(original);
        var layer = use(revision, "second");
        assertEquals(kind.equals("Conv") ? "Conv" : "TransposedConvolution", layer.layer().kind());
        assertThrows(IllegalArgumentException.class,
                () -> revision.withConvolutionStride(layer.useId().orElseThrow(), 3));
        assertEquals(List.of("weight"), layer.stateUses().stream().map(ModelStructure.StateUse::role).toList());
        assertEquals("2", layer.attributes().get("groups"));
        assertEquals("[1, 0]", layer.attributes().get("pads"));
        assertEquals("[2]", layer.attributes().get("dilations"));
        var edited = reopen(revision.withOperand(layer.useId().orElseThrow(), 0, input(revision, 1))
                .build(true).artifact(), "spatial");
        var slot = layer.stateUses().getFirst().slot();
        assertEquals(-1L, original.state().data(slot).mismatch(edited.state().data(slot)));
        var x = HostValue.floats(input.shape(), 1, 2, 3, 4, 5, 6, 7, 8);
        var y = HostValue.floats(input.shape(), 0, 0, 0, 0, 0, 0, 0, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(edited).compileInference()) {
            var out = session.run(List.of(x, y));
            assertEquals(output, out.getFirst().descriptor());
            assertArrayEquals(kind.equals("Conv") ? new float[]{4, 7, 10, 24, 43, 50}
                    : new float[]{2, 5, 8, 6, 8, 18, 41, 48, 28, 32}, out.getFirst().toFloatArray());
            assertArrayEquals(new byte[out.getFirst().toByteArray().length], out.getLast().toByteArray());
        }
    }

    @Test void rewiringAnIndexedPoolChangesBothPortsAndPreservesTheSibling() throws IOException {
        var input = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 6));
        var output = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 3));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", input)).addInput(valueInfo("y", input))
                .addNode(node("MaxPool", "values", "x").setName("window").addOutput("ids")
                        .addAttribute(vector("kernel_shape", 2L)).addAttribute(vector("dilations", 2L))
                        .addAttribute(vector("strides", 2L)).addAttribute(OnnxExport.integer("ceil_mode", 1)))
                .addNode(node("GlobalAveragePool", "mean", "x").setName("other"))
                .addOutput(valueInfo("ids", OnnxTensor.INT64.descriptor(output.shape())))
                .addOutput(valueInfo("values", output))
                .addOutput(valueInfo("mean", OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 1))));
        var revision = ModelRevision.open(read(graph));
        var pool = use(revision, "window");
        assertEquals("true", pool.attributes().get("ceilMode"));
        assertEquals("2", pool.attributes().get("dilation/0"));
        var id = pool.useId().orElseThrow();
        var changed = reopen(revision.withUseName(id, "maxima").withOperand(id, 0, input(revision, 1))
                .build(true).artifact(), "pooled");
        assertEquals(pool.useId(), use(ModelRevision.open(changed), "maxima").useId());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var out = session.run(List.of(HostValue.floats(input.shape(), 1, 2, 3, 4, 5, 6),
                    HostValue.floats(input.shape(), 4, 0, 5, 0, 3, 0)));
            assertArrayEquals(new long[]{2, 2, 4}, out.get(0).toLongArray());
            assertArrayEquals(new float[]{5, 5, 3}, out.get(1).toFloatArray());
            assertArrayEquals(new float[]{3.5f}, out.get(2).toFloatArray());
        }
    }

    @Test void distinguishesAndEditsBothGeluFormsAndExplicitCast() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1));
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addNode(node("Gelu", "exact", "x").setName("a"))
                .addNode(node("Gelu", "approx", "x").setName("b").addAttribute(AttributeProto.newBuilder()
                        .setName("approximate").setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("tanh"))))
                .addNode(node("Cast", "widened", "x").setName("c").addAttribute(OnnxExport.integer("to", 11)))
                .addOutput(valueInfo("exact", type)).addOutput(valueInfo("approx", type))
                .addOutput(valueInfo("widened", OnnxTensor.FLOAT64.descriptor(Shape.of(1)))));
        var revision = ModelRevision.open(original);
        assertEquals("gelu", use(revision, "a").layer().kind());
        assertEquals("geluTanhApproximation", use(revision, "b").layer().kind());
        assertEquals("FLOAT64", use(revision, "c").attributes().get("targetType"));
        var changed = reopen(revision.withGeluApproximation(use(revision, "a").useId().orElseThrow(), true)
                .withGeluApproximation(use(revision, "b").useId().orElseThrow(), false)
                .withCastType(use(revision, "c").useId().orElseThrow(), DataType.INT32).build(true).artifact(), "edited");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, changed)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var results = session.run(List.of(HostValue.floats(Shape.of(1), 1)));
                    int exact = artifact == original ? 0 : 1;
                    assertEquals(0.84134475, results.get(exact).toFloatArray()[0], 1e-6);
                    assertEquals(0.84119199, results.get(1 - exact).toFloatArray()[0], 1e-6);
                    assertEquals(artifact == original ? DataType.FLOAT64 : DataType.INT32, results.getLast().descriptor().dataType());
                }
            }
        }
    }

    @Test void widensOnnxEluAlphaExactlyAndPreservesDoubleEdits() throws IOException {
        var type = OnnxTensor.FLOAT64.descriptor(Shape.of(1));
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addNode(node("Elu", "y", "x").setName("elu").addAttribute(AttributeProto.newBuilder()
                        .setName("alpha").setType(AttributeProto.AttributeType.FLOAT).setF(.1f)))
                .addOutput(valueInfo("y", type)));
        var revision = ModelRevision.open(original);
        var elu = use(revision, "elu");
        assertEquals((double) .1f, Double.parseDouble(elu.attributes().get("alpha")));
        var changed = reopen(revision.withActivationParameter(elu.useId().orElseThrow(), .1)
                .build(true).artifact(), "edited");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var artifact : List.of(original, changed)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var y = session.run(List.of(HostValue.doubles(Shape.of(1), -1))).getFirst();
                    assertEquals((artifact == original ? (double) .1f : .1) * Math.expm1(-1), y.toDoubleArray()[0], 1e-15);
                }
            }
        }
    }

    @Test void unitLeakyReluCanBeEditedWithoutChangingAPublicationOfItsInput() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1));
        var original = read(GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addNode(node("LeakyRelu", "y", "x").setName("slope").addAttribute(AttributeProto.newBuilder()
                        .setName("alpha").setType(AttributeProto.AttributeType.FLOAT).setF(1)))
                .addNode(node("Identity", "z", "y").setName("pass"))
                .addOutput(valueInfo("x", type)).addOutput(valueInfo("z", type)));
        var revision = ModelRevision.open(original);
        var changed = reopen(revision.withActivationParameter(use(revision, "slope").useId().orElseThrow(), .5)
                .build(true).artifact(), "slope");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var results = session.run(List.of(HostValue.floats(Shape.of(1), -2)));
            assertEquals(-2, results.getFirst().toFloatArray()[0]);
            assertEquals(-1, results.getLast().toFloatArray()[0]);
        }
    }

    @Test void reconnectsCompositeActivationsAtTheirInputAndEditsAxes() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type));
        String value = "x";
        for (var kind : List.of("Tanh", "Sigmoid", "LeakyRelu", "Softplus", "Softmax", "LogSoftmax")) {
            graph.addNode(node(kind, kind, value).setName(kind));
            value = kind;
        }
        var original = read(graph.addOutput(valueInfo(value, type)));
        var revision = ModelRevision.open(original);
        var plus = use(revision, "Softplus").useId().orElseThrow();
        var axis = use(revision, "Softmax").useId().orElseThrow();
        assertTrue(revision.canInsertBeforeUse(plus, 0));
        var changed = reopen(revision.withOperand(plus, 0, input(revision, 0)).withActivationAxis(axis, -2)
                .build(true).artifact(), "activations");
        assertEquals("-2", use(ModelRevision.open(changed), "Softmax").attributes().get("axis"));
    }

    private static GraphProto.Builder pair(String first, String second) {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type));
        for (var name : List.of(first, second).stream().distinct().toList())
            graph.addInitializer(OnnxQuantizedTest.tensor(name, OnnxTensor.FLOAT32, type.shape()).addFloatData(3));
        return graph.addNode(node("Gemm", "a", "x", first).setName("left"))
                .addNode(node("Gemm", "b", "x", second).setName("right"))
                .addOutput(valueInfo("a", type)).addOutput(valueInfo("b", type));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void retainsInitializerNamesAndSharesOnlyTheSameDeclaration(boolean shared) throws IOException {
        var name = shared ? "original" : "renamed";
        var original = read(pair("original", name));
        var revision = ModelRevision.open(original);
        var left = use(revision, "left");
        var right = use(revision, "right");
        var first = left.stateUses().getFirst().slot();
        var second = right.stateUses().getFirst().slot();
        assertEquals(shared, first.equals(second));
        assertEquals("weight", right.stateUses().getFirst().role());
        assertEquals(name, right.attributes().get("stateName/weight"));
        assertEquals(-1L, original.state().data(first).mismatch(original.state().data(second)));
        var owner = revision.authoredSource().orElseThrow().stateSlots().get(second);
        var reduced = reopen(revision.withoutUse(left.useId().orElseThrow()).build(true).artifact(), "reduced");
        assertEquals(1, reduced.state().schema().entries().size());
        assertEquals(owner, reduced.program().source().orElseThrow().stateSlots().get(second));
        assertEquals(-1L, original.state().data(second).mismatch(reduced.state().data(second)));
        var file = directory.resolve("export.onnx");
        Onnx.write(file, reduced);
        assertEquals(name, ModelProto.parseFrom(Files.readAllBytes(file)).getGraph().getInitializer(0).getName());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reduced).compileInference()) {
            var results = session.run(List.of(HostValue.floats(Shape.of(1, 1), 2)));
            assertEquals(2, results.getFirst().toFloatArray()[0]);
            assertEquals(6, results.getLast().toFloatArray()[0]);
        }
    }

    @Test void replacingAnImportedBlockDoesNotReuseTheOldInitializerLabel() throws IOException {
        var before = read(pair("old", "old").removeNode(1).removeOutput(1));
        var after = read(pair("new", "new").removeNode(1).removeOutput(1));
        var original = ModelRevision.open(before);
        var empty = reopen(original.withoutUse(use(original, "left").useId().orElseThrow())
                .build(true).artifact(), "empty");
        assertTrue(empty.state().schema().entries().isEmpty());
        var block = Model.fromSource(after.program().source().orElseThrow(), after.state());
        var changed = ModelRevision.open(empty).withBlockAtPublication(0, "fresh", block, 0, List.of());
        var file = directory.resolve("replaced.onnx");
        Onnx.write(file, reopen(changed.build(true).artifact(), "fresh"));
        assertEquals("new", ModelProto.parseFrom(Files.readAllBytes(file)).getGraph().getInitializer(0).getName());
    }

    @Test void dimensionSymbolsDoNotRenameInitializers() throws IOException {
        var graph = pair("N", "N");
        graph.getInputBuilder(0).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        for (var output : graph.getOutputBuilderList())
            output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var file = directory.resolve("symbol.onnx");
        Onnx.write(file, read(graph));
        assertEquals("N", ModelProto.parseFrom(Files.readAllBytes(file)).getGraph().getInitializer(0).getName());
    }

    @Test void aPublishedInitializerReusesItsOwnOutputName() throws IOException {
        var graph = pair("W", "W").addOutput(valueInfo("W", OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1))));
        var file = directory.resolve("published.onnx");
        Onnx.write(file, read(graph));
        var exported = ModelProto.parseFrom(Files.readAllBytes(file)).getGraph();
        assertEquals("W", exported.getInitializer(0).getName());
        assertTrue(exported.getNodeList().stream().noneMatch(node -> node.getOutputList().contains("W")));
    }

    @Test void publicDefaultsRetainTheirPositionsAndWeightsOverrideOneCallOnly() throws IOException {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1));
        var scalar = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var graph = pair("matrix", "matrix").clearInput()
                .addInput(valueInfo("unused", scalar)).addInput(valueInfo("x", type)).addInput(valueInfo("matrix", type))
                .addInitializer(OnnxQuantizedTest.tensor("unused", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(7))
                .addOutput(valueInfo("x", type));
        var original = read(graph);
        assertEquals(List.of(0, 2), original.program().inputDefaults().stream().map(ModelProgram.InputDefault::position).toList());
        var revision = ModelRevision.open(original);
        var reduced = reopen(revision.withoutUse(use(revision, "left").useId().orElseThrow()).build(true).artifact(), "b");
        assertEquals(original.program().inputDefaults(), reduced.program().inputDefaults());
        var last = ModelRevision.open(reduced);
        var detached = reopen(last.withoutUse(use(last, "right").useId().orElseThrow()).build(true).artifact(), "c");
        assertEquals(original.program().inputDefaults(), detached.program().inputDefaults());
        var x = List.of(HostValue.floats(type.shape(), 2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(reduced).compileInference()) {
            assertEquals(6, session.run(x).get(1).toFloatArray()[0]);
            var overridden = session.run(x, Map.of("matrix", HostValue.floats(type.shape(), 5)));
            assertEquals(10, overridden.get(1).toFloatArray()[0]);
            assertEquals(2, overridden.getLast().toFloatArray()[0]);
            assertEquals(6, session.run(x).get(1).toFloatArray()[0]);
        }
    }

    @ParameterizedTest @ValueSource(strings = {"xla", "iree"})
    void bindsDoubleDigitInitializerSlotsToTheirOriginalBranches(String backend) throws Exception {
        var matrix = Shape.of(1, 1);
        var type = OnnxTensor.FLOAT32;
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type.descriptor(matrix)));
        for (int i = 0; i < 11; i++) {
            graph.addInitializer(OnnxQuantizedTest.tensor("w" + i, type, matrix).addFloatData(i + 1))
                    .addNode(node("Gemm", "y" + i, "x", "w" + i).setName("branch" + i))
                    .addOutput(valueInfo("y" + i, type.descriptor(matrix)));
        }
        var original = read(graph);
        var revision = ModelRevision.open(original);
        assertEquals(11, revision.convertibleBuffers().size());
        var weight = use(revision, "branch10").stateUses().getFirst().slot();
        var promoted = reopen(revision.withParameters(Map.of(weight, true)).build(true).artifact(), "promoted");
        assertEquals(List.of(weight), promoted.program().source().orElseThrow().trainableParameters());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(original, promoted)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var values = session.run(List.of(HostValue.floats(matrix, 2)));
                    for (int i = 0; i < 11; i++)
                        assertArrayEquals(new float[]{2 * (i + 1)}, values.get(i).toFloatArray());
                }
            }
        }
    }

    @Test void retainsNativeExpAndLogBlocksAfterReopening() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().addInput(valueInfo("x", type))
                .addNode(node("Exp", "e", "x").setName("exponential"))
                .addNode(node("Log", "y", "e").setName("logarithm"))
                .addOutput(valueInfo("y", type));
        var revision = ModelRevision.open(read(graph));
        var exp = use(revision, "exponential");
        assertEquals("Exp", exp.layer().kind());
        assertEquals("Log", use(revision, "logarithm").layer().kind());
        var changed = reopen(revision.withPublication(0, exp.anchor().orElseThrow()).build(true).artifact(), "exp");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(changed).compileInference()) {
            var input = HostValue.floats(Shape.of(2), 0, 1);
            assertArrayEquals(new float[]{1, (float) Math.E}, session.run(List.of(input)).getFirst().toFloatArray(), 1e-6f);
        }
    }

    private ModelArtifact gemm() throws IOException {
        var path = directory.resolve("gemm.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            Files.copy(stream, path);
        }
        var original = Onnx.read(path);
        Files.delete(path);
        return reopen(original, "a");
    }

    private static ModelStructure.Anchor input(ModelRevision revision, int index) {
        var source = revision.authoredSource().orElseThrow();
        return new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(index).graphInputIndex()));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsGemmAtItsDataBoundaryWithoutFoldingScalesIntoWeights(String provider) throws IOException {
        var original = gemm();
        var revision = ModelRevision.open(original);
        var linear = use(revision, "linear");
        var activation = use(revision, "activation");
        assertEquals("Gemm", linear.layer().kind());
        assertFalse(revision.canChangeScalarOperand(linear.useId().orElseThrow(), "alpha"));
        assertThrows(IllegalArgumentException.class, () ->
                revision.withScalarOperand(linear.useId().orElseThrow(), "alpha", 1));
        assertEquals("2.0", linear.attributes().get("alpha"));
        assertEquals("0.5", linear.attributes().get("beta"));
        assertEquals("true", linear.attributes().get("transB"));
        assertEquals(List.of("weight", "bias"), linear.stateUses().stream().map(ModelStructure.StateUse::role).toList());
        assertEquals(List.of("Gemm", "ReLU"), revision.definition().children().stream()
                .map(child -> child.layer().kind()).filter(kind -> !kind.startsWith("Scope")).toList());
        var id = linear.useId().orElseThrow();
        var relu = activation.useId().orElseThrow();
        assertTrue(revision.canInsertBeforeUse(id, 0));
        assertEquals(List.of(0, 1, 2), revision.editablePublications());
        assertThrows(IllegalArgumentException.class, () -> revision.withOperand(relu, 0, activation.anchor().orElseThrow()));
        assertThrows(IllegalArgumentException.class, () -> revision.withOperand(id, 0, input(revision, 1)));
        assertFalse(Files.exists(directory.resolve("b.synmodel")));

        var data = linear.layer().inputs().getFirst();
        var added = revision.withUseName(relu, "rectify").withDataInput("other", data);
        var tanh = Model.builder().inputExact(data).tanh().build();
        var changed = added.withOperand(id, 0, input(added, 2))
                .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of()).build(true).artifact();
        var edited = reopen(changed, "b");
        var reopened = ModelRevision.open(edited);
        assertEquals(List.of("linear", "rectify"), edited.program().annotations().orElseThrow().nodes().values()
                .stream().map(node -> node.name()).toList());
        assertEquals(id, use(reopened, "linear").useId().orElseThrow());
        assertEquals(relu, use(reopened, "rectify").useId().orElseThrow());
        assertEquals(List.of("features/čísla", "state_1", "other"), edited.program().inputNames());
        assertEquals(List.of("activated", "scores", "state_1"), edited.program().outputNames());
        assertEquals(original.state().schema(), edited.state().schema());
        for (var entry : original.state().schema().entries())
            assertEquals(-1L, original.state().data(entry.name()).mismatch(edited.state().data(entry.name())));
        var duplicate = reopen(revision.withPublication(0, linear.anchor().orElseThrow()).build(true).artifact(), "c");
        assertEquals(original.program().outputNames(), duplicate.program().outputNames());
        var retained = duplicate.program().annotations().orElseThrow();
        assertTrue(retained.exportGraph().isPresent());
        retained.check(duplicate.program().inference().graph().graph());
        var restored = ModelRevision.open(duplicate).withPublication(0, use(ModelRevision.open(duplicate), "activation")
                .anchor().orElseThrow()).build(true).artifact();
        assertEquals(original.program().annotations().orElseThrow().nodes(), restored.program().annotations().orElseThrow().nodes());
        var first = HostValue.floats(Shape.of(1, 3), 1, 0, 0);
        var other = HostValue.floats(Shape.of(1, 3), -1, 0, 0);
        var side = HostValue.floats(Shape.scalar(), 7);
        float t = (float) Math.tanh(1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            try (var session = Execution.on(runtime).load(edited).compileInference()) {
                for (var x : List.of(first, other)) {
                    var results = session.run(List.of(x, side, other));
                    assertArrayEquals(new float[]{0, 1.5f + 2 * t}, results.getFirst().toFloatArray(), 1e-5f);
                    assertArrayEquals(new float[]{-1 - 2 * t, 1.5f + 2 * t}, results.get(1).toFloatArray(), 1e-5f);
                    assertEquals(7, results.getLast().toFloatArray()[0]);
                }
            }
            try (var session = Execution.on(runtime).load(duplicate).compileInference()) {
                var results = session.run(List.of(first, side));
                assertArrayEquals(new float[]{1, -.5f}, results.getFirst().toFloatArray());
                assertArrayEquals(results.getFirst().toFloatArray(), results.get(1).toFloatArray());
                assertEquals(7, results.getLast().toFloatArray()[0]);
            }
        }
    }

    @Test void refusesAnUnverifiedGemmInletEvenWithTheRightDescriptor() throws IOException {
        var original = gemm();
        var revision = ModelRevision.open(original);
        var source = revision.authoredSource().orElseThrow();
        var root = source.structure();
        var block = root.children().getFirst();
        var inlet = block.children().getFirst();
        var invalid = new ModelStructure(inlet.layer(), inlet.children(), inlet.attributes(), inlet.useId(),
                inlet.stateUses(), Optional.of(input(revision, 0)));
        var children = new ArrayList<>(root.children());
        children.set(0, new ModelStructure(block.layer(), List.of(invalid), block.attributes(), block.useId(),
                block.stateUses(), block.anchor()));
        var tree = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var damaged = new Model.Source(source.computation(), tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        var model = Model.fromSource(damaged, original.state());
        var draft = ModelRevision.open(ModelPreparation.inference(model, original.state()));
        var id = block.useId().orElseThrow();
        assertFalse(draft.canInsertBeforeUse(id, 0));
        assertThrows(IllegalArgumentException.class, () -> draft.withOperand(id, 0, input(draft, 0)));
    }

    @Test void leavesTrainingInfoInChargeOfItsInferenceAndAlgorithm() throws Exception {
        var file = directory.resolve("training.onnx");
        var model = relu().addTrainingInfo(TrainingInfoProto.newBuilder()
                .setAlgorithm(GraphProto.newBuilder().setName("step")));
        Files.write(file, model.build().toByteArray());
        var program = reopen(Onnx.read(file), "training").program();
        assertTrue(program.source().isEmpty());
        assertEquals("step", program.statefulTraining().orElseThrow().algorithms().getFirst().name());
    }
}
