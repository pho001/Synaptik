package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class OnnxTest {
    @TempDir Path directory;

    @ParameterizedTest(name = "{displayName} [{0}]")
    @ValueSource(strings = {"xla", "iree"})
    void preservesNamedGemmAndReluAcrossBothFormats(String provider) throws Exception {
        var original = Onnx.read(fixture());
        var loaded = saveAndLoad(original, "first.synmodel");
        var reopened = saveAndLoad(loaded, "second.synmodel");
        var inputNames = List.of("features/čísla", "state_1");
        var outputNames = List.of("activated", "scores", "state_1");
        for (var model : List.of(original, loaded, reopened)) {
            assertEquals(inputNames, model.program().inputNames());
            assertEquals(outputNames, model.program().outputNames());
            assertEquals(List.of("linear", "activation"), model.program().annotations().orElseThrow()
                    .nodes().values().stream().map(node -> node.name()).toList());
            assertEquals(2, model.state().schema().entries().size());
            assertBuffer(model, "onnx/initializer_0", HostValue.floats(Shape.of(2, 3), 1, 2, 3, -1, -2, -3));
            assertBuffer(model, "onnx/initializer_1", HostValue.floats(Shape.of(2), -2, 3));
        }

        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, reopened);
        var encoded = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertEquals(8, encoded.getIrVersion());
        assertEquals(17, encoded.getOpsetImport(0).getVersion());
        var graph = encoded.getGraph();
        assertEquals(inputNames, graph.getInputList().stream().map(ValueInfoProto::getName).toList());
        assertEquals(outputNames, graph.getOutputList().stream().map(ValueInfoProto::getName).toList());
        assertTrue(graph.getInitializerList().stream().noneMatch(tensor -> inputNames.contains(tensor.getName())));
        var roundTrip = Onnx.read(exported);
        assertEquals(inputNames, roundTrip.program().inputNames());
        assertEquals(outputNames, roundTrip.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(original, loaded, reopened, roundTrip)) {
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    assertGemmOutputs(session.run(List.of(HostValue.floats(Shape.of(1, 3), 1, 0, 0),
                            HostValue.floats(Shape.scalar(), 7))), new float[]{1, 0}, new float[]{1, -0.5f}, 7);
                    assertGemmOutputs(session.run(List.of(HostValue.floats(Shape.of(1, 3), 0, 1, -1),
                            HostValue.floats(Shape.scalar(), -4))), new float[]{0, 3.5f}, new float[]{-3, 3.5f}, -4);
                }
            }
        }
    }

    private static void assertGemmOutputs(List<HostValue> outputs, float[] activated, float[] scores, float side) {
        assertEquals(3, outputs.size());
        assertEquals(Shape.of(1, 2), outputs.get(0).descriptor().shape());
        assertEquals(Shape.of(1, 2), outputs.get(1).descriptor().shape());
        assertEquals(Shape.scalar(), outputs.get(2).descriptor().shape());
        assertArrayEquals(activated, outputs.get(0).toFloatArray());
        assertArrayEquals(scores, outputs.get(1).toFloatArray());
        assertArrayEquals(new float[]{side}, outputs.get(2).toFloatArray());
    }

    @ParameterizedTest(name = "{displayName} [{0}]")
    @ValueSource(strings = {"xla", "iree"})
    void preservesOverridableGemmBiasAfterTwoNativeSaves(String provider) throws Exception {
        var path = fixture();
        var source = ModelProto.parseFrom(Files.readAllBytes(path)).toBuilder();
        source.getGraphBuilder().addInput(1, floatPort("bias", 2));
        Files.write(path, source.build().toByteArray());
        var loaded = saveAndLoad(Onnx.read(path), "first.synmodel");
        var reopened = saveAndLoad(loaded, "second.synmodel");
        assertEquals(List.of("features/čísla", "state_1"), reopened.program().inputNames());
        var defaults = reopened.program().inputDefaults();
        assertEquals(1, defaults.size());
        assertEquals("bias", defaults.getFirst().name());
        assertEquals(1, defaults.getFirst().position());
        var inputs = List.of(HostValue.floats(Shape.of(1, 3), 1, 0, 0), HostValue.floats(Shape.scalar(), 7));
        var override = Map.of("bias", HostValue.floats(Shape.of(2), 2, -2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            assertArrayEquals(new float[]{1, -0.5f}, session.run(inputs).get(1).toFloatArray());
            assertArrayEquals(new float[]{3, -3}, session.run(inputs, override).get(1).toFloatArray());
            assertArrayEquals(new float[]{1, -0.5f}, session.run(inputs).get(1).toFloatArray());
        }
    }

    @ParameterizedTest(name = "{displayName} [{0}]")
    @ValueSource(strings = {"xla", "iree"})
    void identityAndDefaultDropoutBothPassThroughTheirInput(String provider) throws Exception {
        var input = HostValue.floats(Shape.of(4), -2, 0, 0.5f, 3);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var op : List.of("Identity", "Dropout")) {
                var graph = GraphProto.newBuilder().setName("passthrough")
                        .addInput(floatPort("x", 4)).addOutput(floatPort("y", 4))
                        .addNode(NodeProto.newBuilder().setName("layer").setOpType(op).addInput("x").addOutput("y"));
                var path = directory.resolve(op + ".onnx");
                Files.write(path, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                        .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
                var original = Onnx.read(path);
                var loaded = saveAndLoad(original, op + ".synmodel");
                var again = saveAndLoad(loaded, op + "-again.synmodel");
                for (var model : List.of(original, loaded, again)) {
                    var revision = ModelRevision.open(model);
                    var layer = revision.definition().children().getFirst();
                    var dropout = op.equals("Dropout");
                    assertEquals(dropout ? "Dropout" : "identity", layer.layer().kind());
                    assertEquals(dropout ? "0.5" : null, layer.attributes().get("probability"));
                    assertTrue(model.state().schema().entries().isEmpty());
                    assertTrue(model.program().source().orElseThrow().modeInputIndex().isEmpty());
                    var id = layer.useId().orElseThrow();
                    assertFalse(revision.canChangeDropoutProbability(id));
                    assertThrows(IllegalArgumentException.class, () -> revision.withDropoutProbability(id, .25));
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var output = session.run(List.of(input)).getFirst();
                        assertEquals(input.descriptor(), output.descriptor(), op);
                        assertArrayEquals(input.toByteArray(), output.toByteArray(), op);
                    }
                }
            }
        }
    }

    private ModelArtifact saveAndLoad(ModelArtifact model, String name) throws IOException {
        var path = directory.resolve(name);
        Artifacts.save(path, model);
        return Artifacts.load(path);
    }

    private static void assertBuffer(ModelArtifact model, String name, HostValue expected) {
        var entry = model.state().schema().entry(name);
        assertEquals(StateRole.BUFFER, entry.role());
        assertEquals(expected.descriptor(), entry.descriptor());
        assertEquals(-1L, expected.data().mismatch(model.state().data(name)), name);
    }

    @Test void projectsImportedTrainingForInferenceAndResumesUpdatedWeights() throws Exception {
        var original = importAdd(true);
        var prediction = directory.resolve("prediction.synmodel");
        var updated = directory.resolve("updated.synmodel");
        var input = List.of(HostValue.floats(Shape.of(2), 2, 3));
        assertEquals("external_update",
                original.program().statefulTraining().orElseThrow().algorithms().getFirst().name());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(original).compileInference()) {
                session.save(prediction);
            }
            assertTrue(Artifacts.load(prediction).program().statefulTraining().isEmpty());
            try (var session = execution.load(prediction).compileInference()) {
                assertArrayEquals(new float[]{3, 4}, session.run(input).getFirst().toFloatArray());
            }
            try (var session = execution.statefulTraining(original)) {
                session.step(0, input);
                Artifacts.save(updated, session.artifact());
            }
            var trained = Artifacts.load(updated);
            try (var resumed = execution.statefulTraining(trained)) {
                assertArrayEquals(new float[]{9, 10}, resumed.predict(input).getFirst().toFloatArray());
                resumed.step(0, input);
                assertArrayEquals(new float[]{15, 16}, resumed.predict(input).getFirst().toFloatArray());
            }
            try (var inference = execution.load(trained).compileInference()) {
                inference.save(prediction);
            }
            var projected = Artifacts.load(prediction);
            assertTrue(projected.program().statefulTraining().isEmpty());
            try (var inference = execution.load(projected).compileInference()) {
                assertArrayEquals(new float[]{9, 10}, inference.run(input).getFirst().toFloatArray());
            }
        }
    }

    @Test void nativeCopiesPreserveRestoredWeightsSpecializationAndPublicNames() throws Exception {
        var original = importAdd(false);
        var shape = ((ValueType.Tensor) original.program().inputTypes().getFirst()).descriptor().shape();
        var axis = assertInstanceOf(DynamicDimension.class, shape.dimension(0));
        var bindings = new ShapeBindings(Map.of(axis, 2L));
        var changed = directory.resolve("changed.synmodel");
        var restored = directory.resolve("restored.synmodel");
        var specialized = directory.resolve("specialized.synmodel");
        var name = original.state().schema().entries().getFirst().name();
        var replacement = StateSnapshot.of(original.state().schema(),
                Map.of(name, HostValue.floats(Shape.scalar(), 7).toByteArray()));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(original).constrainShapes(bindings).compileInference()) {
                session.restore(replacement);
                session.save(changed);
                session.restore(original.state());
                session.save(restored);
            }
            var input = List.of(HostValue.floats(Shape.of(2), 2, 3));
            try (var session = execution.load(changed).compileInference()) {
                assertArrayEquals(new float[]{9, 10}, session.run(input).getFirst().toFloatArray());
            }
            try (var session = execution.load(restored).compileInference()) {
                assertArrayEquals(new float[]{3, 4}, session.run(input).getFirst().toFloatArray());
            }
            try (var session = execution.load(original).shapes(bindings).compileInference()) {
                session.save(specialized);
            }
        }
        assertEquals(bindings.dimensions(), Artifacts.load(specialized).program().dimensions());
        var relabeled = directory.resolve("relabeled.synmodel");
        var renamed = original.program().withPortNames(List.of("new_features"), original.program().outputNames());
        Artifacts.save(relabeled, new ModelArtifact(renamed, original.state(), original.storedValues()));
        assertEquals(List.of("new_features"), Artifacts.load(relabeled).program().inputNames());
    }

    private ModelArtifact importAdd(boolean trainable) throws IOException {
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("items")));
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input.add(weight))).withInputs(List.of(input, weight)),
                schema, Map.of("weight", weight), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("features"), List.of("prediction"));
        if (trainable) {
            var next = weight.add(ScalarValue.float32(6));
            var step = StatefulTraining.capture(schema, Map.of(program.inputNames().getFirst(), input),
                    Map.of("weight", weight), Map.of("training_output", next), Map.of("weight", next));
            var initialize = StatefulTraining.capture(schema, Map.of(), Map.of("weight", weight), Map.of(),
                    Map.of("weight", Tensor.scalar(ScalarValue.float32(1))));
            program = program.withStatefulTraining(new StatefulTraining(schema, Map.of(),
                    List.of(new StatefulTraining.Algorithm("external_update", Optional.of(initialize), Optional.of(step)))));
        }
        var state = StateSnapshot.of(schema, Map.of("weight", HostValue.floats(Shape.scalar(), 1).toByteArray()));
        var onnx = directory.resolve("add.onnx");
        Onnx.write(onnx, new ModelArtifact(program, state));
        return Onnx.read(onnx);
    }

    @Test void reportsUnsupportedOperatorAndRejectsContradictoryExternalWeights() throws Exception {
        var proto = ModelProto.parseFrom(Files.readAllBytes(fixture()));
        var graph = proto.getGraph().toBuilder();
        graph.setNode(1, graph.getNode(1).toBuilder().setOpType("UnregisteredOperator"));
        var file = directory.resolve("unsupported.onnx");
        Files.write(file, proto.toBuilder().setGraph(graph).build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(failure.getMessage().contains("node #1 (activation) UnregisteredOperator"), failure::getMessage);
        assertEquals(failure.getMessage(), assertThrows(IOException.class,
                () -> Onnx.readWithBatchDiagnostics(file, true)).getMessage());

        graph.setInitializer(0, graph.getInitializer(0).toBuilder()
                .setDataLocation(TensorProto.DataLocation.EXTERNAL));
        Files.write(file, proto.toBuilder().setGraph(graph).build().toByteArray());
        var external = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(external.getMessage().contains("Inline or unsupported payload fields contradict external data"), external::getMessage);
    }

    @Test void typedImportBuildsNativeNodesAndExportsTheEditedGraph() throws Exception {
        var original = directory.resolve("sub.onnx");
        double bias = 1.0 + Math.scalb(1.0, -40);
        var graph = GraphProto.newBuilder().setName("double_sub")
                .addInput(port("x", OnnxTensor.FLOAT64, 2)).addOutput(port("difference", OnnxTensor.FLOAT64, 2))
                .addInitializer(TensorProto.newBuilder().setName("bias").setDataType(OnnxTensor.FLOAT64.number)
                        .addDims(2).addDoubleData(bias).addDoubleData(-3.0))
                .addNode(NodeProto.newBuilder().setOpType("Sub").addInput("x").addInput("bias").addOutput("difference"));
        var file = ModelProto.newBuilder().setIrVersion(8).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .setGraph(graph).build().toByteArray();
        Files.write(original, file);
        var saved = directory.resolve("sub.synmodel");
        Artifacts.save(saved, Onnx.read(original));
        var model = Artifacts.load(saved);
        var captured = model.program().inference().graph().graph();
        var node = assertInstanceOf(GraphOperation.Primitive.class, captured.nodes().getFirst().operation());
        assertInstanceOf(Operation.Sub.class, node.operation());
        assertEquals(bias, model.state().data("onnx/initializer_0").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));

        var revision = ModelRevision.open(model);
        var input = revision.authoredSource().orElseThrow().graph().inputs().getFirst();
        var edited = revision.withPublication(0, new ModelStructure.Anchor(List.of(), input)).build(true).artifact();
        var destination = directory.resolve("edited.onnx");
        Onnx.write(destination, edited);
        var result = ModelProto.parseFrom(Files.readAllBytes(destination)).getGraph();
        assertEquals("difference", result.getOutput(0).getName());
        var alias = result.getNodeList().getLast();
        assertEquals("Identity", alias.getOpType());
        assertEquals(List.of("x"), alias.getInputList());
        assertEquals(List.of("difference"), alias.getOutputList());
        assertArrayEquals(file, Files.readAllBytes(original));
    }

    @Test void importsOpset3GroupedDilatedConvWithBiasAndAsymmetricPadding() throws Exception {
        var path = directory.resolve("legacy-conv.onnx");
        var graph = GraphProto.newBuilder().setName("legacy_conv")
                .addInput(floatPort("x", 1, 2, 5)).addInput(floatPort("w", 2, 1, 2)).addInput(floatPort("b", 2))
                .addOutput(floatPort("y", 1, 2, 2))
                .addInitializer(TensorProto.newBuilder().setName("w").setDataType(OnnxTensor.FLOAT32.number)
                        .addAllDims(List.of(2L, 1L, 2L)).addAllFloatData(List.of(1f, 2f, 3f, 4f)))
                .addInitializer(TensorProto.newBuilder().setName("b").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(2).addAllFloatData(List.of(1f, 2f)))
                .addNode(NodeProto.newBuilder().setOpType("Conv").addInput("x").addInput("w").addInput("b").addOutput("y")
                        .addAttribute(intAttribute("group", 2)).addAttribute(ints("strides", 2))
                        .addAttribute(ints("pads", 1, 0)).addAttribute(ints("dilations", 2)));
        var model = ModelProto.newBuilder().setIrVersion(3).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(3))
                .setGraph(graph);
        Files.write(path, model.build().toByteArray());
        var imported = Onnx.read(path);
        assertEquals(List.of("x"), imported.program().inputNames());
        assertEquals(2, imported.state().schema().entries().size());
        var output = directory.resolve("conv-export.onnx");
        Onnx.write(output, imported);
        var restored = Onnx.read(output);
        assertEquals(imported.program().portNames(), restored.program().portNames());
        assertEquals(imported.state().schema(), restored.state().schema());
        assertEquals(imported.program().inference().graph().graph().nodes().size(),
                restored.program().inference().graph().graph().nodes().size());
    }

    @Test void reshapeCopiesTheSymbolicBatchAndInfersTheOtherExtent() throws Exception {
        var path = directory.resolve("reshape.onnx");
        var x = floatPort("x", 1, 2, 3);
        var y = floatPort("y", 1, 6);
        for (var port : List.of(x, y))
            port.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("batch");
        var graph = GraphProto.newBuilder().setName("reshape").addInput(x).addOutput(y)
                .addNode(NodeProto.newBuilder().setOpType("Constant").addOutput("shape")
                        .addAttribute(ints("value_ints", 0, -1)))
                .addNode(NodeProto.newBuilder().setOpType("Reshape").addInput("x").addInput("shape").addOutput("y"));
        var document = ModelProto.newBuilder().setIrVersion(8).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .setGraph(graph).build();
        Files.write(path, document.toByteArray());
        var model = Onnx.read(path);
        assertTrue(model.state().schema().entries().isEmpty());
        var exported = directory.resolve("reshape-export.onnx");
        Onnx.write(exported, model);
        var nativeAgain = Onnx.read(exported);
        assertEquals(model.program().inference().graph().graph().values(), nativeAgain.program().inference().graph().graph().values());
        var exportedGraph = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertTrue(exportedGraph.getNodeList().stream().anyMatch(node -> node.getOpType().equals("Shape")));
        assertEquals(List.of(-1L), exportedGraph.getInitializer(0).getInt64DataList());
    }

    @Test void roundTripsShapeOfASymbolicBatchThroughANativeArtifact() throws Exception {
        var input = floatPort("inputs", 1, 96, 57);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("batch");
        var graph = GraphProto.newBuilder().setName("dynamic_shape").addInput(input)
                .addOutput(port("batch_size", OnnxTensor.INT64, 1))
                .addOutput(port("elements", OnnxTensor.INT64))
                .addOutput(input.clone().setName("reshaped"))
                .addNode(NodeProto.newBuilder().setName("functional_1/lstm_3/Shape")
                        .setOpType("Shape").addInput("inputs").addOutput("batch_size")
                        .addAttribute(intAttribute("start", -3)).addAttribute(intAttribute("end", -2)))
                .addNode(NodeProto.newBuilder().setOpType("Size").addInput("inputs").addOutput("elements"))
                .addNode(NodeProto.newBuilder().setOpType("Shape").addInput("inputs").addOutput("dims"))
                .addNode(NodeProto.newBuilder().setOpType("Reshape").addInput("inputs").addInput("dims").addOutput("reshaped"));
        var path = directory.resolve("dynamic-shape.onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).setGraph(graph).build().toByteArray());
        var saved = directory.resolve("shape.synmodel");
        Artifacts.save(saved, Onnx.read(path));
        var artifact = Artifacts.load(saved);
        var nativeGraph = artifact.program().inference().graph().graph();
        assertEquals(List.of("inputs"), artifact.program().portNames().orElseThrow().inputs());
        assertEquals(List.of("batch_size", "elements", "reshaped"), artifact.program().portNames().orElseThrow().outputs());
        var op = assertInstanceOf(GraphOperation.Primitive.class, nativeGraph.nodes().getFirst().operation()).operation();
        assertEquals(new IndexOperation.ShapeOf(0, 1), op);
        Onnx.write(path, artifact);
        assertEquals(nativeGraph.nodes(), Onnx.read(path).program().inference().graph().graph().nodes());
    }

    @Test void reshapeCanInferAndMoveAnUncopiedSymbolicExtent() throws Exception {
        var input = floatPort("x", 1, 1, 4);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("batch");
        var output = floatPort("y", 1, 1, 4);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).setDimParam("batch");
        var graph = GraphProto.newBuilder().setName("move_batch").addInput(input).addOutput(output)
                .addInitializer(TensorProto.newBuilder().setName("dims").setDataType(OnnxTensor.INT64.number)
                        .addDims(3).addAllInt64Data(List.of(1L, -1L, 4L)))
                .addNode(NodeProto.newBuilder().setOpType("Reshape").addInput("x").addInput("dims").addOutput("y"));
        var path = directory.resolve("move-batch.onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).setGraph(graph).build().toByteArray());
        var model = Onnx.read(path);
        assertTrue(model.state().schema().entries().isEmpty());
        Onnx.write(path, model);
        assertEquals(model.program().inference().graph().graph().values(),
                Onnx.read(path).program().inference().graph().graph().values());
    }

    @Test void preservesNativeDerivedSpatialExtentsThroughOnnxExport() throws Exception {
        var path = directory.resolve("dynamic-spatial.onnx");
        var input = floatPort("x", 1, 1, 1);
        var output = floatPort("y", 1, 1, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("width");
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(2).setDimParam("downsampled");
        var graph = GraphProto.newBuilder().setName("dynamic_spatial").addInput(input).addOutput(output)
                .addInitializer(TensorProto.newBuilder().setName("weights").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(1).addDims(1).addDims(3).addAllFloatData(List.of(1f, 0f, 1f)))
                .addNode(NodeProto.newBuilder().setOpType("Conv").addInput("x").addInput("weights").addOutput("y")
                        .addAttribute(ints("strides", 2)));
        Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).setGraph(graph).build().toByteArray());
        var model = Onnx.read(path);
        var captured = model.program().inference().graph();
        assertInstanceOf(ExpressionDimension.class, captured.graph().value(captured.forwardOutputs().getFirst())
                .descriptor().shape().dimension(2));
        var exported = directory.resolve("dynamic-spatial-export.onnx");
        Onnx.write(exported, model);
        var restored = Onnx.read(exported).program().inference().graph();
        assertEquals(captured.graph().value(captured.forwardOutputs().getFirst()).descriptor(),
                restored.graph().value(restored.forwardOutputs().getFirst()).descriptor());
    }

    @Test void preservesDynamicBatchAxesAndChecksOutputConstraints() throws Exception {
        var file = fixture();
        var model = ModelProto.parseFrom(Files.readAllBytes(file)).toBuilder();
        var graph = model.getGraphBuilder();
        var inputShape = graph.getInputBuilder(0).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        var reluShape = graph.getOutputBuilder(0).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        var scoreShape = graph.getOutputBuilder(1).getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        inputShape.getDimBuilder(0).setDimParam("batch");
        reluShape.getDimBuilder(0).setDimParam("exporter_output_batch");
        scoreShape.getDimBuilder(0).clearValue();
        Files.write(file, model.build().toByteArray());

        var save = directory.resolve("dynamic.synmodel");
        Artifacts.save(save, Onnx.read(file));
        var loaded = Artifacts.load(save);
        var captured = loaded.program().inference().graph();
        assertEquals(new DynamicDimension("batch"), captured.graph().value(captured.graph().inputs().getFirst())
                .descriptor().shape().dimension(0));
        var export = directory.resolve("dynamic.onnx");
        Onnx.write(export, loaded);
        var roundTrip = ModelProto.parseFrom(Files.readAllBytes(export)).getGraph();
        assertEquals("batch", roundTrip.getInput(0).getType().getTensorType().getShape().getDim(0).getDimParam());
        assertEquals("batch", roundTrip.getOutput(0).getType().getTensorType().getShape().getDim(0).getDimParam());
        assertEquals(loaded.program().portNames(), Onnx.read(export).program().portNames());

        reluShape.getDimBuilder(1).setDimValue(99);
        Files.write(file, model.build().toByteArray());
        var mismatch = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(mismatch.getMessage().contains("Port activated axis 1"), mismatch::getMessage);
    }

    @Test void resolvesShapeParametersAndSelectsTheReductionSchemaOfTheExportOpset() throws Exception {
        var path = directory.resolve("reductions.onnx");
        var graph = GraphProto.newBuilder().setName("reductions").addInput(floatPort("x", 2, 3))
                .addInput(port("mask", OnnxTensor.BOOL, 2, 3))
                .addOutput(port("mean", OnnxTensor.FLOAT64, 2)).addOutput(port("all", OnnxTensor.BOOL, 2))
                .addNode(NodeProto.newBuilder().setOpType("Shape").addInput("x").addOutput("shape"))
                .addNode(NodeProto.newBuilder().setOpType("Reshape").addInput("x").addInput("shape").addOutput("reshaped"))
                .addNode(NodeProto.newBuilder().setOpType("CastLike").addInput("reshaped").addInput("wide_type").addOutput("wide"))
                .addInitializer(TensorProto.newBuilder().setName("wide_type").setDataType(OnnxTensor.FLOAT64.number).addDoubleData(0))
                .addNode(NodeProto.newBuilder().setOpType("Constant").addOutput("axes").addAttribute(ints("value_ints", -1)))
                .addNode(NodeProto.newBuilder().setOpType("ReduceMean").addInput("wide").addInput("axes").addOutput("mean")
                        .addAttribute(intAttribute("keepdims", 0)))
                .addNode(NodeProto.newBuilder().setOpType("ReduceMin").addInput("mask").addInput("axes").addOutput("all")
                        .addAttribute(intAttribute("keepdims", 0)));
        Files.write(path, ModelProto.newBuilder().setIrVersion(9)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20)).setGraph(graph).build().toByteArray());
        var model = Onnx.read(path);
        assertTrue(model.state().schema().entries().isEmpty());

        var exported = directory.resolve("reductions-export.onnx");
        Onnx.write(exported, model);
        var encoded = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertEquals(20, encoded.getOpsetImport(0).getVersion());
        for (var node : encoded.getGraph().getNodeList()) {
            if (node.getOpType().startsWith("Reduce")) {
                assertEquals(2, node.getInputCount());
                assertEquals(List.of("keepdims"), node.getAttributeList().stream().map(AttributeProto::getName).toList());
            }
        }
        assertEquals(model.program().portNames(), Onnx.read(exported).program().portNames());
    }

    @Test void splitsAllNamedOutputsAndPreservesAnEmptyPartAndReverseSlice() throws Exception {
        var path = directory.resolve("split.onnx");
        var graph = GraphProto.newBuilder().setName("split").addInput(floatPort("x", 3))
                .addOutput(floatPort("reverse", 3)).addOutput(floatPort("empty", 0))
                .addNode(NodeProto.newBuilder().setOpType("Split").addInput("x").addOutput("whole").addOutput("empty")
                        .addAttribute(ints("split", 3, 0)))
                .addInitializer(TensorProto.newBuilder().setName("starts").setDataType(OnnxTensor.INT32.number)
                        .addDims(1).addInt32Data(2))
                .addInitializer(TensorProto.newBuilder().setName("ends").setDataType(OnnxTensor.INT32.number)
                        .addDims(1).addInt32Data(Integer.MIN_VALUE))
                .addInitializer(TensorProto.newBuilder().setName("steps").setDataType(OnnxTensor.INT32.number)
                        .addDims(1).addInt32Data(-1))
                .addNode(NodeProto.newBuilder().setOpType("Slice").addInput("whole").addInput("starts").addInput("ends")
                        .addInput("").addInput("steps").addOutput("reverse"));
        Files.write(path, ModelProto.newBuilder().setIrVersion(6)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(11)).setGraph(graph).build().toByteArray());
        var model = Onnx.read(path);
        assertTrue(model.state().schema().entries().isEmpty());
        var exported = directory.resolve("split-export.onnx");
        Onnx.write(exported, model);
        var replayed = Onnx.read(exported);
        assertEquals(List.of("reverse", "empty"), replayed.program().outputNames());
        assertEquals(model.program().inference().graph().graph().nodes(), replayed.program().inference().graph().graph().nodes());
    }

    @Test void constantOfShapeRoundTripsAsANativeFillWithExactScalarBits() throws Exception {
        var path = directory.resolve("fill.onnx");
        var value = TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT16.number).addDims(1).addInt32Data(0x8000);
        var graph = GraphProto.newBuilder().setName("fill").addOutput(port("filled", OnnxTensor.FLOAT16, 2))
                .addInitializer(TensorProto.newBuilder().setName("dims").setDataType(OnnxTensor.INT64.number)
                        .addDims(1).addInt64Data(2))
                .addNode(NodeProto.newBuilder().setOpType("ConstantOfShape").addInput("dims").addOutput("filled")
                        .addAttribute(AttributeProto.newBuilder().setName("value").setType(AttributeType.TENSOR).setT(value)));
        Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).setGraph(graph).build().toByteArray());
        var artifact = Onnx.read(path);
        assertTrue(artifact.state().schema().entries().isEmpty());
        var exported = directory.resolve("fill-export.onnx");
        Onnx.write(exported, artifact);
        var replayed = Onnx.read(exported);
        var operation = assertInstanceOf(GraphOperation.Primitive.class,
                replayed.program().inference().graph().graph().nodes().getFirst().operation());
        var full = assertInstanceOf(Operation.Full.class, operation.operation());
        assertEquals((short) 0x8000, full.value().float16Bits());
    }

    @Test void reportsInvalidProtobufAsAnOnnxParseError() throws Exception {
        var file = Files.write(directory.resolve("invalid.onnx"), new byte[] {8});
        var failure = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(failure.getMessage().startsWith("Cannot parse ONNX file:"), failure::getMessage);
    }

    @Test void importsCompatibleOpsetsAndReportsUnsupportedVersions() throws Exception {
        var file = fixture();
        var model = ModelProto.parseFrom(Files.readAllBytes(file)).toBuilder();
        var expected = Onnx.read(file).program().portNames();
        model.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(1));
        for (int version : new int[] {7, 18, 28}) {
            model.getOpsetImportBuilder(0).setVersion(version);
            Files.write(file, model.build().toByteArray());
            assertEquals(expected, Onnx.read(file).program().portNames());
        }
        model.getOpsetImportBuilder(0).setVersion(29);
        Files.write(file, model.build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(file)).getMessage().contains("got 29"));
    }

    @Test void exportsOnlyPortablePropertiesAcrossTensorStructuredAndTrainingGraphs() throws Exception {
        var port = new StructuredGraph.Port("text", new ValueType.Text(Shape.scalar()));
        var block = new StructuredGraph.Block(List.of(port), List.of(), List.of(port));
        var empty = new StateSchema(List.of());
        var structured = new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, empty)), StateSnapshot.of(empty, Map.of()));
        var metadata = new ModelMetadata("model", "test", "", "", 0, "notes",
                Map.of("workbench.inputBinding", "public", "author", "Alice"), "graph", Map.of("layout", "NC"));
        var local = Map.of("workbench.inputBinding", "local", "workbench.position/id", "10,20", "studio.training.loss", "DENSE");
        for (var base : List.of(importAdd(false), structured, importAdd(true))) {
            var program = base.program().withMetadata(metadata.withApplicationProperties(local));
            var artifact = saveAndLoad(new ModelArtifact(program, base.state(), base.storedValues()), "described.synmodel");
            assertEquals(local, artifact.program().metadata().orElseThrow().applicationProperties());
            var target = directory.resolve("export.onnx");
            Onnx.write(target, artifact);
            var wire = ModelProto.parseFrom(Files.readAllBytes(target));
            assertEquals(metadata.properties(), OnnxImport.properties(wire.getMetadataPropsList()));
            assertEquals(metadata.graphProperties(), OnnxImport.properties(wire.getGraph().getMetadataPropsList()));
            assertEquals(program.statefulTraining().isPresent(), wire.getTrainingInfoCount() > 0);
            assertEquals(metadata, Onnx.read(target).program().metadata().orElseThrow());
        }
    }

    @Test void importsModernIrWithDescriptiveMetadata() throws Exception {
        var file = fixture();
        var expected = Onnx.read(file).program().portNames();
        var model = ModelProto.parseFrom(Files.readAllBytes(file)).toBuilder().setIrVersion(14)
                .setProducerName("upstream").setProducerVersion("2026.11").setDomain("models.example")
                .setModelVersion(37).setDocString("Documentation of the model.");
        model.getOpsetImportBuilder(0).setVersion(28);
        var metadata = StringStringEntryProto.newBuilder().setKey("description").setValue("Fixture metadata").build();
        model.addMetadataProps(metadata);
        var graph = model.getGraphBuilder().setDocString("Documentation of the root graph.").addMetadataProps(metadata);
        graph.getNodeBuilder(0).addMetadataProps(metadata);
        graph.getInputBuilder(0).addMetadataProps(metadata);
        graph.getInitializerBuilder(0).addMetadataProps(metadata);
        Files.write(file, model.build().toByteArray());
        var imported = Onnx.read(file);
        assertEquals(expected, imported.program().portNames());
        var nativeFile = directory.resolve("with-metadata.synmodel");
        Artifacts.save(nativeFile, imported);
        var output = directory.resolve("metadata.onnx");
        Onnx.write(output, Artifacts.load(nativeFile));
        var exported = ModelProto.parseFrom(Files.readAllBytes(output));
        assertEquals(model.getProducerName(), exported.getProducerName());
        assertEquals(model.getProducerVersion(), exported.getProducerVersion());
        assertEquals(model.getDomain(), exported.getDomain());
        assertEquals(model.getModelVersion(), exported.getModelVersion());
        assertEquals(model.getDocString(), exported.getDocString());
        assertEquals(model.getMetadataPropsList(), exported.getMetadataPropsList());
        assertEquals(graph.getName(), exported.getGraph().getName());
        assertEquals(graph.getDocString(), exported.getGraph().getDocString());
        assertEquals(graph.getMetadataPropsList(), exported.getGraph().getMetadataPropsList());

        graph.getNodeBuilder(0).setOverload("different_semantics");
        Files.write(file, model.build().toByteArray());
        var overload = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(overload.getMessage().contains("Unknown model-local function overload")
                && overload.getMessage().contains("different_semantics"), overload::getMessage);
    }

    @Test void importsIr3Opset3WithInitializerInputsAndLegacyGemmBias() throws Exception {
        var file = fixture();
        var expected = Onnx.read(file);
        var model = ModelProto.parseFrom(Files.readAllBytes(file)).toBuilder().setIrVersion(3);
        model.getOpsetImportBuilder(0).setVersion(3);
        var graph = model.getGraphBuilder();
        int index = 1;
        for (var initializer : graph.getInitializerList()) {
            var dimensions = initializer.getDimsList().stream().mapToLong(Long::longValue).toArray();
            graph.addInput(index++, floatPort(initializer.getName(), dimensions));
        }
        graph.getNodeBuilder(0).addAttribute(intAttribute("broadcast", 1));
        graph.getNodeBuilder(1).addAttribute(AttributeProto.newBuilder()
                .setName("consumed_inputs").setType(AttributeType.INTS).addInts(0));
        Files.write(file, model.build().toByteArray());

        var legacy = Onnx.read(file);
        assertEquals(expected.program().portNames(), legacy.program().portNames());
        var originalExport = directory.resolve("original-export.onnx");
        var legacyExport = directory.resolve("legacy-export.onnx");
        Onnx.write(originalExport, expected);
        Onnx.write(legacyExport, legacy);
        assertArrayEquals(Files.readAllBytes(originalExport), Files.readAllBytes(legacyExport));
    }

    @Test void legacyElementwiseBroadcastAlignsAnInteriorAxis() throws Exception {
        var file = directory.resolve("legacy-broadcast.onnx");
        var exported = directory.resolve("converted.onnx");
        var graph = GraphProto.newBuilder().setName("legacy_broadcast")
                .addInput(floatPort("image", 2, 3, 4, 5)).addInput(floatPort("channels", 3))
                .addOutput(floatPort("result", 2, 3, 4, 5));
        var model = ModelProto.newBuilder().setIrVersion(3)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(3)).setGraph(graph);
        var node = model.getGraphBuilder().addNodeBuilder().addInput("image").addInput("channels").addOutput("result");
        for (String operation : List.of("Add", "Mul")) {
            node.setOpType(operation).clearAttribute().addAttribute(intAttribute("axis", 1));
            Files.write(file, model.build().toByteArray());
            var failure = assertThrows(IOException.class, () -> Onnx.read(file));
            assertTrue(failure.getMessage().contains("equal shapes without broadcast=1"), failure::getMessage);

            node.addAttribute(intAttribute("broadcast", 1));
            Files.write(file, model.build().toByteArray());
            Onnx.write(exported, Onnx.read(file));
            var nodes = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph().getNodeList();
            assertEquals(List.of("Transpose", operation, "Transpose"), nodes.stream().map(NodeProto::getOpType).toList());
            assertEquals(List.of(0L, 2L, 3L, 1L), nodes.getFirst().getAttribute(0).getIntsList());
            assertEquals(List.of(0L, 3L, 1L, 2L), nodes.getLast().getAttribute(0).getIntsList());
            assertEquals(List.of("result"), Onnx.read(exported).program().outputNames());
        }
    }

    @Test void gemmWithZeroBetaDoesNotReadANaNBias() throws Exception {
        var input = fixture();
        var model = ModelProto.parseFrom(Files.readAllBytes(input)).toBuilder();
        var graph = model.getGraphBuilder();
        var gemm = graph.getNodeBuilder(0);
        for (var attribute : gemm.getAttributeBuilderList()) {
            if (attribute.getName().equals("beta")) attribute.setF(0);
        }
        graph.getInitializerBuilder(1).setFloatData(0, Float.NaN);
        Files.write(input, model.build().toByteArray());

        var output = directory.resolve("zero-beta.onnx");
        Onnx.write(output, Onnx.read(input));
        var converted = ModelProto.parseFrom(Files.readAllBytes(output)).getGraph();
        assertTrue(converted.getNodeList().stream().noneMatch(node -> node.getOpType().equals("Add")));
    }

    @Test void rejectsUnrankedPublicInputWithoutReplacingTheDestination() throws Exception {
        var input = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input.abs())).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var path = fixture();
        var before = Files.readAllBytes(path);
        var failure = assertThrows(IOException.class, () -> Onnx.write(path, artifact));
        assertTrue(failure.getMessage().contains("requires a declared rank"), failure::getMessage);
        assertArrayEquals(before, Files.readAllBytes(path));
    }

    private Path fixture() throws IOException {
        var path = directory.resolve("named-linear-relu.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            assertNotNull(stream);
            Files.copy(stream, path);
        }
        return path;
    }

    private static ValueInfoProto.Builder floatPort(String name, long... dimensions) {
        return port(name, OnnxTensor.FLOAT32, dimensions);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor format, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(format.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static AttributeProto.Builder intAttribute(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder ints(String name, long... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (long value : values) attribute.addInts(value);
        return attribute;
    }
}
