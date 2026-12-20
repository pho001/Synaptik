package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.FunctionProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.IntIntListEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardedDimProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardingSpecProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SimpleShardedDimProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorAnnotation;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxGraphAnnotationsTest {
    @TempDir Path directory;

    @Test void rebindsReluPlacementAndDescriptionAfterRenameInsertionAndRemoval() throws IOException {
        var wire = build("four_devices");
        var graph = wire.getGraphBuilder().clearInitializer();
        var relu = graph.getNodeBuilder(0).setName("activation").setDocString("clip negatives")
                .setOpType("Relu").clearInput().addInput("x");
        relu.getDeviceConfigurationsBuilder(0).getShardingSpecBuilder(0).setTensorName("x");
        var imported = directory.resolve("source.onnx");
        Files.write(imported, wire.build().toByteArray());
        var revision = ModelRevision.open(Onnx.read(imported));
        var activation = revision.definition().children().getFirst();
        var id = activation.useId().orElseThrow();
        var tanh = Model.builder().inputExact(activation.layer().inputs().getFirst()).tanh().build();
        var saved = directory.resolve("model.synmodel");
        var exported = directory.resolve("result.onnx");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (int step = 0; step < 3; step++) {
                revision = switch (step) {
                    case 0 -> revision.withUseName(id, "rectify");
                    case 1 -> revision.withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of());
                    default -> revision.withoutUse(revision.definition().children().stream()
                            .filter(use -> use.layer().name().equals("smooth")).findFirst().orElseThrow().useId().orElseThrow());
                };
                Artifacts.save(saved, revision.build(true).artifact());
                var opened = Artifacts.load(saved);
                revision = ModelRevision.open(opened);
                Onnx.write(exported, opened);
                var result = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
                var node = result.getNodeList().stream().filter(n -> n.getName().equals("rectify")).findFirst().orElseThrow();
                assertEquals("clip negatives", node.getDocString());
                assertEquals(relu.getMetadataPropsList(), node.getMetadataPropsList());
                assertEquals(node.getInput(0), node.getDeviceConfigurations(0).getShardingSpec(0).getTensorName());
                if (step == 1) {
                    var inserted = result.getNodeList().stream().filter(n -> n.getOpType().equals("Tanh")).findFirst().orElseThrow();
                    assertEquals(inserted.getOutput(0), node.getInput(0));
                    assertTrue(inserted.getDocString().isEmpty());
                } else assertEquals("x", node.getInput(0));
                try (var session = Execution.on(runtime).load(Onnx.read(exported)).compileInference()) {
                    var output = session.run(List.of(HostValue.floats(Shape.of(4), 1, -2, 0, 1))).getFirst();
                    float expected = step == 1 ? (float) Math.tanh(1) : 1;
                    assertArrayEquals(new float[]{expected, 0, 0, expected}, output.toFloatArray(), 1e-6f);
                }
            }
        }
    }

    @Test void quantizationReferencesFollowLexicalRenamesAndKeepUnusedParameters() throws Exception {
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var bool = OnnxTensor.BOOL.descriptor(Shape.scalar());
        var whenTrue = GraphProto.newBuilder().setName("quantized_branch")
                .addNode(node("Abs", "local_abs", "x")).addNode(node("Neg", "branch_value", "local_abs"))
                .addOutput(valueInfo("branch_value", data))
                .addQuantizationAnnotation(quantization("local_abs", "root_scale"));
        var whenFalse = GraphProto.newBuilder().setName("pass_through")
                .addNode(node("Identity", "pass", "x")).addOutput(valueInfo("pass", data));
        var root = GraphProto.newBuilder().setName("quantized")
                .addInput(valueInfo("x", data)).addInput(valueInfo("choose", bool)).addOutput(valueInfo("y", data))
                .addInitializer(tensor("root_scale", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(0.5f))
                .addNode(node("If", "y", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeProto.AttributeType.GRAPH).setG(whenTrue))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeProto.AttributeType.GRAPH).setG(whenFalse)))
                .addQuantizationAnnotation(quantization("y", "root_scale"));
        var source = ModelProto.newBuilder().setIrVersion(10).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18));
        var imported = directory.resolve("quantized-source.onnx");
        Files.write(imported, source.build().toByteArray());
        var nativeFile = directory.resolve("quantized.synmodel");
        var annotated = Onnx.read(imported);
        var diagnosed = Onnx.readWithBatchDiagnostics(imported, false).model();
        assertTrue(annotated.program().source().isEmpty());
        assertTrue(diagnosed.program().source().isEmpty());
        assertEquals(annotated.program().structuredInference(), diagnosed.program().structuredInference());
        assertTrue(annotated.program().structuredInference().isPresent());
        Artifacts.save(nativeFile, diagnosed);
        var exported = directory.resolve("quantized-export.onnx");
        Onnx.write(exported, Artifacts.load(nativeFile));
        var result = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        String scale = result.getQuantizationAnnotation(0).getQuantParameterTensorNames(0).getValue();
        assertEquals("y", result.getQuantizationAnnotation(0).getTensorName());
        assertNotEquals("root_scale", scale);
        assertTrue(result.getInitializerList().stream().anyMatch(value -> value.getName().equals(scale))
                || result.getNodeList().stream().anyMatch(node -> node.getOutputList().contains(scale)),
                "quantization parameter must have a real definition in the enclosing scope");
        var branch = result.getNodeList().stream().filter(node -> node.getOpType().equals("If")).findFirst().orElseThrow();
        var inner = branch.getAttributeList().stream().filter(attr -> attr.getName().equals("then_branch")).findFirst().orElseThrow().getG();
        var annotation = inner.getQuantizationAnnotation(0);
        assertEquals(scale, annotation.getQuantParameterTensorNames(0).getValue());
        assertNotEquals("local_abs", annotation.getTensorName());
        assertTrue(inner.getNodeList().stream().flatMap(node -> node.getOutputList().stream()).anyMatch(annotation.getTensorName()::equals));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(Onnx.read(exported)).compileInference()) {
                var yes = HostValue.copyOf(bool, MemorySegment.ofArray(new byte[]{1}));
                var actual = session.run(List.of(HostValue.floats(Shape.of(2), -2, 3), yes));
                assertArrayEquals(new float[]{-2, -3}, actual.getFirst().toFloatArray());
            }
        }
        root.setQuantizationAnnotation(0, quantization("y", "missing"));
        Files.write(imported, source.setGraph(root).build().toByteArray());
        assertThrows(IOException.class, () -> Onnx.read(imported));
    }

    private static TensorAnnotation.Builder quantization(String target, String scale) {
        return TensorAnnotation.newBuilder().setTensorName(target).addQuantParameterTensorNames(
                StringStringEntryProto.newBuilder().setKey("SCALE_TENSOR").setValue(scale));
    }

    @Test void shardingFollowsTheRenamedInitializerAndDoesNotChangeSingleDeviceResults() throws Exception {
        var source = build("four_devices");
        var original = directory.resolve("sharded.onnx");
        Files.write(original, source.build().toByteArray());
        var artifact = Onnx.read(original);
        var saved = directory.resolve("description.synmodel");
        Artifacts.save(saved, artifact);
        var restored = Artifacts.load(saved);
        assertEquals(artifact.program().annotations(), restored.program().annotations());
        var exported = directory.resolve("restored.onnx");
        Onnx.write(exported, restored);
        var onnx = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(onnx.getIrVersion() >= 11);
        assertEquals(source.getConfigurationList(), onnx.getConfigurationList());
        var add = onnx.getGraph().getNodeList().stream().filter(n -> n.getOpType().equals("Add")).findFirst().orElseThrow();
        var originalAdd = source.getGraph().getNode(0);
        assertEquals(originalAdd.getName(), add.getName());
        assertEquals(originalAdd.getDocString(), add.getDocString());
        assertEquals(originalAdd.getMetadataPropsList(), add.getMetadataPropsList());
        var declared = originalAdd.getDeviceConfigurations(0);
        var actual = add.getDeviceConfigurations(0);
        assertEquals("weights", add.getInput(1));
        assertEquals(declared, actual);
        var revision = ModelRevision.open(restored);
        var first = revision.definition().children().getFirst();
        var colliding = revision.withOutput("weights", first.anchor().orElseThrow()).build(true).artifact();
        var renamed = directory.resolve("renamed.onnx");
        Onnx.write(renamed, colliding);
        var moved = ModelProto.parseFrom(Files.readAllBytes(renamed)).getGraph().getNodeList().stream()
                .filter(n -> n.getOpType().equals("Add")).findFirst().orElseThrow();
        assertNotEquals("weights", moved.getInput(1));
        assertEquals(declared.toBuilder().setShardingSpec(0, declared.getShardingSpec(0).toBuilder()
                .setTensorName(moved.getInput(1))).build(), moved.getDeviceConfigurations(0));
        var plain = source.clone().clearConfiguration();
        plain.getGraphBuilder().getNodeBuilder(0).clearDeviceConfigurations().clearMetadataProps().clearName().clearDocString();
        var unannotated = directory.resolve("plain.onnx");
        Files.write(unannotated, plain.build().toByteArray());
        var plainProgram = Onnx.read(unannotated).program();
        assertEquals(Artifacts.programFingerprint(plainProgram), Artifacts.programFingerprint(restored.program()));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, Onnx.read(exported))) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var output = session.run(List.of(HostValue.floats(Shape.of(4), 2, 3, 4, 5))).getFirst();
                        assertArrayEquals(new float[]{12, 23, 34, 45}, output.toFloatArray());
                    }
                }
            }
        }
    }

    @Test void shardingAndNodeMetadataSurviveInsideAnIfRegion() throws Exception {
        var model = build("four_devices");
        var add = model.getGraph().getNode(0);
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var bool = OnnxTensor.BOOL.descriptor(Shape.scalar());
        var thenBranch = GraphProto.newBuilder().setName("add_weights")
                .setDocString("Numeric branch.")
                .addMetadataProps(StringStringEntryProto.newBuilder().setKey("purpose").setValue("add_weights"))
                .addNode(add).addOutput(valueInfo("sum", data));
        var elseBranch = GraphProto.newBuilder().setName("pass_through")
                .addNode(node("Identity", "passed", "x")).addOutput(valueInfo("passed", data));
        var branchPlacement = NodeDeviceConfigurationProto.newBuilder().setConfigurationId("four_devices")
                .setPipelineStage(1).addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("y").addDevice(0));
        model.getGraphBuilder().addInput(valueInfo("choose", bool)).clearOutput().addOutput(valueInfo("y", data)).clearNode()
                .addNode(node("If", "y", "choose").setName("choose_branch").addDeviceConfigurations(branchPlacement)
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeProto.AttributeType.GRAPH).setG(thenBranch))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeProto.AttributeType.GRAPH).setG(elseBranch)));
        var original = directory.resolve("region.onnx");
        Files.write(original, model.build().toByteArray());
        var nativeFile = directory.resolve("region.synmodel");
        Artifacts.save(nativeFile, Onnx.read(original));
        var restored = Artifacts.load(nativeFile);
        var exported = directory.resolve("region-export.onnx");
        Onnx.write(exported, restored, Onnx.WeightStorage.EXTERNAL);
        var result = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertEquals(model.getConfigurationList(), result.getConfigurationList());
        var branch = result.getGraph().getNodeList().stream().filter(n -> n.getOpType().equals("If")).findFirst().orElseThrow();
        assertEquals("choose_branch", branch.getName());
        assertEquals(branch.getOutput(0), branch.getDeviceConfigurations(0).getShardingSpec(0).getTensorName());
        var region = branch.getAttributeList().stream().filter(a -> a.getName().equals("then_branch")).findFirst().orElseThrow().getG();
        assertEquals(thenBranch.getName(), region.getName());
        assertEquals(thenBranch.getDocString(), region.getDocString());
        assertEquals(thenBranch.getMetadataPropsList(), region.getMetadataPropsList());
        var nested = region.getNodeList().stream().filter(n -> n.getOpType().equals("Add")).findFirst().orElseThrow();
        assertEquals(add.getName(), nested.getName());
        assertEquals(add.getMetadataPropsList(), nested.getMetadataPropsList());
        var allocation = add.getDeviceConfigurations(0);
        assertEquals(allocation.toBuilder().setShardingSpec(0, allocation.getShardingSpec(0).toBuilder().setTensorName(nested.getInput(1))).build(),
                nested.getDeviceConfigurations(0));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(restored, Onnx.read(exported))) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        var x = HostValue.floats(Shape.of(4), 2, 3, 4, 5);
                        var yes = HostValue.copyOf(bool, MemorySegment.ofArray(new byte[]{1}));
                        var no = HostValue.copyOf(bool, MemorySegment.ofArray(new byte[]{0}));
                        assertArrayEquals(new float[]{12, 23, 34, 45}, session.run(List.of(x, yes)).getFirst().toFloatArray());
                        assertArrayEquals(new float[]{2, 3, 4, 5}, session.run(List.of(x, no)).getFirst().toFloatArray());
                    }
                }
            }
        }
    }

    @Test void namedOnlyNodesInNumericRegionsSurviveWithoutEnteringExecutableKernels() throws Exception {
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var bool = OnnxTensor.BOOL.descriptor(Shape.scalar());
        var yes = GraphProto.newBuilder().setName("yes")
                .addNode(node("Neg", "unused", "x").setName("discarded_numeric"))
                .addNode(node("Identity", "actual", "x").setName("forwarder"))
                .addOutput(valueInfo("actual", data));
        var no = GraphProto.newBuilder().setName("no")
                .addNode(node("Neg", "result", "x").setName("named_negation"))
                .addOutput(valueInfo("result", data));
        var graph = GraphProto.newBuilder().setName("conditional")
                .addInput(valueInfo("x", data)).addInput(valueInfo("condition", bool)).addOutput(valueInfo("y", data))
                .addNode(node("If", "y", "condition")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeProto.AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeProto.AttributeType.GRAPH).setG(no)));
        var source = directory.resolve("region-names.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var file = directory.resolve("region-names.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var restored = Artifacts.load(file);
        var root = restored.program().structuredInference().orElseThrow().root();
        var branch = (io.github.pho001.synaptik.artifact.StructuredGraph.If) root.steps().getFirst();
        assertTrue(branch.whenTrue().steps().getFirst().outputs().isEmpty());
        var exported = directory.resolve("region-names-export.onnx");
        Onnx.write(exported, restored);
        var model = ModelProto.parseFrom(Files.readAllBytes(exported));
        var branches = model.getGraph().getNode(0).getAttributeList();
        assertEquals(List.of("discarded_numeric", "forwarder"), branches.get(0).getG().getNodeList().stream()
                .map(n -> n.getName()).filter(n -> !n.isEmpty()).toList());
        assertEquals("named_negation", branches.get(1).getG().getNode(0).getName());
        var reimported = directory.resolve("region-names-reimported.onnx");
        Onnx.write(reimported, Onnx.read(exported));
        var repeated = ModelProto.parseFrom(Files.readAllBytes(reimported));
        assertEquals("discarded_numeric", repeated.getGraph().getNode(0).getAttribute(0).getG().getNode(0).getName());
    }

    @Test void normalizationPreservesShardsOfTheOriginalShapeOperandAndTheResult() throws Exception {
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var target = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 2));
        var shapeShard = ShardingSpecProto.newBuilder().setTensorName("requested").addDevice(0).addDevice(1)
                .addShardedDim(ShardedDimProto.newBuilder().setAxis(0)
                        .addSimpleSharding(SimpleShardedDimProto.newBuilder().setDimValue(2).setNumShards(2))).build();
        var resultShard = ShardingSpecProto.newBuilder().setTensorName("result").addDevice(1).build();
        var graph = GraphProto.newBuilder().setName("sharded_reshape")
                .addInput(valueInfo("x", data)).addOutput(valueInfo("result", target))
                .addInitializer(tensor("requested", OnnxTensor.INT64, Shape.of(2)).addAllInt64Data(List.of(2L, 2L)))
                .addNode(node("Reshape", "result", "x", "requested").setName("normalize_me")
                        .setDocString("Retain the original parameter.")
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh").setPipelineStage(3)
                                .addShardingSpec(shapeShard).addShardingSpec(resultShard)));
        var source = directory.resolve("removed-port.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(11).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(2)).build().toByteArray());
        var artifact = Onnx.read(source);
        var first = directory.resolve("retained.synmodel");
        var second = directory.resolve("retained-again.synmodel");
        Artifacts.save(first, artifact);
        var restored = Artifacts.load(first);
        assertEquals(artifact.program().annotations(), restored.program().annotations());
        Artifacts.save(second, restored);
        assertArrayEquals(Files.readAllBytes(first), Files.readAllBytes(second));
        var exported = directory.resolve("removed-port-export.onnx");
        var exportedAgain = directory.resolve("removed-port-export-again.onnx");
        Onnx.write(exported, restored);
        Onnx.write(exportedAgain, restored);
        assertArrayEquals(Files.readAllBytes(exported), Files.readAllBytes(exportedAgain));
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        var reshape = proto.getNodeList().stream().filter(n -> n.getName().equals("normalize_me")).findFirst().orElseThrow();
        var carrier = proto.getNodeList().stream().filter(n -> n.getOpType().equals("Identity")
                && n.getDeviceConfigurationsCount() == 1).findFirst().orElseThrow();
        assertEquals(resultShard, reshape.getDeviceConfigurations(0).getShardingSpec(0));
        assertEquals(shapeShard.toBuilder().setTensorName(carrier.getInput(0)).build(),
                carrier.getDeviceConfigurations(0).getShardingSpec(0));
        assertEquals(3, carrier.getDeviceConfigurations(0).getPipelineStage());
        assertNotEquals(reshape.getInput(1), carrier.getInput(0));
        assertTrue(proto.getInitializerList().stream().anyMatch(t -> t.getName().equals(carrier.getInput(0))));
        var reimported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, reimported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var value = session.run(List.of(HostValue.floats(Shape.of(4), 1, 2, 3, 4))).getFirst();
                        assertEquals(Shape.of(2, 2), value.descriptor().shape());
                        assertArrayEquals(new float[]{1, 2, 3, 4}, value.toFloatArray());
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void trainingPhaseDescriptionsAndPlacementsSurviveWithOrWithoutQuantization(boolean quantized) throws Exception {
        var f32 = OnnxTensor.FLOAT32;
        var scalar = f32.descriptor(Shape.scalar());
        var root = GraphProto.newBuilder().setName("prediction")
                .addInput(valueInfo("x", scalar))
                .addInitializer(tensor("w", f32, Shape.scalar()).addFloatData(3))
                .addNode(node("Add", "y", "x", "w")).addOutput(valueInfo("y", scalar));
        var reset = GraphProto.newBuilder().setName("authored_reset").setDocString("Set the initial weight.")
                .addNode(node("Constant", "initial").setName("make_weight").setDocString("Reset value.")
                        .addAttribute(AttributeProto.newBuilder().setName("value_float").setType(AttributeProto.AttributeType.FLOAT).setF(7))
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh")
                                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("initial").addDevice(0))))
                .addOutput(valueInfo("initial", scalar));
        var update = GraphProto.newBuilder().setName("increment").setDocString("Increment the weight.")
                .addMetadataProps(StringStringEntryProto.newBuilder().setKey("phase").setValue("update"))
                .addNode(node("Add", "next", "w", "x").setName("increment_weight")
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh")
                                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("x").addDevice(1))))
                .addOutput(valueInfo("next", scalar));
        if (quantized) {
            reset.addInitializer(tensor("reset_scale", f32, Shape.scalar()).addFloatData(.25f))
                    .addQuantizationAnnotation(quantization("initial", "reset_scale"));
            update.addQuantizationAnnotation(quantization("next", "w"));
        }
        var source = directory.resolve("annotated-training.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(11).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(2))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(reset).setAlgorithm(update)
                        .addInitializationBinding(StringStringEntryProto.newBuilder().setKey("w").setValue("initial"))
                        .addUpdateBinding(StringStringEntryProto.newBuilder().setKey("w").setValue("next"))).build().toByteArray());
        var saved = directory.resolve("annotated-training.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var restored = Artifacts.load(saved);
        assertEquals(!quantized, restored.program().tensorInference().isPresent());
        var exported = directory.resolve("annotated-training-export.onnx");
        Onnx.write(exported, restored);
        var phase = ModelProto.parseFrom(Files.readAllBytes(exported)).getTrainingInfo(0);
        assertEquals(reset.getName(), phase.getInitialization().getName());
        assertEquals(reset.getDocString(), phase.getInitialization().getDocString());
        var initializer = phase.getInitialization().getNodeList().stream().filter(n -> n.getName().equals("make_weight")).findFirst().orElseThrow();
        assertEquals("Reset value.", initializer.getDocString());
        assertEquals(initializer.getInput(0), initializer.getDeviceConfigurations(0).getShardingSpec(0).getTensorName());
        assertEquals(update.getDocString(), phase.getAlgorithm().getDocString());
        assertEquals(update.getMetadataPropsList(), phase.getAlgorithm().getMetadataPropsList());
        var add = phase.getAlgorithm().getNodeList().stream().filter(n -> n.getName().equals("increment_weight")).findFirst().orElseThrow();
        assertEquals("x", add.getInput(1));
        assertEquals("x", add.getDeviceConfigurations(0).getShardingSpec(0).getTensorName());
        if (quantized) {
            var initQuantization = phase.getInitialization().getQuantizationAnnotation(0);
            assertEquals(phase.getInitializationBinding(0).getValue(), initQuantization.getTensorName());
            String scale = initQuantization.getQuantParameterTensorNames(0).getValue();
            assertTrue(phase.getInitialization().getInitializerList().stream().anyMatch(t -> t.getName().equals(scale))
                    || phase.getInitialization().getNodeList().stream().anyMatch(n -> n.getOutputList().contains(scale)));
            var updateQuantization = phase.getAlgorithm().getQuantizationAnnotation(0);
            assertEquals(phase.getUpdateBinding(0).getValue(), updateQuantization.getTensorName());
            assertEquals(phase.getUpdateBinding(0).getKey(), updateQuantization.getQuantParameterTensorNames(0).getValue());
            OnnxConformance.checkPortableRoundTrip(source, exported);
        }
        var reimported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, reimported)) {
                    try (var session = Execution.on(runtime).statefulTraining(model)) {
                        var inputs = List.of(HostValue.floats(Shape.scalar(), 2));
                        assertArrayEquals(new float[]{5}, session.predict(inputs).getFirst().toFloatArray());
                        session.initialize();
                        assertArrayEquals(new float[]{9}, session.step(0, inputs).getFirst().toFloatArray());
                        assertArrayEquals(new float[]{11}, session.predict(inputs).getFirst().toFloatArray());
                    }
                }
            }
        }
    }

    @Test void localCallAnnotationsFollowItsInputAndOutputAfterInlining() throws Exception {
        var shape = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var version = OperatorSetIdProto.newBuilder().setVersion(18).build();
        var placement = NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh").setPipelineStage(2)
                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("x").addDevice(0))
                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("y").addDevice(1));
        var description = StringStringEntryProto.newBuilder().setKey("purpose").setValue("inlined call").build();
        var graph = GraphProto.newBuilder().setName("annotated_call")
                .addInput(valueInfo("x", shape)).addOutput(valueInfo("y", shape))
                .addNode(node("LocalNegation", "y", "x").setDomain("test.local").setName("original_call")
                        .setDocString("Preserve on the output edge.").addMetadataProps(description).addDeviceConfigurations(placement));
        var source = directory.resolve("placed-call.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(11).setGraph(graph).addOpsetImport(version)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("test.local").setVersion(1))
                .addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(2))
                .addFunctions(FunctionProto.newBuilder().setDomain("test.local").setName("LocalNegation")
                        .addOpsetImport(version).addInput("formal").addOutput("result")
                        .addNode(node("Neg", "result", "formal"))).build().toByteArray());
        var saved = directory.resolve("placed-call.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var exported = directory.resolve("placed-call-export.onnx");
        Onnx.write(exported, Artifacts.load(saved));
        var nodes = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph().getNodeList();
        var negation = nodes.stream().filter(n -> n.getOpType().equals("Neg")).findFirst().orElseThrow();
        var call = nodes.stream().filter(n -> n.getName().equals("original_call")).findFirst().orElseThrow();
        assertEquals("Preserve on the output edge.", call.getDocString());
        assertEquals(List.of(description), call.getMetadataPropsList());
        var shards = new java.util.HashMap<String, List<Long>>();
        for (var op : nodes) for (var config : op.getDeviceConfigurationsList()) {
            assertEquals("mesh", config.getConfigurationId());
            assertEquals(2, config.getPipelineStage());
            for (var shard : config.getShardingSpecList()) {
                assertTrue(op.getInputList().contains(shard.getTensorName()) || op.getOutputList().contains(shard.getTensorName()));
                assertEquals(null, shards.put(shard.getTensorName(), shard.getDeviceList()));
            }
        }
        assertEquals(java.util.Map.of(negation.getInput(0), List.of(0L), negation.getOutput(0), List.of(1L)), shards);
        var model = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                assertArrayEquals(new float[]{-1, -2, -3, -4},
                        session.run(List.of(HostValue.floats(Shape.of(4), 1, 2, 3, 4))).getFirst().toFloatArray());
            }
        }
    }

    @Test void rejectsAPlacementNotDeclaredInTheModel() throws Exception {
        var path = directory.resolve("bad-placement.onnx");
        Files.write(path, build("missing_devices").build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(path));
        assertTrue(failure.getMessage().contains("Unknown or repeated placement configuration: missing_devices"));
    }

    private static ModelProto.Builder build(String configuration) {
        var descriptor = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var shard = ShardingSpecProto.newBuilder().setTensorName("weights").addDevice(4).addDevice(5)
                .addIndexToDeviceGroupMap(IntIntListEntryProto.newBuilder().setKey(4).addValue(0).addValue(1))
                .addIndexToDeviceGroupMap(IntIntListEntryProto.newBuilder().setKey(5).addValue(2).addValue(3))
                .addShardedDim(ShardedDimProto.newBuilder().setAxis(-1)
                        .addSimpleSharding(SimpleShardedDimProto.newBuilder().setDimValue(4).setNumShards(2)));
        var graph = GraphProto.newBuilder().setName("sharded_add")
                .addInput(valueInfo("x", descriptor))
                .addInitializer(tensor("weights", OnnxTensor.FLOAT32, Shape.of(4)).addAllFloatData(List.of(10f, 20f, 30f, 40f)))
                .addNode(node("Add", "sum", "x", "weights").setName("authored_add").setDocString("Adds four weights.")
                        .addMetadataProps(StringStringEntryProto.newBuilder().setKey("purpose").setValue("placement test"))
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId(configuration)
                                .setPipelineStage(2).addShardingSpec(shard)))
                .addOutput(valueInfo("sum", descriptor));
        return ModelProto.newBuilder().setIrVersion(11).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .addConfiguration(DeviceConfigurationProto.newBuilder().setName("four_devices").setNumDevices(4)
                        .addAllDevice(List.of("cpu:0", "cpu:1", "cpu:2", "cpu:3")));
    }
}
