package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxBatchNormalizationTest {
    private static final List<String> INPUTS = List.of("x", "scale", "bias", "mean", "variance");
    @TempDir Path directory;

    @Test void importedStatisticsStayReadOnlyAcrossRenameSaveAndInference() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 1, 2));
        var graph = GraphProto.newBuilder().setName("frozen").addInput(port("x", type)).addOutput(port("y", type))
                .addNode(batch("y").setName("norm").addAttribute(floating("epsilon", 1))
                        .addAttribute(floating("momentum", .25f)));
        float[] parameters = {2, 1, 3, 3};
        for (int i = 0; i < parameters.length; i++)
            graph.addInitializer(OnnxQuantizedTest.tensor(INPUTS.get(i + 1), OnnxTensor.FLOAT32, Shape.of(1))
                    .addFloatData(parameters[i]));
        var file = directory.resolve("frozen.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var original = Onnx.read(file);
        var revision = ModelRevision.open(original);
        var use = revision.authoredSource().orElseThrow().structure().children().getFirst();
        assertTrue(revision.convertibleBuffers().isEmpty());
        assertThrows(IllegalArgumentException.class,
                () -> revision.withParameters(Map.of(use.stateUses().get(2).slot(), true)));
        assertEquals("running", use.attributes().get("statistics"));
        assertEquals("1.0", use.attributes().get("epsilon"));
        assertNull(use.attributes().get("previousWeight"));
        assertEquals(List.of("scale", "bias", "runningMean", "runningVariance"),
                use.stateUses().stream().map(role -> role.role()).toList());
        var id = use.useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withBatchNormMomentum(id, .1));
        var path = directory.resolve("norm.synmodel");
        Artifacts.save(path, revision.withUseName(id, "fixed").build(true).artifact());
        var saved = Artifacts.load(path);
        assertEquals("fixed", saved.program().source().orElseThrow().structure().children().getFirst().layer().name());
        assertEquals(0, saved.program().inference().bindings().stream().filter(b -> b.updateIndex().isPresent()).count());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(saved).compileInference()) {
            var data = HostValue.floats(type.shape(), 5, 9);
            for (int step = 0; step < 2; step++)
                assertArrayEquals(new float[]{3, 7}, session.run(List.of(data)).getFirst().toFloatArray());
            for (var entry : original.state().schema().entries())
                assertEquals(-1L, original.state().data(entry.name()).mismatch(session.snapshot().data(entry.name())));
        }
    }

    @Test void privateStatisticsDoNotReintroducePrunedInitializers() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1, 2));
        var graph = GraphProto.newBuilder().setName("partial").addInput(port("x", type)).addOutput(port("y", type))
                .addNode(batch("y", "newMean", "newVariance").addAttribute(integer("training_mode", 1)));
        for (String name : INPUTS.subList(1, INPUTS.size()))
            graph.addInitializer(OnnxQuantizedTest.tensor(name, OnnxTensor.FLOAT32, Shape.of(1)).addFloatData(1));
        var file = directory.resolve("partial.onnx");
        for (int published = 0; published <= 1; published++) {
            if (published == 1) graph.addOutput(port("newMean", OnnxTensor.FLOAT32.descriptor(Shape.of(1))));
            Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                    .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
            var program = Onnx.read(file).program();
            assertEquals(2 + published, program.inference().schema().entries().size());
            assertEquals(1 + published, program.outputNames().size());
            assertTrue(program.source().isEmpty());
        }
    }

    @Test void publishingOnlyLayerStatisticsDoesNotRequireTheUnusedScaleAndBias() throws Exception {
        var graph = GraphProto.newBuilder().setName("moments")
                .addInput(port("x", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1, 2))))
                .addNode(NodeProto.newBuilder().setOpType("LayerNormalization")
                        .addAllInput(List.of("x", "scale", "bias")).addAllOutput(List.of("y", "mean", "inv")));
        for (String name : List.of("scale", "bias"))
            graph.addInitializer(OnnxQuantizedTest.tensor(name, OnnxTensor.FLOAT32, Shape.of(2))
                    .addFloatData(1).addFloatData(2));
        for (String name : List.of("mean", "inv"))
            graph.addOutput(port(name, OnnxTensor.FLOAT32.descriptor(Shape.of(2, 1, 1))));
        var file = directory.resolve("moments.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var program = Onnx.read(file).program();
        assertTrue(program.schema().entries().isEmpty());
        assertEquals(List.of("mean", "inv"), program.outputNames());
    }

    @Test void legacyNonSpatialNormalizesEachFeatureAndPreservesSavedStatsInTheirSlots() throws Exception {
        var data = Shape.of(2, 1, 2);
        var features = Shape.of(1, 2);
        check(7, batch("y", "running_mean", "", "saved_mean", "saved_var")
                        .addAttribute(integer("spatial", 0)).addAttribute(floating("epsilon", 0))
                        .addAttribute(floating("momentum", 0.25f)),
                List.of(HostValue.floats(data, 2, 10, 6, 18), HostValue.floats(features, 2, 3),
                        HostValue.floats(features, 1, -1), HostValue.floats(features, 20, 30),
                        HostValue.floats(features, 8, 16)),
                List.of("saved_var", "running_mean", "y", "saved_mean"),
                List.of(HostValue.floats(features, 4, 16), HostValue.floats(features, 8, 18),
                        HostValue.floats(data, -1, -4, 3, 2), HostValue.floats(features, 4, 14)), false);
    }

    @Test void modernRankOneTrainingDoesNotRequireTwoContributorsOrBothRunningOutputs() throws Exception {
        var vector = Shape.of(1);
        check(15, batch("y", "", "running_var").addAttribute(integer("training_mode", 1))
                        .addAttribute(floating("epsilon", 0.5f)).addAttribute(floating("momentum", 0.25f)),
                List.of(HostValue.floats(vector, 16), HostValue.doubles(vector, 3),
                        HostValue.doubles(vector, 0.5), HostValue.doubles(vector, 0), HostValue.doubles(vector, 20)),
                List.of("running_var", "y"),
                List.of(HostValue.doubles(vector, 5), HostValue.floats(vector, 0.5f)), false);
    }

    @Test void earliestInferenceUsesNonzeroIsTestAndExportsNativeBatchNormalization() throws Exception {
        var data = Shape.of(1, 1, 1, 2);
        var vector = Shape.of(1);
        var consumed = AttributeProto.newBuilder().setName("consumed_inputs").setType(AttributeProto.AttributeType.INTS)
                .addAllInts(List.of(0L, 0L, 0L, 0L, 0L));
        check(1, batch("y").addAttribute(consumed).addAttribute(integer("is_test", 2))
                        .addAttribute(floating("epsilon", 1)),
                List.of(HostValue.floats(data, 5, 9), HostValue.floats(vector, 2),
                        HostValue.floats(vector, 1), HostValue.floats(vector, 3), HostValue.floats(vector, 3)),
                List.of("y"), List.of(HostValue.floats(data, 3, 7)), true);
    }

    @Test void enforcesHistoricalModeAndDtypeGroupsAndAllowsModernTrailingOmission() {
        var x = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var f32 = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var f64 = Tensor.input(DataType.FLOAT64, Shape.of(1));
        var common = List.of(x, f32, f32, f32, f32);
        var mixedStats = List.of(x, f32, f32, f64, f64);
        var mixedScale = List.of(x, f64, f64, f64, f64);
        var training = Map.of("training_mode", integer("training_mode", 1));

        var modern = OnnxBatchNormalization.decode(List.of("y", "running_mean"), training, 14).lower(mixedStats, null);
        assertEquals(2, modern.size());
        assertEquals(x.descriptor(), modern.getFirst().descriptor());
        assertEquals(f64.descriptor(), modern.get(1).descriptor());
        assertNull(OnnxBatchNormalization.decode(List.of("y", "", "running_var"), training, 14).lower(mixedStats, null).get(1));
        assertNull(OnnxBatchNormalization.decode(List.of("y", "", ""), Map.of(), 15).lower(common, null).get(2));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxBatchNormalization.decode(List.of("y"), Map.of(), 14).lower(mixedScale, null));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxBatchNormalization.decode(List.of("y"), Map.of(), 13).lower(mixedStats, null));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxBatchNormalization.decode(List.of("y", "running_mean", "running_var"), Map.of(), 15));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxBatchNormalization.decode(List.of("y", "running_mean"), Map.of(), 9));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxBatchNormalization.decode(List.of("y"), Map.of(), 6));
    }

    private void check(int opset, NodeProto.Builder node, List<HostValue> inputs, List<String> outputs,
                       List<HostValue> expected, boolean nativeInference) throws Exception {
        var graph = GraphProto.newBuilder().setName("batch_norm").addNode(node);
        for (int i = 0; i < inputs.size(); i++) graph.addInput(port(INPUTS.get(i), inputs.get(i).descriptor()));
        for (int i = 0; i < outputs.size(); i++) graph.addOutput(port(outputs.get(i), expected.get(i).descriptor()));
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(opset == 1 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var artifact = Onnx.read(source);
        var declaration = artifact.program().source().orElseThrow().structure().children().getFirst();
        if (!nativeInference) {
            assertEquals("batch", declaration.attributes().get("statistics"));
            assertEquals("0.25", declaration.attributes().get("previousWeight"));
            assertEquals(opset == 7 ? List.of("output", "runningMean", "batchMean", "batchVariance")
                            : List.of("output", "runningVariance"),
                    declaration.children().stream().map(child -> child.attributes().get("outputRole")).toList());
        }
        var exported = directory.resolve("roundtrip.onnx");
        Onnx.write(exported, artifact);
        var outputGraph = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertEquals(nativeInference, outputGraph.getNodeList().stream()
                .anyMatch(op -> op.getOpType().equals("BatchNormalization")));
        var models = List.of(artifact, Onnx.read(exported));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        // Reusing a session and the same running inputs cannot mutate the explicit state.
                        for (int run = 0; run < 2; run++) {
                            var actual = session.run(inputs);
                            assertEquals(expected.stream().map(HostValue::descriptor).toList(),
                                    actual.stream().map(HostValue::descriptor).toList(), provider);
                            for (int i = 0; i < expected.size(); i++) {
                                if (expected.get(i).descriptor().dataType() == DataType.FLOAT32) {
                                    assertArrayEquals(expected.get(i).toFloatArray(), actual.get(i).toFloatArray(), 1e-6f, provider);
                                } else {
                                    assertArrayEquals(expected.get(i).toDoubleArray(), actual.get(i).toDoubleArray(), 1e-12, provider);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static ValueInfoProto.Builder port(String name, TensorDescriptor descriptor) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var type = port.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.of(descriptor.dataType()).number);
        for (var dimension : descriptor.shape().dimensions())
            type.getShapeBuilder().addDimBuilder().setDimValue(((StaticDimension) dimension).size());
        return port;
    }

    private static NodeProto.Builder batch(String... outputs) {
        return NodeProto.newBuilder().setOpType("BatchNormalization").addAllInput(INPUTS).addAllOutput(List.of(outputs));
    }

    private static AttributeProto integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value).build();
    }

    private static AttributeProto floating(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value).build();
    }
}
