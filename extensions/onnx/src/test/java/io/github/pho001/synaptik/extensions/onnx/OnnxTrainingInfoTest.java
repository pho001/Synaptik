package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StatefulTrainingSession;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxTrainingInfoTest {
    @TempDir Path directory;

    @Test void defaultCreateOnlyExportKeepsPortableTrainingUnlessExplicitlyProjected() throws Exception {
        var source = directory.resolve("portable-training.onnx");
        Files.write(source, training().build().toByteArray());
        var artifact = Onnx.read(source);
        var preserved = directory.resolve("preserved.onnx");
        Onnx.writeNew(preserved, artifact, Onnx.WeightStorage.EMBEDDED);
        var wire = ModelProto.parseFrom(Files.readAllBytes(preserved));
        assertEquals(2, wire.getTrainingInfoCount());
        assertTrue(wire.getOpsetImportList().stream().allMatch(opset -> opset.getDomain().isEmpty()));
        assertEquals(2, Onnx.read(preserved).program().statefulTraining().orElseThrow().algorithms().size());
        var projected = directory.resolve("projected.onnx");
        var result = Onnx.write(projected, artifact, Onnx.WeightStorage.EMBEDDED, new Onnx.ExportOptions(false, true));
        assertEquals(List.of("TrainingInfo 'weights' initialization", "TrainingInfo 'weights' update",
                "TrainingInfo 'bias' initialization", "TrainingInfo 'bias' update"), result.omittedPhases());
        assertEquals(0, ModelProto.parseFrom(Files.readAllBytes(projected)).getTrainingInfoCount());
        assertTrue(Onnx.read(projected).program().statefulTraining().isEmpty());
    }

    @Test void initializesInOrderAndResumesIndependentAlgorithmsOnBothCpus() throws Exception {
        var original = directory.resolve("train.onnx");
        Files.write(original, training().build().toByteArray());
        var artifact = Onnx.read(original);
        var program = artifact.program().statefulTraining().orElseThrow();
        var diagnosed = Onnx.readWithBatchDiagnostics(original, true).model().program();
        assertTrue(artifact.program().source().isEmpty());
        assertTrue(diagnosed.source().isEmpty());
        assertEquals(artifact.program().schema(), diagnosed.schema());
        assertEquals(program.algorithms().stream().map(algorithm -> algorithm.name()).toList(),
                diagnosed.statefulTraining().orElseThrow().algorithms().stream().map(algorithm -> algorithm.name()).toList());
        assertEquals(List.of("weights", "bias"), program.algorithms().stream().map(algorithm -> algorithm.name()).toList());
        assertEquals(List.of("x", "target"), program.algorithms().getFirst().update().orElseThrow().inputs());
        assertEquals(List.of("next_w", "next_iteration"), program.algorithms().getFirst().update().orElseThrow().outputs());
        assertTrue(artifact.inferenceOnly().program().statefulTraining().isEmpty());
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).statefulTraining(artifact)) {
                assertPrediction(session, 5);
                session.initialize();
                assertPrediction(session, 9);
                assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(scalar(2))));
                assertPrediction(session, 9);
                assertEquals(List.of(7f, 6f), scalars(session.step(0, List.of(scalar(2), scalar(1)))));
                assertEquals(List.of(12f, 7f), scalars(session.step(0, List.of(scalar(2), scalar(2)))));
                assertEquals(List.of(), session.step(1, List.of(scalar(2))));
                assertPrediction(session, 49);

                var snapshot = session.artifact();
                var saved = directory.resolve(provider + ".synmodel");
                Artifacts.save(saved, snapshot);
                var restored = Artifacts.load(saved);
                for (var entry : snapshot.state().schema().entries())
                    assertEquals(-1L, snapshot.state().data(entry.name()).mismatch(restored.state().data(entry.name())));
                assertEquals(Artifacts.programFingerprint(snapshot.program()), Artifacts.programFingerprint(restored.program()));
                verifyResume(Execution.on(runtime).statefulTraining(restored));
                for (var storage : List.of(Onnx.WeightStorage.EMBEDDED, Onnx.WeightStorage.EXTERNAL)) {
                    var result = directory.resolve(provider + "-" + storage + ".onnx");
                    Onnx.write(result, restored, storage);
                    var exported = ModelProto.parseFrom(Files.readAllBytes(result));
                    assertEquals(2, exported.getTrainingInfoCount());
                    assertEquals("y", exported.getTrainingInfo(1).getUpdateBinding(0).getValue());
                    verifyResume(Execution.on(runtime).statefulTraining(Onnx.read(result)));
                }
            }
        }
    }

    @Test void appliesInferenceAndPhaseShapeConstraintsWithoutChangingPrediction() throws Exception {
        var f32 = OnnxTensor.FLOAT32;
        var x = f32.descriptor(Shape.ofDimensions(new DynamicDimension("N")));
        var reference = f32.descriptor(Shape.ofDimensions(new DynamicDimension("R")));
        var target = f32.descriptor(Shape.ofDimensions(new DynamicDimension("M")));
        var scalar = f32.descriptor(Shape.scalar());
        var axis = AttributeProto.newBuilder().setName("axis").setType(AttributeProto.AttributeType.INT).setI(0);
        var root = GraphProto.newBuilder().setName("shape_constraints")
                .addInput(valueInfo("x", x)).addInput(valueInfo("reference", reference))
                .addInitializer(tensor("w", f32, Shape.scalar()).addFloatData(9))
                .addNode(node("Identity", "prediction", "w")).addOutput(valueInfo("prediction", scalar))
                .addNode(node("Concat", "input_witness", "x", "x").addAttribute(axis))
                .addValueInfo(valueInfo("input_witness", reference));
        var update = GraphProto.newBuilder().setName("update").addInput(valueInfo("target", target))
                .addNode(node("Concat", "phase_witness", "target", "target").addAttribute(axis))
                .addValueInfo(valueInfo("phase_witness", reference))
                .addNode(node("ReduceSum", "next", "target")
                        .addAttribute(AttributeProto.newBuilder().setName("keepdims").setType(AttributeProto.AttributeType.INT).setI(0)))
                .addOutput(valueInfo("next", scalar));
        var rebind = GraphProto.newBuilder().setName("rebind")
                .addNode(node("Identity", "fixed", "x")).addOutput(valueInfo("fixed", f32.descriptor(Shape.of(2))));
        var model = model(root)
                .addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(update).addUpdateBinding(binding("w", "next")))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(rebind));
        var args = List.of(vector(2, 3), vector(0, 0, 0, 0));
        roundTrip(model, session -> {
            assertEquals(List.of(9f), scalars(session.predict(args)));
            assertEquals(List.of(7f), scalars(session.step(0, List.of(args.get(0), args.get(1), vector(3, 4)))));
            assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(args.get(0), args.get(1), vector(1))));
            assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(args.get(0), vector(0, 0), vector(1))));
            assertEquals(List.of(7f), scalars(session.predict(args)));
            assertArrayEquals(new float[]{2, 3}, session.step(1, args).getFirst().toFloatArray());
            var other = List.of(vector(2, 3, 4), vector(0, 0, 0, 0, 0, 0));
            assertEquals(List.of(7f), scalars(session.predict(other)));
            assertThrows(IllegalArgumentException.class, () -> session.step(1, other));
        });
    }

    @Test void retainsAnInheritedRuntimeOutputCheckDuringAnUpdate() throws Exception {
        var scalar = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var hits = new DynamicDimension("hits");
        var root = GraphProto.newBuilder().setName("runtime_output_constraint")
                .addInput(valueInfo("mask", OnnxTensor.FLOAT32.descriptor(Shape.of(3))))
                .addInput(valueInfo("reference", OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(hits))))
                .addInitializer(tensor("w", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(4))
                .addNode(node("Identity", "prediction", "w")).addOutput(valueInfo("prediction", scalar))
                .addNode(node("NonZero", "indices", "mask"))
                .addOutput(valueInfo("indices", OnnxTensor.INT64.descriptor(Shape.ofDimensions(new StaticDimension(1), hits))));
        var update = GraphProto.newBuilder().setName("update")
                .addInitializer(tensor("one", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Add", "next", "w", "one")).addOutput(valueInfo("next", scalar));
        roundTrip(model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(update).addUpdateBinding(binding("w", "next"))),
                session -> {
                    var valid = List.of(vector(1, 0, 1), vector(0, 0));
                    assertEquals(5f, session.step(0, valid).getFirst().toFloatArray()[0]);
                    assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(vector(1, 0, 0), vector(0, 0))));
                    assertEquals(5f, session.predict(valid).getFirst().toFloatArray()[0]);
                });
    }

    @Test void updatesAndRollsBackStateWhenGradientRankVariesBetweenSteps() throws Exception {
        var preview = "ai.onnx.preview.training";
        var vector = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var root = GraphProto.newBuilder().setName("rank_polymorphic_training")
                .addInitializer(tensor("w", OnnxTensor.FLOAT32, Shape.of(2)).addFloatData(2).addFloatData(-3))
                .addNode(node("Identity", "prediction", "w")).addOutput(valueInfo("prediction", vector));
        var update = GraphProto.newBuilder().setName("differentiate")
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(Shape.ofDimensions(new DynamicDimension("rank")))))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("Reshape", "x", "w", "dimensions"))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(OnnxExport.integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x").setDomain(preview)
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss"))))
                .addNode(node("Reshape", "flat_dx", "dx", "flatten"))
                .addNode(node("Sub", "next", "w", "flat_dx")).addOutput(valueInfo("next", vector));
        roundTrip(model(root).addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(preview).setVersion(1))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(update).addUpdateBinding(binding("w", "next"))),
                session -> {
                    assertArrayEquals(new float[]{2, -3}, session.predict(List.of()).getFirst().toFloatArray(), 0f);
                    assertArrayEquals(new float[]{-2, 3}, session.step(0, List.of(HostValue.longs(Shape.of(2), 2, 1)))
                            .getFirst().toFloatArray(), 0f);
                    assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(HostValue.longs(Shape.of(1), 3))));
                    assertArrayEquals(new float[]{-2, 3}, session.predict(List.of()).getFirst().toFloatArray(), 0f);
                    assertArrayEquals(new float[]{2, -3}, session.step(0, List.of(HostValue.longs(Shape.of(1), 2)))
                            .getFirst().toFloatArray(), 0f);
                });
    }

    @Test void checksDynamicWritesAndRollsBackAnEntireInitialization() throws Exception {
        var staticIndices = Shape.of(1, 2);
        var indices = OnnxTensor.INT64.descriptor(staticIndices);
        var dynamicIndices = OnnxTensor.INT64.descriptor(Shape.ofDimensions(new StaticDimension(1), new DynamicDimension("hits")));
        var f32 = OnnxTensor.FLOAT32;
        var inputShape = Shape.of(3);
        var root = GraphProto.newBuilder().setName("dynamic_state")
                .addInitializer(tensor("ledger", OnnxTensor.INT64, staticIndices).addInt64Data(8).addInt64Data(9))
                .addNode(node("Identity", "prediction", "ledger")).addOutput(valueInfo("prediction", indices));
        var update = GraphProto.newBuilder().setName("update").addInput(valueInfo("mask", f32.descriptor(inputShape)))
                .addInput(valueInfo("expected_hits", f32.descriptor(Shape.ofDimensions(new DynamicDimension("hits")))))
                .addNode(node("NonZero", "next_ledger", "mask")).addOutput(valueInfo("next_ledger", dynamicIndices));
        addRandomOutput(update);
        var initialize = GraphProto.newBuilder().setName("initialize")
                .addInitializer(tensor("baseline", OnnxTensor.INT64, staticIndices).addInt64Data(4).addInt64Data(5))
                .addNode(node("Identity", "initial_ledger", "baseline")).addOutput(valueInfo("initial_ledger", indices));
        addRandomOutput(initialize);
        var checked = GraphProto.newBuilder().setName("checked_initialization")
                .addInitializer(tensor("mask", f32, inputShape).addFloatData(1).addFloatData(0).addFloatData(2))
                .addNode(node("NonZero", "checked", "mask"))
                .addOutput(valueInfo("checked", OnnxTensor.INT64.descriptor(Shape.of(1, 1))));
        var model = model(root)
                .addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(initialize).setAlgorithm(update)
                        .addInitializationBinding(binding("ledger", "initial_ledger")).addUpdateBinding(binding("ledger", "next_ledger")))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(checked)
                        .setAlgorithm(GraphProto.newBuilder().setName("check")));
        roundTrip(model, session -> {
            assertArrayEquals(new long[]{8, 9}, session.predict(List.of()).getFirst().toLongArray());
            assertArrayEquals(new long[]{0, 2}, session.step(0, List.of(vector(1, 0, 2), vector(0, 0))).getFirst().toLongArray());
            var snapshot = session.snapshot();
            assertTrue(snapshot.schema().entries().stream().anyMatch(entry -> entry.role() == StateRole.RNG));
            assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(vector(1, 1, 0), vector(0))));
            assertThrows(IllegalArgumentException.class, () -> session.step(0, List.of(vector(0, 0, 2), vector(0))));
            assertArrayEquals(new long[]{0, 2}, session.predict(List.of()).getFirst().toLongArray());
            assertThrows(IllegalArgumentException.class, session::initialize);
            assertArrayEquals(new long[]{0, 2}, session.predict(List.of()).getFirst().toLongArray());
            var after = session.snapshot();
            for (var entry : snapshot.schema().entries()) {
                assertEquals(-1L, snapshot.data(entry.name()).mismatch(after.data(entry.name())), entry.name());
            }
        });
        checked.setOutput(0, valueInfo("checked", indices));
        model.getTrainingInfoBuilder(1).setInitialization(checked);
        roundTrip(model, session -> {
            session.initialize();
            assertArrayEquals(new long[]{4, 5}, session.predict(List.of()).getFirst().toLongArray());
        });
    }

    private static void addRandomOutput(GraphProto.Builder graph) {
        var shape = AttributeProto.newBuilder().setName("shape").setType(AttributeProto.AttributeType.INTS).addInts(1);
        var seed = AttributeProto.newBuilder().setName("seed").setType(AttributeProto.AttributeType.FLOAT).setF(4);
        graph.addNode(node("RandomUniform", "noise").addAttribute(shape).addAttribute(seed))
                .addOutput(valueInfo("noise", OnnxTensor.FLOAT32.descriptor(Shape.of(1))));
    }

    private void roundTrip(ModelProto.Builder model, Consumer<StatefulTrainingSession> check) throws IOException {
        var source = directory.resolve("phase.onnx");
        var artifact = directory.resolve("phase.synmodel");
        var exported = directory.resolve("phase-export.onnx");
        Files.write(source, model.build().toByteArray());
        var imported = Onnx.read(source);
        Artifacts.save(artifact, imported);
        var restored = Artifacts.load(artifact);
        Onnx.write(exported, restored);
        List<ModelArtifact> variants = List.of(imported, restored, Onnx.read(exported));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var variant : variants) {
                    try (var session = Execution.on(runtime).statefulTraining(variant)) { check.accept(session); }
                }
            }
        }
    }

    private static ModelProto.Builder model(GraphProto.Builder root) {
        return ModelProto.newBuilder().setIrVersion(7).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17));
    }

    private static HostValue vector(float... values) { return HostValue.floats(Shape.of(values.length), values); }

    @Test void rejectsRepeatedUpdateTargetsAndOutOfScopeInitialization() throws Exception {
        var invalid = directory.resolve("invalid.onnx");
        var repeated = training();
        repeated.getTrainingInfoBuilder(1).setUpdateBinding(0, binding("w", "y"));
        Files.write(invalid, repeated.build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(invalid)).getMessage().contains("Duplicate ONNX update_binding target"));
        var outOfScope = training();
        outOfScope.getTrainingInfoBuilder(0).getInitializationBuilder().getNodeBuilder(0).setInput(0, "w");
        Files.write(invalid, outOfScope.build().toByteArray());
        assertThrows(IOException.class, () -> Onnx.read(invalid));
    }

    private static void verifyResume(StatefulTrainingSession session) {
        try (session) {
            assertPrediction(session, 49);
            assertEquals(List.of(21f, 8f), scalars(session.step(0, List.of(scalar(2), scalar(3)))));
            assertPrediction(session, 67);
            session.initialize();
            assertPrediction(session, 9);
            assertEquals(List.of(7f, 6f), scalars(session.step(0, List.of(scalar(2), scalar(1)))));
        }
    }

    private static void assertPrediction(StatefulTrainingSession session, float expected) {
        assertEquals(List.of(expected), scalars(session.predict(List.of(scalar(2)))));
    }

    private static List<Float> scalars(List<HostValue> values) {
        return values.stream().map(value -> value.toFloatArray()[0]).toList();
    }

    private static HostValue scalar(float value) { return HostValue.floats(Shape.scalar(), value); }

    private static StringStringEntryProto.Builder binding(String slot, String result) {
        return StringStringEntryProto.newBuilder().setKey(slot).setValue(result);
    }

    private static ModelProto.Builder training() {
        var f32 = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var root = GraphProto.newBuilder().setName("linear").addInput(valueInfo("x", f32)).addOutput(valueInfo("y", f32))
                .addInitializer(tensor("w", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(2))
                .addInitializer(tensor("b", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Mul", "product", "w", "x")).addNode(node("Add", "y", "product", "b"));
        var init = GraphProto.newBuilder().setName("init_weights")
                .addInitializer(tensor("three", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(3))
                .addInitializer(tensor("five", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(5))
                .addNode(node("Identity", "initial_w", "three")).addNode(node("Identity", "initial_iteration", "five"))
                .addOutput(valueInfo("initial_w", f32)).addOutput(valueInfo("initial_iteration", f32));
        var update = GraphProto.newBuilder().setName("weights").addInput(valueInfo("target", f32))
                .addInitializer(tensor("iteration", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(0))
                .addInitializer(tensor("one", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addNode(node("Sub", "next_w", "product", "target")).addNode(node("Add", "next_iteration", "iteration", "one"))
                .addOutput(valueInfo("next_w", f32)).addOutput(valueInfo("next_iteration", f32));
        var initLast = GraphProto.newBuilder().setName("init_last")
                .addInitializer(tensor("four", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(4))
                .addNode(node("Identity", "last_w", "four")).addOutput(valueInfo("last_w", f32));
        return ModelProto.newBuilder().setIrVersion(7).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(init).setAlgorithm(update)
                        .addInitializationBinding(binding("w", "initial_w"))
                        .addInitializationBinding(binding("iteration", "initial_iteration"))
                        .addUpdateBinding(binding("w", "next_w")).addUpdateBinding(binding("iteration", "next_iteration")))
                .addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(initLast)
                        .setAlgorithm(GraphProto.newBuilder().setName("bias"))
                        .addInitializationBinding(binding("w", "last_w")).addUpdateBinding(binding("b", "y")));
    }
}
