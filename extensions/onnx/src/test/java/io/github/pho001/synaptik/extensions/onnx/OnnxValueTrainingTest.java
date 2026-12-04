package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.SparseTensorValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxValueTrainingTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final ValueType.Text TEXT = new ValueType.Text(SCALAR);
    private static final ValueType.Sparse SPARSE = new ValueType.Sparse(OnnxTensor.FLOAT32.descriptor(Shape.of(2)));
    private static final ValueType.Complex COMPLEX = new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX64, SCALAR);
    @TempDir Path directory;

    @Test void structuredPhasesUseStepDefaultsWithoutOverwritingThemAndRoundTripTheCheckpoint() throws Exception {
        var source = directory.resolve("value-training.onnx");
        Files.write(source, stringTraining().toByteArray());
        var original = Onnx.read(source);
        assertEquals(List.of("x"), original.program().inputNames());
        var sequence = SequenceValue.of(TEXT, List.of(text("first"), text("čaj")));
        var inputs = List.of(scalar(2), sequence);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).statefulTraining(original)) {
                var x = List.of(scalar(2));
                assertEquals(4f, number(session.predict(x).getFirst()));
                session.initialize();
                assertEquals(2f, number(session.predict(x).getFirst()));
                assertThrows(IllegalArgumentException.class, () -> session.stepValues(0, inputs, Map.of("weight", scalar(7))));
                assertThrows(IllegalArgumentException.class, () -> session.stepValues(0, inputs, Map.of("delta", text("wrong"))));
                assertEquals(2f, number(session.predict(x).getFirst()));
                var suppliedSparse = SparseTensorValue.of(SPARSE, HostValue.longs(Shape.of(1), 0), HostValue.floats(Shape.of(1), 7));
                var overridden = session.stepValues(0, inputs, Map.of("position", HostValue.longs(SCALAR, 1), "suffix", text("☕"),
                        "delta", scalar(3), "iteration", scalar(4), "sparse", suppliedSparse));
                verify(overridden, "čaj☕", 4, 5, 7, 0);
                assertEquals(8f, number(session.predict(x).getFirst()));
                verify(session.stepValues(0, inputs), "first!", 5, 6, 0, 11);
                assertEquals(10f, number(session.predict(x).getFirst()));

                var path = directory.resolve(provider + ".synmodel");
                var snapshot = session.artifact();
                Artifacts.save(path, snapshot);
                var saved = Artifacts.loadCurrent(path);
                for (var entry : snapshot.state().schema().entries())
                    assertEquals(-1L, snapshot.state().data(entry.name()).mismatch(saved.state().data(entry.name())));
                assertEquals(Artifacts.programFingerprint(snapshot.program()), Artifacts.programFingerprint(saved.program()));
                var onnx = directory.resolve(provider + "-structured.onnx");
                Onnx.write(onnx, saved, Onnx.WeightStorage.EXTERNAL, new Onnx.ExportOptions(true, false));
                var wire = ModelProto.parseFrom(Files.readAllBytes(onnx));
                var algorithm = wire.getTrainingInfo(0).getAlgorithm();
                assertEquals(List.of("position", "names", "suffix", "delta", "iteration", "sparse"),
                        algorithm.getInputList().stream().map(ValueInfoProto::getName).toList());
                assertFalse(wire.getGraph().getInitializerList().stream().anyMatch(t -> t.getName().equals("iteration")));
                assertEquals(TensorProto.DataLocation.EXTERNAL, algorithm.getInitializerList().stream()
                        .filter(t -> t.getName().equals("iteration")).findFirst().orElseThrow().getDataLocation());
                assertEquals(TensorProto.DataLocation.EXTERNAL, algorithm.getSparseInitializer(0).getIndices().getDataLocation());
                for (var model : List.of(saved, Onnx.read(onnx))) {
                    try (var reopened = Execution.on(runtime).statefulTraining(model)) {
                        assertEquals(10f, number(reopened.predict(x).getFirst()));
                        verify(reopened.stepValues(0, inputs), "first!", 6, 7, 0, 11);
                        reopened.initialize();
                        assertEquals(2f, number(reopened.predict(x).getFirst()));
                        verify(reopened.stepValues(0, inputs), "first!", 2, 1, 0, 11);
                    }
                }
            }
        }
    }

    @Test void complexUpdatePublishesTheExactLanesAndCanBeExportedBeforeReset() throws Exception {
        var root = GraphProto.newBuilder().setName("complex_prediction")
                .addInitializer(complex("weight", 2, 5))
                .addNode(node("Identity", "prediction", "weight")).addOutput(OnnxValueTypes.port("prediction", COMPLEX));
        var train = GraphProto.newBuilder().setName("replace_complex")
                .addInput(OnnxValueTypes.port("replacement", COMPLEX)).addInitializer(complex("replacement", 6, 7))
                .addNode(node("Identity", "next", "replacement")).addOutput(OnnxValueTypes.port("next", COMPLEX));
        var source = directory.resolve("complex.onnx");
        Files.write(source, model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(train)
                .addUpdateBinding(binding("weight", "next"))).build().toByteArray());
        var artifact = Onnx.read(source);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).statefulTraining(artifact)) {
                assertLanes(session.predictValues(List.of()).getFirst(), 2, 5);
                var replacement = ComplexTensorValue.of(COMPLEX.precision(), SCALAR, HostValue.floats(Shape.of(2), -0f, 8));
                assertLanes(session.stepValues(0, List.of(), Map.of("replacement", replacement)).getFirst(), -0f, 8);
                assertLanes(session.predictValues(List.of()).getFirst(), -0f, 8);
                var output = directory.resolve(provider + "-complex.onnx");
                Onnx.write(output, session.artifact(), Onnx.WeightStorage.EMBEDDED);
                try (var restored = Execution.on(runtime).statefulTraining(Onnx.read(output))) {
                    assertLanes(restored.predictValues(List.of()).getFirst(), -0f, 8);
                    restored.initialize();
                    assertLanes(restored.predictValues(List.of()).getFirst(), 2, 5);
                    assertLanes(restored.stepValues(0, List.of()).getFirst(), 6, 7);
                }
            }
        }
    }

    @Test void inferenceInitializerCanBeADefaultOnlyForTheAlgorithm() throws Exception {
        var root = GraphProto.newBuilder().setName("inference")
                .addInitializer(writtenText("word", "saved"))
                .addNode(node("Identity", "prediction", "word")).addOutput(OnnxValueTypes.port("prediction", TEXT));
        var phase = GraphProto.newBuilder().setName("algorithm").addInput(OnnxValueTypes.port("word", TEXT))
                .addNode(node("Identity", "reported", "word")).addOutput(OnnxValueTypes.port("reported", TEXT));
        var source = directory.resolve("guarded.onnx");
        Files.write(source, model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(phase)).build().toByteArray());
        var exported = directory.resolve("guarded-out.onnx");
        Onnx.write(exported, Onnx.read(source));
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertEquals(0, wire.getGraph().getInputCount());
        assertEquals("word", wire.getGraph().getInitializer(0).getName());
        assertEquals(List.of("word"), wire.getTrainingInfo(0).getAlgorithm().getInputList().stream().map(ValueInfoProto::getName).toList());
        assertTrue(wire.getTrainingInfo(0).getAlgorithm().getInitializerList().isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).statefulTraining(Onnx.read(exported))) {
            assertEquals(List.of("saved"), ((StringTensorValue) session.predictValues(List.of()).getFirst()).strings());
            assertEquals(List.of("override"), ((StringTensorValue) session.stepValues(0, List.of(), Map.of("word", text("override")))
                    .getFirst()).strings());
            assertEquals(List.of("saved"), ((StringTensorValue) session.stepValues(0, List.of()).getFirst()).strings());
            assertThrows(IllegalArgumentException.class, () -> session.predictValues(List.of(), Map.of("word", text("override"))));
        }
    }

    private static ModelProto stringTraining() {
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var root = GraphProto.newBuilder().setName("prediction").addInput(valueInfo("x", f32))
                .addInitializer(tensor("weight", OnnxTensor.FLOAT32, SCALAR).addFloatData(2))
                .addNode(node("Mul", "y", "x", "weight")).addOutput(valueInfo("y", f32));
        var init = GraphProto.newBuilder().setName("reset")
                .addInitializer(writtenText("first", "x")).addInitializer(writtenText("second", "y")).addInitializer(writtenText("expected", "xy"))
                .addNode(node("StringConcat", "joined", "first", "second"))
                .addNode(node("Equal", "matched", "joined", "expected"))
                .addNode(node("Cast", "initial", "matched").addAttribute(AttributeProto.newBuilder().setName("to")
                        .setType(AttributeProto.AttributeType.INT).setI(OnnxTensor.FLOAT32.number)))
                .addOutput(valueInfo("initial", f32));
        var opt = new ValueType.OptionalValue(TEXT);
        var train = GraphProto.newBuilder().setName("update")
                .addInput(valueInfo("position", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("names", new ValueType.Sequence(TEXT)))
                .addInput(OnnxValueTypes.port("suffix", TEXT)).addInput(valueInfo("delta", f32)).addInput(valueInfo("iteration", f32))
                .addInput(OnnxValueTypes.port("sparse", SPARSE))
                .addInitializer(tensor("position", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(writtenText("suffix", "!"))
                .addInitializer(tensor("delta", OnnxTensor.FLOAT32, SCALAR).addFloatData(1))
                .addInitializer(tensor("iteration", OnnxTensor.FLOAT32, SCALAR).addFloatData(0))
                .addInitializer(tensor("one", OnnxTensor.FLOAT32, SCALAR).addFloatData(1))
                .addSparseInitializer(SparseTensorProto.newBuilder().addDims(2)
                        .setValues(tensor("sparse", OnnxTensor.FLOAT32, Shape.of(1)).addFloatData(11))
                        .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(1)))
                .addNode(node("SequenceAt", "selected", "names", "position"))
                .addNode(node("StringConcat", "message", "selected", "suffix"))
                .addNode(node("Optional", "label", "message"))
                .addNode(node("Add", "next_weight", "weight", "delta"))
                .addNode(node("Add", "next_iteration", "iteration", "one"))
                .addNode(node("Identity", "seen_sparse", "sparse"))
                .addOutput(OnnxValueTypes.port("label", opt)).addOutput(valueInfo("next_weight", f32))
                .addOutput(valueInfo("next_iteration", f32)).addOutput(OnnxValueTypes.port("seen_sparse", SPARSE));
        return model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setInitialization(init).setAlgorithm(train)
                .addInitializationBinding(binding("weight", "initial"))
                .addUpdateBinding(binding("weight", "next_weight")).addUpdateBinding(binding("iteration", "next_iteration"))).build();
    }

    private static ModelProto.Builder model(GraphProto.Builder root) {
        return ModelProto.newBuilder().setIrVersion(9).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20));
    }

    private static void verify(List<Value> results, String label, float weight, float iteration, float left, float right) {
        assertEquals(List.of(label), ((StringTensorValue) ((OptionalValue) results.get(0)).value().orElseThrow()).strings());
        assertEquals(weight, number(results.get(1)));
        assertEquals(iteration, number(results.get(2)));
        assertArrayEquals(new float[]{left, right},
                ((HostValue) ((SparseTensorValue) results.get(3)).toDenseValue()).toFloatArray());
    }

    private static void assertLanes(Value value, float real, float imaginary) {
        assertArrayEquals(new float[]{real, imaginary}, ((ComplexTensorValue) value).interleaved().toFloatArray());
    }

    private static StringStringEntryProto.Builder binding(String destination, String publication) {
        return StringStringEntryProto.newBuilder().setKey(destination).setValue(publication);
    }

    private static TensorProto.Builder writtenText(String name, String value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.STRING).addStringData(ByteString.copyFromUtf8(value));
    }

    private static TensorProto.Builder complex(String name, float real, float imaginary) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.dtype(COMPLEX)).addFloatData(real).addFloatData(imaginary);
    }

    private static StringTensorValue text(String value) { return StringTensorValue.of(SCALAR, List.of(value)); }
    private static HostValue scalar(float value) { return HostValue.floats(SCALAR, value); }
    private static float number(Value value) { return ((HostValue) value).toFloatArray()[0]; }
}
