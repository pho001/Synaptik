package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.SparseTensorValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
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

class OnnxPersistentTrainingTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final ValueType.Text TEXT = new ValueType.Text(SCALAR);
    private static final ValueType.Sparse SPARSE = new ValueType.Sparse(OnnxTensor.FLOAT32.descriptor(Shape.of(5)));
    private static final ValueType.SparseSpecial SPARSE_TEXT = new ValueType.SparseSpecial(new ValueType.Text(Shape.of(5)));
    private static final Onnx.ExportOptions ALLOW_TYPED_ALIASES = new Onnx.ExportOptions(true, false);
    @TempDir Path directory;

    @Test void updatesUnicodeAndSparseStorageAndRestoresTheOriginalInitializers() throws Exception {
        var root = GraphProto.newBuilder().setName("saved_values")
                .addInput(OnnxValueTypes.port("word", TEXT)).addInitializer(textInitializer("word", "original"))
                .addSparseInitializer(SparseTensorProto.newBuilder().addDims(5)
                        .setValues(tensor("slots", OnnxTensor.FLOAT32, Shape.of(1)).addFloatData(4))
                        .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(4)))
                .addValueInfo(OnnxValueTypes.port("slots", SPARSE))
                .addNode(node("Identity", "seen_word", "word")).addOutput(OnnxValueTypes.port("seen_word", TEXT))
                .addNode(node("Identity", "seen_slots", "slots")).addOutput(OnnxValueTypes.port("seen_slots", SPARSE));
        var update = GraphProto.newBuilder().setName("replace_values")
                .addInput(OnnxValueTypes.port("new_word", TEXT)).addInput(OnnxValueTypes.port("new_slots", SPARSE))
                .addNode(node("Identity", "previous", "seen_word")).addOutput(OnnxValueTypes.port("previous", TEXT))
                .addNode(node("Identity", "next_word", "new_word")).addOutput(OnnxValueTypes.port("next_word", TEXT))
                .addNode(node("Identity", "next_slots", "new_slots")).addOutput(OnnxValueTypes.port("next_slots", SPARSE));
        var artifact = read("host-state", model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(update)
                .addUpdateBinding(binding("word", "next_word")).addUpdateBinding(binding("slots", "next_slots"))));
        var next = sparse(new long[]{0, 2, 4}, 3f, -0f, 5f);
        var updatedWord = text("žluťoučký\0☕");
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).statefulTraining(artifact)) {
                assertValues(session.predictValues(List.of()), "original", sparse(new long[]{4}, 4f));
                var outputs = session.stepValues(0, List.of(updatedWord, next), Map.of("word", text("ephemeral")));
                assertEquals(List.of("ephemeral"), strings(outputs.getFirst()));
                assertValues(session.predictValues(List.of()), updatedWord.strings().getFirst(), next);
                assertThrows(IllegalArgumentException.class, () -> session.stepValues(0, List.of(text("bad"), updatedWord)));
                assertValues(session.predictValues(List.of()), updatedWord.strings().getFirst(), next);
                var checkpoint = session.artifact();
                var saved = directory.resolve(provider + "-host.synmodel");
                Artifacts.save(saved, checkpoint);
                var restored = Artifacts.load(saved);
                assertEquals(checkpoint.storedValues(), restored.storedValues());
                assertEquals(Artifacts.programFingerprint(artifact.program()), Artifacts.programFingerprint(restored.program()));
                var prediction = directory.resolve(provider + "-prediction.synmodel");
                try (var inference = Execution.on(runtime).load(restored).compileInference()) {
                    assertValues(inference.runValues(List.of()), updatedWord.strings().getFirst(), next);
                    inference.save(prediction);
                }
                var projected = Artifacts.load(prediction);
                assertTrue(projected.program().statefulTraining().isEmpty());
                assertEquals(restored.inferenceOnly().storedValues(), projected.storedValues());
                try (var reopened = Execution.on(runtime).load(projected).compileInference()) {
                    assertValues(reopened.runValues(List.of()), updatedWord.strings().getFirst(), next);
                }
                var onnx = directory.resolve(provider + "-host.onnx");
                var refused = assertThrows(java.io.IOException.class, () -> Onnx.write(onnx, restored, Onnx.WeightStorage.EXTERNAL));
                assertTrue(refused.getMessage().contains("::ValueIdentity@1"), refused::getMessage);
                assertFalse(Files.exists(onnx));
                Onnx.write(onnx, restored, Onnx.WeightStorage.EXTERNAL, ALLOW_TYPED_ALIASES);
                var wire = ModelProto.parseFrom(Files.readAllBytes(onnx));
                assertEquals(3L, wire.getGraph().getSparseInitializer(0).getValues().getDims(0));
                assertEquals(TensorProto.DataLocation.EXTERNAL, wire.getTrainingInfo(0).getInitialization()
                        .getSparseInitializer(0).getIndices().getDataLocation());
                for (var copy : List.of(restored, Onnx.read(onnx))) {
                    try (var reopened = Execution.on(runtime).statefulTraining(copy)) {
                        assertValues(reopened.predictValues(List.of()), updatedWord.strings().getFirst(), next);
                        reopened.initialize();
                        assertValues(reopened.predictValues(List.of()), "original", sparse(new long[]{4}, 4f));
                    }
                }
            }
        }
    }

    @Test void sparseStringLocalStateKeepsEmptyStoredElementsAndChangingNnz() throws Exception {
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var root = GraphProto.newBuilder().setName("predict").addInput(valueInfo("x", scalar))
                .addNode(node("Identity", "y", "x")).addOutput(valueInfo("y", scalar));
        var phase = GraphProto.newBuilder().setName("sparse_optimizer_state")
                .addInput(OnnxValueTypes.port("sparse_text", SPARSE_TEXT)).addInput(OnnxValueTypes.port("written", SPARSE_TEXT))
                .addSparseInitializer(SparseTensorProto.newBuilder().addDims(5)
                        .setValues(textInitializer("sparse_text", "old").addDims(1))
                        .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(3)))
                .addNode(node("Identity", "before", "sparse_text")).addOutput(OnnxValueTypes.port("before", SPARSE_TEXT))
                .addNode(node("Identity", "next", "written")).addOutput(OnnxValueTypes.port("next", SPARSE_TEXT));
        var artifact = read("local-sparse-text", model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(phase)
                .addUpdateBinding(binding("sparse_text", "next"))));
        var replacement = SparseTensorValue.of(SPARSE_TEXT, HostValue.longs(Shape.of(2), 0, 4),
                StringTensorValue.of(Shape.of(2), List.of("", "東京")));
        var arguments = List.of(HostValue.floats(SCALAR, 0), replacement);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).statefulTraining(artifact)) {
            assertSparseText(session.stepValues(0, arguments).getFirst(), new long[]{3}, List.of("old"));
            var onnx = directory.resolve("sparse-text.onnx");
            Onnx.write(onnx, session.artifact(), Onnx.WeightStorage.EMBEDDED, ALLOW_TYPED_ALIASES);
            try (var reopened = Execution.on(runtime).statefulTraining(Onnx.read(onnx))) {
                assertSparseText(reopened.stepValues(0, arguments).getFirst(), new long[]{0, 4}, List.of("", "東京"));
                reopened.initialize();
                assertSparseText(reopened.stepValues(0, arguments).getFirst(), new long[]{3}, List.of("old"));
            }
        }
    }

    @Test void rngAdvancesAcrossLoopVisitsAndRollsBackOnFailureAndResumesExactlyInSynmodel() throws Exception {
        var vector = OnnxTensor.FLOAT32.descriptor(Shape.of(8));
        var booleanScalar = OnnxTensor.BOOL.descriptor(SCALAR);
        var intScalar = OnnxTensor.INT64.descriptor(SCALAR);
        var root = GraphProto.newBuilder().setName("random_prediction")
                .addInitializer(tensor("weights", OnnxTensor.FLOAT32, Shape.of(8)).addAllFloatData(java.util.Collections.nCopies(8, 0f)))
                .addNode(draw("sample")).addNode(node("Add", "prediction", "sample", "weights"))
                .addOutput(valueInfo("prediction", vector));
        var body = GraphProto.newBuilder().setName("draw_each_visit")
                .addInput(valueInfo("i", intScalar)).addInput(valueInfo("condition", booleanScalar))
                .addNode(node("Identity", "again", "condition")).addOutput(valueInfo("again", booleanScalar))
                .addNode(draw("drawn")).addOutput(valueInfo("drawn", vector));
        var sequence = new ValueType.Sequence(TEXT);
        var phase = GraphProto.newBuilder().setName("random_updates").addInput(OnnxValueTypes.port("labels", sequence))
                .addInitializer(tensor("iterations", OnnxTensor.INT64, SCALAR).addInt64Data(2))
                .addInitializer(tensor("enter", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("zero", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("Loop", "samples", "iterations", "enter").addAttribute(AttributeProto.newBuilder()
                        .setName("body").setType(AttributeProto.AttributeType.GRAPH).setG(body)))
                .addNode(node("SequenceAt", "label", "labels", "zero"))
                .addNode(draw("tail"))
                .addOutput(valueInfo("samples", OnnxTensor.FLOAT32.descriptor(Shape.of(2, 8))))
                .addOutput(OnnxValueTypes.port("label", TEXT)).addOutput(valueInfo("tail", vector));
        var initialization = GraphProto.newBuilder().setName("sample_initial_weights")
                .addNode(draw("initial")).addOutput(valueInfo("initial", vector));
        var artifact = read("random", model(root).addTrainingInfo(TrainingInfoProto.newBuilder().setAlgorithm(phase)
                .setInitialization(initialization).addInitializationBinding(binding("weights", "initial"))));
        var required = List.of(SequenceValue.of(TEXT, List.of(text("ok"))));
        var empty = List.of(SequenceValue.of(TEXT, List.of()));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).statefulTraining(artifact)) {
                session.initialize();
                var before = session.snapshot();
                assertEquals(3, before.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).count());
                assertThrows(IllegalArgumentException.class, () -> session.stepValues(0, empty));
                var after = session.snapshot();
                for (var entry : before.schema().entries())
                    if (entry.role() == StateRole.RNG)
                        assertEquals(-1, before.data(entry.name()).mismatch(after.data(entry.name())));
                var forecast = floats(session.predict(List.of()).getFirst());
                var first = session.stepValues(0, required);
                assertDistinctDraws(first);
                var saved = directory.resolve(provider + "-rng.synmodel");
                Artifacts.save(saved, session.artifact());
                var nextForecast = floats(session.predict(List.of()).getFirst());
                assertFalse(Arrays.equals(forecast, nextForecast));
                var second = session.stepValues(0, required);
                assertFalse(Arrays.equals(floats(first.getFirst()), floats(second.getFirst())));
                var stored = Artifacts.load(saved);
                try (var inference = Execution.on(runtime).load(stored.inferenceOnly()).compileInference()) {
                    assertArrayEquals(nextForecast, floats(inference.run(List.of()).getFirst()));
                    assertFalse(Arrays.equals(nextForecast, floats(inference.run(List.of()).getFirst())));
                }
                try (var reopened = Execution.on(runtime).statefulTraining(stored)) {
                    assertArrayEquals(nextForecast, floats(reopened.predict(List.of()).getFirst()));
                    assertArrayEquals(floats(second.getFirst()), floats(reopened.stepValues(0, required).getFirst()));
                    reopened.initialize();
                    assertArrayEquals(forecast, floats(reopened.predict(List.of()).getFirst()));
                    assertArrayEquals(floats(first.getFirst()), floats(reopened.stepValues(0, required).getFirst()));
                }
                var onnx = directory.resolve(provider + "-rng.onnx");
                var failure = assertThrows(java.io.IOException.class, () -> Onnx.write(onnx, session.artifact()));
                assertTrue(failure.getMessage().contains("checkpoint of private training RNG slot"), failure::getMessage);
                assertFalse(Files.exists(onnx));
            }
        }
    }

    private static NodeProto.Builder draw(String name) {
        return node("RandomUniform", name).addAttribute(AttributeProto.newBuilder().setName("shape")
                        .setType(AttributeProto.AttributeType.INTS).addInts(8))
                .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeProto.AttributeType.FLOAT).setF(21));
    }

    private static void assertDistinctDraws(List<Value> results) {
        var pair = floats(results.getFirst());
        assertEquals(16, pair.length);
        assertFalse(Arrays.equals(pair, 0, 8, pair, 8, 16));
        assertFalse(Arrays.equals(pair, 8, 16, floats(results.get(2)), 0, 8));
        for (float value : pair) assertTrue(value >= 0 && value < 1);
    }

    private ModelArtifact read(String name, ModelProto.Builder proto) throws Exception {
        var path = directory.resolve(name + ".onnx");
        Files.write(path, proto.build().toByteArray());
        return Onnx.read(path);
    }

    private static ModelProto.Builder model(GraphProto.Builder root) {
        return ModelProto.newBuilder().setIrVersion(10).setGraph(root)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(20));
    }

    private static TensorProto.Builder textInitializer(String name, String value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.STRING).addStringData(ByteString.copyFromUtf8(value));
    }

    private static StringStringEntryProto.Builder binding(String name, String result) {
        return StringStringEntryProto.newBuilder().setKey(name).setValue(result);
    }

    private static SparseTensorValue sparse(long[] indices, float... values) {
        var packed = Shape.of(indices.length);
        return SparseTensorValue.of(SPARSE, HostValue.longs(packed, indices), HostValue.floats(packed, values));
    }

    private static void assertValues(List<Value> values, String expected, SparseTensorValue sparse) {
        assertEquals(List.of(expected), strings(values.getFirst()));
        assertArrayEquals(sparse.indices().toLongArray(), ((SparseTensorValue) values.get(1)).indices().toLongArray());
        assertArrayEquals(sparse.values().toFloatArray(), ((SparseTensorValue) values.get(1)).values().toFloatArray());
    }

    private static void assertSparseText(Value result, long[] indices, List<String> expected) {
        var sparse = (SparseTensorValue) result;
        assertArrayEquals(indices, sparse.indices().toLongArray());
        assertEquals(expected, strings(sparse.storedValues()));
    }

    private static float[] floats(Value value) { return ((HostValue) value).toFloatArray(); }
    private static List<String> strings(Value value) { return ((StringTensorValue) value).strings(); }
    private static StringTensorValue text(String value) { return StringTensorValue.of(SCALAR, List.of(value)); }
}
