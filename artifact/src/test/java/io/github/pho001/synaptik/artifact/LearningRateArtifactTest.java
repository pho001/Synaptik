package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.schedule.*;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class LearningRateArtifactTest {
    @TempDir Path directory;

    @Test void genuineV2ImportsMetricsWithoutInventingRuntimeLearningRate() throws Exception {
        Path old = directory.resolve("v2.synmodel");
        try (var input = getClass().getResourceAsStream("/legacy/model-v2.synmodel")) {
            assertNotNull(input);
            Files.copy(input, old);
        }
        assertEquals(2, ByteBuffer.wrap(Files.readAllBytes(old)).getInt(8));
        ModelArtifact imported = Artifacts.load(old);
        assertTrue(imported.program().structure().isEmpty());
        var training = imported.program().training().orElseThrow();
        assertTrue(training.learningRate().isEmpty());
        assertEquals(List.of("loss"), training.metrics());
        assertInstanceOf(AdamW.class, training.optimizer());
        assertTrue(training.lossScaling().isPresent());
        assertTrue(imported.program().evaluation().isPresent());
        Path current = directory.resolve("v5.synmodel");
        Artifacts.save(current, imported);
        assertEquals(5, ByteBuffer.wrap(Files.readAllBytes(current)).getInt(8));
        ModelArtifact restored = Artifacts.load(current);
        assertEquals(imported.program(), restored.program());
        assertRawEquals(imported.state(), restored.state());
    }

    @Test void roundTripsBothPoliciesRuntimeRawValuesAndNativeTrigVocabulary() throws Exception {
        for (LearningRateSchedule schedule : List.of(LearningRateSchedule.constant(),
                LearningRateSchedule.warmupCosine(3, 17).minRatio(.12))) {
            for (Optimizer optimizer : List.of(new Sgd(.25), new AdamW(.25, .9, .99, 1e-8, .1))) {
                var artifact = artifact(schedule, optimizer);
                var raw = raw(artifact.state());
                raw.put(LearningRateState.BASE_STATE, f64(.03125));
                raw.put(LearningRateState.FACTOR_STATE, f64(.125));
                raw.put(LearningRateState.stepState(optimizer), ByteBuffer.allocate(8).order(ByteOrder.nativeOrder())
                        .putLong(9_007_199_254_740_993L).array());
                artifact = new ModelArtifact(artifact.program(), StateSnapshot.of(artifact.state().schema(), raw));
                Path path = directory.resolve("scheduled.synmodel");
                Artifacts.save(path, artifact);
                var restored = Artifacts.load(path);
                assertEquals(artifact.program(), restored.program());
                assertEquals(Optional.of(schedule), restored.program().training().orElseThrow().learningRate());
                assertEquals(new LearningRateState(9_007_199_254_740_993L, .03125, .125),
                        LearningRateState.from(restored.state(), optimizer));
                assertRawEquals(artifact.state(), restored.state());
                var inference = restored.inferenceOnly();
                assertTrue(inference.program().training().isEmpty());
                assertEquals(List.of("p"), inference.state().schema().entries().stream().map(StateEntry::name).toList());
            }
        }
    }

    @Test void validatesRuntimeScalarsAndFrozenTelemetryAtColdAdmission() throws Exception {
        var artifact = artifact(LearningRateSchedule.constant(), new Sgd(.25));
        var training = artifact.program().training().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(training.graph(), training.modelSchema(),
                training.optimizer(), training.parameters(), training.lossScaling(), training.metrics()));
        for (var invalid : Map.of(LearningRateState.BASE_STATE, Double.NaN,
                LearningRateState.FACTOR_STATE, 1.1).entrySet()) {
            var raw = raw(artifact.state());
            raw.put(invalid.getKey(), f64(invalid.getValue()));
            assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(artifact.program(),
                    StateSnapshot.of(artifact.state().schema(), raw)));
        }
        Path path = directory.resolve("version.synmodel");
        Artifacts.save(path, artifact);
        byte[] bytes = Files.readAllBytes(path);
        ByteBuffer.wrap(bytes).putInt(8, 2);
        byte[] hash = MessageDigest.getInstance("SHA-256").digest(Arrays.copyOf(bytes, bytes.length - 32));
        System.arraycopy(hash, 0, bytes, bytes.length - 32, hash.length);
        Files.write(path, bytes);
        assertThrows(IOException.class, () -> Artifacts.load(path));
    }

    private static ModelArtifact artifact(LearningRateSchedule schedule, Optimizer optimizer) {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor())));
        var request = new TrainingRequest(p.mul(p), List.of(), schema, Map.of("p", p), List.of("p"))
                .withLearningRate(schedule);
        var step = switch (optimizer) {
            case Sgd sgd -> TrainingStep.sgd(request, sgd);
            case AdamW adam -> TrainingStep.adamW(request, adam);
            case Adam adam -> TrainingStep.adam(request, adam);
        };
        var training = new TrainingProgram(step.graph(), step.modelSchema(), optimizer, step.parameters(),
                step.lossScaling(), step.metrics(), step.learningRate());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(p.sin().cos())).withInputs(List.of(p)),
                schema, Map.of("p", p), Map.of());
        var program = new ModelProgram(inference, Optional.of(training), Map.of());
        return new ModelArtifact(program, step.initialState(StateSnapshot.of(schema, Map.of("p", f64(2)))));
    }

    private static Map<String, byte[]> raw(StateSnapshot state) {
        var raw = new HashMap<String, byte[]>();
        for (var entry : state.schema().entries()) raw.put(entry.name(), state.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        return raw;
    }

    private static void assertRawEquals(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                    actual.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), entry.name());
        }
    }

    private static byte[] f64(double value) {
        return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array();
    }
}
