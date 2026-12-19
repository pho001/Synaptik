package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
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

class GroupedAccumulationArtifactTest {
    @TempDir Path directory;

    @Test void resettingTrainingStateKeepsModelBitsAndRestoresEveryFrozenAuxiliarySlot() {
        for (boolean schedule : List.of(false, true)) for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1),
                new Adam(.125, .5, .75, 1e-8, .1), new AdamW(.125, .5, .75, 1e-8, .1))) {
            var initial = artifact(optimizer, schedule);
            var changed = raw(initial.state());
            changed.put("p", f64(-17)); changed.put("q", f64(29));
            changed.put(LearningRateState.stepState(optimizer), i64(100));
            changed.put(AccumulationState.PENDING_STATE, i64(3));
            changed.put(AccumulationState.gradientState("p"), f64(15));
            changed.put("training/loss_scale/scale", ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putFloat(4).array());
            changed.put("training/loss_scale/finite_steps", i64(6));
            changed.replaceAll((name, bytes) -> name.contains("/momentum/") || name.contains("/first/")
                    || name.contains("/second/") ? f64(7) : bytes);
            if (schedule) { changed.put(LearningRateState.BASE_STATE, f64(.001)); changed.put(LearningRateState.FACTOR_STATE, f64(.01)); }
            var trained = new ModelArtifact(initial.program(), StateSnapshot.of(initial.state().schema(), changed));
            var reset = trained.resetTrainingState();
            assertSame(trained.program(), reset.program());
            assertEquals(LossScaling.dynamic().initialScale(),
                    reset.state().data("training/loss_scale/scale").get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
            if (schedule) assertEquals(.5, LearningRateState.from(reset.state(), optimizer).factor());
            for (var entry : reset.state().schema().entries()) {
                var expected = Set.of("p", "q").contains(entry.name()) ? trained.state() : initial.state();
                assertArrayEquals(expected.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), reset.state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE), entry.name());
            }
            assertEquals(new AccumulationState(100, 3), AccumulationState.from(trained.state(), optimizer));
        }
    }

    @Test void genuineV3SgdAndScheduledAdamWUseExplicitPriorLayoutsAndRewriteAsV23() throws Exception {
        for (String name : List.of("model-v3-sgd.synmodel", "model-v3-adamw.synmodel")) {
            Path path = directory.resolve(name);
            try (var input = getClass().getResourceAsStream("/legacy/" + name)) {
                assertNotNull(input);
                Files.copy(input, path);
            }
            assertEquals(3, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
            var archive = ArtifactMigration.load(path);
            assertTrue(archive.hierarchy().isEmpty());
            var imported = archive.model();
            var training = imported.program().training().orElseThrow();
            assertTrue(training.parameterGroups().isEmpty());
            assertTrue(training.accumulationClear().isEmpty());
            if (name.contains("sgd")) {
                var sgd = assertInstanceOf(Sgd.class, training.optimizer());
                assertEquals(0, sgd.dampening());
                assertFalse(sgd.nesterov());
            } else {
                assertInstanceOf(AdamW.class, training.optimizer());
                assertTrue(training.learningRate().isPresent());
                LearningRateState.from(imported.state(), training.optimizer());
            }
            var converted = directory.resolve("converted-" + name);
            ArtifactMigration.migrate(path, converted);
            assertEquals(23, ByteBuffer.wrap(Files.readAllBytes(converted)).getInt(Long.BYTES));
            var restored = Artifacts.load(converted);
            assertEquals(imported.program(), restored.program());
            assertRawEquals(imported.state(), restored.state());
            byte[] mislabeled = Files.readAllBytes(converted);
            ByteBuffer.wrap(mislabeled).putInt(Long.BYTES, 3);
            Files.write(converted, resign(mislabeled));
            assertThrows(IOException.class, () -> ArtifactMigration.load(converted));
        }
    }

    @Test void frozenClearGroupsAlgorithmsAndPendingRawBitsRoundTripWithoutRecapture() throws Exception {
        for (boolean schedule : List.of(false, true)) {
            for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1, .25, false),
                    new Sgd(.125, .5, .1).nesterov(true), new Adam(.125, .5, .75, 1e-8, .1),
                    new AdamW(.125, .5, .75, 1e-8, .1))) {
                var artifact = artifact(optimizer, schedule);
                var raw = raw(artifact.state());
                raw.put(LearningRateState.stepState(optimizer), i64(9_007_199_254_740_993L));
                raw.put(AccumulationState.PENDING_STATE, i64(7));
                raw.put(AccumulationState.gradientState("p"), f64(-13.5));
                raw.put(AccumulationState.gradientState("q"), f64(29.25));
                artifact = new ModelArtifact(artifact.program(), StateSnapshot.of(artifact.state().schema(), raw));
                Path path = directory.resolve("grouped.synmodel");
                Artifacts.save(path, artifact);
                var loaded = Artifacts.load(path);
                assertEquals(artifact.program(), loaded.program());
                assertRawEquals(artifact.state(), loaded.state());
                assertEquals(new AccumulationState(9_007_199_254_740_993L, 7), AccumulationState.from(loaded.state(), optimizer));
                var training = loaded.program().training().orElseThrow();
                assertEquals(List.of(new ParameterGroup(List.of("q"), new Adam(.25, .25, .5, 1e-7, .2))), training.parameterGroups());
                assertEquals(artifact.program().training().orElseThrow().accumulationClear(), training.accumulationClear());
                var inference = loaded.inferenceOnly();
                assertTrue(inference.program().training().isEmpty());
                assertEquals(List.of("p", "q"), inference.state().schema().entries().stream().map(StateEntry::name).toList());
            }
        }
    }

    @Test void coldAdmissionRejectsMissingCapabilityWrongGroupsAndNonClearingGraph() {
        var artifact = artifact(new Sgd(.125, .5, .1), true);
        var training = artifact.program().training().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(training.graph(), training.modelSchema(),
                training.optimizer(), training.parameters(), training.lossScaling(), training.metrics(), training.learningRate(),
                training.parameterGroups(), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(training.graph(), training.modelSchema(),
                training.optimizer(), training.parameters(), training.lossScaling(), training.metrics(), training.learningRate(),
                List.of(new ParameterGroup(List.of("q"), new Sgd(.25))), training.accumulationClear()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(training.graph(), training.modelSchema(),
                training.optimizer(), training.parameters(), training.lossScaling(), training.metrics(), training.learningRate(),
                List.of(new ParameterGroup(List.of("missing"), new Sgd(.25))), training.accumulationClear()));
        StatefulGraph clear = training.accumulationClear().orElseThrow();
        var bindings = new ArrayList<>(clear.bindings());
        int pending = clear.schema().indexOf(AccumulationState.PENDING_STATE);
        bindings.set(pending, new StateBinding(bindings.get(pending).inputIndex(), OptionalInt.empty()));
        var noClear = new StatefulGraph(clear.graph(), clear.schema(), bindings, 0);
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(training.graph(), training.modelSchema(),
                training.optimizer(), training.parameters(), training.lossScaling(), training.metrics(), training.learningRate(),
                training.parameterGroups(), Optional.of(noClear)));
        var raw = raw(artifact.state());
        raw.put(AccumulationState.PENDING_STATE, i64(-1));
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(artifact.program(), StateSnapshot.of(artifact.state().schema(), raw)));
    }

    private static ModelArtifact artifact(Optimizer optimizer, boolean schedule) {
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar()), q = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor()),
                new StateEntry("q", StateRole.PARAMETER, q.descriptor())));
        var request = new TrainingRequest(p.mul(p).add(q.mul(q)), List.of(), schema, Map.of("p", p, "q", q), List.of("p", "q"))
                .withGradientAccumulation().withLossScaling(LossScaling.dynamic()).withParameterGroups(List.of(
                        new ParameterGroup(List.of("q"), new Adam(.25, .25, .5, 1e-7, .2))));
        if (schedule) request = request.withLearningRate(LearningRateSchedule.warmupCosine(2, 13).minRatio(.2));
        var step = TrainingStep.capture(request, optimizer);
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(p.add(q))).withInputs(List.of(p, q)),
                schema, Map.of("p", p, "q", q), Map.of());
        return new ModelArtifact(new ModelProgram(inference, Optional.of(step), Map.of()),
                step.initialState(StateSnapshot.of(schema, Map.of("p", f64(2), "q", f64(3)))));
    }

    private static Map<String, byte[]> raw(StateSnapshot state) {
        var raw = new HashMap<String, byte[]>();
        for (var entry : state.schema().entries()) raw.put(entry.name(), state.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        return raw;
    }

    private static void assertRawEquals(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                actual.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), entry.name());
    }

    private static byte[] resign(byte[] bytes) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(Arrays.copyOf(bytes, bytes.length - 32));
        System.arraycopy(digest, 0, bytes, bytes.length - 32, digest.length);
        return bytes;
    }

    private static byte[] f64(double value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array(); }
    private static byte[] i64(long value) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(value).array(); }
}
