package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class TrainingStepTest {
    @Test
    void rejectsCoefficientsInvalidAfterWorkingTypeRounding() {
        var invalid = List.of(new Sgd(Double.MIN_VALUE), new Sgd(Double.MAX_VALUE),
                new Sgd(1, Math.nextDown(1.0), 0), new Sgd(1, 0, Double.MAX_VALUE));
        for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            Tensor parameter = Tensor.input(type, Shape.scalar());
            TrainingRequest request = request(parameter, parameter);
            for (Sgd optimizer : invalid) {
                assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(request, optimizer));
            }
        }
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        for (Sgd optimizer : invalid) {
            assertDoesNotThrow(() -> TrainingStep.capture(request(parameter, parameter), optimizer));
        }
    }

    @Test
    void rejectsUnusableLowPrecisionCoefficientsWithTypedDiagnostics() {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            double overflow = type == DataType.FLOAT16 ? 65536 : Float.MAX_VALUE;
            double roundsToOne = type == DataType.FLOAT16 ? 0.9999 : 0.999;
            Tensor parameter = Tensor.input(type, Shape.scalar());
            var invalid = Map.of("learningRate", new Sgd(overflow),
                    "momentum", new Sgd(0.5, roundsToOne, 0),
                    "weightDecay", new Sgd(0.5, 0, overflow));
            for (var entry : invalid.entrySet()) {
                var error = assertThrows(IllegalArgumentException.class,
                        () -> TrainingStep.capture(request(parameter, parameter), entry.getValue()));
                assertTrue(error.getMessage().contains(entry.getKey()));
                assertTrue(error.getMessage().contains(type.name()));
            }
        }
    }

    @Test
    void coefficientsNarrowingToZeroDoNotCreateMomentumSlots() {
        Tensor parameter = Tensor.input(DataType.FLOAT16, Shape.scalar());
        TrainingStep step = TrainingStep.capture(request(parameter, parameter),
                new Sgd(0.5, Double.MIN_VALUE, Double.MIN_VALUE));
        StateSnapshot initial = step.initialState(StateSnapshot.of(step.modelSchema(), Map.of("p", new byte[2])));
        assertThrows(IllegalArgumentException.class, () -> initial.data("optimizer/sgd/momentum/p"));
        assertThrows(IllegalArgumentException.class, () -> initial.data("optimizer/sgd/master/p"));
    }

    @Test
    void initialStatePreservesRawModelBitsAndZerosIndependentOptimizerSlots() {
        Tensor low = Tensor.input(DataType.FLOAT16, Shape.of(3));
        Tensor full = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor buffer = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor rng = Tensor.input(DataType.INT64, Shape.scalar());
        var schema = new StateSchema(List.of(entry("layer/low", StateRole.PARAMETER, low),
                entry("full", StateRole.PARAMETER, full), entry("stats", StateRole.BUFFER, buffer),
                entry("rng", StateRole.RNG, rng)));
        TrainingRequest request = new TrainingRequest(full.sum().add(low.cast(DataType.FLOAT64).sum()),
                List.of(), schema, Map.of("layer/low", low, "full", full, "stats", buffer, "rng", rng),
                List.of("layer/low", "full"));
        TrainingStep step = TrainingStep.capture(request, new Sgd(0.25, 0.5, 0.125));
        var modelBits = new HashMap<String, byte[]>();
        modelBits.put("layer/low", ByteBuffer.allocate(6).order(ByteOrder.nativeOrder())
                .putShort((short) 0x8000).putShort((short) 0x7d55).putShort((short) 0x3c00).array());
        modelBits.put("full", ByteBuffer.allocate(16).order(ByteOrder.nativeOrder())
                .putLong(0x8000000000000000L).putLong(0x7ff8123456789abcL).array());
        modelBits.put("stats", ByteBuffer.allocate(8).order(ByteOrder.nativeOrder())
                .putInt(0x80000000).putInt(0x7fc12345).array());
        modelBits.put("rng", ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(-1).array());
        StateSnapshot model = StateSnapshot.of(schema, modelBits);
        StateSnapshot initial = step.initialState(model);
        for (var entry : schema.entries()) {
            assertArrayEquals(modelBits.get(entry.name()), bytes(initial, entry.name()));
        }
        assertArrayEquals(new byte[8], bytes(initial, "optimizer/sgd/step"));
        assertThrows(IllegalArgumentException.class, () -> initial.data("optimizer/sgd/master/layer/low"));
        assertArrayEquals(new byte[6], bytes(initial, "optimizer/sgd/momentum/layer/low"));
        assertArrayEquals(new byte[16], bytes(initial, "optimizer/sgd/momentum/full"));
        assertThrows(IllegalArgumentException.class, () -> initial.data("optimizer/sgd/master/full"));
        assertThrows(IllegalArgumentException.class,
                () -> initial.data("full").set(ValueLayout.JAVA_BYTE, 0, (byte) 0));
        StateSnapshot second = step.initialState(model);
        byte[] exported = bytes(initial, "layer/low");
        exported[0] ^= (byte) 0xff;
        assertArrayEquals(modelBits.get("layer/low"), bytes(second, "layer/low"));
        assertArrayEquals(modelBits.get("layer/low"), bytes(model, "layer/low"));
    }

    @Test
    void lossScalingMetadataAndInitialValuesAreDetachedAndSharedByBothOptimizers() {
        LossScaling policy = new LossScaling(3.25f, 2, 2, 0.5f, 1, 16);
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
            Tensor parameter = Tensor.input(type, Shape.scalar());
            TrainingRequest original = request(parameter, parameter);
            TrainingRequest scaled = original.withLossScaling(policy);
            assertEquals(Optional.empty(), TrainingStep.capture(original, new Sgd(0.5)).lossScaling());
            assertEquals(Optional.empty(),
                    TrainingStep.capture(original, new AdamW(0.5, 0.5, 0.75, 0.01, 0)).lossScaling());
            for (TrainingStep step : List.of(TrainingStep.capture(scaled, new Sgd(0.5, 0.5, 0)),
                    TrainingStep.capture(scaled, new AdamW(0.5, 0.5, 0.75, 0.01, 0)))) {
                assertEquals(Optional.of(policy), step.lossScaling());
                assertEquals(original.schema(), step.modelSchema());
                var scaleEntry = step.schema().entry("training/loss_scale/scale");
                assertEquals(StateRole.BUFFER, scaleEntry.role());
                assertEquals(DataType.FLOAT32, scaleEntry.descriptor().dataType());
                assertEquals(Shape.scalar(), scaleEntry.descriptor().shape());
                var countEntry = step.schema().entry("training/loss_scale/finite_steps");
                assertEquals(StateRole.BUFFER, countEntry.role());
                assertEquals(DataType.INT64, countEntry.descriptor().dataType());
                assertEquals(Shape.scalar(), countEntry.descriptor().shape());
                int size = Math.toIntExact(original.schema().entry("p").byteSize());
                byte[] raw = new byte[size];
                raw[0] = (byte) 0xa5;
                raw[size - 1] = (byte) 0xff;
                StateSnapshot model = StateSnapshot.of(step.modelSchema(), Map.of("p", raw));
                StateSnapshot initial = step.initialState(model);
                assertArrayEquals(raw, bytes(initial, "p"));
                byte[] scaleBits = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putFloat(3.25f).array();
                assertArrayEquals(scaleBits, bytes(initial, "training/loss_scale/scale"));
                for (var entry : step.schema().entries()) {
                    if (!entry.name().equals("p") && !entry.name().equals("training/loss_scale/scale")) {
                        assertArrayEquals(new byte[Math.toIntExact(entry.byteSize())], bytes(initial, entry.name()));
                    }
                }
                assertThrows(IllegalArgumentException.class, () -> step.initialState(initial));
                byte[] exported = bytes(initial, "training/loss_scale/scale");
                exported[0] ^= (byte) 0xff;
                StateSnapshot second = step.initialState(model);
                assertArrayEquals(scaleBits, bytes(second, "training/loss_scale/scale"));
                assertArrayEquals(raw, bytes(model, "p"));
                assertThrows(IllegalArgumentException.class,
                        () -> initial.data("training/loss_scale/scale").set(ValueLayout.JAVA_BYTE, 0, (byte) 0));
            }
        }
    }

    @Test
    void initialStateRequiresExactlyModelSchemaIncludingRolesNamesAndTypes() {
        Tensor parameter = Tensor.input(DataType.FLOAT32, Shape.scalar());
        TrainingStep step = TrainingStep.capture(request(parameter, parameter), new Sgd(0.5));
        StateSchema wrongName = new StateSchema(List.of(entry("other", StateRole.PARAMETER, parameter)));
        StateSchema wrongRole = new StateSchema(List.of(entry("p", StateRole.BUFFER, parameter)));
        Tensor integer = Tensor.input(DataType.INT32, Shape.scalar());
        StateSchema wrongType = new StateSchema(List.of(entry("p", StateRole.PARAMETER, integer)));
        var missing = StateSnapshot.of(new StateSchema(List.of()), Map.of());
        var wrong = StateSnapshot.of(wrongName, Map.of("other", new byte[4]));
        assertThrows(IllegalArgumentException.class, () -> initialize(step, missing));
        assertThrows(IllegalArgumentException.class, () -> TrainingState.initialize(step.schema(), missing.schema(), missing,
                step.optimizer(), step.lossScaling(), step.learningRate()));
        assertThrows(IllegalArgumentException.class, () -> initialize(step, wrong));
        for (StateSchema schema : List.of(wrongRole, wrongType)) {
            assertThrows(IllegalArgumentException.class,
                    () -> initialize(step, StateSnapshot.of(schema, Map.of("p", new byte[4]))));
        }
        var modelValues = StateSnapshot.of(step.modelSchema(), Map.of("p", new byte[4]));
        var stepName = "optimizer/sgd/step";
        var history = StateSnapshot.copyOf(step.schema(),
                Map.of("p", modelValues.data("p"), stepName, MemorySegment.ofArray(new long[]{9})));
        assertThrows(IllegalArgumentException.class, () -> initialize(step, history));
        assertThrows(IllegalArgumentException.class, () -> TrainingState.initialize(step.schema(), history.schema(), history,
                step.optimizer(), step.lossScaling(), step.learningRate()));
        assertThrows(IllegalArgumentException.class, () -> step.initialState(history));
    }

    @Test
    void publicInitializationRejectsMissingPoliciesForDeclaredScaleAndRateSlots() {
        var p = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var optimizer = new Sgd(.125);
        var step = TrainingStep.capture(request(p, p).withLossScaling(LossScaling.dynamic())
                .withLearningRate(LearningRateSchedule.constant()), optimizer);
        var values = StateSnapshot.copyOf(step.modelSchema(), Map.of("p", MemorySegment.ofArray(new float[]{2})));

        assertThrows(IllegalArgumentException.class, () -> TrainingState.initialize(step.schema(), step.modelSchema(), values,
                optimizer, step.lossScaling(), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> TrainingState.initialize(step.schema(), step.modelSchema(), values,
                optimizer, Optional.empty(), step.learningRate()));
    }

    private static StateSnapshot initialize(TrainingStep step, StateSnapshot values) {
        return TrainingState.initialize(step.schema(), step.modelSchema(), values, step.optimizer(),
                step.lossScaling(), step.learningRate());
    }


    private static TrainingRequest request(Tensor loss, Tensor parameter) {
        return new TrainingRequest(loss, List.of(), new StateSchema(List.of(entry("p", StateRole.PARAMETER, parameter))),
                Map.of("p", parameter), List.of("p"));
    }

    private static StateEntry entry(String name, StateRole role, Tensor value) {
        return new StateEntry(name, role, value.descriptor());
    }

    private static byte[] bytes(StateSnapshot snapshot, String name) {
        return snapshot.data(name).toArray(ValueLayout.JAVA_BYTE);
    }
}
