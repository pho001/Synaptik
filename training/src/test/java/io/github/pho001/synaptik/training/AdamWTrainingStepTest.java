package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class AdamWTrainingStepTest {
    @Test
    void rejectsInvalidCoefficientsAfterWorkingTypeRounding() {
        var invalid = List.of(new AdamW(Double.MIN_VALUE, 0, 0, 1, 0),
                new AdamW(Double.MAX_VALUE, 0, 0, 1, 0),
                new AdamW(1, Math.nextDown(1.0), 0, 1, 0),
                new AdamW(1, 0, Math.nextDown(1.0), 1, 0),
                new AdamW(1, 0, 0, Double.MIN_VALUE, 0),
                new AdamW(1, 0, 0, Double.MAX_VALUE, 0),
                new AdamW(1, 0, 0, 1, Double.MAX_VALUE));
        for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            Tensor parameter = Tensor.input(type, Shape.scalar());
            TrainingRequest request = request(parameter, parameter);
            for (AdamW optimizer : invalid) {
                assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(request, optimizer));
            }
        }
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        for (AdamW optimizer : invalid) {
            assertDoesNotThrow(() -> TrainingStep.capture(request(parameter, parameter), optimizer));
        }
    }

    @Test
    void adamAcceptsBetaImmediatelyBelowTheBfloat16MidpointButNotTheTie() {
        Tensor parameter = Tensor.input(DataType.BFLOAT16, Shape.scalar());
        var request = request(parameter, parameter);
        double midpoint = 0.998046875;
        double below = Math.nextDown(midpoint);
        var step = TrainingStep.capture(request, new Adam(.125, below, below, 1, 0));
        assertEquals(List.of("p"), step.parameters());
        for (double value : new double[]{midpoint, Math.nextUp(midpoint)}) {
            var first = assertThrows(IllegalArgumentException.class, () ->
                    TrainingStep.capture(request, new Adam(.125, value, 0, 1, 0)));
            assertEquals("beta1 is invalid after BFLOAT16 rounding: 1.0", first.getMessage());
            var second = assertThrows(IllegalArgumentException.class, () ->
                    TrainingStep.capture(request, new Adam(.125, 0, value, 1, 0)));
            assertEquals("beta2 is invalid after BFLOAT16 rounding: 1.0", second.getMessage());
        }
    }

    @Test
    void rejectsLowPrecisionEpsilonUnderflowBetaRoundingAndScalarOverflow() {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            double overflow = type == DataType.FLOAT16 ? 65536 : Float.MAX_VALUE;
            double roundsToOne = type == DataType.FLOAT16 ? 0.9999 : 0.999;
            double underflow = type == DataType.FLOAT16 ? 1e-8 : Double.MIN_VALUE;
            Tensor parameter = Tensor.input(type, Shape.scalar());
            var invalid = Map.of("learningRate", new AdamW(overflow, 0, 0, 0.01, 0),
                    "beta1", new AdamW(0.5, roundsToOne, 0, 0.01, 0),
                    "beta2", new AdamW(0.5, 0, roundsToOne, 0.01, 0),
                    "epsilon", new AdamW(0.5, 0, 0, underflow, 0),
                    "weightDecay", new AdamW(0.5, 0, 0, 0.01, overflow));
            for (var entry : invalid.entrySet()) {
                var error = assertThrows(IllegalArgumentException.class,
                        () -> TrainingStep.capture(request(parameter, parameter), entry.getValue()));
                assertTrue(error.getMessage().contains(entry.getKey()));
                assertTrue(error.getMessage().contains(type.name()));
            }
        }
    }

    @Test
    void acceptsSmallWorkingCoefficientsAndKeepsBothMomentSlotsEvenForZeroBetas() {
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            Tensor parameter = Tensor.input(type, Shape.scalar());
            double minimum = switch (type) {
                case FLOAT16 -> 0x1.0p-24;
                case BFLOAT16 -> 0x1.0p-133;
                case FLOAT64 -> Double.MIN_VALUE;
                default -> Float.MIN_VALUE;
            };
            AdamW optimizer = new AdamW(minimum, 0, -0.0, minimum, Double.MIN_VALUE);
            TrainingStep step = TrainingStep.capture(request(parameter, parameter), optimizer);
            assertSame(optimizer, step.optimizer());
            for (String suffix : List.of("first/p", "second/p")) {
                var entry = step.schema().entry("optimizer/adamw/" + suffix);
                assertEquals(StateRole.BUFFER, entry.role());
                DataType working = type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2
                        ? DataType.FLOAT32 : type;
                assertEquals(working, entry.descriptor().dataType());
                assertEquals(Shape.scalar(), entry.descriptor().shape());
            }
        }
    }

    @Test
    void initializerPreservesEveryModelBitAndZerosMomentsMastersAndStep() {
        var tensors = new HashMap<String, Tensor>();
        var entries = new ArrayList<StateEntry>();
        var parameters = new ArrayList<String>();
        var modelBits = new HashMap<String, byte[]>();
        Tensor loss = null;
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT16,
                DataType.BFLOAT16, DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            String name = "layer/" + type;
            Tensor parameter = Tensor.input(type, Shape.of(2));
            StateEntry entry = entry(name, StateRole.PARAMETER, parameter);
            entries.add(entry);
            tensors.put(name, parameter);
            parameters.add(name);
            byte[] bits = new byte[Math.toIntExact(entry.byteSize())];
            for (int i = 0; i < bits.length; i++) bits[i] = (byte) (0x80 + i);
            modelBits.put(name, bits);
            Tensor term = parameter.cast(DataType.FLOAT64).sum();
            loss = loss == null ? term : loss.add(term);
        }
        Tensor buffer = Tensor.input(DataType.INT64, Shape.scalar());
        entries.add(entry("model/buffer", StateRole.BUFFER, buffer));
        tensors.put("model/buffer", buffer);
        modelBits.put("model/buffer", new byte[]{-1, 2, 3, 4, 5, 6, 7, 8});
        var modelSchema = new StateSchema(entries);
        TrainingStep step = TrainingStep.capture(new TrainingRequest(loss, List.of(), modelSchema, tensors, parameters),
                new AdamW(0.25, 0.5, 0.75, 0.01, 0.125));
        assertEquals(modelSchema, step.modelSchema());
        assertEquals(parameters, step.parameters());
        assertThrows(UnsupportedOperationException.class, () -> step.parameters().clear());
        StateSnapshot model = StateSnapshot.of(modelSchema, modelBits);
        StateSnapshot initial = step.initialState(model);
        for (var entry : modelSchema.entries()) {
            assertArrayEquals(modelBits.get(entry.name()), bytes(initial, entry.name()));
        }
        for (var entry : step.schema().entries()) {
            if (!modelBits.containsKey(entry.name())) {
                assertEquals(StateRole.BUFFER, entry.role());
                assertArrayEquals(new byte[Math.toIntExact(entry.byteSize())], bytes(initial, entry.name()));
            }
        }
        var counter = step.schema().entry("optimizer/adamw/step");
        assertEquals(DataType.INT64, counter.descriptor().dataType());
        assertEquals(Shape.scalar(), counter.descriptor().shape());
        for (String name : parameters) {
            var logical = modelSchema.entry(name).descriptor();
            DataType working = logical.dataType() == DataType.FLOAT8_E4M3
                    || logical.dataType() == DataType.FLOAT8_E5M2 ? DataType.FLOAT32 : logical.dataType();
            for (String moment : List.of("first/", "second/")) {
                var descriptor = step.schema().entry("optimizer/adamw/" + moment + name).descriptor();
                assertEquals(working, descriptor.dataType());
                assertEquals(logical.shape(), descriptor.shape());
            }
            String master = "optimizer/adamw/master/" + name;
            if (logical.dataType() == working) {
                assertThrows(IllegalArgumentException.class, () -> initial.data(master));
            } else {
                var descriptor = step.schema().entry(master).descriptor();
                assertEquals(DataType.FLOAT32, descriptor.dataType());
                assertEquals(logical.shape(), descriptor.shape());
            }
        }
        byte[] detached = bytes(initial, parameters.getFirst());
        detached[0] ^= (byte) 0xff;
        assertArrayEquals(modelBits.get(parameters.getFirst()), bytes(model, parameters.getFirst()));
        assertArrayEquals(modelBits.get(parameters.getFirst()),
                bytes(step.initialState(model), parameters.getFirst()));
        assertThrows(IllegalArgumentException.class, () -> step.initialState(initial));
    }

    @Test
    void initializerRejectsWrongModelNameRoleAndType() {
        Tensor parameter = Tensor.input(DataType.FLOAT32, Shape.scalar());
        TrainingStep step = TrainingStep.capture(request(parameter, parameter), new AdamW(0.1, 0.9, 0.99, 0.01, 0));
        for (var entry : List.of(entry("other", StateRole.PARAMETER, parameter),
                entry("p", StateRole.BUFFER, parameter),
                entry("p", StateRole.PARAMETER, Tensor.input(DataType.INT32, Shape.scalar())))) {
            var schema = new StateSchema(List.of(entry));
            StateSnapshot wrong = StateSnapshot.of(schema, Map.of(entry.name(), new byte[4]));
            assertThrows(IllegalArgumentException.class, () -> step.initialState(wrong));
        }
    }

    @Test
    void constructionPublishesOneCaptureSuccessAndExposesCommonOptimizer() {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var events = new ArrayList<TraceEvent>();
        AdamW optimizer = new AdamW(0.1, 0.9, 0.99, 0.01, 0);
        TrainingStep step = TrainingStep.capture(request(parameter.mul(parameter), parameter), optimizer,
                TraceContext.of(events::add));
        Optimizer common = step.optimizer();
        assertSame(optimizer, common);
        assertEquals(1, events.size());
        TraceEvent event = events.getFirst();
        assertEquals(TracePhase.CAPTURE, event.phase());
        assertEquals(TraceOutcome.SUCCESS, event.outcome());
        assertTrue(event.payload().isPresent());
        assertTrue(event.failure().isEmpty());
    }


    private static TrainingRequest request(Tensor loss, Tensor parameter) {
        return new TrainingRequest(loss, List.of(), new StateSchema(List.of(entry("p", StateRole.PARAMETER, parameter))),
                Map.of("p", parameter), List.of("p"));
    }

    private static StateEntry entry(String name, StateRole role, Tensor tensor) {
        return new StateEntry(name, role, tensor.descriptor());
    }

    private static byte[] bytes(StateSnapshot snapshot, String name) {
        return snapshot.data(name).toArray(ValueLayout.JAVA_BYTE);
    }
}
