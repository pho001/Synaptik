package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class StateInspectionTest {
    @Test void coldSlicesValidateBeforeCopyingAndPreserveExactLongLanes() {
        HostValue value = HostValue.longs(Shape.of(2, 2), Long.MIN_VALUE, 9007199254740993L, -7, Long.MAX_VALUE);
        var schema = new StateSchema(List.of(new StateEntry("n", StateRole.BUFFER, value.descriptor())));
        var snapshot = StateSnapshot.of(schema, Map.of("n", value.toByteArray()));
        StateSlice selected = StateSlice.from(snapshot, "n", 1, 2);
        assertArrayEquals(new long[]{9007199254740993L, -7}, selected.values().toLongArray());
        assertEquals(value.descriptor(), selected.descriptor());
        assertEquals(Shape.of(2), selected.values().descriptor().shape());
        assertTrue(selected.stateVersion().isEmpty());
        assertEquals(0, StateSlice.from(snapshot, "n", 4, 0).values().data().byteSize());
        assertThrows(IllegalArgumentException.class, () -> StateSlice.from(snapshot, "n", -1, 1));
        assertThrows(IllegalArgumentException.class, () -> StateSlice.from(snapshot, "n", Long.MAX_VALUE, 2));
        assertThrows(IllegalArgumentException.class, () -> StateSlice.from(snapshot, "n", 0, 257));
        assertThrows(IllegalArgumentException.class, () -> StateSlice.from(snapshot, "n", 3, 2));
        var empty = new TensorDescriptor(DataType.FLOAT16, Shape.of(3, 0));
        var emptySchema = new StateSchema(List.of(new StateEntry("empty", StateRole.BUFFER, empty)));
        assertEquals(0, StateSlice.from(StateSnapshot.of(emptySchema, Map.of("empty", new byte[0])),
                "empty", 0, 0).values().descriptor().shape().elementCount());
        assertThrows(IllegalArgumentException.class, () -> StateSlice.validateRange(
                new TensorDescriptor(DataType.INT64, Shape.of(Long.MAX_VALUE, 2)), 0, 0));
    }

    @Test void nativeGatherPreservesEveryDtypeAndBoundsTransfersRatherThanDownloadingTheTensor() {
        var events = new ArrayList<TraceEvent>();
        TraceContext trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace); var reader = new StateReader()) {
            for (DataType dtype : DataType.values()) {
                HostValue host;
                if (dtype == DataType.INT64) {
                    long[] lanes = new long[4096];
                    Arrays.fill(lanes, 9007199254740993L);
                    lanes[2050] = Long.MAX_VALUE;
                    host = HostValue.longs(Shape.of(64, 64), lanes);
                } else {
                    host = HostValue.randomBernoulli(dtype, Shape.of(64, 64), 71, .5);
                }
                try (var source = runtime.upload(host.descriptor(), host.data())) {
                    int eventStart = events.size();
                    HostValue first = reader.read(runtime, source, 2048, 7, trace);
                    HostValue second = reader.read(runtime, source, 5, 7, trace);
                    int width = dtype.bitWidth() / Byte.SIZE;
                    assertArrayEquals(host.data().asSlice(2048L * width, 7L * width).toArray(ValueLayout.JAVA_BYTE), first.toByteArray(), dtype.name());
                    assertArrayEquals(host.data().asSlice(5L * width, 7L * width).toArray(ValueLayout.JAVA_BYTE), second.toByteArray(), dtype.name());
                    assertEquals(dtype, first.descriptor().dataType());
                    var queryEvents = events.subList(eventStart, events.size());
                    assertEquals(1, queryEvents.stream().filter(event -> event.phase() == TracePhase.COMPILE).count());
                    var transfers = queryEvents.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST).toList();
                    assertFalse(transfers.isEmpty());
                    assertTrue(transfers.stream().allMatch(event ->
                            ((TracePayload.Transfer) event.payload().orElseThrow()).byteCount() <= 7L * width), dtype.name());
                }
            }
        }
    }

    @Test void coherentSessionQueriesPreserveAllStateAndObserveOnlyCommittedVersions() {
        HostValue weights = HostValue.doubles(Shape.of(4), 1, 2, 3, 4);
        HostValue random = HostValue.longs(Shape.of(2), Long.MIN_VALUE, 9007199254740993L);
        var schema = new StateSchema(List.of(new StateEntry("weights", StateRole.PARAMETER, weights.descriptor()),
                new StateEntry("rng", StateRole.RNG, random.descriptor())));
        Tensor p = Tensor.input(weights.descriptor());
        Tensor rng = Tensor.input(random.descriptor());
        var initial = StateSnapshot.of(schema, Map.of("weights", weights.toByteArray(), "rng", random.toByteArray()));
        var step = TrainingStep.capture(new TrainingRequest(p.sum(), List.of(), schema,
                Map.of("weights", p, "rng", rng), List.of("weights")), new Sgd(.25));
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(step).initialState(initial).compile()) {
            StateSnapshot before = session.snapshot();
            assertEquals(0, session.readState("weights", 1, 2).stateVersion().orElseThrow());
            assertArrayEquals(new double[]{2, 3}, session.readState("weights", 1, 2).values().toDoubleArray());
            assertArrayEquals(random.toLongArray(), session.readState("rng", 0, 2).values().toLongArray());
            assertEquals(0, session.readState("weights", 4, 0).values().data().byteSize());
            assertThrows(IllegalArgumentException.class, () -> session.readState("weights", 4, 1));
            StateSnapshot after = session.snapshot();
            for (var entry : before.schema().entries()) {
                assertArrayEquals(before.data(entry.name()).toArray(ValueLayout.JAVA_BYTE),
                        after.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), entry.name());
            }
            assertEquals(0, session.stateVersion());
            try (var ignored = session.step(List.of())) {
                StateSlice current = session.readState("weights", 1, 2);
                assertEquals(1, current.stateVersion().orElseThrow());
                assertArrayEquals(new double[]{1.75, 2.75}, current.values().toDoubleArray());
            }
            assertArrayEquals(random.toLongArray(), session.readState("rng", 0, 2).values().toLongArray());
        }
    }
}
