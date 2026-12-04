package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class XlaStateProjectionTest {
    private static final StateEntry WEIGHT = new StateEntry("model/weight", StateRole.PARAMETER,
            new TensorDescriptor(DataType.FLOAT32, Shape.of(2)));
    private static final StateEntry STEP = new StateEntry("optimizer/step", StateRole.BUFFER,
            new TensorDescriptor(DataType.INT64, Shape.scalar()));
    private static final StateSchema FULL = new StateSchema(List.of(WEIGHT, STEP));
    private static final StateSchema MODEL = new StateSchema(List.of(WEIGHT));

    @Test
    void projectedValuesOutliveOriginalStateWithoutTransferringOrCopyingDeviceData() {
        var events = new ArrayList<TraceEvent>();
        byte[] weights = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putFloat(1.25f).putFloat(-2).array();
        StateSnapshot snapshot = StateSnapshot.of(FULL, Map.of(WEIGHT.name(), weights, STEP.name(), new byte[8]));
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var original = runtime.uploadState(snapshot)) {
            events.clear();
            try (var projected = original.project(MODEL)) {
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE
                        || event.phase() == TracePhase.DEVICE_TO_HOST));
                original.close();
                assertArrayEquals(weights, projected.snapshot().data(WEIGHT.name()).toArray(JAVA_BYTE));
                try (var retained = projected.retain(WEIGHT.name())) {
                    projected.close();
                    assertArrayEquals(weights, retained.toHost());
                }
            }
        }
    }

    @Test
    void incompatibleProjectionCannotChangeOrInvalidateTheOriginalState() {
        byte[] weights = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putFloat(3).putFloat(4).array();
        StateSnapshot snapshot = StateSnapshot.of(FULL, Map.of(WEIGHT.name(), weights, STEP.name(), new byte[8]));
        var wrongRole = new StateEntry(WEIGHT.name(), StateRole.BUFFER, WEIGHT.descriptor());
        var wrongShape = new StateEntry(WEIGHT.name(), StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2)));
        var wrongType = new StateEntry(WEIGHT.name(), StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT64, Shape.scalar()));
        var unknown = new StateEntry("missing", StateRole.PARAMETER, WEIGHT.descriptor());
        try (var runtime = XlaBackend.open(); var original = runtime.uploadState(snapshot)) {
            for (var invalid : List.of(wrongRole, wrongShape, wrongType, unknown)) {
                assertThrows(IllegalArgumentException.class,
                        () -> original.project(new StateSchema(List.of(invalid))));
                assertArrayEquals(weights, original.snapshot().data(WEIGHT.name()).toArray(JAVA_BYTE));
            }
            try (var empty = original.project(new StateSchema(List.of()))) {
                assertTrue(empty.snapshot().schema().entries().isEmpty());
            }
        }
    }
}
