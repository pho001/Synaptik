package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class XlaStateAssemblyTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final StateSchema SCHEMA = new StateSchema(List.of(
            new StateEntry("weight", StateRole.PARAMETER, SCALAR)));

    @Test void assemblyBorrowsBuffersAndOwnsIndependentLeasesWithoutTransfers() {
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var buffer = runtime.upload(SCALAR, bytes(2))) {
            events.clear();
            try (var state = runtime.retainState(SCHEMA, Map.of("weight", buffer));
                 var other = runtime.retainState(SCHEMA, Map.of("weight", buffer))) {
                assertTrue(events.isEmpty());
                buffer.close();
                state.close();
                try (var retained = other.retain("weight")) {
                    other.close();
                    assertArrayEquals(bytes(2), retained.toHost());
                }
            }
        }
    }

    @Test void invalidAssociationsLeaveBorrowedValuesUsable() {
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.cpu(2)); var foreignRuntime = XlaBackend.open();
             var valid = runtime.upload(SCALAR, bytes(1));
             var foreign = foreignRuntime.upload(SCALAR, bytes(2));
             var wrongDevice = runtime.upload(runtime.devices().get(1), SCALAR, bytes(3));
             var wrongShape = runtime.upload(new TensorDescriptor(DataType.FLOAT64, Shape.of(1)), bytes(4));
             var wrongType = runtime.upload(new TensorDescriptor(DataType.INT64, Shape.scalar()), bytes(5));
             var closed = runtime.upload(SCALAR, bytes(6))) {
            closed.close();
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of()));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("other", valid)));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", valid, "extra", valid)));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", foreign)));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", wrongDevice)));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", wrongShape)));
            assertThrows(IllegalArgumentException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", wrongType)));
            assertThrows(IllegalStateException.class, () -> runtime.retainState(SCHEMA, Map.of("weight", closed)));
            assertArrayEquals(bytes(1), valid.toHost());
            try (var state = runtime.retainState(runtime.devices().get(1), SCHEMA, Map.of("weight", wrongDevice))) {
                assertSame(runtime.devices().get(1), state.device());
            }
        }
    }

    private static byte[] bytes(double value) {
        return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array();
    }
}
