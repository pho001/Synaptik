package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import org.junit.jupiter.api.Test;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;

class XlaStateReplacementTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final StateSchema SCHEMA = new StateSchema(List.of(
            new StateEntry("base", StateRole.PARAMETER, SCALAR), new StateEntry("weight", StateRole.PARAMETER, SCALAR)));

    @Test void replacementBorrowsBuffersAndRetainsEveryVersionWithoutTransfers() {
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var original = runtime.uploadState(StateSnapshot.of(SCHEMA, Map.of("base", bytes(1), "weight", bytes(2))));
             var replacement = runtime.upload(SCALAR, bytes(.25))) {
            events.clear();
            try (var next = original.withValue("base", replacement);
                 var oldBase = original.retain("base"); var base = next.retain("base"); var weight = next.retain("weight")) {
                assertTrue(events.isEmpty(), "Retaining a state version performs no native work");
                assertEquals(SCHEMA, next.schema());
                original.close();
                replacement.close();
                assertArrayEquals(bytes(1), oldBase.toHost());
                assertArrayEquals(bytes(.25), base.toHost());
                assertArrayEquals(bytes(2), weight.toHost());
                next.close();
                assertArrayEquals(bytes(.25), base.toHost());
            }
        }
    }

    @Test void invalidReplacementRejectsBeforeRetainingAndLeavesOriginalUsable() {
        try (var runtime = XlaBackend.open(); var foreignRuntime = XlaBackend.open();
             var original = runtime.uploadState(StateSnapshot.of(SCHEMA, Map.of("base", bytes(1), "weight", bytes(2))));
             var foreign = foreignRuntime.upload(SCALAR, bytes(3));
             var wrong = runtime.upload(new TensorDescriptor(DataType.INT64, Shape.scalar()), bytes(4));
             var closed = runtime.upload(SCALAR, bytes(5));
             var valid = runtime.upload(SCALAR, bytes(6))) {
            closed.close();
            assertThrows(IllegalArgumentException.class, () -> original.withValue("missing", valid));
            assertThrows(IllegalArgumentException.class, () -> original.withValue("base", foreign));
            assertThrows(IllegalArgumentException.class, () -> original.withValue("base", wrong));
            assertThrows(IllegalStateException.class, () -> original.withValue("base", closed));
            assertThrows(NullPointerException.class, () -> original.withValue("base", null));
            try (var base = original.retain("base")) { assertArrayEquals(bytes(1), base.toHost()); }
            try (var next = original.withValue("base", valid)) { assertFalse(valid.isClosed()); }
            original.close();
            assertThrows(IllegalStateException.class, () -> original.withValue("base", valid));
        }
    }

    private static byte[] bytes(double value) {
        return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(value).array();
    }
}
