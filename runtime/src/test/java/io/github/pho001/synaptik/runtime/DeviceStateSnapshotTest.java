package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;

import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DeviceStateSnapshotTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.INT64, Shape.scalar());

    @Test
    void failedSecondDownloadLeavesOriginalStateReadable() {
        var device = new BackendClient.Device() {
            @Override public int id() { return 0; }
            @Override public String kind() { return "CPU"; }
            @Override public StableHloTarget target() { return StableHloTarget.PORTABLE; }
        };
        var schema = new StateSchema(List.of(new StateEntry("second", StateRole.BUFFER, SCALAR),
                new StateEntry("first", StateRole.BUFFER, SCALAR)));
        var reads = new ArrayList<Long>();
        var fault = new IllegalStateException("Injected readback failure");
        var client = (BackendClient) Proxy.newProxyInstance(BackendClient.class.getClassLoader(),
                new Class<?>[]{BackendClient.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "devices" -> List.of(device);
                    case "platform" -> "test";
                    case "close" -> null;
                    case "download" -> {
                        var source = (TestValue) args[0];
                        reads.add(source.raw());
                        if (reads.size() == 2) throw fault;
                        ((MemorySegment) args[1]).set(JAVA_LONG_UNALIGNED, 0, source.raw());
                        yield null;
                    }
                    default -> throw new AssertionError(method);
                });
        long first = (1L << 53) + 1;
        long second = -17;
        try (var runtime = new DeviceRuntime(client, 0, TraceContext.disabled());
             var state = new DeviceState(runtime, schema, new DeviceBuffer[]{
                     new DeviceBuffer(runtime, new TestValue(first), 1),
                     new DeviceBuffer(runtime, new TestValue(second), 2)}, runtime.device())) {
            assertSame(fault, assertThrows(IllegalStateException.class, state::snapshot));
            assertEquals(List.of(first, second), reads);
            var recovered = state.snapshot();
            assertEquals(first, recovered.data("first").get(JAVA_LONG_UNALIGNED, 0));
            assertEquals(second, recovered.data("second").get(JAVA_LONG_UNALIGNED, 0));
        }
    }

    private record TestValue(long raw) implements BackendClient.Buffer {
        @Override public TensorDescriptor descriptor() { return SCALAR; }
        @Override public long byteSize() { return Long.BYTES; }
        @Override public int deviceOrdinal() { return 0; }
        @Override public boolean isClosed() { return false; }
        @Override public void close() {}
    }
}
