package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DeviceBufferTest {
    @Test
    void oversizedReadbackIsRejectedBeforeAllocationOrTransfer() {
        var device = new BackendClient.Device() {
            @Override public int id() { return 0; }
            @Override public String kind() { return "CPU"; }
            @Override public StableHloTarget target() { return StableHloTarget.PORTABLE; }
        };
        var client = (BackendClient) Proxy.newProxyInstance(BackendClient.class.getClassLoader(),
                new Class<?>[]{BackendClient.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "devices" -> List.of(device);
                    case "platform" -> "test";
                    case "close" -> null;
                    default -> throw new AssertionError(method);
                });
        var storage = new BackendClient.Buffer() {
            private final int length = Integer.MAX_VALUE - 7;
            private final TensorDescriptor descriptor = new TensorDescriptor(DataType.BOOL, Shape.of(length));
            @Override public TensorDescriptor descriptor() { return descriptor; }
            @Override public long byteSize() { return length; }
            @Override public int deviceOrdinal() { return 0; }
            @Override public boolean isClosed() { return false; }
            @Override public void close() {}
        };
        var events = new ArrayList<TraceEvent>();
        try (var runtime = new DeviceRuntime(client, 0, TraceContext.of(events::add));
             var buffer = new DeviceBuffer(runtime, storage, 1)) {
            var failure = assertThrows(IllegalArgumentException.class, buffer::toHost);
            assertTrue(failure.getMessage().contains("copyTo(MemorySegment)"));
            assertTrue(events.isEmpty(), "Rejected array readback must not start a transfer");
        }
    }
}
