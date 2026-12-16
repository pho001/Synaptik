package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.runtime.spi.ProgramCompiler;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Proxy;
import java.util.AbstractMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DeviceStateUploadTest {
    private static final TensorDescriptor FLOAT = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());

    private static DeviceRuntime noUploadRuntime(AtomicInteger uploads) {
        var device = new BackendClient.Device() {
            @Override public int id() { return 0; }
            @Override public String kind() { return "CPU"; }
        };
        var client = (BackendClient) Proxy.newProxyInstance(BackendClient.class.getClassLoader(),
                new Class<?>[]{BackendClient.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "devices" -> List.of(device);
                    case "platform" -> "test";
                    case "close" -> null;
                    case "upload" -> {
                        uploads.incrementAndGet();
                        throw new AssertionError("Backend must not receive any upload");
                    }
                    default -> throw new AssertionError(method);
                });
        var compiler = (ProgramCompiler) Proxy.newProxyInstance(ProgramCompiler.class.getClassLoader(),
                new Class<?>[]{ProgramCompiler.class}, (proxy, method, args) -> { throw new AssertionError(method); });
        return new DeviceRuntime(client, compiler, 0, TraceContext.disabled());
    }

    @Test void rejectsInvalidSecondAssociationBeforeInvokingAnyBackendUpload() throws Exception {
        var uploads = new AtomicInteger();
        var first = new StateEntry("first", StateRole.BUFFER, FLOAT);
        var second = new StateEntry("second", StateRole.BUFFER, new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.scalar()));
        var schema = new StateSchema(List.of(first, second));
        var ordinary = new StateSchema(List.of(first, new StateEntry("second", StateRole.BUFFER, FLOAT)));
        var valid = MemorySegment.ofArray(new float[]{3});
        try (var runtime = noUploadRuntime(uploads);
             var executor = Executors.newSingleThreadExecutor()) {
            assertThrows(IllegalArgumentException.class, () -> runtime.uploadState(schema,
                    Map.of("first", valid, "other", MemorySegment.ofArray(new int[]{7}))));
            assertThrows(IllegalArgumentException.class, () -> runtime.uploadState(schema,
                    Map.of("first", valid, "second", MemorySegment.ofArray(new int[]{7, 7}))));
            var malformed = assertThrows(IllegalArgumentException.class, () -> runtime.uploadState(schema,
                    Map.of("first", valid, "second", MemorySegment.ofArray(new int[]{16}))));
            assertTrue(malformed.getMessage().contains("second"));
            var arena = Arena.ofConfined();
            var inaccessible = arena.allocate(Integer.BYTES);
            try (arena) {
                var failure = assertThrows(ExecutionException.class, () -> executor.submit(() -> runtime.uploadState(ordinary,
                        Map.of("first", valid, "second", inaccessible))).get());
                assertInstanceOf(WrongThreadException.class, failure.getCause());
            }
            assertThrows(IllegalStateException.class, () -> runtime.uploadState(ordinary,
                    Map.of("first", valid, "second", inaccessible)));
            assertEquals(0, uploads.get());
        }
    }

    @Test void aMapClosingTheRuntimeDuringLookupCannotTransferToTheClosedBackend() {
        var uploads = new AtomicInteger();
        var schema = new StateSchema(List.of(new StateEntry("first", StateRole.BUFFER, FLOAT),
                new StateEntry("second", StateRole.BUFFER, FLOAT)));
        var valid = Map.of("first", MemorySegment.ofArray(new float[]{3}),
                "second", MemorySegment.ofArray(new float[]{7}));
        try (var runtime = noUploadRuntime(uploads)) {
            var closesOnLookup = new AbstractMap<String, MemorySegment>() {
                @Override public Set<Entry<String, MemorySegment>> entrySet() { return valid.entrySet(); }
                @Override public MemorySegment get(Object key) {
                    if ("second".equals(key)) runtime.close();
                    return valid.get(key);
                }
            };
            assertThrows(IllegalStateException.class, () -> runtime.uploadState(schema, closesOnLookup));
            assertEquals(0, uploads.get());
        }
    }
}
