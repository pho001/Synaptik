package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.trace.TraceContext;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SuppressWarnings("try")
class RuntimesTest {
    @Test void registrationAndBackendScopesAffectNewDefaultSelections() throws Exception {
        var target = RuntimeConfiguration.cpu("recording");
        var previous = Runtimes.setGlobalBackend(RuntimeConfiguration.cpu("xla"));
        var opened = new AtomicReference<RuntimeConfiguration>();
        var provider = recordingProvider(opened);
        try (var registration = Runtimes.registerBackend(provider)) {
            assertTrue(Runtimes.providers().contains("recording"));
            assertTrue(Runtimes.catalog().stream().anyMatch(d -> d.id().equals("recording")));
            assertThrows(IllegalArgumentException.class, () -> Runtimes.registerBackend(provider));
            try (var backend = Runtimes.setBackend(target); var workers = Runtimes.setWorkers(3);
                 var executor = Executors.newSingleThreadExecutor()) {
                assertEquals(target, RuntimeConfiguration.defaults());
                assertEquals("xla", executor.submit(() -> RuntimeConfiguration.defaults().provider()).get());
                assertEquals(0, executor.submit(Runtimes::getWorkers).get());
                assertEquals(3, Runtimes.getWorkers());
                try (var skipped = Runtimes.skipBackend(" recording ")) {
                    assertEquals("xla", RuntimeConfiguration.defaults().provider());
                    assertThrows(UnsupportedOperationException.class, () -> Runtimes.open(target.option("workers", "1")));
                    assertEquals("1", opened.get().options().get("workers"));
                }
                assertThrows(UnsupportedOperationException.class, Runtimes::open);
                assertEquals("3", opened.get().options().get("workers"));
                try (var automatic = Runtimes.setWorkers(0)) {
                    assertEquals(0, Runtimes.getWorkers());
                    assertThrows(UnsupportedOperationException.class, Runtimes::open);
                    assertFalse(opened.get().options().containsKey("workers"));
                }
                assertEquals(3, Runtimes.getWorkers());
            }
            assertEquals(0, Runtimes.getWorkers());
            try (var skipped = Runtimes.skipBackend("xla")) {
                assertEquals(target, RuntimeConfiguration.defaults());
            }
            assertEquals("xla", Runtimes.setGlobalBackend(target).provider());
            assertEquals(target, RuntimeConfiguration.defaults());
        } finally {
            Runtimes.setGlobalBackend(previous);
        }
        assertFalse(Runtimes.providers().contains("recording"));
        assertThrows(IllegalArgumentException.class, () -> Runtimes.open(target));
    }

    @Test void workerScopesRequireReverseCloseOrder() {
        assertThrows(IllegalArgumentException.class, () -> Runtimes.setWorkers(-1));
        try (var one = Runtimes.setWorkers(1); var two = Runtimes.setWorkers(2)) {
            assertThrows(IllegalStateException.class, one::close);
            assertEquals(2, Runtimes.getWorkers());
        }
        assertEquals(0, Runtimes.getWorkers());
    }

    private static RuntimeProvider recordingProvider(AtomicReference<RuntimeConfiguration> opened) {
        return new RuntimeProvider() {
            @Override public String id() { return "recording"; }

            @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
                opened.set(configuration);
                throw new UnsupportedOperationException("test provider rejects admission");
            }
        };
    }
}
