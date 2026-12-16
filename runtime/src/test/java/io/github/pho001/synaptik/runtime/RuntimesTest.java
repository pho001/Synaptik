package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.runtime.spi.RuntimeProvider;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SuppressWarnings("try")
class RuntimesTest {
    @Test void registrationIsColdAndClosingItPreventsFutureOpens() {
        var target = RuntimeConfiguration.cpu("recording");
        var opened = new AtomicReference<RuntimeConfiguration>();
        var provider = recordingProvider(target.provider(), opened::set);
        try (var registration = Runtimes.registerBackend(provider)) {
            var declared = Runtimes.catalog().stream().filter(entry -> entry.id().equals(target.provider())).findFirst().orElseThrow();
            assertTrue(declared.targets().stream().anyMatch(entry -> entry.deviceType().equals("cpu")));
            assertNull(opened.get(), "Catalog discovery must not open the registered provider");
            assertThrows(IllegalArgumentException.class, () -> Runtimes.registerBackend(provider));
            assertEquals(RuntimeConfiguration.cpu("xla"), RuntimeConfiguration.defaults());
            assertThrows(UnsupportedOperationException.class, () -> Runtimes.open(target));
            assertEquals(target, opened.get());
        }
        assertFalse(Runtimes.catalog().stream().anyMatch(entry -> entry.id().equals(target.provider())));
        assertThrows(IllegalArgumentException.class, () -> Runtimes.open(target));
    }

    @Test void simultaneousOpensKeepTheirProviderDeviceAndWorkerCount() throws Exception {
        var first = RuntimeConfiguration.cpu("recording-first").device(1).option("workers", "1");
        var second = RuntimeConfiguration.cpu("recording-second").device(2).option("workers", "2");
        var openedFirst = new AtomicReference<RuntimeConfiguration>();
        var openedSecond = new AtomicReference<RuntimeConfiguration>();
        var overlap = new CyclicBarrier(2);
        try (var registeredFirst = Runtimes.registerBackend(recordingProvider(first.provider(), configuration -> {
                 await(overlap);
                 openedFirst.set(configuration);
             }));
             var registeredSecond = Runtimes.registerBackend(recordingProvider(second.provider(), configuration -> {
                 await(overlap);
                 openedSecond.set(configuration);
             }));
             var executor = Executors.newFixedThreadPool(2)) {
            var firstOpen = executor.submit(() -> assertThrows(UnsupportedOperationException.class, () -> Runtimes.open(first)));
            var secondOpen = executor.submit(() -> assertThrows(UnsupportedOperationException.class, () -> Runtimes.open(second)));
            firstOpen.get(10, TimeUnit.SECONDS);
            secondOpen.get(10, TimeUnit.SECONDS);
            assertEquals(first, openedFirst.get());
            assertEquals(second, openedSecond.get());
        }
    }

    private static void await(CyclicBarrier overlap) {
        try {
            overlap.await(5, TimeUnit.SECONDS);
        } catch (InterruptedException failure) {
            Thread.currentThread().interrupt();
            throw new AssertionError("Interrupted while opening the provider", failure);
        } catch (BrokenBarrierException | TimeoutException failure) {
            throw new AssertionError("The two provider opens did not overlap", failure);
        }
    }

    private static RuntimeProvider recordingProvider(String id, Consumer<RuntimeConfiguration> opened) {
        return new RuntimeProvider() {
            @Override public String id() { return id; }

            @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
                opened.accept(configuration);
                throw new UnsupportedOperationException("test provider rejects admission");
            }
        };
    }
}
