package io.github.pho001.synaptik.runtime.spi;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.trace.TraceContext;

/**
 * ServiceLoader factory for an explicitly selected backend. Construction, {@link #id()} and
 * {@link #descriptor()} must remain cold: no native libraries, devices or compiler processes.
 * Register a public no-argument implementation in
 * {@code META-INF/services/io.github.pho001.synaptik.runtime.spi.RuntimeProvider}.
 * Native ownership begins only at {@link #open}.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
 */
public interface RuntimeProvider {
    /**
     * {@return stable unique selection token, for example {@code iree}, not a display label}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    String id();
    /**
     * Enumerates declared targets/profiles without host admission.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @return detached catalogue; the default declares an unversioned CPU profile with portable lowering
     */
    default RuntimeDescriptor descriptor() {
        // The default has no knowledge of the actual compiler profile returned by open().
        return new RuntimeDescriptor(id(), "unversioned", java.util.List.of(new RuntimeDescriptor.Target("cpu", "cpu",
                java.util.List.of(new RuntimeDescriptor.Profile("Default", java.util.Map.of(), StableHloTarget.PORTABLE)))));
    }
    /**
     * Opens exactly the requested implementation; unavailable targets fail rather than fall back.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param configuration provider id, device type/ordinal and strictly admitted provider options
     * @param trace nonblocking observation context; callbacks must not reenter the opened runtime
     * @return caller-owned runtime; closing it releases all remaining native children
     */
    DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace);
}
