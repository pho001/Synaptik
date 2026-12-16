package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.runtime.spi.RuntimeProvider;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.Locale;
import java.util.Objects;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;

/**
 * ServiceLoader discovery and explicit opening, without implicit backend/device fallback.
 * Provider JARs must be present on the application's runtime classpath.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerSelection"}
 */
public final class Runtimes {
    private static final ConcurrentHashMap<String, RuntimeProvider> REGISTERED = new ConcurrentHashMap<>();

    private Runtimes() {}

    /** A provider registration that can be closed without checked exceptions. */
    @FunctionalInterface
    public interface Scope extends AutoCloseable {
        /** Removes the registration for future opens. */
        @Override void close();
    }

    /**
     * Adds a cold provider to discovery and selection for the process.
     * @param provider provider with a unique, normalized id
     * @return registration handle that can be closed to unregister the provider for future opens
     * @throws IllegalArgumentException if the id is invalid or already installed
     */
    public static Scope registerBackend(RuntimeProvider provider) {
        String id = Objects.requireNonNull(provider, "provider").id();
        if (!normalizedId(id).equals(id) || !provider.descriptor().id().equals(id))
            throw new IllegalArgumentException("Invalid runtime provider id: " + id);
        for (var installed : ServiceLoader.load(RuntimeProvider.class)) {
            if (id.equals(installed.id())) throw new IllegalArgumentException("Runtime provider already installed: " + id);
        }
        if (REGISTERED.putIfAbsent(id, provider) != null)
            throw new IllegalArgumentException("Runtime provider already installed: " + id);
        var closed = new AtomicBoolean();
        return () -> {
            if (closed.compareAndSet(false, true)) REGISTERED.remove(id, provider);
        };
    }

    private static String normalizedId(String provider) {
        var id = Objects.requireNonNull(provider, "provider").strip().toLowerCase(Locale.ROOT);
        if (id.isEmpty()) throw new IllegalArgumentException("Runtime provider id must be nonblank");
        return id;
    }

    private static Iterable<RuntimeProvider> installedProviders() {
        return () -> Stream.concat(ServiceLoader.load(RuntimeProvider.class).stream().map(ServiceLoader.Provider::get),
                REGISTERED.values().stream()).iterator();
    }

    /**
     * {@return immutable provider-id-sorted cold descriptors; no host/device availability is implied}
     * @throws IllegalStateException if ids collide or a descriptor disagrees with its provider id
     */
    public static java.util.List<RuntimeDescriptor> catalog() {
        var found = new java.util.TreeMap<String, RuntimeDescriptor>();
        for (var provider : installedProviders()) {
            var descriptor = provider.descriptor();
            if (!provider.id().equals(descriptor.id())) throw new IllegalStateException("Provider descriptor id differs");
            if (found.put(provider.id(), descriptor) != null)
                throw new IllegalStateException("Duplicate runtime provider: " + provider.id());
        }
        return java.util.List.copyOf(found.values());
    }

    /**
     * Opens a selection with tracing disabled.
     * @param configuration detached provider/device/options selection
     * @return caller-owned runtime; no alternative is attempted on failure
     * @throws IllegalArgumentException if the provider is absent or rejects the selection
     */
    public static DeviceRuntime open(RuntimeConfiguration configuration) {
        return open(configuration, TraceContext.disabled());
    }

    /** {@return a caller-owned runtime using the default XLA CPU target at ordinal zero} */
    public static DeviceRuntime open() {
        return open(RuntimeConfiguration.defaults());
    }

    /**
     * Opens only the selected provider, performing its real native host/device admission.
     * @param configuration provider id, target device ordinal and provider-specific options
     * @param trace nonblocking observation context, not a callback for runtime reentry
     * @return caller-owned runtime
     * @throws IllegalArgumentException if the provider is absent or rejects the selection
     * @throws IllegalStateException if the selected id has multiple providers
     */
    public static DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
        Objects.requireNonNull(configuration, "configuration");
        Objects.requireNonNull(trace, "trace");
        RuntimeProvider selected = null;
        for (var provider : installedProviders()) {
            if (!configuration.provider().equals(provider.id())) continue;
            if (selected != null)
                throw new IllegalStateException("Duplicate runtime provider: " + configuration.provider());
            selected = provider;
        }
        if (selected == null)
            throw new IllegalArgumentException("Runtime provider is not installed: " + configuration.provider());
        return selected.open(configuration, trace);
    }
}
