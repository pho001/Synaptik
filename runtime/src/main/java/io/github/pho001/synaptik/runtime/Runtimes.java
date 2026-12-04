package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.trace.TraceContext;
import java.util.Objects;
import java.util.ServiceLoader;

/**
 * ServiceLoader discovery and explicit opening, without implicit backend/device fallback.
 * Provider JARs must be present on the application's runtime classpath.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerSelection"}
 */
public final class Runtimes {
    private Runtimes() {}

    /**
     * {@return immutable provider-id-sorted cold descriptors; no host/device availability is implied}
     * @throws IllegalStateException if ids collide or a descriptor disagrees with its provider id
     */
    public static java.util.List<RuntimeDescriptor> catalog() {
        var found = new java.util.TreeMap<String, RuntimeDescriptor>();
        for (var provider : ServiceLoader.load(RuntimeProvider.class)) {
            var descriptor = provider.descriptor();
            if (!provider.id().equals(descriptor.id())) throw new IllegalStateException("Provider descriptor id differs");
            if (found.put(provider.id(), descriptor) != null)
                throw new IllegalStateException("Duplicate runtime provider: " + provider.id());
        }
        return java.util.List.copyOf(found.values());
    }

    /**
     * {@return immutable sorted installed ids without opening native resources}
     * @throws IllegalStateException if two installed providers claim the same id
     */
    public static java.util.List<String> providers() {
        var ids = new java.util.TreeSet<String>();
        for (var provider : ServiceLoader.load(RuntimeProvider.class)) {
            if (!ids.add(provider.id()))
                throw new IllegalStateException("Duplicate runtime provider: " + provider.id());
        }
        return java.util.List.copyOf(ids);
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
        for (var provider : ServiceLoader.load(RuntimeProvider.class)) {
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
