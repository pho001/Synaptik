package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.trace.TraceContext;
import java.util.HashSet;
import java.util.Locale;
import java.util.Objects;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Stream;

/**
 * ServiceLoader discovery and explicit opening, without implicit backend/device fallback.
 * Provider JARs must be present on the application's runtime classpath.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerSelection"}
 */
public final class Runtimes {
    private static final String WORKERS_OPTION = "workers";
    private static final AtomicReference<RuntimeConfiguration> GLOBAL_BACKEND =
            new AtomicReference<>(RuntimeConfiguration.cpu("xla"));
    private static final ConcurrentHashMap<String, RuntimeProvider> REGISTERED = new ConcurrentHashMap<>();
    private static final ThreadLocal<Settings> SCOPED = new ThreadLocal<>();

    private record Settings(RuntimeConfiguration backend, String skipped, Integer workers, Settings outer) {}

    private Runtimes() {}

    /** A runtime setting or registration that can be closed without checked exceptions. */
    @FunctionalInterface
    public interface Scope extends AutoCloseable {
        /** Restores the preceding setting or removes the registration. */
        @Override void close();
    }

    /**
     * Sets the current thread's default worker count for newly opened runtimes.
     * Zero delegates sizing to the provider. Providers must accept the requested count when opened.
     * @param workers nonnegative count
     * @return scope to close on the same thread, in reverse order of creation
     */
    public static Scope setWorkers(int workers) {
        if (workers < 0) throw new IllegalArgumentException("Worker count must be nonnegative");
        return push(new Settings(null, null, workers, SCOPED.get()));
    }

    /** {@return the current thread's default worker count, or zero for provider sizing} */
    public static int getWorkers() {
        for (var settings = SCOPED.get(); settings != null; settings = settings.outer()) {
            if (settings.workers() != null) return settings.workers();
        }
        return 0;
    }

    /**
     * Prefers a configuration when selecting the default runtime on the current thread.
     * @param configuration cold backend and device selection
     * @return scope to close on the same thread, in reverse order of creation
     */
    public static Scope setBackend(RuntimeConfiguration configuration) {
        return push(new Settings(Objects.requireNonNull(configuration, "configuration"), null, null, SCOPED.get()));
    }

    /**
     * Excludes a provider from default selection on the current thread.
     * Explicit calls to {@link #open(RuntimeConfiguration)} can still select it.
     * @param provider provider id
     * @return scope to close on the same thread, in reverse order of creation
     */
    public static Scope skipBackend(String provider) {
        return push(new Settings(null, normalizedId(provider), null, SCOPED.get()));
    }

    /**
     * Sets the process-wide default for new runtime selections.
     * @param configuration cold backend and device selection
     * @return the previous process-wide default
     */
    public static RuntimeConfiguration setGlobalBackend(RuntimeConfiguration configuration) {
        return GLOBAL_BACKEND.getAndSet(Objects.requireNonNull(configuration, "configuration"));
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

    static RuntimeConfiguration defaultConfiguration() {
        var current = SCOPED.get();
        var global = GLOBAL_BACKEND.get();
        if (current == null) return global;
        var skipped = new HashSet<String>();
        for (var settings = current; settings != null; settings = settings.outer()) {
            if (settings.skipped() != null) skipped.add(settings.skipped());
        }
        for (var settings = current; settings != null; settings = settings.outer()) {
            var backend = settings.backend();
            if (backend != null && !skipped.contains(backend.provider())) return backend;
        }
        if (!skipped.contains(global.provider())) return global;
        for (var descriptor : catalog()) {
            if (skipped.contains(descriptor.id())) continue;
            if (descriptor.targets().stream().anyMatch(target -> target.deviceType().equals("cpu")))
                return RuntimeConfiguration.cpu(descriptor.id());
        }
        throw new IllegalStateException("No CPU runtime provider remains after skipping " + skipped);
    }

    private static String normalizedId(String provider) {
        var id = Objects.requireNonNull(provider, "provider").strip().toLowerCase(Locale.ROOT);
        if (id.isEmpty()) throw new IllegalArgumentException("Runtime provider id must be nonblank");
        return id;
    }

    private static Scope push(Settings settings) {
        SCOPED.set(settings);
        return () -> {
            if (SCOPED.get() != settings)
                throw new IllegalStateException("Close runtime settings on the creating thread in reverse order");
            if (settings.outer() == null) SCOPED.remove();
            else SCOPED.set(settings.outer());
        };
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
     * {@return immutable sorted installed ids without opening native resources}
     * @throws IllegalStateException if two installed providers claim the same id
     */
    public static java.util.List<String> providers() {
        var ids = new java.util.TreeSet<String>();
        for (var provider : installedProviders()) {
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

    /** {@return a caller-owned runtime using the current default backend and worker settings} */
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
        int workers = getWorkers();
        if (workers > 0 && !configuration.options().containsKey(WORKERS_OPTION))
            configuration = configuration.option(WORKERS_OPTION, Integer.toString(workers));
        return selected.open(configuration, trace);
    }
}
