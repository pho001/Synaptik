package io.github.pho001.synaptik.xla;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.spi.RuntimeProvider;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;
import io.github.pho001.synaptik.xla.internal.PjrtClient;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Explicit XLA/PJRT provider. Discovery is cold; opening performs native host/device admission.
 * CPU offers O3 (default) and O2 profiles. Metal defaults to packaged Graft; setting both
 * {@code synaptik.xla.metaljax.library} and {@code synaptik.xla.metaljax.sha256} adds a checksum-pinned
 * metaljax profile without probing its binary.
 * CPU, Metal and explicit checksum-pinned PJRT plugins never silently fall back or change dtype.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
 */
public final class XlaBackend implements RuntimeProvider {
    private static final XlaRuntimeOptions DEFAULT_OPTIONS = XlaRuntimeOptions.cpu(1);
    private static final Set<String> CPU_OPTIONS = Set.of("cpu-device-count", "optimization-level");
    private static final Set<String> METAL_OPTIONS = Set.of("allocator", "memory-fraction", "preallocate");
    private static final Set<String> PLUGIN_OPTIONS = Set.of("library", "sha256");
    private static final String METALJAX_LIBRARY = "synaptik.xla.metaljax.library";
    private static final String METALJAX_SHA256 = "synaptik.xla.metaljax.sha256";

    /** Constructs a cold ServiceLoader factory; no native client or device is opened. */
    public XlaBackend() {}

    @Override public String id() { return "xla"; }
    @Override public RuntimeDescriptor descriptor() {
        var cpu = cpuProfile(DEFAULT_OPTIONS);
        var reference = new RuntimeConfiguration(id(), "cpu", 0, cpu.parameters());
        return new RuntimeDescriptor(id(), "profile-v2/" + RuntimeDescriptor.resourceVersion(XlaBackend.class,
                "/io/github/pho001/synaptik/xla/internal/native/toolchain.properties",
                "/io/github/pho001/synaptik/xla/internal/native/graft-metal.properties"), List.of(
                new RuntimeDescriptor.Target("cpu", "cpu", List.of(
                        cpu, cpuProfile(DEFAULT_OPTIONS.optimizationLevel(2)))),
                new RuntimeDescriptor.Target("metal", "gpu", metalProfiles(),
                        Set.of("library", "sha256"), Optional.of(reference))));
    }

    private static RuntimeDescriptor.Profile cpuProfile(XlaRuntimeOptions options) {
        int level = options.optimizationLevel();
        return new RuntimeDescriptor.Profile("LLVM O" + level, Map.of("optimization-level", Integer.toString(level)),
                PjrtClient.cpuTarget(options));
    }

    private static List<RuntimeDescriptor.Profile> metalProfiles() {
        var options = configuredMetaljax();
        var graft = new RuntimeDescriptor.Profile(options == null ? "Default" : "Graft", Map.of(), PjrtClient.GRAFT_TARGET);
        return options == null ? List.of(graft)
                : List.of(graft, new RuntimeDescriptor.Profile("metaljax",
                        Map.of("library", options.library().toString(), "sha256", options.sha256()), PjrtClient.metaljaxTarget(options)));
    }

    private static XlaRuntimeOptions configuredMetaljax() {
        var library = System.getProperty(METALJAX_LIBRARY);
        var digest = System.getProperty(METALJAX_SHA256);
        if (library == null && digest == null) return null;
        if (library == null || digest == null)
            throw new IllegalArgumentException("Set both " + METALJAX_LIBRARY + " and " + METALJAX_SHA256);
        try {
            return metaljaxOptions(library, digest);
        } catch (IllegalArgumentException invalid) {
            throw new IllegalArgumentException("Invalid " + METALJAX_LIBRARY + " or " + METALJAX_SHA256
                    + ": " + invalid.getMessage(), invalid);
        }
    }

    /** {@return owned pinned CPU runtime with one addressable device and tracing disabled} */
    public static DeviceRuntime open() { return open(DEFAULT_OPTIONS); }
    /**
     * {@return owned pinned CPU runtime with one addressable device}
     * @param trace nonblocking observer; runtime callbacks must not reenter the runtime
     */
    public static DeviceRuntime open(TraceContext trace) { return open(DEFAULT_OPTIONS, trace); }
    /**
     * {@return owned runtime using these options with tracing disabled}
     * @param options immutable explicit CPU/Metal/plugin selection, admitted on open
     */
    public static DeviceRuntime open(XlaRuntimeOptions options) { return open(options, TraceContext.disabled()); }
    /**
     * {@return caller-owned runtime; close invalidates all remaining child leases}
     * @param options immutable device/client/compiler selection; never substitutes another backend
     * @param trace nonblocking observer; callbacks cannot reenter runtime mutation
     */
    public static DeviceRuntime open(XlaRuntimeOptions options, TraceContext trace) {
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(trace, "trace");
        return new DeviceRuntime(PjrtClient.open(options), options.defaultOrdinal(), trace);
    }

    /**
     * {@return caller-owned runtime after exact option and native-device admission}
     * @param configuration xla selection: CPU cpu-device-count/optimization-level; Metal
     *        Graft allocator/memory-fraction/preallocate or metaljax library/sha256; plugin library/sha256
     * @param trace nonblocking runtime observer
     * @throws IllegalArgumentException if provider/device/options are unsupported
     */
    @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
        Objects.requireNonNull(configuration, "configuration");
        if (!id().equals(configuration.provider()))
            throw new IllegalArgumentException("XLA provider received another provider's configuration");
        var values = configuration.options();
        if ("metal".equals(configuration.deviceType())
                && (values.containsKey("library") || values.containsKey("sha256")))
            return openMetaljax(values, configuration.deviceOrdinal(), trace);
        return open(options(configuration).device(configuration.deviceOrdinal()), trace);
    }

    private static DeviceRuntime openMetaljax(Map<String, String> values, int ordinal, TraceContext trace) {
        if (!Collections.disjoint(values.keySet(), METAL_OPTIONS))
            throw new IllegalArgumentException("metaljax library and sha256 cannot be mixed with Graft allocator options"
                    + " (allocator, memory-fraction, preallocate)");
        validateOptions(values, PLUGIN_OPTIONS);
        if (!values.containsKey("library") || !values.containsKey("sha256"))
            throw new IllegalArgumentException("metaljax requires library and sha256");
        if (ordinal != 0)
            throw new IllegalArgumentException("metaljax requires device ordinal zero");
        var selected = metaljaxOptions(values.get("library"), values.get("sha256"));
        var configured = configuredMetaljax();
        // A saved or caller-supplied profile cannot authorize loading a different native binary.
        if (configured == null || !configured.library().equals(selected.library()) || !configured.sha256().equals(selected.sha256()))
            throw new IllegalArgumentException("Saved or requested metaljax library and digest do not match the process opt-in");
        Objects.requireNonNull(trace, "trace");
        return new DeviceRuntime(PjrtClient.openMetaljax(selected), ordinal, trace);
    }

    private static XlaRuntimeOptions metaljaxOptions(String library, String digest) {
        var path = Path.of(library);
        if (!path.isAbsolute()) throw new IllegalArgumentException("metaljax requires an absolute library path");
        var options = XlaRuntimeOptions.plugin(path, digest);
        if (options.library().getFileName() == null)
            throw new IllegalArgumentException("metaljax requires a library file path, not a filesystem root");
        return options;
    }

    private static XlaRuntimeOptions options(RuntimeConfiguration configuration) {
        var values = configuration.options();
        Set<String> supported = switch (configuration.deviceType()) {
            case "cpu" -> CPU_OPTIONS;
            case "metal" -> METAL_OPTIONS;
            case "plugin" -> PLUGIN_OPTIONS;
            default -> throw new IllegalArgumentException("Unsupported XLA device type: " + configuration.deviceType());
        };
        validateOptions(values, supported);
        return switch (configuration.deviceType()) {
            case "cpu" -> XlaRuntimeOptions.cpu(Integer.parseInt(values.getOrDefault("cpu-device-count", "1")))
                    .optimizationLevel(Integer.parseInt(values.getOrDefault("optimization-level", "3")));
            case "metal" -> metal(values);
            case "plugin" -> plugin(values);
            default -> throw new IllegalArgumentException("Unsupported XLA device type");
        };
    }

    private static void validateOptions(Map<String, String> values, Set<String> supported) {
        for (String name : values.keySet()) {
            if (!supported.contains(name)) throw new IllegalArgumentException("Unsupported XLA runtime option: " + name);
        }
    }

    private static XlaRuntimeOptions metal(Map<String, String> values) {
        var options = XlaRuntimeOptions.metal();
        if (values.containsKey("allocator")) options = options.allocator(XlaRuntimeOptions.Allocator.valueOf(
                values.get("allocator").toUpperCase(Locale.ROOT)));
        if (values.containsKey("memory-fraction")) options = options.memoryFraction(Double.parseDouble(values.get("memory-fraction")));
        if (values.containsKey("preallocate")) options = options.preallocate(switch (values.get("preallocate")) {
            case "true" -> true;
            case "false" -> false;
            default -> throw new IllegalArgumentException("Invalid preallocate boolean");
        });
        return options;
    }

    private static XlaRuntimeOptions plugin(Map<String, String> values) {
        if (!values.containsKey("library") || !values.containsKey("sha256"))
            throw new IllegalArgumentException("Native plugin requires library and sha256");
        return XlaRuntimeOptions.plugin(Path.of(values.get("library")), values.get("sha256"));
    }
}
