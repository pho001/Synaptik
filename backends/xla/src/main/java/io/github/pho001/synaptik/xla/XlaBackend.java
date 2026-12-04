package io.github.pho001.synaptik.xla;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeProvider;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.stablehlo.StableHloCompiler;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;
import io.github.pho001.synaptik.xla.internal.PjrtClient;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Explicit XLA/PJRT provider. Discovery is cold; opening performs native host/device admission.
 * CPU offers O3 (default) and O2 profiles; packaged experimental Metal has one default profile.
 * CPU, Metal and explicit checksum-pinned PJRT plugins never silently fall back or change dtype.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
 */
public final class XlaBackend implements RuntimeProvider {
    private static final StableHloCompiler COMPILER = new StableHloCompiler();
    private static final XlaRuntimeOptions DEFAULT_OPTIONS = XlaRuntimeOptions.cpu(1);
    private static final Set<String> CPU_OPTIONS = Set.of("cpu-device-count", "optimization-level");
    private static final Set<String> METAL_OPTIONS = Set.of("allocator", "memory-fraction", "preallocate");
    private static final Set<String> PLUGIN_OPTIONS = Set.of("library", "sha256");

    /** Constructs a cold ServiceLoader factory; no native client or device is opened. */
    public XlaBackend() {}

    @Override public String id() { return "xla"; }
    @Override public RuntimeDescriptor descriptor() {
        return new RuntimeDescriptor(id(), "profile-v1/" + RuntimeDescriptor.resourceVersion(XlaBackend.class,
                "/io/github/pho001/synaptik/xla/internal/native/toolchain.properties",
                "/io/github/pho001/synaptik/xla/internal/native/graft-metal.properties"), java.util.List.of(
                new RuntimeDescriptor.Target("cpu", "cpu", java.util.List.of(
                        new RuntimeDescriptor.Profile("LLVM O3", Map.of("optimization-level", "3")),
                        new RuntimeDescriptor.Profile("LLVM O2", Map.of("optimization-level", "2")))),
                new RuntimeDescriptor.Target("metal", "gpu", java.util.List.of(
                        new RuntimeDescriptor.Profile("Default", Map.of())))));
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
        return new DeviceRuntime(PjrtClient.open(options), COMPILER, options.defaultOrdinal(), trace);
    }

    /**
     * {@return caller-owned runtime after exact option and native-device admission}
     * @param configuration xla selection: CPU cpu-device-count/optimization-level; Metal
     *        allocator/memory-fraction/preallocate; plugin library/sha256
     * @param trace nonblocking runtime observer
     * @throws IllegalArgumentException if provider/device/options are unsupported
     */
    @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
        Objects.requireNonNull(configuration, "configuration");
        if (!id().equals(configuration.provider()))
            throw new IllegalArgumentException("XLA provider received another provider's configuration");
        return open(options(configuration).device(configuration.deviceOrdinal()), trace);
    }

    private static XlaRuntimeOptions options(RuntimeConfiguration configuration) {
        var values = configuration.options();
        Set<String> supported = switch (configuration.deviceType()) {
            case "cpu" -> CPU_OPTIONS;
            case "metal" -> METAL_OPTIONS;
            case "plugin" -> PLUGIN_OPTIONS;
            default -> throw new IllegalArgumentException("Unsupported XLA device type: " + configuration.deviceType());
        };
        for (String name : values.keySet()) {
            if (!supported.contains(name)) throw new IllegalArgumentException("Unsupported XLA runtime option: " + name);
        }
        return switch (configuration.deviceType()) {
            case "cpu" -> XlaRuntimeOptions.cpu(Integer.parseInt(values.getOrDefault("cpu-device-count", "1")))
                    .optimizationLevel(Integer.parseInt(values.getOrDefault("optimization-level", "3")));
            case "metal" -> metal(values);
            case "plugin" -> plugin(values);
            default -> throw new IllegalArgumentException("Unsupported XLA device type");
        };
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
