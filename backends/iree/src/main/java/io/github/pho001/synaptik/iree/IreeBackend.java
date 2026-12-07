package io.github.pho001.synaptik.iree;

import io.github.pho001.synaptik.iree.internal.IreeClient;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeProvider;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.stablehlo.StableHloCompiler;
import io.github.pho001.synaptik.trace.TraceContext;

import java.util.Objects;

/**
 * Bundled native IREE provider. Supports CPU (local-task), or explicit Metal when present in the
 * host package, at ordinal zero. The optimization-level option accepts 1..3 (default 2).
 * Other compiler settings are fixed: StableHLO, host llvm-cpu for CPU;
 * metal-spirv/macOS without metallib compilation for Metal.
 * FLOAT64/FLOAT32/BFLOAT16/FLOAT16/INT32/INT64/BOOL have exact native mappings; FLOAT8 is rejected.
 *
 * <p>Compilation invokes only the verified bundled compiler and linker, never Python or PATH tools.
 * Calls are synchronous and never donate inputs. Results remain device-resident across calls and
 * executable close. The shared runtime owns public leases; closing it releases all code and buffers,
 * then the native context and library, then its private extracted files. Inspection is unsupported.</p>
 * <p>The cold catalogue advertises O2 (default), O1 and O3 profiles for CPU and Metal; it is not a
 * host-availability probe. Profile changes do not relax dtype/checked-execution policy.</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="directIreeTrace"}
 */
public final class IreeBackend implements RuntimeProvider {
    private static final StableHloCompiler COMPILER = new StableHloCompiler();
    @Override public String id() { return "iree"; }
    @Override public RuntimeDescriptor descriptor() {
        var profiles = java.util.List.of(
                new RuntimeDescriptor.Profile("O2", java.util.Map.of("optimization-level", "2")),
                new RuntimeDescriptor.Profile("O1", java.util.Map.of("optimization-level", "1")),
                new RuntimeDescriptor.Profile("O3", java.util.Map.of("optimization-level", "3")));
        return new RuntimeDescriptor(id(), "3.14.0/profile-v1/" + RuntimeDescriptor.resourceVersion(IreeBackend.class,
                "/io/github/pho001/synaptik/iree/internal/native/macos-arm64/native.properties",
                "/io/github/pho001/synaptik/iree/internal/native/linux-arm64/native.properties",
                "/io/github/pho001/synaptik/iree/internal/native/linux-x86_64/native.properties"), java.util.List.of(
                new RuntimeDescriptor.Target("cpu", "cpu", profiles),
                new RuntimeDescriptor.Target("metal", "gpu", profiles)));
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="directIreeDefault"}
     * @return owned CPU local-task runtime at ordinal zero, O2, with tracing disabled
     */
    public static DeviceRuntime open() { return open(TraceContext.disabled()); }
    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="directIreeTrace"}
     * @param trace nonblocking observer that must not reenter runtime mutation
     * @return owned CPU local-task runtime at ordinal zero and O2
     */
    public static DeviceRuntime open(TraceContext trace) {
        return openDriver("local-task", trace);
    }

    /**
     * {@return owned native runtime using verified packaged compiler/linker and runtime bridge}
     * @param configuration iree CPU or Metal, ordinal zero; optional optimization-level 1..3
     *                      and CPU workers (0 for provider sizing, or 1..256)
     * @param trace nonblocking runtime observer
     * @throws IllegalArgumentException if provider/device/ordinal/options are unsupported
     */
    @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
        Objects.requireNonNull(configuration, "configuration");
        Objects.requireNonNull(trace, "trace");
        if (!configuration.provider().equals(id()))
            throw new IllegalArgumentException("IREE provider cannot open " + configuration.provider());
        if (!java.util.Set.of("optimization-level", "workers").containsAll(configuration.options().keySet()))
            throw new IllegalArgumentException("Unsupported IREE options: " + configuration.options().keySet());
        if (configuration.deviceOrdinal() != 0)
            throw new IllegalArgumentException("IREE supports only selected device ordinal 0");
        String driver = switch (configuration.deviceType()) {
            case "cpu" -> "local-task";
            case "metal" -> "metal";
            default -> throw new IllegalArgumentException("Unsupported IREE device type: " + configuration.deviceType());
        };
        int level;
        try { level = Integer.parseInt(configuration.options().getOrDefault("optimization-level", "2")); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid IREE optimization-level", failure); }
        if (level < 1 || level > 3) throw new IllegalArgumentException("IREE optimization-level must be 1..3");
        int workers;
        try { workers = Integer.parseInt(configuration.options().getOrDefault("workers", "0")); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid IREE worker count", failure); }
        if (workers < 0 || workers > 256 || workers > 0 && !driver.equals("local-task"))
            throw new IllegalArgumentException("IREE workers must be 0 (automatic), or 1..256 on CPU");
        return new DeviceRuntime(new IreeClient(driver, level, workers), COMPILER, 0, trace);
    }

    private static DeviceRuntime openDriver(String driver, TraceContext trace) {
        Objects.requireNonNull(trace, "trace");
        return new DeviceRuntime(new IreeClient(driver), COMPILER, 0, trace);
    }
}
