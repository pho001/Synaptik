package io.github.pho001.synaptik.xla.execution;

import java.nio.file.Path;
import java.util.Locale;
import java.util.Objects;

/**
 * Immutable, cold XLA client selection; opening, not construction, loads native code.
 * Defaults select pinned packaged CPU, ordinal zero, LLVM O3; no runtime fallback occurs.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
 */
public final class XlaRuntimeOptions {
    /**
     * Native client route. Selecting a token does not load its library or probe the device.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
     */
    public enum Backend {
        /** Pinned packaged CPU PJRT client; independent of CPU thread-pool sizing. */
        CPU,
        /** Experimental packaged Graft Metal client; requires a compatible Apple host when opened. */
        METAL,
        /** Explicit caller-selected PJRT binary whose configured checksum is checked before loading. */
        PLUGIN
    }
    /**
     * Metal allocation policy, configured before opening the client.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
     */
    public enum Allocator {
        /** Direct platform allocations without the reusable BFC pool. */
        PLATFORM,
        /** Reusable best-fit-with-coalescing memory pool, with explicit fraction/preallocation options. */
        BFC
    }

    private final Backend backend;
    private final int cpuDeviceCount;
    private final Path library;
    private final String sha256;
    private final int defaultOrdinal;
    private final Allocator allocator;
    private final double memoryFraction;
    private final boolean preallocate;
    private final int optimizationLevel;

    private XlaRuntimeOptions(Backend backend, int cpuDeviceCount, Path library, String sha256,
                              int defaultOrdinal, Allocator allocator, double memoryFraction, boolean preallocate, int optimizationLevel) {
        this.backend = backend;
        this.cpuDeviceCount = cpuDeviceCount;
        this.library = library;
        this.sha256 = sha256;
        this.defaultOrdinal = defaultOrdinal;
        this.allocator = allocator;
        this.memoryFraction = memoryFraction;
        this.preallocate = preallocate;
        this.optimizationLevel = optimizationLevel;
    }

    /**
     * {@return cold packaged CPU options at ordinal zero and LLVM O3}
     * @param deviceCount positive number of addressable CPU devices to request, not CPU thread count
     * @throws IllegalArgumentException if deviceCount is less than one
     */
    public static XlaRuntimeOptions cpu(int deviceCount) {
        if (deviceCount < 1) throw new IllegalArgumentException("CPU device count must be positive");
        return new XlaRuntimeOptions(Backend.CPU, deviceCount, null, null, 0, Allocator.PLATFORM, 1.0, false, 3);
    }

    /**
     * Selects experimental packaged Graft Metal, without loading native code.
     * Opening requires Apple Silicon and macOS 26+; failure never falls back to CPU.
     * @return cold Metal selection with PLATFORM allocator, fraction 1.0 and no preallocation
     */
    public static XlaRuntimeOptions metal() {
        return new XlaRuntimeOptions(Backend.METAL, 0, null, null, 0, Allocator.PLATFORM, 1.0, false, 3);
    }

    /**
     * Selects only this binary; opening verifies its bytes before loading it.
     * @param library explicit PJRT shared-library path, normalized to an absolute path
     * @param sha256 64 hexadecimal digits for the expected binary, normalized to lower case
     * @return cold plugin selection; host/ABI/device compatibility is admitted when opened
     * @throws IllegalArgumentException if the digest is not 64 hexadecimal digits
     */
    public static XlaRuntimeOptions plugin(Path library, String sha256) {
        Objects.requireNonNull(library, "library");
        Objects.requireNonNull(sha256, "sha256");
        if (!sha256.matches("[0-9a-fA-F]{64}")) throw new IllegalArgumentException("Expected a SHA-256 hex digest");
        return new XlaRuntimeOptions(Backend.PLUGIN, 0, library.toAbsolutePath().normalize(),
                sha256.toLowerCase(Locale.ROOT), 0, Allocator.PLATFORM, 1.0, false, 3);
    }

    /**
     * {@return new options retaining all other choices}
     * @param defaultOrdinal addressable-device list position, not native id; Metal requires zero
     * @throws IllegalArgumentException for a negative, out-of-CPU-range or nonzero Metal ordinal
     */
    public XlaRuntimeOptions device(int defaultOrdinal) {
        if (backend == Backend.METAL && defaultOrdinal != 0) {
            throw new IllegalArgumentException("Packaged Metal supports only addressable device ordinal 0");
        }
        if (defaultOrdinal < 0 || backend == Backend.CPU && defaultOrdinal >= cpuDeviceCount) {
            throw new IllegalArgumentException("Invalid default device ordinal: " + defaultOrdinal);
        }
        return copy(defaultOrdinal, allocator, memoryFraction, preallocate);
    }

    /**
     * Metal only: choose BFC before changing pool fraction or enabling preallocation.
     * @param allocator PLATFORM for direct allocation, BFC for the vendor's pooled allocator
     * @return new options; PLATFORM requires fraction 1.0 and preallocation false
     * @throws IllegalArgumentException if not Metal or existing pool settings conflict with PLATFORM
     */
    public XlaRuntimeOptions allocator(Allocator allocator) {
        requireMetal();
        Objects.requireNonNull(allocator, "allocator");
        if (allocator == Allocator.PLATFORM && (memoryFraction != 1.0 || preallocate)) {
            throw new IllegalArgumentException("PLATFORM requires memoryFraction=1.0 and preallocate=false");
        }
        return copy(defaultOrdinal, allocator, memoryFraction, preallocate);
    }

    /**
     * Metal BFC pool fraction, finite and in (0, 1], representable as a positive PJRT float.
     * Not a universal Metal RAM cap: the vendor's physical memory governor is independent.
     * PLATFORM permits only 1.0.
     * @param memoryFraction fraction of the vendor BFC pool budget; finite in (0,1] and positive as float
     * @return new Metal options; no compiler precision settings change
     * @throws IllegalArgumentException if out of range, not Metal, or a nontrivial fraction without BFC
     */
    public XlaRuntimeOptions memoryFraction(double memoryFraction) {
        requireMetal();
        if (!Double.isFinite(memoryFraction) || memoryFraction <= 0 || memoryFraction > 1
                || (float) memoryFraction <= 0) {
            throw new IllegalArgumentException("Memory fraction must be finite, in (0, 1], and positive as a PJRT float");
        }
        if (allocator != Allocator.BFC && memoryFraction != 1.0) {
            throw new IllegalArgumentException("Select BFC before setting memoryFraction");
        }
        return copy(defaultOrdinal, allocator, memoryFraction, preallocate);
    }

    /**
     * {@return new options; PLATFORM permits only false}
     * @param preallocate whether the Metal BFC allocator should reserve its pool eagerly
     * @throws IllegalArgumentException if not Metal or enabling preallocation before selecting BFC
     */
    public XlaRuntimeOptions preallocate(boolean preallocate) {
        requireMetal();
        if (allocator != Allocator.BFC && preallocate) {
            throw new IllegalArgumentException("Select BFC before enabling preallocation");
        }
        return copy(defaultOrdinal, allocator, memoryFraction, preallocate);
    }

    private void requireMetal() {
        if (backend != Backend.METAL) throw new IllegalArgumentException("Allocator controls require the Metal backend");
    }

    private XlaRuntimeOptions copy(int ordinal, Allocator allocator, double fraction, boolean preallocate) {
        return new XlaRuntimeOptions(backend, cpuDeviceCount, library, sha256, ordinal, allocator, fraction, preallocate, optimizationLevel);
    }

    /**
     * Selects CPU LLVM optimization without changing numerical/precision flags.
     * @param level 2 or 3; O3 is the default
     * @return new CPU options, preserving all other selections
     * @throws IllegalArgumentException if not CPU or level is not 2 or 3
     */
    public XlaRuntimeOptions optimizationLevel(int level) {
        if (backend != Backend.CPU || level < 2 || level > 3)
            throw new IllegalArgumentException("XLA CPU optimization-level must be 2 or 3");
        return new XlaRuntimeOptions(backend, cpuDeviceCount, library, sha256, defaultOrdinal,
                allocator, memoryFraction, preallocate, level);
    }
    /** {@return selected LLVM optimization level; configurable only on CPU} */
    public int optimizationLevel() { return optimizationLevel; }

    /** {@return explicit native loading route} */
    public Backend backend() { return backend; }
    /** {@return requested CPU device count; zero for non-CPU selections, not a worker-thread count} */
    public int cpuDeviceCount() { return cpuDeviceCount; }
    /** {@return normalized explicit plugin path, or null for packaged CPU/Metal} */
    public Path library() { return library; }
    /** {@return expected explicit plugin SHA-256, or null for packaged selections} */
    public String sha256() { return sha256; }
    /** {@return selected addressable-device position, not native device id} */
    public int defaultOrdinal() { return defaultOrdinal; }
    /** {@return Metal allocator selection; PLATFORM is the inert default on other routes} */
    public Allocator allocator() { return allocator; }
    /** {@return Metal BFC pool fraction, not a universal physical-RAM limit} */
    public double memoryFraction() { return memoryFraction; }
    /** {@return whether Metal BFC pool preallocation is requested} */
    public boolean preallocate() { return preallocate; }
}
