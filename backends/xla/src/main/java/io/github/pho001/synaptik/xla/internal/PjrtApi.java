package io.github.pho001.synaptik.xla.internal;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Properties;

import static io.github.pho001.synaptik.xla.internal.PjrtAbi.Function;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/** Process-lifetime native code, with independently owned persistent PJRT clients. */
final class PjrtApi {
    private static final String RESOURCE = "/io/github/pho001/synaptik/xla/internal/native/";
    private final MethodHandle[] functions = new MethodHandle[Function.values().length];
    private static final java.util.Map<String, PjrtApi> PLUGINS = new java.util.HashMap<>();
    private static PjrtApi metal;

    private static final class Holder {
        private static final PjrtApi INSTANCE = new PjrtApi();
    }

    static PjrtApi get() { return Holder.INSTANCE; }

    static synchronized PjrtApi metal() {
        if (metal == null) metal = new PjrtApi(PjrtMetalLibrary.library(), 115);
        return metal;
    }

    static synchronized PjrtApi plugin(Path library, String sha256) {
        try {
            // Load a private verified snapshot, never a mutable caller-owned file after checking it.
            Path copy = Files.createTempDirectory("synaptik-pjrt-plugin-").resolve(library.getFileName());
            copy.getParent().toFile().deleteOnExit();
            copy.toFile().deleteOnExit();
            Files.copy(library, copy);
            String actual;
            try (var input = Files.newInputStream(copy)) {
                var digest = MessageDigest.getInstance("SHA-256");
                var bytes = new byte[65536];
                int count;
                while ((count = input.read(bytes)) != -1) digest.update(bytes, 0, count);
                actual = HexFormat.of().formatHex(digest.digest());
            }
            if (!actual.equals(sha256)) {
                Files.deleteIfExists(copy);
                Files.deleteIfExists(copy.getParent());
                throw new IllegalArgumentException("PJRT plugin SHA-256 mismatch");
            }
            String key = library + ":" + actual;
            var existing = PLUGINS.get(key);
            if (existing != null) {
                Files.deleteIfExists(copy);
                Files.deleteIfExists(copy.getParent());
                return existing;
            }
            var api = new PjrtApi(copy, -1);
            PLUGINS.put(key, api);
            return api;
        } catch (IOException | NoSuchAlgorithmException failure) {
            throw new IllegalStateException("Cannot load PJRT plugin " + library, failure);
        }
    }

    private PjrtApi() { this(cpuLibrary(), 116); }

    /** A positive minor pins a packaged artifact; -1 allows append-only external plugins. */
    private PjrtApi(Path library, int packagedMinor) {
        if (ADDRESS.byteSize() != 8 || JAVA_LONG.byteSize() != 8) {
            throw new LinkageError("The pinned XLA PJRT ABI requires a 64-bit host");
        }
        var linker = Linker.nativeLinker();
        // Native code is process-lifetime; no client or function can outlive its library.
        var lookup = SymbolLookup.libraryLookup(library, Arena.global());
        var getApi = linker.downcallHandle(lookup.find("GetPjrtApi").orElseThrow(
                () -> new LinkageError("The PJRT library does not export GetPjrtApi")),
                FunctionDescriptor.of(ADDRESS));
        MemorySegment pointer;
        try {
            pointer = (MemorySegment) getApi.invokeExact();
        } catch (Throwable failure) {
            throw invocationFailure(failure);
        }
        if (pointer.address() == 0) throw new LinkageError("GetPjrtApi returned null");
        var prefix = pointer.reinterpret(40);
        long size = prefix.get(JAVA_LONG, 0);
        long versionSize = prefix.get(JAVA_LONG, 16);
        int major = prefix.get(JAVA_INT, 32);
        int minor = prefix.get(JAVA_INT, 36);
        boolean packaged = packagedMinor >= 0;
        if (packaged && (size != 1144 || versionSize != 24 || major != 0 || minor != packagedMinor)) {
            throw new LinkageError("Packaged PJRT ABI mismatch: expected 0." + packagedMinor + ", table 1144, version 24; got "
                    + major + "." + minor + ", table " + size + ", version " + versionSize);
        }
        // API 0 is append-only. 0.47 includes all required functions and the non-donation
        // execute prefix we use. Inspection memory statistics were appended later and are optional.
        if (!packaged && (major != 0 || minor < 47 || versionSize < 24 || size < 776 || size > 1_048_576)) {
            throw new LinkageError("Unsupported PJRT plugin ABI " + major + "." + minor
                    + ", table " + size + ", version " + versionSize + "; require append-only 0.47+ execution prefix");
        }
        var table = pointer.reinterpret(size);
        for (var function : Function.values()) {
            boolean optional = !packaged && (function == Function.EXECUTABLE_GET_COMPILED_MEMORY_STATS
                    || function == Function.EXECUTABLE_OPTIMIZED_PROGRAM);
            if (function.offset + ADDRESS.byteSize() > size) {
                if (optional) continue;
                throw new LinkageError("Missing required PJRT function " + function);
            }
            var address = table.get(ADDRESS, function.offset);
            if (address.address() == 0) {
                if (optional) continue;
                throw new LinkageError("Missing required PJRT function " + function);
            }
            functions[function.ordinal()] = linker.downcallHandle(address, function.returnsVoid
                    ? FunctionDescriptor.ofVoid(ADDRESS) : FunctionDescriptor.of(ADDRESS, ADDRESS));
        }
        try (var arena = Arena.ofConfined()) {
            check(call(Function.PLUGIN_INITIALIZE, PjrtAbi.EMPTY.allocate(arena)), "PJRT_Plugin_Initialize");
        }
    }

    boolean supports(Function function) { return functions[function.ordinal()] != null; }

    MemorySegment call(Function function, MemorySegment arguments) {
        if (!supports(function)) throw new UnsupportedOperationException("PJRT plugin does not expose " + function);
        try {
            return (MemorySegment) functions[function.ordinal()].invokeExact(arguments);
        } catch (Throwable failure) {
            throw invocationFailure(failure);
        }
    }

    private void callVoid(Function function, MemorySegment arguments) {
        try {
            functions[function.ordinal()].invokeExact(arguments);
        } catch (Throwable failure) {
            throw invocationFailure(failure);
        }
    }

    void check(MemorySegment error, String operation) {
        if (error.address() == 0) return;
        try (var arena = Arena.ofConfined()) {
            var args = PjrtAbi.ERROR_MESSAGE.allocate(arena);
            PjrtAbi.ERROR_MESSAGE.pointer(args, "error", error);
            String message;
            try {
                callVoid(Function.ERROR_MESSAGE, args);
                long size = PjrtAbi.ERROR_MESSAGE.size(args, "message_size");
                var bytes = PjrtAbi.ERROR_MESSAGE.pointer(args, "message").reinterpret(size);
                message = new String(bytes.toArray(JAVA_BYTE), StandardCharsets.UTF_8);
            } finally {
                var destroy = PjrtAbi.HANDLE.allocate(arena);
                PjrtAbi.HANDLE.pointer(destroy, "handle", error);
                callVoid(Function.ERROR_DESTROY, destroy);
            }
            throw new IllegalArgumentException(operation + ": " + message);
        }
    }

    private static RuntimeException invocationFailure(Throwable failure) {
        if (failure instanceof Error error) throw error;
        if (failure instanceof RuntimeException runtime) return runtime;
        return new IllegalStateException("Calling the packaged XLA PJRT API failed", failure);
    }

    private static Path cpuLibrary() {
        try {
            var lock = new Properties();
            try (var input = resource("toolchain.properties")) { lock.load(input); }
            String os = System.getProperty("os.name").toLowerCase(Locale.ROOT);
            String arch = System.getProperty("os.arch").toLowerCase(Locale.ROOT);
            String host;
            if (os.contains("mac") && (arch.equals("aarch64") || arch.equals("arm64"))) host = "macos-arm64";
            else if (os.contains("linux") && (arch.equals("aarch64") || arch.equals("arm64"))) host = "linux-aarch64";
            else if (os.contains("linux") && (arch.equals("amd64") || arch.equals("x86_64"))) host = "linux-x86_64";
            else if (os.contains("windows") && (arch.equals("amd64") || arch.equals("x86_64"))) host = "windows-amd64";
            else throw new LinkageError("The fixed XLA CPU distribution does not support " + os + "/" + arch);
            String library = lock.getProperty(host + ".library");
            String expected;
            try (var input = resource(host + "/library.sha256")) {
                expected = new String(input.readAllBytes(), StandardCharsets.US_ASCII).strip();
            }
            var fingerprint = new Properties();
            try (var input = resource(host + "/fingerprint.properties")) { fingerprint.load(input); }
            for (String key : new String[]{"artifact.identity", "publisher.commit", "jax.commit", "xla.commit",
                    "stablehlo.commit", "stablehlo.version", "pjrt.header.sha256"}) {
                if (!lock.getProperty(key).equals(fingerprint.getProperty(key))) {
                    throw new LinkageError("Packaged XLA upstream fingerprint mismatch: " + key);
                }
            }
            if (!host.equals(fingerprint.getProperty("build.host"))
                    || !lock.getProperty(host + ".wheel.sha256").equals(fingerprint.getProperty("wheel.sha256"))
                    || !expected.equals(fingerprint.getProperty("library.sha256"))
                    || !fingerprint.getProperty("build.fingerprint", "").matches("[0-9a-f]{64}")) {
                throw new LinkageError("Packaged XLA artifact build fingerprint is invalid");
            }
            var installed = installedLibrary(library, expected);
            if (installed != null) return installed;
            Path directory = Files.createTempDirectory("synaptik-xla-");
            directory.toFile().deleteOnExit();
            Path destination = directory.resolve(library);
            destination.toFile().deleteOnExit();
            try (var input = resource(host + "/" + library)) {
                Files.copy(input, destination);
            }
            String actual;
            try (var input = Files.newInputStream(destination)) { actual = sha256(input); }
            if (!expected.equals(actual)) {
                Files.deleteIfExists(destination);
                throw new LinkageError("Packaged XLA CPU library checksum mismatch");
            }
            return destination;
        } catch (IOException failure) {
            throw new IllegalStateException("Cannot load the mandatory packaged XLA CPU compiler", failure);
        }
    }

    static Path installedLibrary(String library, String expected) throws IOException {
        var source = PjrtApi.class.getProtectionDomain().getCodeSource();
        if (source == null || !"file".equals(source.getLocation().getProtocol())) return null;
        Path jar;
        try { jar = Path.of(source.getLocation().toURI()); }
        catch (URISyntaxException invalid) { throw new IOException("Invalid XLA JAR location", invalid); }
        if (!Files.isRegularFile(jar)) return null;
        var directory = jar.toRealPath().resolveSibling("xla-native");
        if (Files.notExists(directory, LinkOption.NOFOLLOW_LINKS)) return null;
        var file = directory.resolve(library);
        if (!Files.isDirectory(directory, LinkOption.NOFOLLOW_LINKS) || !Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Missing or unusable installed XLA library: " + file);
        try (var input = Files.newInputStream(file, LinkOption.NOFOLLOW_LINKS)) {
            if (!expected.equals(sha256(input))) throw new LinkageError("Installed XLA library checksum mismatch: " + file);
        }
        return file;
    }

    private static String sha256(InputStream input) throws IOException {
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            new DigestInputStream(input, digest).transferTo(OutputStream.nullOutputStream());
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException missing) { throw new AssertionError(missing); }
    }

    private static InputStream resource(String name) throws IOException {
        var input = PjrtApi.class.getResourceAsStream(RESOURCE + name);
        if (input == null) throw new IOException("Missing mandatory XLA resource " + RESOURCE + name
                + "; build :backends:xla:processResources for this host");
        return input;
    }
}
