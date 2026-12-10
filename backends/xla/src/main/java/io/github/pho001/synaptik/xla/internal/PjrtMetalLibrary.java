package io.github.pho001.synaptik.xla.internal;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Properties;

/** Locates the pinned Metal library and verifies its bytes before loading. */
final class PjrtMetalLibrary {
    private static final String RESOURCE = "/io/github/pho001/synaptik/xla/internal/native/";
    private static final String LIBRARY = "pjrt_c_api_mtl_plugin.dylib";

    private PjrtMetalLibrary() {}

    static Path library() {
        requireSupportedHost(System.getProperty("os.name"), System.getProperty("os.arch"), System.getProperty("os.version"));
        try {
            var lock = new Properties();
            try (var input = resource("graft-metal.properties")) { lock.load(input); }
            validateMetadata(lock);
            var expected = lock.getProperty("library.sha256");
            var installed = PjrtApi.installedLibrary(LIBRARY, expected);
            if (installed != null) return installed;
            try (var input = resource("metal/macos-arm64/" + LIBRARY)) {
                return extractVerified(input, expected);
            }
        } catch (IOException failure) {
            throw new IllegalStateException("Cannot load experimental packaged Graft Metal; no CPU fallback", failure);
        }
    }

    static void requireSupportedHost(String os, String arch, String version) {
        String normalizedOs = os.toLowerCase(Locale.ROOT);
        String normalizedArch = arch.toLowerCase(Locale.ROOT);
        if (!normalizedOs.contains("mac") || !(normalizedArch.equals("aarch64") || normalizedArch.equals("arm64"))) {
            throw new LinkageError("Experimental packaged Metal requires Apple Silicon macOS 26+; got "
                    + os + "/" + arch + " " + version + "; no CPU fallback");
        }
        int major;
        try {
            major = Integer.parseInt(version.split("\\.", 2)[0]);
        } catch (NumberFormatException failure) {
            throw new LinkageError("Cannot determine macOS version for experimental packaged Metal: " + version, failure);
        }
        if (major < 26) throw new LinkageError("Experimental packaged Metal requires macOS 26+; got " + version + "; no CPU fallback");
    }

    static void validateMetadata(Properties lock) {
        require(lock, "artifact.identity", "graft-metal/0.0.5");
        require(lock, "version", "0.0.5");
        require(lock, "publisher.commit", "9d8a009d9ece207904784b176b3374111a767d20");
        require(lock, "macos-arm64.library", LIBRARY);
        require(lock, "minimum.macos", "26");
        require(lock, "pjrt.api.major", "0");
        require(lock, "pjrt.api.minor", "115");
        require(lock, "pjrt.api.struct_size", "1144");
        require(lock, "library.sha256", "c268830cbd7b326c9fe43da95ae41359557234717b7dddd95103f3aff426bdcc");
    }

    private static void require(Properties lock, String key, String expected) {
        if (!expected.equals(lock.getProperty(key))) throw new LinkageError("Packaged Graft Metal metadata mismatch: " + key);
    }

    static Path extractVerified(InputStream input, String expected) throws IOException {
        if (expected == null || !expected.matches("[0-9a-f]{64}")) {
            throw new LinkageError("Invalid packaged Graft Metal library SHA-256");
        }
        MessageDigest digest;
        try { digest = MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException failure) { throw new AssertionError(failure); }
        Path directory = Files.createTempDirectory("synaptik-graft-metal-");
        Path temporary = directory.resolve(LIBRARY + ".part");
        Path destination = directory.resolve(LIBRARY);
        try {
            // Hash the same stream written to the private file; never copy the full library twice.
            Files.copy(new DigestInputStream(input, digest), temporary);
            if (!HexFormat.of().formatHex(digest.digest()).equals(expected)) {
                throw new LinkageError("Packaged Graft Metal library checksum mismatch; no CPU fallback");
            }
            Files.move(temporary, destination, StandardCopyOption.ATOMIC_MOVE);
            directory.toFile().deleteOnExit();
            destination.toFile().deleteOnExit();
            return destination;
        } catch (IOException | RuntimeException | Error failure) {
            try {
                Files.deleteIfExists(temporary);
                Files.deleteIfExists(destination);
                Files.deleteIfExists(directory);
            } catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    private static InputStream resource(String name) throws IOException {
        var input = PjrtMetalLibrary.class.getResourceAsStream(RESOURCE + name);
        if (input == null) throw new IOException("Missing packaged Graft Metal resource " + RESOURCE + name
                + "; build :backends:xla:processResources on Apple Silicon macOS 26+ to package the optional backend");
        return input;
    }
}
