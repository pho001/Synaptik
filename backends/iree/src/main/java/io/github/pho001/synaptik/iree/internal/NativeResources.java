package io.github.pho001.synaptik.iree.internal;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeSet;

/** Verified compiler tools shared by the process and a private runtime workspace per client. */
final class NativeResources implements AutoCloseable {
    private static final String VERSION = "3.14.0";
    private static final String COMMIT = "5332c68297a68fafd596277d7686f91009ebf1cb";
    private static final String SOURCE = "bb84a7fc974345c23b9883cef4509b18641a02d87f2c030756b56df8676b7d50";
    private static final String ROOT = "/io/github/pho001/synaptik/iree/internal/native/";
    private static final Map<String, Path> TOOLCHAINS = new HashMap<>();
    final Path directory;
    final Path compiler;
    final Path linker;
    final Path runtime;

    NativeResources(String driver) {
        Path extracted = null;
        try {
            String host = host();
            String prefix = ROOT + host + "/";
            Properties metadata = new Properties();
            try (InputStream input = resource(prefix + "native.properties")) { metadata.load(input); }
            require(metadata, "schema.version", "1");
            require(metadata, "abi.version", "2");
            require(metadata, "host", host);
            require(metadata, "iree.version", VERSION);
            require(metadata, "iree.commit", COMMIT);
            require(metadata, "source.sha256", SOURCE);
            require(metadata, "compiler.wheel.sha256", wheelHash(host));
            verifyFingerprint(metadata);
            var drivers = Set.of(required(metadata, "drivers").split(","));
            if (!drivers.contains(driver))
                throw new UnsupportedOperationException("Packaged IREE does not support driver " + driver + "; available: " + drivers);
            extracted = privateDirectory("synaptik-iree-");
            try (InputStream input = resource(prefix + "native.properties")) {
                Files.copy(input, extracted.resolve("native.properties"));
            }
            String suffix = host.startsWith("macos-") ? ".dylib" : ".so";
            extract(prefix, metadata, extracted, "runtime", "libsynaptik_iree" + suffix, false);
            var toolchain = toolchain(prefix, metadata, suffix);
            directory = extracted;
            compiler = toolchain.resolve("iree-compile");
            linker = toolchain.resolve("iree-lld");
            runtime = directory.resolve("libsynaptik_iree" + suffix);
        } catch (IOException failure) {
            cleanup(extracted, failure);
            throw new UncheckedIOException("Cannot prepare packaged IREE resources", failure);
        } catch (RuntimeException | Error failure) {
            cleanup(extracted, failure);
            throw failure;
        }
    }

    private static synchronized Path toolchain(String prefix, Properties metadata, String suffix) throws IOException {
        var existing = TOOLCHAINS.get(prefix);
        if (existing != null) return existing;
        String library = "libIREECompiler" + suffix;
        var installed = installedToolchain();
        if (installed != null) {
            verifyInstalled(installed, metadata, "compiler", "iree-compile", true);
            verifyInstalled(installed, metadata, "linker", "iree-lld", true);
            verifyInstalled(installed, metadata, "compiler.library", library, false);
            TOOLCHAINS.put(prefix, installed);
            return installed;
        }
        var directory = privateDirectory("synaptik-iree-toolchain-");
        try {
            extract(prefix, metadata, directory, "compiler", "iree-compile", true);
            extract(prefix, metadata, directory, "linker", "iree-lld", true);
            extract(prefix, metadata, directory, "compiler.library", library, false);
            directory.toFile().deleteOnExit();
            directory.resolve("iree-compile").toFile().deleteOnExit();
            directory.resolve("iree-lld").toFile().deleteOnExit();
            directory.resolve(library).toFile().deleteOnExit();
            TOOLCHAINS.put(prefix, directory);
            return directory;
        } catch (IOException | RuntimeException | Error failure) {
            cleanup(directory, failure);
            throw failure;
        }
    }

    private static Path installedToolchain() throws IOException {
        var source = NativeResources.class.getProtectionDomain().getCodeSource();
        if (source == null || !"file".equals(source.getLocation().getProtocol())) return null;
        Path jar;
        try { jar = Path.of(source.getLocation().toURI()); }
        catch (URISyntaxException invalid) { throw new IOException("Invalid IREE JAR location", invalid); }
        if (!Files.isRegularFile(jar)) return null;
        var directory = jar.toRealPath().resolveSibling("iree-toolchain");
        if (Files.notExists(directory, LinkOption.NOFOLLOW_LINKS)) return null;
        if (!Files.isDirectory(directory, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Invalid installed IREE toolchain directory: " + directory);
        return directory;
    }

    private static void verifyInstalled(Path directory, Properties metadata, String key,
                                        String filename, boolean executable) throws IOException {
        require(metadata, key + ".file", filename);
        var file = directory.resolve(filename);
        if (!Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS) || (executable && !Files.isExecutable(file)))
            throw new IOException("Missing or unusable installed IREE file: " + file);
        var digest = sha256();
        try (var input = new java.security.DigestInputStream(Files.newInputStream(file, LinkOption.NOFOLLOW_LINKS), digest)) {
            input.transferTo(OutputStream.nullOutputStream());
        }
        verifyDigest(metadata, key, file.toString(), digest);
    }

    private static Path privateDirectory(String prefix) throws IOException {
        return Files.createTempDirectory(prefix, PosixFilePermissions.asFileAttribute(
                PosixFilePermissions.fromString("rwx------")));
    }

    private static String host() {
        String os = System.getProperty("os.name").toLowerCase(Locale.ROOT);
        String architecture = System.getProperty("os.arch").toLowerCase(Locale.ROOT);
        String platform = os.contains("mac") ? "macos" : os.contains("linux") ? "linux" : "unsupported";
        String arch = switch (architecture) {
            case "aarch64", "arm64" -> "arm64";
            case "amd64", "x86_64" -> "x86_64";
            default -> "unsupported";
        };
        String host = platform + "-" + arch;
        if (!Set.of("macos-arm64", "linux-arm64", "linux-x86_64").contains(host))
            throw new UnsupportedOperationException("No pinned IREE package for " + host);
        return host;
    }

    private static String wheelHash(String host) {
        return switch (host) {
            case "macos-arm64" -> "ffce8576f60bc9c02c25fd1a1f83ad445638fb38228dcd9ef8aabef2367d91a0";
            case "linux-arm64" -> "a9bfa552d9a7b3bf2a066f327a9b85f59ebcb7c8ec995fe4508958771bd4b4b1";
            case "linux-x86_64" -> "2993ccbb0e6c15578557745b55f60eb564055dcfd4280633d9378d780db18c7b";
            default -> throw new UnsupportedOperationException(host);
        };
    }

    private static void extract(String prefix, Properties metadata, Path directory, String key,
                                String filename, boolean executable) throws IOException {
        require(metadata, key + ".file", filename);
        Path target = directory.resolve(filename);
        MessageDigest digest = sha256();
        try (InputStream source = resource(prefix + filename);
             var input = new java.security.DigestInputStream(source, digest)) {
            Files.copy(input, target);
        }
        verifyDigest(metadata, key, filename, digest);
        Files.setPosixFilePermissions(target, PosixFilePermissions.fromString(executable ? "r-x------" : "r--------"));
    }

    private static void verifyDigest(Properties metadata, String key, String filename, MessageDigest digest) {
        if (!HexFormat.of().formatHex(digest.digest()).equals(required(metadata, key + ".sha256")))
            throw new IllegalStateException("SHA-256 mismatch for packaged IREE " + filename);
    }

    private static void verifyFingerprint(Properties metadata) {
        MessageDigest digest = sha256();
        for (String key : new TreeSet<>(metadata.stringPropertyNames())) {
            if (!key.equals("fingerprint.sha256"))
                digest.update((key + "=" + metadata.getProperty(key) + "\n").getBytes(StandardCharsets.UTF_8));
        }
        if (!HexFormat.of().formatHex(digest.digest()).equals(required(metadata, "fingerprint.sha256")))
            throw new IllegalStateException("Packaged IREE metadata fingerprint mismatch");
    }

    private static String required(Properties metadata, String key) {
        String value = metadata.getProperty(key);
        if (value == null || value.isBlank()) throw new IllegalStateException("Missing IREE metadata: " + key);
        return value;
    }

    private static void require(Properties metadata, String key, String expected) {
        if (!required(metadata, key).equals(expected))
            throw new IllegalStateException("Unexpected pinned IREE " + key + ": " + metadata.getProperty(key));
    }

    private static InputStream resource(String name) {
        InputStream stream = NativeResources.class.getResourceAsStream(name);
        if (stream == null) throw new IllegalStateException("Missing bundled IREE resource " + name
                + "; build :backends:iree:prepareIreeNative before packaging");
        return stream;
    }

    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    static void deleteTree(Path directory) throws IOException {
        if (directory == null) return;
        try (var paths = Files.walk(directory)) {
            for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) Files.delete(path);
        }
    }

    private static void cleanup(Path directory, Throwable failure) {
        try { deleteTree(directory); }
        catch (IOException cleanup) { failure.addSuppressed(cleanup); }
    }

    @Override public void close() {
        try { deleteTree(directory); }
        catch (IOException failure) { throw new UncheckedIOException("Cannot remove private IREE resources", failure); }
    }
}
