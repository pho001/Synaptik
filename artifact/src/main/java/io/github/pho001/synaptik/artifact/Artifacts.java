package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.artifact.internal.ProgramCodec;
import io.github.pho001.synaptik.artifact.internal.ProgramSections;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.FilterInputStream;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;

/**
 * Bounded, versioned logical SYNMODEL V24 artifacts. Program sections and selected phase origins
 * precede an optional opaque run section, one exact SYNSTATE V1 checkpoint and the outer SHA-256.
 * The model and all values are admitted without compiling or opening a native runtime. The checksums
 * detect corruption, not malicious replacement by a party able to recompute them.
 *
 * <p>All managed path writers coordinate a forced, atomic publication; no non-atomic fallback or
 * parent-directory power-loss durability is promised. For older models use {@link ArtifactMigration}.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
 */
public final class Artifacts {
    static final long MAGIC = 0x53594e4d4f44454cL;
    static final int HEADER_BYTES = Long.BYTES + Integer.BYTES;
    static final int DIGEST_BYTES = 32;
    static final int MIN_CHECKPOINT_BYTES = 16 + DIGEST_BYTES;
    private static final int CHUNK_BYTES = 64 * 1024;
    private static final HexFormat HEX = HexFormat.of();
    private static final String WRITE_LOCK = ".synaptik-model-write.lock";
    private static final Object[] WRITERS = new Object[32];

    static { Arrays.setAll(WRITERS, index -> new Object()); }

    private Artifacts() {}

    /**
     * Computes compiler-profile identity over graphs and their positional ABI, excluding the authored
     * source, public aliases, detached descriptions, inference input defaults and annotations.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @throws UncheckedIOException if program encoding exceeds the default policy
     */
    public static String programFingerprint(ModelProgram program) {
        Objects.requireNonNull(program, "program");
        var digest = sha256();
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            output.write("synmodel-profile/v2\0".getBytes(StandardCharsets.US_ASCII));
            ProgramCodec.writeFingerprint(output, program, ArtifactLimits.defaults());
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
        return HEX.formatHex(digest.digest());
    }

    /**
     * Streams the bounded, canonical model contribution to runner continuation identity without
     * writing the snapshot or detached presentation metadata. The stream remains caller-owned.
     * @param destination stream to receive the canonical identity input
     * @param program selected logical model and phases
     * @param limits aggregate file and metadata budgets
     * @param validation whether the evaluation phase participates in this continuation
     * @throws IOException if a selected phase origin disagrees or encoding fails
     */
    public static void writeContinuationFingerprint(OutputStream destination, ModelProgram program,
                                                    ArtifactLimits limits, boolean validation) throws IOException {
        ProgramCodec.writeContinuationFingerprint(new BoundedOutputStream(destination, limits.maxFileBytes()),
                program, limits, validation);
    }

    /** Probes magic only; {@link #load(Path)} is required to admit contents. */
    public static boolean hasHeader(Path path) throws IOException {
        try (var input = new DataInputStream(Files.newInputStream(path))) {
            try {
                return input.readLong() == MAGIC;
            } catch (EOFException truncated) {
                return false;
            }
        }
    }

    /** Atomically saves an artifact with default limits and returns the published document's token. */
    public static String save(Path path, ModelArtifact artifact) throws IOException {
        return save(path, artifact, ArtifactLimits.defaults());
    }

    /** Atomically saves a forced sibling temporary with explicit limits and returns its version token. */
    public static String save(Path path, ModelArtifact artifact, ArtifactLimits limits) throws IOException {
        return publish(path, artifact, limits, false, null);
    }

    /**
     * Atomically publishes only if the existing complete document matches the supplied token, or
     * only if the path does not exist when {@code expectedVersion} is null. Create-only publication
     * requires hard-link support. A conflict does not change the destination.
     * @param path destination whose parent already exists
     * @param expectedVersion token from {@link #open(Path)} or {@link #versionToken(Path)}, or null to create
     * @param artifact complete replacement document
     * @return token of the published document
     * @throws IOException if the destination changed or publishing fails
     */
    public static String replace(Path path, String expectedVersion, ModelArtifact artifact) throws IOException {
        return replace(path, expectedVersion, artifact, ArtifactLimits.defaults());
    }

    /** Conditionally publishes the complete document with explicit admission limits. */
    public static String replace(Path path, String expectedVersion, ModelArtifact artifact, ArtifactLimits limits) throws IOException {
        return publish(path, artifact, limits, true, expectedVersion);
    }

    /** Returns the SHA-256 token of the complete file bytes, without admitting it as an artifact. */
    public static String versionToken(Path path) throws IOException {
        var digest = sha256();
        try (var input = new DigestInputStream(Files.newInputStream(path), digest)) {
            input.transferTo(OutputStream.nullOutputStream());
        }
        return HEX.formatHex(digest.digest());
    }

    private static String publish(Path path, ModelArtifact artifact, ArtifactLimits limits,
                                  boolean conditional, String expectedVersion) throws IOException {
        Objects.requireNonNull(artifact, "artifact");
        Objects.requireNonNull(limits, "limits");
        var target = canonicalPath(path);
        var directory = target.getParent();
        // This stable lock is not part of any document. Never replace or delete it: a waiting
        // writer may already hold its inode. Use one directory lock also for case-insensitive aliases.
        if (target.getFileName().toString().equalsIgnoreCase(WRITE_LOCK))
            throw new IOException("Reserved artifact filename: " + WRITE_LOCK);
        var run = artifact.runSection().orElse(null);
        if (run != null) {
            if (run.needsDirectory()) throw new IOException("Associate a directory with the streamed run section before saving");
            if (run.directory().filter(base -> !base.equals(directory)).isPresent())
                throw new IOException("Rebase the run section before saving in another directory");
        }
        var temporary = Files.createTempFile(directory, ".synaptik-model-", ".tmp");
        try {
            var digest = sha256();
            try (var channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                 var output = new BufferedOutputStream(Channels.newOutputStream(channel), CHUNK_BYTES)) {
                writeTo(new DigestOutputStream(output, digest), artifact, limits);
                output.flush();
                channel.force(true);
            }
            var token = HEX.formatHex(digest.digest());
            synchronized (WRITERS[Math.floorMod(directory.hashCode(), WRITERS.length)]) {
                try (var lock = FileChannel.open(directory.resolve(WRITE_LOCK), StandardOpenOption.CREATE,
                        StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS); var ignored = lock.lock()) {
                    if (conditional && expectedVersion == null) {
                        // A rename can replace a file published by a writer that does not take this lock.
                        try {
                            Files.createLink(target, temporary);
                        } catch (FileAlreadyExistsException exists) {
                            throw changed(target);
                        } catch (UnsupportedOperationException unsupported) {
                            throw new IOException("Atomic create-only artifact publication requires hard-link support", unsupported);
                        }
                        Files.delete(temporary);
                    } else {
                        if (conditional) {
                            String actual;
                            try {
                                actual = versionToken(target);
                            } catch (NoSuchFileException missing) {
                                throw changed(target);
                            }
                            if (!expectedVersion.equals(actual)) throw changed(target);
                        }
                        Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
                    }
                }
            }
            return token;
        } catch (IOException | RuntimeException | Error failure) {
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException cleanup) {
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
    }

    private static IOException changed(Path target) {
        return new IOException("Artifact changed on disk; save as a different file: " + target);
    }

    /**
     * Fully admitted artifact and exact file token from the same open operation.
     * @param artifact admitted model, snapshot and optional run section
     * @param version token identifying the complete document bytes
     */
    public record Opened(ModelArtifact artifact, String version) {}

    /** Admits a current file and returns the exact token for that file handle. */
    public static Opened open(Path path) throws IOException {
        return open(path, ArtifactLimits.defaults());
    }

    /** Admits a current file with explicit limits and returns the exact token for that file handle. */
    public static Opened open(Path path, ArtifactLimits limits) throws IOException {
        var digest = sha256();
        var artifact = openFile(path, limits, digest);
        return new Opened(artifact, HEX.formatHex(digest.digest()));
    }

    /** Loads and validates a complete V24 file with default limits. */
    public static ModelArtifact load(Path path) throws IOException {
        return load(path, ArtifactLimits.defaults());
    }

    /** Loads and validates a complete V24 file with explicit file, metadata and state limits. */
    public static ModelArtifact load(Path path, ArtifactLimits limits) throws IOException {
        return openFile(path, limits, null);
    }

    private static ModelArtifact openFile(Path path, ArtifactLimits limits, MessageDigest digest) throws IOException {
        Path target = canonicalPath(path);
        try (var channel = FileChannel.open(target, StandardOpenOption.READ)) {
            var input = new BufferedInputStream(Channels.newInputStream(channel), CHUNK_BYTES);
            var artifact = readFrom(digest == null ? input : new DigestInputStream(input, digest),
                    channel.size(), limits, target.getParent());
            if (input.read() != -1) throw new IOException("Trailing artifact bytes");
            return artifact;
        }
    }

    static Path canonicalPath(Path path) throws IOException {
        Path absolute = path.toAbsolutePath();
        var parent = absolute.getParent();
        if (parent == null) throw new IOException("Artifact path must name a file: " + path);
        return parent.toRealPath().resolve(absolute.getFileName());
    }

    /**
     * Writes one V24 block, borrowing and flushing the destination. The caller owns framing and
     * any external publication, including choosing a compatible path base for an opaque run section.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     */
    public static void writeTo(OutputStream destination, ModelArtifact artifact, ArtifactLimits limits) throws IOException {
        Objects.requireNonNull(destination, "destination");
        Objects.requireNonNull(artifact, "artifact");
        Objects.requireNonNull(limits, "limits");
        var digest = sha256();
        var bounded = new BoundedOutputStream(destination, limits.maxFileBytes());
        var digested = new DigestOutputStream(bounded, digest);
        var output = new DataOutputStream(digested);
        output.writeLong(MAGIC);
        output.writeInt(ProgramCodec.DOCUMENT_VERSION);
        ProgramSections.write(output, artifact.program(), artifact.storedValues(), limits);
        var run = artifact.runSection().orElse(null);
        output.writeLong(run == null ? -1 : run.size());
        if (run != null) run.writeTo(output);
        Checkpoint.writeTo(output, artifact.state(), limits.stateLimits());
        digested.on(false);
        output.write(digest.digest());
        output.flush();
    }

    /**
     * Reads exactly one current block, without closing or reading past {@code encodedBytes}. The
     * caller owns framing and any enclosing EOF check. A stream does not declare a run directory;
     * associate a base with its run section before publishing it through a path.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     */
    public static ModelArtifact readFrom(InputStream source, long encodedBytes, ArtifactLimits limits) throws IOException {
        return readFrom(source, encodedBytes, limits, null);
    }

    private static ModelArtifact readFrom(InputStream source, long encodedBytes, ArtifactLimits limits,
                                          Path directory) throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(limits, "limits");
        if (encodedBytes > limits.maxFileBytes()) throw new IOException("Artifact exceeds file byte limit");
        if (encodedBytes < HEADER_BYTES) throw new IOException("Truncated artifact");
        var digest = sha256();
        var counted = new BoundedInputStream(source, encodedBytes);
        var digested = new DigestInputStream(counted, digest);
        var input = new DataInputStream(digested);
        if (input.readLong() != MAGIC) throw new IOException("Unknown artifact magic");
        int version = input.readInt();
        if (version != ProgramCodec.DOCUMENT_VERSION) {
            if (version >= 1 && version <= ProgramCodec.SECTIONED_VERSION)
                throw new IOException("Model format V" + version + " requires ArtifactMigration before opening as V24"
                        + " (use RunMigration for an attached continuation)");
            throw new IOException("Unsupported artifact version " + version + " (expected V24)");
        }
        return readSectioned(input, counted, digested, limits, directory, version, (artifact, hierarchy) -> artifact);
    }

    /** Reads the sectioned body after the caller has admitted its version and digested the header. */
    static <T> T readSectioned(DataInputStream input, BoundedInputStream counted, DigestInputStream digested,
                               ArtifactLimits limits, Path directory, int version,
                               BiFunction<ModelArtifact, Optional<ModelStructure>, T> resultFactory) throws IOException {
        if (counted.remaining() < Long.BYTES + MIN_CHECKPOINT_BYTES + DIGEST_BYTES)
            throw new IOException("Truncated artifact");
        var decoded = ProgramSections.read(input,
                () -> counted.remaining() - Long.BYTES - MIN_CHECKPOINT_BYTES - DIGEST_BYTES, limits, version);
        long runLength = input.readLong();
        long available = counted.remaining() - MIN_CHECKPOINT_BYTES - DIGEST_BYTES;
        if (runLength < -1 || runLength > available || runLength > Integer.MAX_VALUE - 8)
            throw new IOException("Invalid run section extent");
        var run = runLength == -1 ? null : RunSection.readFrom(input, (int) runLength);
        var state = Checkpoint.readFrom(input, counted.remaining() - DIGEST_BYTES,
                decoded.program().schema(), limits.stateLimits());
        digested.on(false);
        byte[] expected = new byte[DIGEST_BYTES];
        input.readFully(expected);
        if (!MessageDigest.isEqual(expected, digested.getMessageDigest().digest()))
            throw new IOException("Artifact checksum mismatch");
        if (counted.remaining() != 0) throw new IOException("Artifact length mismatch");
        try {
            if (run != null && directory != null) run = run.atDirectory(directory);
            var artifact = new ModelArtifact(decoded.program(), state, decoded.values(), Optional.ofNullable(run));
            var result = resultFactory.apply(artifact, decoded.hierarchy());
            decoded.retainAdmittedDetails();
            return result;
        } catch (IllegalArgumentException | NullPointerException failure) {
            throw new IOException("Invalid artifact program or state", failure);
        }
    }

    static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    private static final class BoundedOutputStream extends FilterOutputStream {
        private long remaining;

        BoundedOutputStream(OutputStream output, long maximum) {
            super(output);
            remaining = maximum;
        }

        @Override public void write(int value) throws IOException {
            reserve(1);
            out.write(value);
        }

        @Override public void write(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            reserve(length);
            out.write(bytes, offset, length);
        }

        private void reserve(int length) throws IOException {
            if (length > remaining) throw new IOException("Artifact exceeds file byte limit");
            remaining -= length;
        }
    }

    static final class BoundedInputStream extends FilterInputStream {
        private long remaining;

        BoundedInputStream(InputStream input, long maximum) {
            super(input);
            remaining = maximum;
        }

        long remaining() { return remaining; }

        @Override public int read() throws IOException {
            if (remaining == 0) return -1;
            int value = in.read();
            if (value >= 0) remaining--;
            return value;
        }

        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            if (length == 0) return 0;
            if (remaining == 0) return -1;
            int actual = in.read(bytes, offset, (int) Math.min(length, remaining));
            if (actual > 0) remaining -= actual;
            return actual;
        }
    }
}
