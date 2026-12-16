package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.ProgramCodec;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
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
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Objects;

/**
 * Bounded, versioned logical model artifacts. The wire layout uses eight ASCII bytes {@code SYNMODEL},
 * a big-endian int32 version, one self-delimiting allowlisted program, a current-value table
 * (V13 and later), one complete raw {@code SYNSTATE} V1 checkpoint, and exactly 32 SHA-256 bytes over
 * all preceding bytes, then EOF.
 * Both the nested checkpoint checksum and the whole-artifact checksum are verified. Logical IR
 * type/schema compatibility is checked; no persisted executable or class-name-directed loading is
 * used. SHA-256 detects corruption, not malicious replacement with a recomputed digest.
 * Version 1 imports its frozen record layouts with empty metrics and no evaluation graph.
 * Version 2 imports its frozen training layout with metrics but without learning-rate metadata.
 * Version 3 imports scheduled training without parameter groups/accumulation; V1–V3 SGD uses
 * its explicit historical three-field layout with zero dampening and no Nesterov.
 * Version 4 imports its frozen model layout without frontend structure metadata, as do V1–V3.
 * Version 6 adds explicitly named public inference ports. Version 7 adds a detached model
 * description. Version 8 adds defaulted public inference inputs backed by read-only state.
 * Version 9 adds graph annotations, and V10 adds structured inference with composite values.
 * Version 11 adds graph-defined interchange training and immutable reset-source links.
 * V12 adds structured training and shared structured state links. V13 adds detached text and
 * sparse state and private structured RNG writes. V14 adds independent tensor-phase shape
 * bindings and structured image decoding. V15 adds tensor quantization annotations in lexical regions.
 * V16 adds packed runtime-loop tapes with per-iteration tensor shapes.
 * Programs not using newer features keep previous layouts.
 *
 * <p>Save streams to one sibling temporary file, forces it and requires atomic replacement without
 * a non-atomic fallback. Any failure cleans up the temporary file and leaves the old target intact.
 * Parent-directory power-loss durability is not claimed. Load publishes only after full metadata,
 * state schema, checksums and EOF validation. No native runtime is needed for either operation.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
 */
public final class Artifacts {
    private static final long MAGIC = 0x53594e4d4f44454cL;
    private static final int HEADER_BYTES = Long.BYTES + Integer.BYTES;
    private static final int DIGEST_BYTES = 32;
    private static final int MIN_CHECKPOINT_BYTES = 16 + DIGEST_BYTES;
    private static final int CHUNK_BYTES = 64 * 1024;

    private Artifacts() {}

    /**
     * Computes compiler-profile identity over the frozen graph and positional ABI, excluding
     * public port aliases, the detached source description, inference input defaults and annotations.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param program logical program encoded for profiling with default artifact budgets
     * @return lowercase SHA-256 hexadecimal identity; not an authentication signature
     * @throws java.io.UncheckedIOException if program encoding exceeds the default policy
     */
    public static String programFingerprint(ModelProgram program) {
        return fingerprint(program, false);
    }

    /**
     * Computes the pre-canonical identity for checking a saved version-1 optimization profile.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param program frozen logical program
     * @return legacy encoding identity, which can depend on map iteration order
     */
    public static String legacyProgramFingerprint(ModelProgram program) {
        return fingerprint(program, true);
    }

    private static String fingerprint(ModelProgram program, boolean legacy) {
        Objects.requireNonNull(program, "program");
        var digest = sha256();
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            output.writeInt(ProgramCodec.fingerprintVersion(program));
            ProgramCodec.writeFingerprint(output, program, ArtifactLimits.defaults(), !legacy);
        } catch (IOException failure) { throw new java.io.UncheckedIOException(failure); }
        return java.util.HexFormat.of().formatHex(digest.digest());
    }

    /**
     * Probes only magic; {@link #load(Path)} is required for actual format/integrity admission.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param path file opened and closed by this call
     * @return true for matching magic, false for different or truncated magic
     * @throws IOException if the file cannot be read
     */
    public static boolean hasHeader(Path path) throws IOException {
        try (var input = new DataInputStream(Files.newInputStream(path))) {
            try {
                return input.readLong() == MAGIC;
            } catch (EOFException truncated) {
                return false;
            }
        }
    }

    /**
     * Atomically saves a logical artifact using default limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param path destination with an existing writable parent
     * @param artifact detached admitted program and exact state
     * @throws IOException if limits, encoding, force or required atomic replacement fail
     */
    public static void save(Path path, ModelArtifact artifact) throws IOException {
        save(path, artifact, ArtifactLimits.defaults());
    }

    /**
     * Streams to a forced sibling temporary and atomically replaces the target without fallback.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param path destination; parent directories are not created
     * @param artifact detached immutable program/current values
     * @param limits aggregate program/file and nested checkpoint admission budgets
     * @throws IOException if encoding, budgets, storage or atomic replacement fail
     */
    public static void save(Path path, ModelArtifact artifact, ArtifactLimits limits) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(artifact, "artifact");
        Objects.requireNonNull(limits, "limits");
        Path target = path.toAbsolutePath();
        Path temporary = Files.createTempFile(target.getParent(), ".synaptik-model-", ".tmp");
        try {
            try (FileChannel channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                 var output = new BufferedOutputStream(Channels.newOutputStream(channel), CHUNK_BYTES)) {
                writeTo(output, artifact, limits);
                output.flush();
                channel.force(true);
            }
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException | Error failure) {
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException cleanup) {
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
    }

    /**
     * Loads and validates one complete supported artifact file with default limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param path source opened and closed by this call
     * @return detached admitted logical program and exact current state
     * @throws IOException if format, semantics, integrity, EOF or source I/O validation fails
     */
    public static ModelArtifact load(Path path) throws IOException {
        return load(path, ArtifactLimits.defaults());
    }

    /**
     * Admits a complete file after bounded metadata, exact state, both checksums and EOF checks.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param path artifact source opened and closed by this operation
     * @param limits explicit file, aggregate metadata and nested state ceilings
     * @return detached model artifact without compiling a native executable
     * @throws IOException if file is unsupported, incompatible, oversized, corrupt or unreadable
     */
    public static ModelArtifact load(Path path, ArtifactLimits limits) throws IOException {
        return load(path, limits, false);
    }

    /**
     * Loads a complete artifact using a current wire version (V5–V21) and default limits.
     * @param path source opened and closed by this call
     * @return detached logical program and exact current state
     * @throws IOException if the version, format, or contents cannot be admitted
     */
    public static ModelArtifact loadCurrent(Path path) throws IOException {
        return load(path, ArtifactLimits.defaults(), true);
    }

    private static ModelArtifact load(Path path, ArtifactLimits limits, boolean current) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(limits, "limits");
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            var input = new BufferedInputStream(Channels.newInputStream(channel), CHUNK_BYTES);
            ModelArtifact artifact = readFrom(input, channel.size(), limits, current);
            if (input.read() != -1) throw invalid("Trailing artifact bytes");
            return artifact;
        }
    }

    /**
     * Writes one V5–V21 block, borrowing and flushing the destination.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param destination caller-owned output; partial bytes may remain if writing fails
     * @param artifact admitted immutable logical program and exact state
     * @param limits complete-file, aggregate-program and nested-checkpoint budgets
     * @throws IOException if limits or encoding/output operations fail; caller owns atomic publication
     */
    public static void writeTo(OutputStream destination, ModelArtifact artifact,
                               ArtifactLimits limits) throws IOException {
        Objects.requireNonNull(destination, "destination");
        Objects.requireNonNull(artifact, "artifact");
        Objects.requireNonNull(limits, "limits");
        MessageDigest digest = sha256();
        var bounded = new BoundedOutputStream(destination, limits.maxFileBytes());
        var digested = new DigestOutputStream(bounded, digest);
        var output = new DataOutputStream(digested);
        output.writeLong(MAGIC);
        int version = ProgramCodec.version(artifact.program());
        output.writeInt(version);
        ProgramCodec.writeWithValues(output, artifact.program(), artifact.storedValues(), limits, version);
        Checkpoint.writeTo(output, artifact.state(), limits.stateLimits());
        output.flush();
        digested.on(false);
        output.write(digest.digest());
        output.flush();
    }

    /**
     * Reads exactly one V1–V21 block without closing, buffering or probing past {@code encodedBytes}.
     * The caller owns framing and any enclosing EOF check.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
     * @param source caller-owned encoded source, never closed
     * @param encodedBytes exact complete artifact block length including nested/outer checksums
     * @param limits file, aggregate-program and nested-state admission budgets
     * @return detached semantically admitted logical program and values, without native compilation
     * @throws IOException if framing, version, semantics, schema, checksum, limits or I/O fail
     */
    public static ModelArtifact readFrom(InputStream source, long encodedBytes,
                                         ArtifactLimits limits) throws IOException {
        return readFrom(source, encodedBytes, limits, false);
    }

    /**
     * Reads exactly one V5–V21 artifact block, leaving the stream open for the caller.
     * @param source caller-owned encoded source
     * @param encodedBytes complete artifact block length
     * @param limits file, metadata and state admission budgets
     * @return detached validated artifact
     * @throws IOException if the version, framing, or contents cannot be admitted
     */
    public static ModelArtifact readCurrentFrom(InputStream source, long encodedBytes,
                                                ArtifactLimits limits) throws IOException {
        return readFrom(source, encodedBytes, limits, true);
    }

    private static ModelArtifact readFrom(InputStream source, long encodedBytes,
                                          ArtifactLimits limits, boolean current) throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(limits, "limits");
        if (encodedBytes > limits.maxFileBytes()) throw invalid("Artifact exceeds file byte limit");
        if (encodedBytes < HEADER_BYTES + MIN_CHECKPOINT_BYTES + DIGEST_BYTES) {
            throw invalid("Truncated artifact");
        }
        MessageDigest digest = sha256();
        var counted = new BoundedInputStream(source, encodedBytes);
        var digested = new DigestInputStream(counted, digest);
        var input = new DataInputStream(digested);
        if (input.readLong() != MAGIC) throw invalid("Unknown artifact magic");
        int version = input.readInt();
        if (version < 1 || version > ProgramCodec.ALIASED_PUBLICATIONS_VERSION) throw invalid("Unsupported artifact version");
        if (current && version < ProgramCodec.UNNAMED_VERSION)
            throw invalid("Model file uses format version " + version + ". Convert it to version "
                    + ProgramCodec.UNNAMED_VERSION + " or " + ProgramCodec.NAMED_VERSION + " before opening it.");
        var decoded = ProgramCodec.readWithValues(input, limits,
                encodedBytes - HEADER_BYTES - MIN_CHECKPOINT_BYTES - DIGEST_BYTES, version);
        long stateBytes = encodedBytes - counted.count - DIGEST_BYTES;
        if (stateBytes < MIN_CHECKPOINT_BYTES) throw invalid("Truncated artifact state");
        var state = Checkpoint.readFrom(input, stateBytes, decoded.program().schema(), limits.stateLimits());
        digested.on(false);
        byte[] expected = new byte[DIGEST_BYTES];
        input.readFully(expected);
        if (!MessageDigest.isEqual(expected, digest.digest())) throw invalid("Artifact checksum mismatch");
        if (counted.count != encodedBytes) throw invalid("Artifact length mismatch");
        try {
            return new ModelArtifact(decoded.program(), state, decoded.storedValues());
        } catch (IllegalArgumentException | NullPointerException failure) {
            throw new IOException("Invalid artifact program or state", failure);
        }
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    private static IOException invalid(String message) {
        return new IOException(message);
    }

    private static final class BoundedOutputStream extends FilterOutputStream {
        private final long maximum;
        private long count;

        private BoundedOutputStream(OutputStream output, long maximum) {
            super(output);
            this.maximum = maximum;
        }

        @Override public void write(int value) throws IOException {
            reserve(1);
            out.write(value);
            count++;
        }

        @Override public void write(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            reserve(length);
            out.write(bytes, offset, length);
            count += length;
        }

        private void reserve(int length) throws IOException {
            if (length > maximum - count) throw invalid("Artifact exceeds file byte limit");
        }
    }

    private static final class BoundedInputStream extends FilterInputStream {
        private final long maximum;
        private long count;

        private BoundedInputStream(InputStream input, long maximum) {
            super(input);
            this.maximum = maximum;
        }

        @Override public int read() throws IOException {
            if (count == maximum) return -1;
            int value = in.read();
            if (value >= 0) count++;
            return value;
        }

        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            if (length == 0) return 0;
            if (count == maximum) return -1;
            int actual = in.read(bytes, offset, (int) Math.min(length, maximum - count));
            if (actual > 0) count += actual;
            return actual;
        }
    }
}
