package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.Artifacts;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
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
 * SYNAPRUN V7: V5 source/progress/metric/monitor/LR/plateau/accumulation prefix, V6 configuration map,
 * bounded epoch loss history and
 * optional exact accumulation progress, one complete SYNMODEL artifact, then SHA-256.
 * V1–V5 imports have no launch configuration. V1–V4 default to one microbatch and no accumulation progress.
 * V1–V3 have no LR/plateau metadata; V1 has empty metrics and V1/V2 no monitor history.
 * Integers are big-endian and optional tags canonical.
 * No artifact staging/copy or sidecar is used. Saves require atomic replacement; checksums detect
 * corruption, not malicious replacement. Parent-directory power-loss durability is not claimed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class RunCheckpoints {
    private static final long MAGIC = 0x53594e415052554eL;
    private static final int VERSION = 7;
    private static final int DIGEST_BYTES = 32;
    private RunCheckpoints() {}

    /**
     * Probes only the magic header; {@link #load(Path)} performs full format validation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return true only when the complete recognized magic prefix is present
     * @throws java.io.IOException if the input cannot be opened or its header read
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
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, RunCheckpoint checkpoint) throws IOException {
        save(path, checkpoint, RunCheckpointLimits.defaults());
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, RunCheckpoint checkpoint, RunCheckpointLimits limits) throws IOException {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(limits, "limits");
        Path target = path.toAbsolutePath();
        Path temporary = Files.createTempFile(target.getParent(), ".synaptik-run-", ".tmp");
        try {
            MessageDigest digest = sha256();
            try (FileChannel channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                 var bounded = new RunSectionCodec.LimitedOutput(new BufferedOutputStream(Channels.newOutputStream(channel)),
                         limits.maxFileBytes());
                 var digested = new DigestOutputStream(bounded, digest);
                 var output = new DataOutputStream(digested)) {
                output.writeLong(MAGIC);
                output.writeInt(VERSION);
                RunSectionCodec.writeMetadata(output, checkpoint, limits);
                Artifacts.writeTo(output, checkpoint.model(), limits.artifactLimits());
                output.flush();
                digested.on(false);
                output.write(digest.digest());
                output.flush();
                channel.force(true);
            }
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException | Error failure) {
            try { Files.deleteIfExists(temporary); }
            catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    /**
     * Loads the declared bounded artifact, properties, or aligned embedding table; it does not infer a new symbolic model recipe.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a validated complete detached run continuation document
     * @throws java.io.IOException if bounded checkpoint parsing, integrity checks or embedded artifact loading fails
     */
    public static RunCheckpoint load(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults());
    }

    /**
     * Loads the declared bounded artifact, properties, or aligned embedding table; it does not infer a new symbolic model recipe.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @return a validated complete detached run continuation document
     * @throws java.io.IOException if bounded checkpoint parsing, integrity checks or embedded artifact loading fails
     */
    public static RunCheckpoint load(Path path, RunCheckpointLimits limits) throws IOException {
        return load(path, limits, false);
    }

    /**
     * Loads a complete training snapshot and embedded model using the current wire versions.
     * @param path source opened and closed by this call
     * @return validated detached training state
     * @throws IOException if the version, format, or contents cannot be admitted
     */
    public static RunCheckpoint loadCurrent(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults(), true);
    }

    private static RunCheckpoint load(Path path, RunCheckpointLimits limits, boolean current) throws IOException {
        Objects.requireNonNull(limits, "limits");
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size > limits.maxFileBytes()) throw new IOException("Run checkpoint exceeds file limit");
            if (size < 12 + DIGEST_BYTES) throw new IOException("Truncated run checkpoint");
            var digest = sha256();
            try (var file = new BufferedInputStream(Channels.newInputStream(channel))) {
                var bounded = new RunSectionCodec.BoundedInput(file, size);
                var digested = new DigestInputStream(bounded, digest);
                var input = new DataInputStream(digested);
                if (input.readLong() != MAGIC) throw new IOException("Unknown run checkpoint magic");
                int version = input.readInt();
                if (version != 1 && version != 2 && version != 3 && version != 4 && version != 5 && version != 6 && version != VERSION) {
                    throw new IOException("Unsupported run checkpoint version");
                }
                if (current && version != VERSION)
                    throw new IOException("Training snapshot uses format version " + version + ". Convert it to version " + VERSION + " before opening it.");
                var metadata = RunSectionCodec.readMetadata(input, () -> bounded.remaining() - DIGEST_BYTES, limits, version);
                long modelBytes = bounded.remaining() - DIGEST_BYTES;
                if (modelBytes <= 0) throw new IOException("Truncated embedded model");
                var model = current ? Artifacts.readCurrentFrom(input, modelBytes, limits.artifactLimits())
                        : Artifacts.readFrom(input, modelBytes, limits.artifactLimits());
                digested.on(false);
                byte[] expected = new byte[DIGEST_BYTES];
                input.readFully(expected);
                if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Run checkpoint checksum mismatch");
                if (bounded.remaining() != 0 || file.read() != -1 || channel.size() != size) {
                    throw new IOException("Trailing run checkpoint bytes");
                }
                return metadata.attach(model);
            } catch (IllegalArgumentException | ArithmeticException failure) {
                throw new IOException("Invalid run checkpoint metadata", failure);
            }
        }
    }

    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
}
