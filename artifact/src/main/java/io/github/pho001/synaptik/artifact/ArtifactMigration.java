package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.artifact.internal.LegacySourcePromotion;
import io.github.pho001.synaptik.artifact.internal.ProgramCodec;
import io.github.pho001.synaptik.artifact.internal.ProgramValidation;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Objects;
import java.util.Optional;

/** Explicit offline reader for SYNMODEL versions 1 through 22 and conversion path to the current format. */
public final class ArtifactMigration {
    private ArtifactMigration() {}

    /**
     * Frozen historical payload and its separately admitted inspection hierarchy, if any.
     * {@code model} alone contains only the executable payload; pass the archive to
     * {@link #promoteDefinition} to verify a hierarchy before it becomes editable.
     * @param model admitted frozen program, exact values and any attached continuation
     * @param hierarchy optional standalone historical description, without authored graph identities
     */
    public record Archive(ModelArtifact model, Optional<ModelStructure> hierarchy) {
        /** Checks the archived hierarchy against the frozen public descriptors and state schema. */
        public Archive {
            Objects.requireNonNull(model, "model");
            Objects.requireNonNull(hierarchy, "hierarchy")
                    .ifPresent(description -> ProgramValidation.validateLegacyHierarchy(model.program(), description));
        }
    }

    /**
     * Archive plus the version token computed from the same open file.
     * @param archive admitted historical payload
     * @param versionToken lowercase SHA-256 token for the exact document bytes
     */
    public record Opened(Archive archive, String versionToken) {}

    /** Reads one supported file with default limits, leaving the source unchanged. */
    public static Archive load(Path path) throws IOException {
        return loadFile(Artifacts.canonicalPath(path), ArtifactLimits.defaults(), null);
    }

    /**
     * Admits a historical document with explicit resource limits and a token for the exact bytes
     * used for admission. The token can be used to protect a subsequent conditional publication.
     * @param path historical model or model with an attached continuation
     * @param limits resource limits for decoding the document
     * @return the admitted model and the complete source document's token from the same file handle
     * @throws IOException if the file cannot be admitted
     */
    public static Opened open(Path path, ArtifactLimits limits) throws IOException {
        var digest = Artifacts.sha256();
        var archive = loadFile(Artifacts.canonicalPath(path), limits, digest);
        return new Opened(archive, HexFormat.of().formatHex(digest.digest()));
    }

    private static Archive loadFile(Path target, ArtifactLimits limits, MessageDigest digest) throws IOException {
        try (FileChannel channel = FileChannel.open(target, StandardOpenOption.READ)) {
            var input = new BufferedInputStream(Channels.newInputStream(channel));
            var archive = readFrom(digest == null ? input : new DigestInputStream(input, digest),
                    channel.size(), limits, target.getParent());
            if (input.read() != -1) throw new IOException("Trailing artifact bytes");
            return archive;
        }
    }

    /**
     * Converts a V1–V22 model to a new file without replacing the input or another document.
     * Inspection-only NN definitions are promoted only if they reproduce the saved inference;
     * the default placeholder for raw Java has no NN declaration and is saved as a captured computation.
     * Use the runner's migration for a V22 model with an attached continuation.
     * @param source historical model file
     * @param destination new output path
     * @throws IOException if the model cannot be admitted, promoted, or published at the destination
     */
    public static void migrate(Path source, Path destination) throws IOException {
        var opened = Artifacts.canonicalPath(source);
        var archive = loadFile(opened, ArtifactLimits.defaults(), null);
        if (archive.model().runSection().isPresent())
            throw new IOException("Historical model has a run continuation; use RunMigration.migrateModel");
        try {
            if (Files.isSameFile(opened, destination)) {
                throw new IOException("Cannot migrate artifact: conversion destination (" + destination
                        + ") aliases legacy artifact input (" + source + ")");
            }
        } catch (NoSuchFileException missing) {
            // A destination that does not exist cannot alias the historical file.
        }
        Artifacts.replace(destination, null, promoteDefinition(archive));
    }

    /**
     * Replaces a legacy inspection hierarchy with an authored definition only if its reconstructed
     * computation reproduces the saved inference. Frozen phases, public ports and snapshot bytes
     * are retained. A continuation must be handled separately by the runner before rebinding it
     * to the new model identity. The default raw Java placeholder is removed without adding
     * an authored definition. An archive without a legacy hierarchy yields its original frozen payload.
     * @param archive admitted model and historical description, for example from {@link #load(Path)}
     * @return the model with a verified authored definition, or the frozen captured computation without its placeholder
     * @throws IOException if the hierarchy cannot be promoted or a run is attached to it
     */
    public static ModelArtifact promoteDefinition(Archive archive) throws IOException {
        return LegacySourcePromotion.promote(Objects.requireNonNull(archive, "archive"));
    }

    /**
     * Computes the canonical program identity used by pre-V22 version-2 runtime profiles.
     * Use the archive admitted from the historical file, before converting it: the old
     * encoding can depend on object sharing across phases. This value alone does not establish
     * profile compatibility; the runtime must still verify the complete workload fingerprint.
     * @param archive historical document with a source-free program
     * @return lowercase SHA-256 identity under the historical canonical encoding
     * @throws IllegalArgumentException if the program has an authored source
     * @throws UncheckedIOException if the program cannot be encoded within the default budget
     */
    public static String profileProgramFingerprint(Archive archive) {
        var program = Objects.requireNonNull(archive, "archive").model().program();
        if (program.source().isPresent()) throw new IllegalArgumentException("A legacy profile has no authored source");
        var digest = Artifacts.sha256();
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            ProgramCodec.writeHistoricalProfile(output, program, archive.hierarchy(), ArtifactLimits.defaults());
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    /**
     * Reads exactly one supported block from a borrowed stream, without consuming a sibling block.
     * As with {@link Artifacts#readFrom}, no directory is associated with a streamed run section.
     */
    public static Archive readFrom(InputStream source, long encodedBytes, ArtifactLimits limits) throws IOException {
        return readFrom(source, encodedBytes, limits, null);
    }

    private static Archive readFrom(InputStream source, long encodedBytes, ArtifactLimits limits,
                                    Path directory) throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(limits, "limits");
        if (encodedBytes > limits.maxFileBytes()) throw new IOException("Artifact exceeds file byte limit");
        if (encodedBytes < Artifacts.HEADER_BYTES + Artifacts.MIN_CHECKPOINT_BYTES + Artifacts.DIGEST_BYTES)
            throw new IOException("Truncated artifact");
        var digest = Artifacts.sha256();
        var counted = new Artifacts.BoundedInputStream(source, encodedBytes);
        var digested = new DigestInputStream(counted, digest);
        var input = new DataInputStream(digested);
        if (input.readLong() != Artifacts.MAGIC) throw new IOException("Unknown artifact magic");
        int version = input.readInt();
        if (version == ProgramCodec.SECTIONED_VERSION)
            return Artifacts.readSectioned(input, counted, digested, limits, directory, version, Archive::new);
        if (version < 1 || version > ProgramCodec.ALIASED_PUBLICATIONS_VERSION)
            throw new IOException("Unsupported historical artifact version " + version + " (expected V1–V22)");
        var decoded = ProgramCodec.readWithValues(input, limits,
                encodedBytes - Artifacts.HEADER_BYTES - Artifacts.MIN_CHECKPOINT_BYTES - Artifacts.DIGEST_BYTES, version);
        long stateBytes = counted.remaining() - Artifacts.DIGEST_BYTES;
        if (stateBytes < Artifacts.MIN_CHECKPOINT_BYTES) throw new IOException("Truncated artifact state");
        var state = Checkpoint.readFrom(input, stateBytes, decoded.program().schema(), limits.stateLimits());
        digested.on(false);
        byte[] expected = new byte[Artifacts.DIGEST_BYTES];
        input.readFully(expected);
        if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Artifact checksum mismatch");
        if (counted.remaining() != 0) throw new IOException("Artifact length mismatch");
        try {
            return new Archive(new ModelArtifact(decoded.program(), state, decoded.storedValues()), decoded.hierarchy());
        } catch (IllegalArgumentException | NullPointerException failure) {
            throw new IOException("Invalid artifact program or state", failure);
        }
    }
}
