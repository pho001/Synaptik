package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.RunSection;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Map;
import java.util.Optional;

/** Publishes and admits exact training continuation in the ordinary model document. */
public final class RunFiles {
    private static final int BINDING_VERSION = 1;
    // The complete document's own token guards best, even after copying or splitting a hard link.
    private static final int SELF_GUARDED_BEST = 2;
    private static final int DIGEST_BYTES = 32;
    private static final int MAX_ARRAY_BYTES = Integer.MAX_VALUE - 8;
    private static final String EXPERIMENT_ROOT = "studio.experiment.root";
    private static final String RELATIVE = "@/";
    static final String BEST_DESTINATION = "policy.best-checkpoint";

    private RunFiles() {}

    /** Publishes the complete run. Retain the returned checkpoint for subsequent saves to the opened document. */
    public static RunCheckpoint save(Path path, RunCheckpoint checkpoint) throws IOException {
        return save(path, checkpoint, RunCheckpointLimits.defaults());
    }

    /** Returns the updated opening version after an in-place save. Saving a copy leaves the opening unchanged. */
    public static RunCheckpoint save(Path path, RunCheckpoint checkpoint, RunCheckpointLimits limits) throws IOException {
        var opened = checkpoint.opening().orElse(null);
        boolean replace = isOpenedTarget(path, opened);
        boolean inPlace = replace && ArtifactPaths.followsPublication(opened.path(), path);
        var best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint);
        boolean writesBest = best.isPresent() && ArtifactPaths.followsPublication(best.get(), path);
        var prepared = atDestination(checkpoint, path);
        String expected = replace ? opened.version() : null;
        if (writesBest) {
            var guard = checkpoint.bestDestinationVersion()
                    .or(() -> checkpoint.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion));
            if (guard.isEmpty() && opened != null && (checkpoint.publishedBest() || opened.bestAlias().equals(best)))
                guard = Optional.of(opened.version());
            if (guard.isPresent()) {
                if (expected != null && !expected.equals(guard.get()))
                    throw new IOException("Artifact changed on disk; save as a different file: " + path);
                expected = guard.get();
                // The new document's own version becomes the guard when it is opened.
                prepared = prepared.withBestPublicationVersion(Optional.empty());
            }
        }
        var artifact = encode(prepared, limits,
                writesBest && !prepared.publishedBest() ? SELF_GUARDED_BEST : BINDING_VERSION);
        var policy = artifactLimits(limits);
        var version = expected == null ? Artifacts.save(path, artifact, policy) : Artifacts.replace(path, expected, artifact, policy);
        if (!inPlace) return writesBest ? checkpoint.withBestPublicationVersion(Optional.of(version)) : checkpoint;
        var alias = writesBest && !prepared.publishedBest() ? best : Optional.<Path>empty();
        return prepared.atOrigin(prepared.directory(), Optional.of(new RunCheckpoint.OpenedDocument(opened.path(), version, alias)));
    }

    static void create(Path path, RunCheckpoint checkpoint) throws IOException {
        var limits = RunCheckpointLimits.defaults();
        Artifacts.replace(path, null, encode(atDestination(checkpoint, path), limits, BINDING_VERSION), artifactLimits(limits));
    }

    static String publishArtifact(Path path, ModelArtifact artifact, RunCheckpoint.OpenedDocument opened) throws IOException {
        return isOpenedTarget(path, opened) ? Artifacts.replace(path, opened.version(), artifact) : Artifacts.save(path, artifact);
    }

    static boolean isOpenedTarget(Path path, RunCheckpoint.OpenedDocument opened) throws IOException {
        return opened != null && ArtifactPaths.sameTarget(opened.path(), path);
    }

    static String publishBest(Path path, String expectedVersion, RunCheckpoint checkpoint) throws IOException {
        var artifact = encode(atDestination(checkpoint, path).asPublishedBest());
        return expectedVersion == null ? Artifacts.save(path, artifact) : Artifacts.replace(path, expectedVersion, artifact);
    }

    private static RunCheckpoint atDestination(RunCheckpoint checkpoint, Path path) throws IOException {
        if (checkpoint.directory().isEmpty()) return checkpoint;
        Path destination = documentDirectory(path);
        Path origin = checkpoint.directory().orElseThrow();
        return rebaseDirectories(protectBestCopy(checkpoint, path), origin, destination);
    }

    /**
     * Loads a detached continuation from a current model document and retains its exact version
     * for automatic best checkpoints that replace that input.
     */
    public static RunCheckpoint load(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults());
    }

    /** Loads a current model document with explicit admission limits. */
    public static RunCheckpoint load(Path path, RunCheckpointLimits limits) throws IOException {
        Path input = path.toAbsolutePath();
        var opened = Artifacts.open(input, artifactLimits(limits));
        return decode(opened.artifact(), limits, input, opened.version())
                .orElseThrow(() -> new IOException("Model document has no run continuation; start a new run explicitly"));
    }

    /** Encodes a detached continuation with its existing best guard. Use {@link #save} for in-place saves. */
    public static ModelArtifact encode(RunCheckpoint checkpoint) throws IOException {
        if (!checkpoint.publishedBest()) checkpoint = protectBestCopy(checkpoint, null);
        return encode(checkpoint, RunCheckpointLimits.defaults(), BINDING_VERSION);
    }

    private static ModelArtifact encode(RunCheckpoint checkpoint, RunCheckpointLimits limits, int bindingVersion) throws IOException {
        if (checkpoint.requiresDirectory())
            throw new IOException("The streamed run has no known document directory; explicitly rebase it before encoding or saving");
        boolean validation = checkpoint.validationSource().isPresent();
        byte[] receipt = binding(checkpoint.model(), validation, limits, bindingVersion);
        var bytes = new ByteArrayOutputStream();
        var bounded = new RunSectionCodec.LimitedOutput(bytes, Math.min(MAX_ARRAY_BYTES, artifactLimits(limits).maxFileBytes()));
        var output = new DataOutputStream(bounded);
        output.writeInt(bindingVersion);
        output.writeBoolean(validation);
        output.write(receipt);
        RunSectionCodec.writeTo(output, checkpoint, limits);
        var section = new RunSection(bytes.toByteArray());
        if (checkpoint.directory().isPresent()) section = section.atDirectory(checkpoint.directory().orElseThrow());
        return checkpoint.model().withoutRunSection().withRunSection(section);
    }

    /** Admits a continuation against the supplied model, or returns empty only when it has none. */
    public static Optional<RunCheckpoint> decode(ModelArtifact artifact) throws IOException {
        return decode(artifact, RunCheckpointLimits.defaults(), null, null);
    }

    /** Decodes an explicitly admitted file while preserving the exact version from its opening operation. */
    public static Optional<RunCheckpoint> decode(Artifacts.Opened opened, Path document) throws IOException {
        return decode(opened.artifact(), RunCheckpointLimits.defaults(), document.toAbsolutePath(), opened.version());
    }

    static Optional<RunCheckpoint> decode(ModelArtifact artifact, RunCheckpointLimits limits,
                                          Path path, String version) throws IOException {
        var section = artifact.runSection();
        if (section.isEmpty()) return Optional.empty();
        byte[] bytes = section.orElseThrow().bytes();
        if (bytes.length > limits.maxFileBytes()) throw new IOException("Run section exceeds byte limit");
        var body = new ByteArrayInputStream(bytes);
        var input = new DataInputStream(body);
        int bindingVersion = input.readInt();
        if (bindingVersion != BINDING_VERSION && bindingVersion != SELF_GUARDED_BEST)
            throw new IOException("Unsupported run continuation version");
        int flag = input.readUnsignedByte();
        if (flag > 1) throw new IOException("Invalid run validation phase tag");
        boolean validation = flag == 1;
        byte[] expected = new byte[DIGEST_BYTES];
        input.readFully(expected);
        if (!MessageDigest.isEqual(expected, binding(artifact, validation, limits, bindingVersion))) {
            throw new IOException("Run continuation model, phase or exact snapshot fingerprint mismatch");
        }
        var result = RunSectionCodec.readFrom(body, body.available(), artifact.withoutRunSection(), limits);
        if (result.validationSource().isPresent() != validation) {
            throw new IOException("Run continuation validation phase differs from cursor metadata");
        }
        var opening = Optional.<RunCheckpoint.OpenedDocument>empty();
        if (path != null) {
            Path best = result.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
            if (result.options().monitor().isPresent()) {
                var resolved = resolvePath(result.configuration(), BEST_DESTINATION, path);
                if (resolved != null && (best == null || !ArtifactPaths.sameTarget(best, resolved))) {
                    result = result.withResolvedBestDestination(resolved);
                    best = resolved;
                }
            }
            // Published best snapshots already carry the durable role; only unmarked documents need an alias probe.
            boolean self = best != null && !result.publishedBest()
                    && (path.equals(best) || Files.exists(path) && Files.exists(best) && Files.isSameFile(path, best));
            opening = Optional.of(new RunCheckpoint.OpenedDocument(path, version, self ? Optional.of(best) : Optional.empty()));
        }
        if (bindingVersion == SELF_GUARDED_BEST) {
            if (result.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).isEmpty()
                    || result.publishedBest() || result.bestDestinationVersion().isPresent()
                    || result.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isPresent())
                throw new IOException("Inconsistent self-guarded best checkpoint");
            if (opening.flatMap(RunCheckpoint.OpenedDocument::bestAlias).isEmpty()) {
                // A detached model has no opening token. Recreate the exact canonical document, without buffering it.
                if (version == null) {
                    var digest = sha256();
                    Artifacts.writeTo(new DigestOutputStream(OutputStream.nullOutputStream(), digest), artifact, artifactLimits(limits));
                    version = HexFormat.of().formatHex(digest.digest());
                }
                result = result.withBestPublicationVersion(Optional.of(version));
            }
        }
        var run = section.orElseThrow();
        result = result.atOrigin(run.directory(), opening);
        return Optional.of(run.needsDirectory() ? result.requiringDirectory() : result);
    }

    private static byte[] binding(ModelArtifact artifact, boolean validation, RunCheckpointLimits limits, int bindingVersion) throws IOException {
        if (artifact.program().training().isEmpty() || validation && artifact.program().evaluation().isEmpty()) {
            throw new IOException("Run continuation requires the selected training and validation phases");
        }
        var digest = sha256();
        var output = new RunSectionCodec.LimitedOutput(new DigestOutputStream(OutputStream.nullOutputStream(), digest),
                artifactLimits(limits).maxFileBytes());
        output.write(bindingVersion);
        output.write(validation ? 1 : 0);
        Artifacts.writeContinuationFingerprint(output, artifact.program(), limits.artifactLimits(), validation);
        Checkpoint.writeTo(output, artifact.state(), limits.artifactLimits().stateLimits());
        return digest.digest();
    }

    /** Rewrites document-relative references without changing their targets or the consumed cursor. */
    public static RunCheckpoint rebase(RunCheckpoint checkpoint, Path source, Path destination) throws IOException {
        Path origin = checkpoint.directory().isPresent() ? checkpoint.directory().orElseThrow() : documentDirectory(source);
        return rebaseDirectories(protectBestCopy(checkpoint, destination), origin, documentDirectory(destination));
    }

    private static RunCheckpoint protectBestCopy(RunCheckpoint checkpoint, Path destination) throws IOException {
        if (checkpoint.bestDestinationVersion().isPresent()
                || checkpoint.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isPresent()) return checkpoint;
        var opening = checkpoint.opening().orElse(null);
        var best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        // Changing the policy clears the receipt, not the original file's opening record.
        if (best == null || !checkpoint.publishedBest() && (opening == null || opening.bestAlias().filter(best::equals).isEmpty()))
            return checkpoint;
        if (destination != null && ArtifactPaths.followsPublication(best, destination))
            return checkpoint;
        if (opening == null) throw new IOException("Open the best checkpoint with its exact document version before saving a copy");
        return checkpoint.withBestPublicationVersion(Optional.of(opening.version()));
    }

    private static RunCheckpoint rebaseDirectories(RunCheckpoint checkpoint, Path source, Path destination) throws IOException {
        var values = checkpoint.configuration();
        if (source.equals(destination)) return checkpoint.atDirectory(Optional.of(destination));
        HashMap<String, String> rebased = null;
        String root = values.get(EXPERIMENT_ROOT);
        if (root != null) {
            Path moved = relativeOrAbsolute(destination, source.resolve(root).normalize());
            rebased = new HashMap<>(values);
            rebased.put(EXPERIMENT_ROOT, moved.isAbsolute() ? moved.toString() : relativeText(moved));
        } else {
            for (var entry : values.entrySet()) {
                // Frozen recipe properties are relative to the pipeline file, not the run.
                if (!entry.getValue().startsWith(RELATIVE)
                        || entry.getKey().startsWith("training.property.")
                        || entry.getKey().startsWith("validation.property.")) continue;
                Path target = resolveRelative(source, entry.getValue());
                Path moved = relativeOrAbsolute(destination, target);
                if (rebased == null) rebased = new HashMap<>(values);
                rebased.put(entry.getKey(), moved.isAbsolute() ? moved.toString() : RELATIVE + relativeText(moved));
            }
        }
        return checkpoint.withConfigurationAt(rebased == null ? values : rebased, Optional.of(destination));
    }

    /** Resolves a reopen reference; an absent key returns null. */
    public static Path resolvePath(Map<String, String> values, String key, Path document) throws IOException {
        String value = values.get(key);
        if (value == null) return null;
        if (!value.startsWith(RELATIVE)) return Path.of(value).toAbsolutePath().normalize();
        if (document == null) throw new IOException("Run path has no document anchor: " + key);
        Path base = documentDirectory(document);
        String root = values.get(EXPERIMENT_ROOT);
        if (root == null) return resolveRelative(base, value);
        base = base.resolve(root).normalize();
        Path target = resolveRelative(base, value);
        if (!target.startsWith(base)) throw new IOException("Run path escapes its experiment root: " + key);
        return target;
    }

    static Path documentDirectory(Path document) throws IOException {
        Path parent = document.toAbsolutePath().getParent();
        if (parent == null) throw new IOException("Run document needs a filename");
        // Resolving existing ancestors leaves prospective destinations usable without creating directories.
        var suffix = new ArrayDeque<Path>();
        while (true) {
            try {
                Path real = parent.toRealPath();
                for (Path name : suffix) real = real.resolve(name);
                return real.normalize();
            } catch (NoSuchFileException missing) {
                if (parent.getParent() == null) throw missing;
                suffix.addFirst(parent.getFileName());
                parent = parent.getParent();
            }
        }
    }

    private static Path resolveRelative(Path base, String value) throws IOException {
        Path suffix = Path.of(value.substring(RELATIVE.length()));
        if (suffix.isAbsolute()) throw new IOException("Invalid document-relative run path: " + value);
        return base.resolve(suffix).normalize();
    }

    private static String relativeText(Path path) {
        return path.toString().replace(path.getFileSystem().getSeparator(), "/");
    }

    private static Path relativeOrAbsolute(Path base, Path target) {
        return base.getFileSystem().equals(target.getFileSystem()) && base.getRoot().equals(target.getRoot())
                ? base.relativize(target) : target;
    }

    static ArtifactLimits artifactLimits(RunCheckpointLimits limits) {
        var artifact = limits.artifactLimits();
        return artifact.maxFileBytes() <= limits.maxFileBytes() ? artifact
                : new ArtifactLimits(limits.maxFileBytes(), artifact.maxObjects(), artifact.maxCollectionElements(),
                        artifact.maxStringBytes(), artifact.maxTotalStringBytes(), artifact.maxDepth(), artifact.maxRank(),
                        artifact.stateLimits());
    }

    static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
}
