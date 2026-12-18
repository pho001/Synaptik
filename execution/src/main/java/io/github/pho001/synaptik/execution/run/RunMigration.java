package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.PushbackInputStream;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.TreeMap;

/** Explicit offline conversion of historical run documents and legacy model definitions. */
public final class RunMigration {
    private static final long MAGIC = 0x53594e415052554eL;
    private static final int DIGEST_BYTES = 32;
    private static final int MODEL_HEADER_BYTES = Long.BYTES + Integer.BYTES;
    private static final int LAST_EMBEDDED_MODEL_VERSION = 21;

    private RunMigration() {}

    /**
     * Promotes the saved model's legacy NN hierarchy to a verified authored definition without
     * changing its frozen phases, values, cursors, progress or publication provenance.
     * Decode any attached run using {@link RunFiles} after explicitly admitting its model; the
     * next encode or save binds the continuation to the promoted model. This method does not read
     * or write files.
     *
     * @param checkpoint admitted checkpoint with a detached model
     * @return the promoted checkpoint, or the same checkpoint if no legacy hierarchy is present
     * @throws IOException if the checkpoint's model still has an attached run section or its legacy hierarchy cannot be promoted
     */
    public static RunCheckpoint promoteDefinition(RunCheckpoint checkpoint) throws IOException {
        var model = Objects.requireNonNull(checkpoint, "checkpoint").model();
        if (model.runSection().isPresent()) {
            throw new IOException("Decode the attached run section before promoting the checkpoint definition");
        }
        var promoted = ArtifactMigration.promoteDefinition(model);
        if (promoted == model) return checkpoint;
        return new RunCheckpoint(promoted, checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                checkpoint.metrics(), checkpoint.validationSource(), checkpoint.configuration(),
                checkpoint.directory(), checkpoint.pendingBestSave(), checkpoint.opening(),
                checkpoint.publishedBest(), checkpoint.bestDestinationVersion(), checkpoint.requiresDirectory());
    }

    /**
     * Converts a historical model with a continuation to a separate current document. Admits the
     * continuation against the original model and state before promoting any NN hierarchy, then
     * retains the original directory when resolving and rebasing paths. Does not open data sources.
     * @param source historical model containing a valid continuation
     * @param destination new output that does not alias the run's data or other destinations
     * @throws IOException if the run cannot be admitted, promoted, or saved
     */
    public static void migrateModel(Path source, Path destination) throws IOException {
        rejectAlias("conversion destination", destination, "legacy run input", source);
        var opened = ArtifactMigration.open(source, ArtifactLimits.defaults());
        var checkpoint = RunFiles.decode(opened, source)
                .orElseThrow(() -> new IOException("Historical model has no run continuation; use ArtifactMigration"));
        var values = checkpoint.configuration();
        var best = RunFiles.resolvePath(values, RunFiles.BEST_DESTINATION, source);
        if (best == null) best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        var latest = RunFiles.resolvePath(values, "output.checkpoint", source);
        validateDestinations(values, source, destination,
                new Output(RunFiles.BEST_DESTINATION, best, best, false),
                new Output("output.checkpoint", latest, latest, false));
        // The saved pipeline may name additional files that are not known to the offline converter.
        RunFiles.create(destination, promoteDefinition(checkpoint));
    }

    /** Reads an old run only when its saved metadata supports exact continuation. */
    public static RunCheckpoint load(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults());
    }

    /** Reads an old run under the supplied admission limits. */
    public static RunCheckpoint load(Path path, RunCheckpointLimits limits) throws IOException {
        return load(path, limits, null);
    }

    private static RunCheckpoint load(Path path, RunCheckpointLimits limits, Path destination) throws IOException {
        Objects.requireNonNull(limits, "limits");
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size > limits.maxFileBytes()) throw new IOException("Legacy run exceeds file limit");
            if (size < 12 + DIGEST_BYTES) throw new IOException("Truncated legacy run");
            var digest = RunFiles.sha256();
            try (var file = new BufferedInputStream(Channels.newInputStream(channel))) {
                var bounded = new RunSectionCodec.BoundedInput(file, size);
                var digested = new DigestInputStream(bounded, digest);
                var input = new DataInputStream(digested);
                if (input.readLong() != MAGIC) throw new IOException("Unknown legacy run magic");
                int version = input.readInt();
                if (version < 1 || version > 7) throw new IOException("Unsupported legacy run version: " + version);
                var metadata = RunSectionCodec.readMetadata(input, () -> bounded.remaining() - DIGEST_BYTES, limits, version);
                long modelBytes = bounded.remaining() - DIGEST_BYTES;
                if (modelBytes < MODEL_HEADER_BYTES) throw new IOException("Truncated embedded model");
                // This historical envelope owns the continuation. A sectioned model can carry its own.
                // Push back the already digested header so both checksums see it exactly once.
                var embedded = new PushbackInputStream(input, MODEL_HEADER_BYTES);
                byte[] header = embedded.readNBytes(MODEL_HEADER_BYTES);
                if (header.length != MODEL_HEADER_BYTES) throw new IOException("Truncated embedded model");
                int modelVersion = ByteBuffer.wrap(header).getInt(Long.BYTES);
                if (modelVersion > LAST_EMBEDDED_MODEL_VERSION)
                    throw new IOException("Unsupported embedded model version V" + modelVersion + " in legacy run");
                embedded.unread(header);
                var model = ArtifactMigration.readFrom(embedded, modelBytes, limits.artifactLimits());
                digested.on(false);
                byte[] expected = new byte[DIGEST_BYTES];
                input.readFully(expected);
                if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Legacy run checksum mismatch");
                if (bounded.remaining() != 0 || file.read() != -1 || channel.size() != size) {
                    throw new IOException("Trailing legacy run bytes");
                }
                var checkpoint = metadata.attach(model);
                // In particular V1 has no completed epoch summaries. Its first uncompleted epoch
                // can be resumed, but prior observations cannot be constructed from the cursor.
                if (checkpoint.source().epoch() != 0 && checkpoint.metrics().lastEpoch().isEmpty()) {
                    throw new IOException("Legacy run cannot prove exact continuation: missing completed epoch summary");
                }
                RunValidation.validateSectionProgress(checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                        checkpoint.metrics(), checkpoint.validationSource().orElse(null));
                return migrateRecipe(checkpoint, path, destination).atDirectory(Optional.of(RunFiles.documentDirectory(path)));
            } catch (IllegalArgumentException | ArithmeticException failure) {
                throw new IOException("Legacy run cannot prove exact continuation: " + failure.getMessage(), failure);
            }
        }
    }

    private static RunCheckpoint migrateRecipe(RunCheckpoint checkpoint, Path source, Path destination) throws IOException {
        var values = checkpoint.configuration();
        boolean studio = "1".equals(values.get("studio.configuration"));
        boolean profile = "2".equals(values.get("optimization.version")) && values.containsKey("optimization.fingerprint");
        var options = checkpoint.options();
        var monitor = options.monitor().orElse(null);
        boolean configuredBest = monitor != null && values.containsKey(RunFiles.BEST_DESTINATION);
        Map<String, String> recipe = studio || profile || configuredBest ? new TreeMap<>(values) : values;
        Path oldBest;
        Path best;
        if (configuredBest) {
            oldBest = RunFiles.resolvePath(values, RunFiles.BEST_DESTINATION, source);
            recipe.computeIfPresent(RunFiles.BEST_DESTINATION, (key, value) -> nativeRunName(value));
            best = RunFiles.resolvePath(recipe, RunFiles.BEST_DESTINATION, source);
        } else {
            oldBest = monitor == null ? null : monitor.bestCheckpoint().orElse(null);
            best = oldBest == null ? null : oldBest.resolveSibling(nativeRunName(oldBest.getFileName().toString()));
        }
        Path oldCheckpoint = null;
        Path convertedCheckpoint = null;
        if (studio) {
            oldCheckpoint = RunFiles.resolvePath(values, "output.checkpoint", source);
            recipe.computeIfPresent("output.checkpoint", (key, value) -> nativeRunName(value));
            convertedCheckpoint = RunFiles.resolvePath(recipe, "output.checkpoint", source);
        }
        validateDestinations(values, source, destination,
                new Output(RunFiles.BEST_DESTINATION, oldBest, best, configuredBest),
                new Output("output.checkpoint", oldCheckpoint, convertedCheckpoint, false));
        if (best != null && !best.equals(monitor.bestCheckpoint().orElse(null))) {
            checkpoint = checkpoint.withOptions(options.monitor(monitor.saveBest(best)));
        }
        if (profile) {
            var program = checkpoint.model().program();
            recipe.put("optimization.migration.legacy-program", ArtifactMigration.profileProgramFingerprint(program));
            recipe.put("optimization.migration.current-program", Artifacts.programFingerprint(program));
        }
        return checkpoint.withConfiguration(recipe);
    }

    private record Output(String key, Path original, Path converted, boolean configuredBest) {
        boolean needsCollisionCheck() {
            return configuredBest || (converted != null && !converted.equals(original));
        }
    }

    private static void validateDestinations(Map<String, String> values, Path source, Path destination,
                                             Output best, Output checkpoint) throws IOException {
        if (destination == null && !best.needsCollisionCheck() && !checkpoint.needsCollisionCheck()) return;
        var inputs = new LinkedHashMap<String, Path>();
        for (String key : new String[]{"original.model", "training.data", "training.pipeline",
                "validation.data", "validation.pipeline", "runtime.library"}) {
            Path path = RunFiles.resolvePath(values, key, source);
            if (path != null) inputs.put(key, path);
        }
        for (String prefix : new String[]{"training.", "validation."}) {
            Path pipeline = inputs.get(prefix + "pipeline");
            if (pipeline == null || pipeline.getParent() == null) continue;
            for (String property : new String[]{"manifest", "text.vocabulary"}) {
                String key = prefix + "property." + property;
                String value = values.get(key);
                if (value != null && !value.isBlank()) inputs.put(key, pipeline.getParent().resolve(value.trim()).normalize());
            }
        }

        Path savedModel = RunFiles.resolvePath(values, "output.save-model", source);
        Path savedInference = RunFiles.resolvePath(values, "output.save-inference", source);
        Output[] outputs = {best, checkpoint, new Output("output.save-model", savedModel, savedModel, false),
                new Output("output.save-inference", savedInference, savedInference, false)};
        for (int i = 0; i < outputs.length; i++) {
            Output output = outputs[i];
            if (output.needsCollisionCheck()) {
                rejectAlias(output.key(), output.converted(), "legacy run input", source);
                for (var input : inputs.entrySet()) {
                    rejectAlias(output.key(), output.converted(), input.getKey(), input.getValue());
                }
            }
            for (int j = 0; j < i; j++) {
                Output previous = outputs[j];
                if (output.needsCollisionCheck() || previous.needsCollisionCheck()) {
                    rejectAlias(output.key(), output.converted(), previous.key(), previous.converted());
                }
            }
            if (destination != null && output.converted() != null && ArtifactPaths.sameTarget(destination, output.converted())
                    // The native counterpart of the input's own historical best/latest is an intentional destination.
                    && !(i < 2 && ArtifactPaths.sameTarget(output.original(), source))) {
                throw alias("conversion destination", destination, output.key(), output.converted());
            }
        }
        for (var input : inputs.entrySet()) {
            rejectAlias("conversion destination", destination, input.getKey(), input.getValue());
        }
    }

    private static void rejectAlias(String name, Path path, String otherName, Path other) throws IOException {
        if (path != null && other != null && ArtifactPaths.sameTarget(path, other)) {
            throw alias(name, path, otherName, other);
        }
    }

    private static IOException alias(String name, Path path, String otherName, Path other) {
        return new IOException("Cannot migrate run: " + name + " (" + path + ") aliases " + otherName + " (" + other + ")");
    }

    private static String nativeRunName(String value) {
        String lower = value.toLowerCase(Locale.ROOT);
        if (lower.endsWith(".synmodel")) return value;
        if (lower.endsWith(".synrun")) return value.substring(0, value.length() - ".synrun".length()) + ".synmodel";
        return value + ".synmodel";
    }

    /**
     * Converts a legacy run to a new current document without compiling or opening saved data sources.
     * Best checkpoints and historical Studio run outputs use the equivalent {@code .synmodel} names;
     * source paths are unchanged. The hierarchy, if present, must reproduce the saved inference
     * to become an authored definition in the current document.
     */
    public static void migrate(Path source, Path destination) throws IOException {
        rejectAlias("conversion destination", destination, "legacy run input", source);
        var checkpoint = load(source, RunCheckpointLimits.defaults(), destination);
        RunFiles.create(destination, promoteDefinition(checkpoint));
    }
}
