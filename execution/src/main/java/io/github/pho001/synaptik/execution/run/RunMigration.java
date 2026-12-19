package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.execution.run.internal.BucketCursor;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.PushbackInputStream;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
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
    private static final String HISTORICAL_LAZY_KIND = "synaptik.lazy-samples.v1.splitmix64.v1.samplecontext.v1";

    private RunMigration() {}

    /** Checkpoint and inspection hierarchy verified together from one historical document. */
    public static final class AdmittedRun {
        private final RunCheckpoint checkpoint;
        private final ArtifactMigration.Archive archive;

        private AdmittedRun(RunCheckpoint checkpoint, ArtifactMigration.Archive archive) {
            this.checkpoint = checkpoint;
            this.archive = archive;
        }

        /** Returns the detached checkpoint before model promotion or properties-pipeline cursor conversion. */
        public RunCheckpoint checkpoint() { return checkpoint; }

        /** Returns the admitted model and any embedded inspection hierarchy. */
        public ArtifactMigration.Archive archive() { return archive; }

        /**
         * Promotes the archived hierarchy against the admitted frozen model without opening or writing files.
         * The exact values, phases, cursors, progress and publication provenance are retained.
         * The next encode or save binds the continuation to the promoted model.
         * @return the promoted checkpoint, or the original checkpoint if no legacy hierarchy is present
         * @throws IOException if the hierarchy cannot be promoted
         */
        public RunCheckpoint promoteDefinition() throws IOException {
            if (archive.hierarchy().isEmpty()) return checkpoint;
            var model = checkpoint.model();
            var promoted = ArtifactMigration.promoteDefinition(model == archive.model() ? archive
                    : new ArtifactMigration.Archive(model, archive.hierarchy()));
            return new RunCheckpoint(promoted, checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                    checkpoint.metrics(), checkpoint.validationSource(), checkpoint.configuration(),
                    checkpoint.directory(), checkpoint.pendingBestSave(), checkpoint.opening(),
                    checkpoint.publishedBest(), checkpoint.bestDestinationVersion(), checkpoint.requiresDirectory());
        }
    }

    /** Reads a historical model and continuation together with default limits, without promoting its definition. */
    public static AdmittedRun loadModel(Path path) throws IOException {
        return loadModel(path, RunCheckpointLimits.defaults());
    }

    /** Reads a historical model and continuation under the supplied limits, retaining its original opening token. */
    public static AdmittedRun loadModel(Path path, RunCheckpointLimits limits) throws IOException {
        var input = path.toAbsolutePath();
        var opened = ArtifactMigration.open(input, RunFiles.artifactLimits(limits));
        var archive = opened.archive();
        var checkpoint = RunFiles.decode(archive.model(), limits, input, opened.versionToken())
                .orElseThrow(() -> new IOException("Historical model has no run continuation; use ArtifactMigration"));
        return new AdmittedRun(checkpoint, archive);
    }

    /**
     * Converts a historical model with a continuation to a separate current document. Admits the
     * continuation against the original model and state before promoting any NN hierarchy, then
     * retains the original directory when resolving and rebasing paths. A saved properties pipeline
     * is verified against its original recipe and contents before its cursor is converted.
     * @param source historical model containing a valid continuation
     * @param destination new output that does not alias the run's data or other destinations
     * @throws IOException if the run cannot be admitted, promoted, or saved
     */
    public static void migrateModel(Path source, Path destination) throws IOException {
        rejectAlias("conversion destination", destination, "legacy run input", source);
        var admitted = loadModel(source);
        validateModelDestinations(admitted.checkpoint(), source, destination);
        RunFiles.create(destination, migratePipelines(admitted.promoteDefinition(), source, destination));
    }

    /**
     * Offline conversion of saved properties-pipeline cursors in a current {@code .synmodel}.
     * The saved recipe must identify the pipeline and its data must prove the original cursor.
     * Model state, progress, sampler decisions and unrelated source cursors are not reset.
     * @param source current model document with a saved properties-pipeline continuation
     * @param destination new output path
     * @throws IOException if the run or its exact continuation cannot be proved, or the new file cannot be published
     */
    public static void migratePipeline(Path source, Path destination) throws IOException {
        rejectAlias("conversion destination", destination, "run input", source);
        var checkpoint = RunFiles.load(source);
        validateModelDestinations(checkpoint, source, destination);
        var migrated = migratePipelines(checkpoint, source, destination);
        if (migrated == checkpoint)
            throw new IOException("Run has no historical properties-pipeline cursor to migrate");
        RunFiles.create(destination, migrated);
    }

    private static void validateModelDestinations(RunCheckpoint checkpoint, Path source, Path destination) throws IOException {
        var values = checkpoint.configuration();
        var best = RunFiles.resolvePath(values, RunFiles.BEST_DESTINATION, source);
        if (best == null) best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        var latest = RunFiles.resolvePath(values, "output.checkpoint", source);
        validateDestinations(values, source, destination,
                new Output(RunFiles.BEST_DESTINATION, best, best, false),
                new Output("output.checkpoint", latest, latest, false));
    }

    private static RunCheckpoint migratePipelines(RunCheckpoint checkpoint, Path source, Path destination) throws IOException {
        var oldValidation = checkpoint.validationSource().orElse(null);
        if (oldValidation == null && checkpoint.configuration().keySet().stream().anyMatch(key ->
                key.equals("validation.pipeline") || key.equals("validation.data") || key.startsWith("validation.property."))) {
            throw new IOException("Saved validation recipe has no validation cursor");
        }
        var train = migratePipelineCursor(checkpoint, checkpoint.source(), false, source, destination);
        var validation = oldValidation == null ? null
                : migratePipelineCursor(checkpoint, oldValidation, true, source, destination);
        if (train == checkpoint.source() && validation == oldValidation) return checkpoint;
        return new RunCheckpoint(checkpoint.model(), checkpoint.options(), train, checkpoint.progress(), checkpoint.metrics(),
                Optional.ofNullable(validation), checkpoint.configuration(), checkpoint.directory(), checkpoint.pendingBestSave(),
                checkpoint.opening(), checkpoint.publishedBest(), checkpoint.bestDestinationVersion(), checkpoint.requiresDirectory());
    }

    private static BatchSourceState migratePipelineCursor(RunCheckpoint checkpoint, BatchSourceState cursor, boolean validation,
                                                          Path document, Path destination) throws IOException {
        String role = validation ? "validation" : "training";
        var values = checkpoint.configuration();
        String prefix = role + ".property.";
        var recipe = new TreeMap<String, String>();
        values.forEach((key, value) -> {
            if (key.startsWith(prefix)) recipe.put(key.substring(prefix.length()), value);
        });
        Path file = RunFiles.resolvePath(values, role + ".pipeline", document);
        // Programmatic lazy and bucket sources share these kinds but have no properties-pipeline provenance.
        if (file == null && recipe.isEmpty()) return cursor;
        if (file == null) throw new IOException("Cannot prove " + role + " continuation: missing saved pipeline location");
        if (recipe.isEmpty()) throw new IOException("Cannot prove " + role + " continuation: missing saved pipeline properties");
        if (!HISTORICAL_LAZY_KIND.equals(cursor.kind()) && !BucketCursor.KIND.equals(cursor.kind()))
            throw new IOException("Cannot prove " + role + " continuation: cursor provider differs from saved pipeline");
        var config = PipelineConfig.restore(file, recipe);
        try (var source = config.openMigrated(cursor)) {
            validatePipelineOutputs(checkpoint, config, document, destination);
            var phase = validation ? Execution.Phase.EVALUATION : Execution.Phase.TRAINING;
            for (var signature : source.inputSignatures()) Execution.validateInputs(checkpoint.model().program(), phase, signature);
            long batches = source.batchesPerEpoch(), examples = source.examplesPerEpoch();
            long examplesPerBatch = examples / batches; // Every properties-pipeline bucket has the same full-batch size.
            if (validation) {
                var progress = checkpoint.metrics().validation().orElseThrow();
                RunValidation.validateValidationGeometry(progress, batches, examples);
                if (progress.completedExamples() != Math.multiplyExact(cursor.position(), examplesPerBatch))
                    throw new IllegalArgumentException("Saved validation example count differs from the acknowledged batches");
            } else {
                var progress = checkpoint.progress();
                RunValidation.validateProgress(checkpoint.options(), cursor, progress, batches, examples);
                RunValidation.validateTrainingBoundary(cursor, checkpoint.metrics(), batches);
                if (progress.completedExamples() != Math.multiplyExact(progress.completedBatches(), examplesPerBatch))
                    throw new IllegalArgumentException("Saved training example count differs from the acknowledged batches");
            }
            var migrated = source.snapshot();
            return migrated.equals(cursor) ? cursor : migrated;
        } catch (IOException | IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Cannot prove " + role + " continuation: " + failure.getMessage(), failure);
        }
    }

    private static void validatePipelineOutputs(RunCheckpoint checkpoint, PipelineConfig config, Path source,
                                                Path destination) throws IOException {
        protectPipelineInput("conversion destination", destination, config);
        var values = checkpoint.configuration();
        Path best = RunFiles.resolvePath(values, RunFiles.BEST_DESTINATION, source);
        if (best == null) best = checkpoint.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        protectPipelineInput(RunFiles.BEST_DESTINATION, best, config);
        for (String key : new String[]{"output.checkpoint", "output.save-model", "output.save-inference"}) {
            protectPipelineInput(key, RunFiles.resolvePath(values, key, source), config);
        }
    }

    private static void protectPipelineInput(String name, Path output, PipelineConfig config) throws IOException {
        if (output == null) return;
        // A saved recipe can be reopened without the original configuration file.
        Path configuration = config.configurationPath();
        rejectAlias(name, output, "pipeline configuration", configuration);
        if (Files.notExists(output)) return; // The manifest, vocabulary and admitted samples had to exist.
        for (Path input : config.sourcePaths()) {
            if (!input.equals(configuration)) rejectAlias(name, output, "pipeline input", input);
        }
    }

    /** Admits a legacy run and exposes its embedded model archive, without promoting it or converting its data cursors. */
    public static AdmittedRun load(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults());
    }

    /** Admits a legacy run and its embedded model archive under the supplied limits, without promoting it. */
    public static AdmittedRun load(Path path, RunCheckpointLimits limits) throws IOException {
        return admit(path, limits, null);
    }

    private static AdmittedRun admit(Path path, RunCheckpointLimits limits, Path destination) throws IOException {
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
                var archive = ArtifactMigration.readFrom(embedded, modelBytes, limits.artifactLimits());
                digested.on(false);
                byte[] expected = new byte[DIGEST_BYTES];
                input.readFully(expected);
                if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Legacy run checksum mismatch");
                if (bounded.remaining() != 0 || file.read() != -1 || channel.size() != size) {
                    throw new IOException("Trailing legacy run bytes");
                }
                var checkpoint = metadata.attach(archive.model());
                // In particular V1 has no completed epoch summaries. Its first uncompleted epoch
                // can be resumed, but prior observations cannot be constructed from the cursor.
                if (checkpoint.source().epoch() != 0 && checkpoint.metrics().lastEpoch().isEmpty()) {
                    throw new IOException("Legacy run cannot prove exact continuation: missing completed epoch summary");
                }
                RunValidation.validateSectionProgress(checkpoint.options(), checkpoint.source(), checkpoint.progress(),
                        checkpoint.metrics(), checkpoint.validationSource().orElse(null));
                checkpoint = migrateRecipe(checkpoint, archive, path, destination)
                        .atDirectory(Optional.of(RunFiles.documentDirectory(path)));
                return new AdmittedRun(checkpoint, archive);
            } catch (IllegalArgumentException | ArithmeticException failure) {
                throw new IOException("Legacy run cannot prove exact continuation: " + failure.getMessage(), failure);
            }
        }
    }

    private static RunCheckpoint migrateRecipe(RunCheckpoint checkpoint, ArtifactMigration.Archive archive,
                                               Path source, Path destination) throws IOException {
        var values = checkpoint.configuration();
        boolean studio = "1".equals(values.get("studio.configuration"));
        boolean profile = "2".equals(values.get("optimization.version")) && values.containsKey("optimization.fingerprint");
        var options = checkpoint.options();
        var monitor = options.monitor().orElse(null);
        boolean configuredBest = monitor != null && values.containsKey(RunFiles.BEST_DESTINATION);
        Map<String, String> recipe = studio || profile || configuredBest ? new TreeMap<>(values) : values;
        if (profile) {
            recipe.put("optimization.migration.legacy-program", ArtifactMigration.profileProgramFingerprint(archive));
            recipe.put("optimization.migration.current-program", Artifacts.programFingerprint(archive.model().program()));
        }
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
     * Converts a legacy run to a new current document without compiling it. A saved properties
     * pipeline is opened on the host only to prove and convert its historical continuation.
     * Best checkpoints and historical Studio run outputs use the equivalent {@code .synmodel} names;
     * source paths are unchanged. The hierarchy, if present, must reproduce the saved inference
     * to become an authored definition in the current document.
     */
    public static void migrate(Path source, Path destination) throws IOException {
        rejectAlias("conversion destination", destination, "legacy run input", source);
        var admitted = admit(source, RunCheckpointLimits.defaults(), destination);
        RunFiles.create(destination, migratePipelines(admitted.promoteDefinition(), source, destination));
    }
}
