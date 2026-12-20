package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactPaths;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.execution.run.internal.BucketCursor;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;

/** Offline conversion of saved properties-pipeline cursors in a current model document. */
public final class RunMigration {
    private static final String HISTORICAL_LAZY_KIND = "synaptik.lazy-samples.v1.splitmix64.v1.samplecontext.v1";

    private RunMigration() {}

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
        rejectAlias("conversion destination", destination, RunFiles.BEST_DESTINATION, best);
        rejectAlias("conversion destination", destination, "output.checkpoint", latest);
        for (String key : new String[]{"output.save-model", "output.save-inference"})
            rejectAlias("conversion destination", destination, key, RunFiles.resolvePath(values, key, source));
        validateInputs(values, source, destination);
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

    private static void validateInputs(Map<String, String> values, Path source, Path destination) throws IOException {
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
}
