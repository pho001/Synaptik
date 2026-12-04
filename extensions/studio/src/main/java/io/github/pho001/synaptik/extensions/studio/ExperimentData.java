package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Immutable physical dataset versions. Copies preserve source order, transformations and sampler identity. */
final class ExperimentData {
    record Source(Path data, Path pipeline, Map<String, String> frozen) {
        Source { if (data != null && pipeline != null) throw new IllegalArgumentException("Choose batches or pipeline"); frozen = Map.copyOf(frozen); }
        Source(Path data, Path pipeline) { this(data, pipeline, Map.of()); }
        boolean present() { return data != null || pipeline != null; }
        PipelineConfig config() throws IOException { return frozen.isEmpty() ? PipelineConfig.load(pipeline) : PipelineConfig.restore(pipeline, frozen); }
        String identity() throws IOException {
            if (!present()) return "";
            try (var opened = pipeline == null ? BatchFiles.open(data) : config().open()) { return opened.snapshot().identity(); }
        }
        String recipe() throws IOException {
            if (pipeline == null) return "";
            try {
                var digest = java.security.MessageDigest.getInstance("SHA-256");
                new java.util.TreeMap<>(config().configuration()).forEach((key, value) -> {
                    digest.update(key.getBytes(StandardCharsets.UTF_8)); digest.update((byte) 0);
                    digest.update(value.getBytes(StandardCharsets.UTF_8)); digest.update((byte) 0);
                });
                return java.util.HexFormat.of().formatHex(digest.digest());
            } catch (java.security.NoSuchAlgorithmException failure) { throw new IllegalStateException(failure); }
        }
        List<Path> files() throws IOException {
            if (!present()) return List.of();
            if (pipeline != null) return List.copyOf(config().sourcePaths());
            Path vocabulary = TextSequences.vocabularyFor(data);
            return Files.isRegularFile(vocabulary) ? List.of(data, vocabulary) : List.of(data);
        }
    }
    record Plan(Source training, Source validation, Path destination, long bytes, int files, String trainingIdentity, String validationIdentity) {}
    record Progress(long bytes, long total, String message) {}
    record Version(Path directory, Source training, Source validation) { String name() { return directory.getFileName().toString(); } }
    private ExperimentData() {}

    static Plan plan(Source training, Source validation, Path destination) throws IOException {
        if (!training.present()) throw new IllegalArgumentException("Choose training data before preparing a dataset version");
        var paths = new LinkedHashSet<Path>(); paths.addAll(training.files()); paths.addAll(validation.files());
        long bytes = 0;
        for (Path file : paths) { if (!Files.isRegularFile(file)) throw new IOException("Missing data file: " + file); bytes = Math.addExact(bytes, Files.size(file)); }
        return new Plan(training, validation, destination, bytes, paths.size(), training.identity(), validation.identity());
    }

    static Version create(Plan plan, BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        if (Files.exists(plan.destination())) throw new IOException("Dataset version already exists: " + plan.destination());
        Files.createDirectories(plan.destination().getParent());
        Path staging = Files.createTempDirectory(plan.destination().getParent(), ".preparing-data-");
        long[] copied = {0};
        try {
            check(cancelled);
            var train = copySource(plan.training(), staging, "training", cancelled, progress, copied, plan.bytes());
            var valid = copySource(plan.validation(), staging, "validation", cancelled, progress, copied, plan.bytes());
            if (!train.identity().equals(plan.trainingIdentity()) || !valid.identity().equals(plan.validationIdentity()))
                throw new IOException("Copied dataset identity differs from the selected source");
            if (!plan.training().identity().equals(plan.trainingIdentity()) || !plan.validation().identity().equals(plan.validationIdentity()))
                throw new IOException("Source data changed while being copied");
            var properties = new Properties(); properties.setProperty("version", "1");
            describe(properties, "training", train, staging, plan.trainingIdentity());
            describe(properties, "validation", valid, staging, plan.validationIdentity());
            properties.setProperty("training.recipe", train.recipe()); properties.setProperty("validation.recipe", valid.recipe());
            Experiment.writeProperties(staging.resolve("dataset.properties"), properties, false);
            check(cancelled);
            Files.move(staging, plan.destination());
            progress.accept(new Progress(copied[0], copied[0], "Dataset version prepared: " + plan.destination().getFileName()));
            return load(plan.destination());
        } finally { Experiment.removeTree(staging); }
    }
    static Version load(Path directory) throws IOException {
        var p = Experiment.readProperties(directory.resolve("dataset.properties"));
        if (!p.getProperty("version", "").equals("1")) throw new IOException("Unsupported dataset version");
        return new Version(directory, source(p, "training", directory), source(p, "validation", directory));
    }
    private static Source source(Properties p, String role, Path directory) throws IOException {
        String value = p.getProperty(role + ".file");
        if (value == null) return new Source(null, null);
        Path file = Experiment.child(directory, value);
        return p.getProperty(role + ".type").equals("pipeline") ? new Source(null, file) : new Source(file, null);
    }
    private static void describe(Properties p, String role, Source source, Path directory, String identity) {
        if (!source.present()) return;
        p.setProperty(role + ".type", source.pipeline() == null ? "batches" : "pipeline");
        p.setProperty(role + ".file", directory.relativize(source.pipeline() == null ? source.data() : source.pipeline()).toString());
        p.setProperty(role + ".identity", identity);
    }
    private static Source copySource(Source source, Path root, String role, BooleanSupplier cancelled, Consumer<Progress> progress, long[] copied, long total) throws IOException {
        if (!source.present()) return new Source(null, null);
        if (source.pipeline() == null) {
            Path file = root.resolve(role + ".synbatches");
            copy(source.data(), file, cancelled, progress, copied, total);
            Path vocabulary = TextSequences.vocabularyFor(source.data());
            if (Files.isRegularFile(vocabulary)) {
                Path saved = TextSequences.vocabularyFor(file);
                copy(vocabulary, saved, cancelled, progress, copied, total);
                if (Files.mismatch(vocabulary, saved) != -1) throw new IOException("Character vocabulary changed while being copied");
            }
            return new Source(file, null);
        }
        var config = source.config();
        Path directory = root.resolve(role); Files.createDirectories(directory.resolve("samples"));
        var rows = new ArrayList<String>(); var paths = new java.util.HashMap<Path, String>();
        for (var sample : config.sampleRows()) {
            check(cancelled);
            String relative = paths.get(sample.path());
            if (relative == null) {
                relative = "samples/" + paths.size() + "-" + sample.path().getFileName();
                copy(sample.path(), directory.resolve(relative), cancelled, progress, copied, total); paths.put(sample.path(), relative);
            }
            rows.add(relative + "\t" + sample.targetValues());
        }
        Files.write(directory.resolve("manifest.tsv"), rows, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW);
        var properties = new Properties(); properties.putAll(config.configuration()); properties.setProperty("manifest", "manifest.tsv");
        if (properties.containsKey("text.vocabulary")) {
            Path vocabulary = config.configurationPath().getParent().resolve(properties.getProperty("text.vocabulary")).normalize();
            copy(vocabulary, directory.resolve("vocabulary.txt"), cancelled, progress, copied, total);
            properties.setProperty("text.vocabulary", "vocabulary.txt");
        }
        Experiment.writeProperties(directory.resolve("pipeline.properties"), properties, false);
        return new Source(null, directory.resolve("pipeline.properties"));
    }
    private static void copy(Path source, Path destination, BooleanSupplier cancelled, Consumer<Progress> progress, long[] copied, long total) throws IOException {
        try (var input = Files.newInputStream(source); var output = Files.newOutputStream(destination, StandardOpenOption.CREATE_NEW)) {
            byte[] buffer = new byte[128 * 1024]; int n;
            while ((n = input.read(buffer)) >= 0) {
                check(cancelled); output.write(buffer, 0, n); copied[0] = Math.addExact(copied[0], n);
                progress.accept(new Progress(copied[0], total, "Copying " + source.getFileName()));
            }
        }
    }
    static void check(BooleanSupplier cancelled) { if (cancelled.getAsBoolean()) throw new CancellationException("File preparation cancelled"); }
}
