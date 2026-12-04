package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Map;
import java.util.TreeMap;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;

/** Detached Studio reopen recipe. Model/optimizer/embedding tensors and sampler state live in the checkpoint. */
final class TrainingConfiguration {
    static final java.util.Set<String> PATH_KEYS = java.util.Set.of("training.data", "training.pipeline", "validation.data", "validation.pipeline",
            "output.checkpoint", "output.save-model", "output.save-inference", "original.model", "runtime.library", "policy.best-checkpoint");
    private TrainingConfiguration() {}

    static Map<String, String> capture(CliOptions options, DataSources.Opened training, DataSources.Opened validation) throws IOException {
        var values = new TreeMap<String, String>();
        values.put("studio.configuration", "1");
        training.configuration().forEach((key, value) -> values.put("training." + key, value));
        if (validation != null) validation.configuration().forEach((key, value) -> values.put("validation." + key, value));
        var runtime = options.runtimeOptions();
        values.put("runtime.provider", runtime.provider());
        values.put("runtime.backend", runtime.deviceType());
        values.put("runtime.device", Integer.toString(runtime.deviceOrdinal()));
        runtime.options().forEach((key, value) -> values.put("runtime." + key, value));
        if (runtime.provider().equals("xla") && runtime.options().containsKey("library"))
            putPath(values, "runtime.library", Path.of(runtime.options().get("library")));
        putPath(values, "output.checkpoint", options.checkpoint());
        putPath(values, "output.save-model", options.saveModel());
        putPath(values, "output.save-inference", options.saveInference());
        putPath(values, "original.model", options.model());
        if (options.monitor() != null) options.monitor().bestCheckpoint().ifPresent(path -> putPath(values, "policy.best-checkpoint", path));
        values.put("original.epochs", Long.toString(options.epochs()));
        values.put("original.seed", Long.toString(options.seed()));
        values.put("original.shuffle", Boolean.toString(options.shuffle()));
        values.putAll(options.optimizationProfile());
        values.put("optimization.autotuning", options.optimization().autotuning().name().toLowerCase(java.util.Locale.ROOT));
        values.put("optimization.budget-seconds", Integer.toString(options.optimization().budgetSeconds()));
        var experiment = Experiment.find(options.modelOrRun());
        return experiment != null && options.checkpoint() != null && options.checkpoint().toAbsolutePath().normalize().startsWith(experiment.root())
                ? experiment.decorate(values, options.checkpoint(), experiment.phase(options.modelOrRun())) : Map.copyOf(values);
    }

    static CliOptions resolve(CliOptions options) throws IOException {
        return options.run() != null && (options.command().equals("resume") || options.command().equals("check"))
                ? resolve(options, load(options.run())) : options;
    }

    static CliOptions resolve(CliOptions options, RunCheckpoint checkpoint) {
        var saved = checkpoint.configuration();
        long epochs = options.command().equals("resume") && options.epochs() > 0 ? options.epochs() : checkpoint.options().epochs();
        if (epochs < checkpoint.options().epochs()) throw new IllegalArgumentException(
                "Target epochs must be at least the saved target (" + checkpoint.options().epochs() + ")");
        if (!"1".equals(saved.get("studio.configuration"))) return new CliOptions(options.command(), options.model(),
                options.data(), options.validationData(), options.run(), options.output(), epochs, options.startPaused(),
                options.headless(), options.checkpoint(), options.saveModel(), options.saveInference(), options.seed(),
                options.shuffle(), options.monitor(), options.plateau(), options.accumulationSteps(), options.pipeline(),
                options.validationPipeline(), options.view(), options.validationPreview(),
                // Checkpoints without a Studio recipe were resumed on XLA CPU unless the caller chose another target.
                options.runtimeExplicit() ? options.runtimeOptions() : RuntimeConfiguration.cpu("xla"),
                options.runtimeExplicit(), options.optimization(), options.optimizationProfile(), options.optimizationExplicit());
        boolean trainingExplicit = options.data() != null || options.pipeline() != null;
        boolean validationExplicit = options.validationData() != null || options.validationPipeline() != null;
        var runtime = options.runtimeOptions();
        if (!options.runtimeExplicit()) {
            // Pre-provider Studio launch recipes were always XLA; never infer from installed providers.
            String provider = saved.getOrDefault("runtime.provider", "xla");
            var providerOptions = new TreeMap<String, String>();
            saved.forEach((key, value) -> {
                if (key.startsWith("runtime.") && !java.util.Set.of("runtime.provider", "runtime.backend", "runtime.device").contains(key))
                    providerOptions.put(key.substring("runtime.".length()), value);
            });
            if (provider.equals("xla") && providerOptions.containsKey("library"))
                providerOptions.put("library", path(saved, "runtime.library", options.run()).toString());
            runtime = CliOptions.validateRuntime(new RuntimeConfiguration(provider, saved.getOrDefault("runtime.backend", "cpu"),
                    Integer.parseInt(saved.getOrDefault("runtime.device", "0")), providerOptions));
        }
        Path output = options.checkpoint() == null ? path(saved, "output.checkpoint", options.run()) : options.checkpoint();
        if (options.command().equals("resume") && options.checkpoint() == null && saved.containsKey("studio.experiment.root"))
            output = SnapshotFiles.suggest(options.run().toAbsolutePath().getParent(), epochs);
        if (options.command().equals("resume") && options.checkpoint() == null
                && (output == null || absolute(output).equals(absolute(options.run())))) {
            String name = options.run().getFileName().toString();
            int dot = name.lastIndexOf('.');
            output = absolute(options.run()).resolveSibling((dot > 0 ? name.substring(0, dot) : name) + "-resumed.synrun");
        }
        var profile = new TreeMap<String, String>();
        saved.forEach((key, value) -> { if (key.startsWith("optimization.") || key.startsWith("execution.transition.")) profile.put(key, value); });
        if (!options.optimizationProfile().isEmpty()) { profile.clear(); profile.putAll(options.optimizationProfile()); }
        var tuning = options.optimizationExplicit() ? options.optimization() : new io.github.pho001.synaptik.execution.RuntimeOptimization.Settings(
                io.github.pho001.synaptik.execution.RuntimeOptimization.Autotuning.valueOf(saved.getOrDefault("optimization.autotuning", "auto").toUpperCase(java.util.Locale.ROOT)),
                Integer.parseInt(saved.getOrDefault("optimization.budget-seconds", "30")), false);
        return new CliOptions(options.command(), options.model(), trainingExplicit ? options.data() : path(saved, "training.data", options.run()),
                validationExplicit ? options.validationData() : path(saved, "validation.data", options.run()), options.run(), options.output(),
                epochs, options.startPaused(), options.headless(), output,
                options.saveModel() == null ? path(saved, "output.save-model", options.run()) : options.saveModel(),
                options.saveInference() == null ? path(saved, "output.save-inference", options.run()) : options.saveInference(),
                Long.parseLong(saved.getOrDefault("original.seed", "0")), Boolean.parseBoolean(saved.getOrDefault("original.shuffle", "false")),
                options.monitor(), options.plateau(), checkpoint.options().accumulationSteps(),
                trainingExplicit ? options.pipeline() : path(saved, "training.pipeline", options.run()),
                validationExplicit ? options.validationPipeline() : path(saved, "validation.pipeline", options.run()),
                options.view(), options.validationPreview(), runtime, options.runtimeExplicit(), tuning, profile, options.optimizationExplicit());
    }

    static DataSources.Opened open(CliOptions options, RunCheckpoint saved, boolean validation) throws IOException {
        Path data = validation ? options.validationData() : options.data();
        Path pipeline = validation ? options.validationPipeline() : options.pipeline();
        String prefix = validation ? "validation." : "training.";
        if (pipeline != null && saved != null && "1".equals(saved.configuration().get("studio.configuration"))) {
            Path original = path(saved.configuration(), prefix + "pipeline", options.run());
            if (original != null && absolute(original).equals(absolute(pipeline))) {
                return DataSources.open(PipelineConfig.restore(original, pipelineProperties(saved, prefix)));
            }
        }
        if (data == null && pipeline == null) throw new IllegalArgumentException(
                "Checkpoint has no saved " + (validation ? "validation" : "training")
                        + " source configuration; choose --" + (validation ? "validation-data or --validation-pipeline" : "data or --pipeline"));
        return DataSources.open(data, pipeline, saved != null || validation, options.seed(), options.shuffle());
    }

    private static void putPath(Map<String, String> map, String key, Path value) {
        if (value != null) map.put(key, absolute(value).toString());
    }
    static Path path(Map<String, String> values, String key, Path checkpoint) {
        String value = values.get(key);
        if (value == null) return null;
        if (value.startsWith("@/")) {
            if (checkpoint == null || !values.containsKey("studio.experiment.root")) throw new IllegalArgumentException("Portable path has no experiment anchor");
            Path root = checkpoint.toAbsolutePath().normalize().getParent().resolve(values.get("studio.experiment.root")).normalize();
            try { return Experiment.child(root, value.substring(2)); }
            catch (IOException failure) { throw new IllegalArgumentException(failure.getMessage(), failure); }
        }
        Path path = Path.of(value);
        if (!path.isAbsolute()) throw new IllegalArgumentException("Saved configuration path must be absolute: " + key);
        return path;
    }
    static RunCheckpoint load(Path file) throws IOException {
        var saved = StudioArtifact.loadSnapshot(file);
        Path best = path(saved.configuration(), "policy.best-checkpoint", file);
        if (best != null && saved.options().monitor().isPresent()) {
            var old = saved.options();
            saved = new RunCheckpoint(saved.model(), new io.github.pho001.synaptik.execution.run.RunOptions(old.epochs(),
                    java.util.Optional.of(old.monitor().orElseThrow().saveBest(best)), old.plateau(), old.accumulationSteps()),
                    saved.source(), saved.progress(), saved.metrics(), saved.validationSource(), saved.configuration());
        }
        return saved;
    }
    static Map<String, String> absoluteConfiguration(RunCheckpoint saved, Path source) {
        var values = new TreeMap<>(saved.configuration());
        for (String key : PATH_KEYS) { var path = path(saved.configuration(), key, source); if (path != null) values.put(key, path.toString()); }
        values.remove("studio.experiment.root"); values.remove("studio.experiment");
        return values;
    }
    static RunCheckpoint rebase(RunCheckpoint saved, Path source, Path destination) {
        if (!saved.configuration().containsKey("studio.experiment.root")) return saved;
        Path root = source.toAbsolutePath().getParent().resolve(saved.configuration().get("studio.experiment.root")).normalize();
        var values = new TreeMap<>(saved.configuration());
        values.put("studio.experiment.root", destination.toAbsolutePath().getParent().relativize(root).toString());
        return saved.withConfiguration(values);
    }
    static ExperimentData.Source source(CliOptions options, boolean validation) throws IOException {
        Path data = validation ? options.validationData() : options.data(), pipeline = validation ? options.validationPipeline() : options.pipeline();
        if (pipeline == null || options.run() == null) return new ExperimentData.Source(data, pipeline);
        var saved = savedSource(load(options.run()), options.run(), validation);
        return absolute(pipeline).equals(saved.pipeline()) ? saved : new ExperimentData.Source(data, pipeline);
    }

    static ExperimentData.Source savedSource(RunCheckpoint checkpoint, Path location, boolean validation) {
        String prefix = validation ? "validation." : "training.";
        return new ExperimentData.Source(path(checkpoint.configuration(), prefix + "data", location),
                path(checkpoint.configuration(), prefix + "pipeline", location), pipelineProperties(checkpoint, prefix));
    }

    private static Map<String, String> pipelineProperties(RunCheckpoint checkpoint, String prefix) {
        var frozen = new TreeMap<String, String>();
        checkpoint.configuration().forEach((key, value) -> {
            if (key.startsWith(prefix + "property.")) frozen.put(key.substring((prefix + "property.").length()), value);
        });
        return frozen;
    }
    private static Path absolute(Path path) { return path.toAbsolutePath().normalize(); }
}
