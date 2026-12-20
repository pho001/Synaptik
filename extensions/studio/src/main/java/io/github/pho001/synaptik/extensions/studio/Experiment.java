package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.run.RunFiles;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.UUID;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** A portable experiment directory. Native model/checkpoint codecs remain authoritative. */
final class Experiment {
    static final String FILE = "experiment.properties", PHASE = "phase.properties";
    private final Path root;
    Experiment(Path root) { this.root = root.toAbsolutePath().normalize(); }
    Path root() { return root; }
    String name() { return root.getFileName().toString(); }
    Path baseline() { return root.resolve("model.synmodel"); }
    Path active() throws IOException { return child(root, readProperties(root.resolve(FILE)).getProperty("active", "model.synmodel")); }
    static Experiment find(Path artifact) {
        if (artifact == null) return null;
        for (Path path = artifact.toAbsolutePath().normalize().getParent(); path != null; path = path.getParent())
            if (Files.isRegularFile(path.resolve(FILE))) return new Experiment(path);
        return null;
    }
    static Path open(Path path) throws IOException {
        path = path.toAbsolutePath().normalize();
        if (Files.isDirectory(path)) path = path.resolve(FILE);
        if (!path.getFileName().toString().equals(FILE)) return path;
        var properties = readProperties(path);
        if (!properties.getProperty("studio.experiment", "").equals("1")) throw new IOException("Not a Studio experiment");
        return child(path.getParent(), properties.getProperty("active", "model.synmodel"));
    }
    static Experiment create(Path destination, ArtifactInspection document, Path origin,
                             ExperimentData.Plan data, BooleanSupplier cancelled, Consumer<ExperimentData.Progress> progress) throws IOException {
        destination = destination.toAbsolutePath().normalize();
        if (Files.exists(destination)) throw new IOException("Choose a new experiment directory: " + destination);
        Files.createDirectories(destination.getParent());
        Path staging = Files.createTempDirectory(destination.getParent(), ".preparing-experiment-");
        try {
            var experiment = new Experiment(staging);
            ExperimentData.check(cancelled);
            Artifacts.save(experiment.baseline(), document.model().withoutRunSection());
            var properties = new Properties(); properties.setProperty("studio.experiment", "1");
            properties.setProperty("id", UUID.randomUUID().toString()); properties.setProperty("name", destination.getFileName().toString());
            properties.setProperty("active", "model.synmodel");
            writeProperties(staging.resolve(FILE), properties, false);
            ExperimentData.Version version = null;
            if (data != null) version = ExperimentData.create(new ExperimentData.Plan(data.training(), data.validation(), staging.resolve("data/v001"),
                    data.bytes(), data.files(), data.trainingIdentity(), data.validationIdentity()), cancelled, progress);
            if (version != null) validateImportedData(version, document);
            if (document.run() != null || version != null) {
                Path phase = experiment.initialPhase();
                experiment.ensurePhase(phase);
                if (version != null) experiment.setDataset(phase, version);
                if (document.run() != null) {
                    var values = new java.util.TreeMap<>(TrainingConfiguration.absoluteConfiguration(document.run(), origin));
                    values.put("studio.configuration", "1");
                    if (version != null) replaceSources(values, version);
                    var run = document.run();
                    var monitor = run.options().monitor().orElse(null);
                    if (monitor != null && monitor.bestCheckpoint().isPresent()) {
                        var best = phase.resolve("best.synmodel");
                        run = run.withOptions(run.options().monitor(monitor.saveBest(best)));
                        values.put("policy.best-checkpoint", best.toString());
                    }
                    Path snapshot = SnapshotFiles.suggest(phase, SnapshotFiles.epochs(run));
                    var portable = RunFiles.rebase(run, origin, snapshot)
                            .withConfiguration(experiment.decorate(values, snapshot, phase));
                    SnapshotFiles.saveNew(snapshot, portable);
                    properties.setProperty("active", staging.relativize(snapshot).toString());
                    writeProperties(staging.resolve(FILE), properties, true);
                }
            }
            ExperimentData.check(cancelled);
            Files.move(staging, destination);
            return new Experiment(destination);
        } finally { removeTree(staging); }
    }
    Path initialPhase() throws IOException {
        return root.resolve("snapshots/initial-training");
    }
    private void ensurePhase(Path directory) throws IOException {
        if (!Files.isRegularFile(directory.resolve(PHASE))) {
            Files.createDirectories(directory);
            var p = new Properties(); p.setProperty("kind", "initial-training"); p.setProperty("model", relative(baseline()));
            writeProperties(directory.resolve(PHASE), p, false);
        }
    }
    private Properties phaseProperties(Path directory) throws IOException {
        if (Files.isRegularFile(directory.resolve(PHASE))) return readProperties(directory.resolve(PHASE));
        var p = new Properties(); p.setProperty("kind", "initial-training"); p.setProperty("model", relative(baseline())); return p;
    }
    CliOptions modelOptions(CliOptions options) throws IOException {
        Path phase = options.model().toAbsolutePath().getParent();
        if (!Files.isRegularFile(phase.resolve(PHASE))) phase = root.resolve("snapshots/initial-training");
        if (!Files.isRegularFile(phase.resolve(PHASE))) return options;
        var properties = readProperties(phase.resolve(PHASE));
        if (!properties.containsKey("dataset")) return options;
        var version = ExperimentData.load(child(root, properties.getProperty("dataset")));
        return options.withSources(version.training().data(), version.training().pipeline(), version.validation().data(), version.validation().pipeline());
    }
    Path phase(Path artifact) throws IOException {
        for (Path p = artifact.toAbsolutePath().normalize().getParent(); p != null && p.startsWith(root) && !p.equals(root); p = p.getParent())
            if (Files.isRegularFile(p.resolve(PHASE))) return p;
        return initialPhase();
    }
    Path createFineTuning(Path parent, io.github.pho001.synaptik.artifact.ModelArtifact model, boolean reset) throws IOException {
        if (!parent.toAbsolutePath().normalize().startsWith(root)) throw new IllegalArgumentException("Import the source snapshot into this experiment first");
        Path directory; int number = 1;
        do { directory = root.resolve("snapshots/fine-tuning-" + String.format(java.util.Locale.ROOT, "%03d", number++)); } while (Files.exists(directory));
        Files.createDirectories(directory.getParent());
        Path staging = Files.createTempDirectory(directory.getParent(), ".preparing-phase-");
        try {
            var selected = reset ? model.resetTrainingState() : model.withoutRunSection();
            var training = selected.program().training().orElseThrow(() -> new IllegalArgumentException("Fine-tuning requires a training-capable model"));
            if (!reset && training.accumulationClear().isPresent()
                    && io.github.pho001.synaptik.training.AccumulationState.from(selected.state(), training.optimizer()).pendingBatches() != 0)
                throw new IllegalArgumentException("Finish the gradient accumulation window or reset optimizer state before fine-tuning");
            Artifacts.save(staging.resolve("model.synmodel"), selected);
            var p = new Properties(); p.setProperty("kind", "fine-tuning"); p.setProperty("parent", relative(parent));
            p.setProperty("optimizer", reset ? "reset" : "preserve"); p.setProperty("model", relative(directory.resolve("model.synmodel")));
            writeProperties(staging.resolve(PHASE), p, false);
            Files.move(staging, directory); return directory;
        } finally { removeTree(staging); }
    }
    boolean preservesOptimizer(Path model) throws IOException {
        var phase = phaseProperties(phase(model));
        return "fine-tuning".equals(phase.getProperty("kind"))
                && "preserve".equals(phase.getProperty("optimizer"))
                && model.toAbsolutePath().normalize().equals(child(root, phase.getProperty("model")));
    }

    ExperimentData.Plan dataPlan(CliOptions options) throws IOException {
        Path phase = phase(options.modelOrRun());
        var p = phaseProperties(phase);
        if (p.containsKey("dataset")) {
            var existing = ExperimentData.load(child(root, p.getProperty("dataset")));
            if (!same(existing.training(), options.data(), options.pipeline()) || !same(existing.validation(), options.validationData(), options.validationPipeline()))
                throw new IllegalArgumentException("This phase uses fixed data " + existing.name() + ". Choose Fine-tune with new data to change datasets.");
            verify(existing);
            return null;
        }
        return newDataPlan(options, p.containsKey("parent") ? child(root, p.getProperty("parent")) : null);
    }
    ExperimentData.Plan newDataPlan(CliOptions options, Path parent) throws IOException {
        if (parent != null) verifyVocabulary(parent, options);
        Path directory; int number = 1;
        do { directory = root.resolve("data/v" + String.format(java.util.Locale.ROOT, "%03d", number++)); } while (Files.exists(directory));
        return ExperimentData.plan(TrainingConfiguration.source(options, false), TrainingConfiguration.source(options, true), directory);
    }
    CliOptions attach(CliOptions options, ExperimentData.Plan copy, BooleanSupplier cancelled, Consumer<ExperimentData.Progress> progress) throws IOException {
        Path phase = phase(options.modelOrRun());
        ensurePhase(phase);
        ExperimentData.Version version;
        if (copy != null) { version = ExperimentData.create(copy, cancelled, progress); setDataset(phase, version); }
        else version = ExperimentData.load(child(root, readProperties(phase.resolve(PHASE)).getProperty("dataset")));
        return options.withSources(version.training().data(), version.training().pipeline(), version.validation().data(), version.validation().pipeline())
                .withCheckpoint(SnapshotFiles.suggest(phase, options.epochs()));
    }
    void use(Path artifact) throws IOException {
        if (!contains(artifact)) throw new IOException("Choose a snapshot inside this experiment: " + root);
        if (!Files.isRegularFile(artifact)) throw new IOException("Saved snapshot is unavailable: " + artifact);
        var p = readProperties(root.resolve(FILE));
        p.setProperty("active", root.toRealPath().relativize(artifact.toRealPath()).toString());
        writeProperties(root.resolve(FILE), p, true);
    }

    boolean contains(Path artifact) throws IOException {
        Path path = artifact.toAbsolutePath().normalize();
        var owner = find(path);
        return owner != null && Files.isSameFile(owner.root, root) && canonicalTarget(path).startsWith(root.toRealPath());
    }
    void validateOutputs(CliOptions options, io.github.pho001.synaptik.execution.run.ValidationMonitor monitor) throws IOException {
        var realRoot = root.toRealPath();
        for (Path destination : new Path[] {options.checkpoint(), options.saveModel(), options.saveInference(), options.output()})
            if (destination != null && Files.exists(destination) && destination.toRealPath().startsWith(realRoot))
                throw new IllegalArgumentException("Experiment files are immutable; choose a new output path: " + destination);
        if (monitor != null && monitor.bestCheckpoint().isPresent()) {
            Path best = monitor.bestCheckpoint().orElseThrow();
            if (Files.exists(best)) {
                Path actual = best.toRealPath();
                if (actual.startsWith(realRoot) && !actual.equals(canonicalTarget(phase(options.modelOrRun()).resolve("best.synmodel"))))
                    throw new IllegalArgumentException("Best-checkpoint output would replace an experiment file: " + best);
            }
        }
    }
    List<String> describe(Path artifact) throws IOException {
        var result = new java.util.ArrayList<String>(); result.add("Experiment: " + name());
        Path directory = artifact.getParent();
        if (directory != null && Files.isRegularFile(directory.resolve(PHASE))) {
            var p = readProperties(directory.resolve(PHASE));
            result.add("Phase: " + directory.getFileName());
            if (p.containsKey("parent")) result.add("Starting snapshot: " + p.getProperty("parent"));
            if (p.containsKey("dataset")) result.add("Dataset: " + p.getProperty("dataset"));
            if (p.containsKey("optimizer")) result.add("Optimizer state: " + p.getProperty("optimizer"));
        }
        return result;
    }
    static final String ROOT_KEY = "studio.experiment.root";

    static void validatePaths(Map<String, String> configuration, Path document) throws IOException {
        if (!configuration.containsKey(ROOT_KEY)) return;
        Path root = RunFiles.resolvePath(configuration, ROOT_KEY, document);
        for (String key : TrainingConfiguration.PATH_KEYS) {
            String value = configuration.get(key);
            if (value != null && value.startsWith("@/")
                    && !RunFiles.resolvePath(configuration, key, document).startsWith(root))
                throw new IOException("Run path escapes its experiment root: " + key);
        }
    }

    private static String reference(Path directory, Path target) {
        return "@/" + directory.relativize(target).toString().replace(directory.getFileSystem().getSeparator(), "/");
    }

    Map<String, String> decorate(Map<String, String> configuration, Path destination, Path phase) throws IOException {
        var values = new java.util.TreeMap<>(configuration);
        Path realRoot = root.toRealPath();
        Path base = canonicalTarget(destination.toAbsolutePath().normalize().getParent());
        values.put("studio.experiment", "1");
        values.put(ROOT_KEY, reference(base, realRoot));
        values.put("experiment.id", readProperties(root.resolve(FILE)).getProperty("id"));
        values.put("experiment.phase", relative(phase));
        var p = phaseProperties(phase);
        for (String key : List.of("kind", "parent", "dataset", "optimizer")) if (p.containsKey(key)) values.put("experiment." + key, p.getProperty(key));
        for (String key : TrainingConfiguration.PATH_KEYS) {
            String value = values.get(key);
            if (value != null && !value.startsWith("@/")) {
                Path path = canonicalTarget(Path.of(value).toAbsolutePath().normalize());
                if (path.startsWith(realRoot)) values.put(key, reference(base, path));
            }
        }
        return Map.copyOf(values);
    }
    private void setDataset(Path phase, ExperimentData.Version version) throws IOException {
        var p = readProperties(phase.resolve(PHASE)); p.setProperty("dataset", relative(version.directory())); writeProperties(phase.resolve(PHASE), p, true);
    }
    private static boolean same(ExperimentData.Source source, Path data, Path pipeline) {
        return java.util.Objects.equals(absolute(source.data()), absolute(data)) && java.util.Objects.equals(absolute(source.pipeline()), absolute(pipeline));
    }
    private static void verify(ExperimentData.Version version) throws IOException {
        var p = readProperties(version.directory().resolve("dataset.properties"));
        if (!version.training().identity().equals(p.getProperty("training.identity"))
                || !version.validation().identity().equals(p.getProperty("validation.identity", ""))
                || !version.training().recipe().equals(p.getProperty("training.recipe", ""))
                || !version.validation().recipe().equals(p.getProperty("validation.recipe", ""))) throw new IOException("Prepared experiment data changed: " + version.directory());
    }
    private static void validateImportedData(ExperimentData.Version version, ArtifactInspection document) throws IOException {
        try (var source = DataSources.open(version.training().data(), version.training().pipeline(), true, 0, false)) {
            RunPreparation.checkInputs(document.model(), source.source(), false);
            if (document.run() != null) source.source().validateRestore(document.run().source());
        }
        if (document.run() != null && document.run().validationSource().isPresent() != version.validation().present())
            throw new IllegalArgumentException("A checkpoint import requires its original validation set. Use fine-tuning to change validation data.");
        if (version.validation().present()) try (var source = DataSources.open(version.validation().data(), version.validation().pipeline(), true, 0, false)) {
            RunPreparation.checkInputs(document.model(), source.source(), true);
            if (document.run() != null) source.source().validateRestore(document.run().validationSource().orElseThrow());
        }
    }
    private static void verifyVocabulary(Path parent, CliOptions next) throws IOException {
        var old = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", parent.toString()));
        TextSequences.verifySharedVocabulary(old.data(), next.data());
        if (next.pipeline() == null) return;
        if (old.pipeline() == null) return;
        var previous = TrainingConfiguration.source(old, false).config();
        var current = TrainingConfiguration.source(next, false).config();
        if (!previous.configuration().get("reader").equals("text") || !current.configuration().get("reader").equals("text")) return;
        Path oldVocabulary = previous.configurationPath().getParent().resolve(previous.configuration().get("text.vocabulary")).normalize();
        Path newVocabulary = current.configurationPath().getParent().resolve(current.configuration().get("text.vocabulary")).normalize();
        if (Files.mismatch(oldVocabulary, newVocabulary) != -1) throw new IllegalArgumentException("Fine-tuning text vocabulary differs from the parent model. Token IDs must keep the same embedding mapping.");
    }
    static void replaceSources(Map<String, String> values, ExperimentData.Version version) throws IOException {
        for (String role : List.of("training", "validation")) {
            values.keySet().removeIf(key -> key.startsWith(role + "."));
            var source = role.equals("training") ? version.training() : version.validation();
            if (source.data() != null) values.put(role + ".data", source.data().toString());
            if (source.pipeline() != null) TrainingConfiguration.putPipeline(values, role + ".", source.config());
        }
    }
    private static Path canonicalTarget(Path path) throws IOException {
        try {
            return path.toRealPath();
        } catch (NoSuchFileException missing) {
            var parent = path.getParent();
            if (parent == null) throw missing;
            return canonicalTarget(parent).resolve(path.getFileName());
        }
    }

    private String relative(Path path) { path = path.toAbsolutePath().normalize(); if (!path.startsWith(root)) throw new IllegalArgumentException("Path is outside experiment: " + path); return root.relativize(path).toString(); }
    private static Path absolute(Path path) { return path == null ? null : path.toAbsolutePath().normalize(); }
    static Path child(Path root, String value) throws IOException {
        if (value == null || Path.of(value).isAbsolute()) throw new IOException("Expected a relative experiment path");
        Path result = root.toAbsolutePath().normalize().resolve(value).normalize();
        if (!result.startsWith(root.toAbsolutePath().normalize())) throw new IOException("Experiment path escapes its directory");
        return result;
    }
    static Properties readProperties(Path path) throws IOException {
        if (Files.size(path) > 1024 * 1024) throw new IOException("Experiment metadata exceeds size limit");
        var p = new Properties(); try (var reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) { p.load(reader); } return p;
    }
    static void writeProperties(Path path, Properties p, boolean replace) throws IOException {
        Files.createDirectories(path.toAbsolutePath().getParent());
        Path staging = Files.createTempFile(path.toAbsolutePath().getParent(), ".metadata-", ".tmp");
        try {
            try (var writer = Files.newBufferedWriter(staging, StandardCharsets.UTF_8)) { p.store(writer, "Studio experiment"); }
            if (replace) Files.move(staging, path, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            else Files.move(staging, path);
        } finally { Files.deleteIfExists(staging); }
    }
    static void removeTree(Path path) throws IOException {
        if (!Files.exists(path)) return;
        try (var files = Files.walk(path)) { for (Path p : files.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(p); }
    }
}
