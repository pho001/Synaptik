package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;

/** One platform worker owns all file sources, compilation and native lifetimes. */
final class Workflow implements RunSession {
    private volatile CliOptions options;
    private final Thread worker;
    private TrainingRunner runner;
    private boolean stop;
    private boolean paused;
    private volatile boolean done;
    private volatile int exitCode;
    private volatile String status = "Initializing";
    private volatile List<String> details = List.of();
    private volatile RunSnapshot finalSnapshot;
    private volatile RunTrace trace;
    private final boolean confirmBeforeStart;
    private boolean confirmed;
    private volatile boolean ready;
    private volatile ArtifactInspection inspection;
    private volatile List<Path> protectedInputs = List.of();
    private volatile PredictionProgress prediction;
    private volatile List<RunExport> automaticExports = List.of();
    private volatile RunCheckpoint completedCheckpoint;
    private volatile java.util.Map<String, String> optimizationProfile = java.util.Map.of();
    private volatile String optimizationStatus = "Waiting for confirmed start";
    private io.github.pho001.synaptik.runtime.RuntimeConfiguration selectedRuntime;
    private boolean usingSavedProfile;
    private boolean optimizing;
    @Override public java.util.Map<String, String> optimizationProfile() { return optimizationProfile; }
    @Override public String optimizationStatus() { return optimizationStatus; }

    Workflow(CliOptions options) { this(options, false); }

    Workflow(CliOptions options, boolean confirmBeforeStart) {
        this.options = options;
        this.confirmBeforeStart = confirmBeforeStart;
        paused = options.startPaused();
        worker = Thread.ofPlatform().name("synaptik-owner").unstarted(this::execute);
    }
    @Override public void start() { worker.start(); }
    @Override public boolean done() { return done; }
    @Override public int exitCode() { return exitCode; }
    @Override public String status() { return status; }
    @Override public List<String> details() { return details; }
    @Override public List<RunTrace.PhaseStats> trace() { RunTrace current = trace; return current == null ? List.of() : current.snapshot(); }
    @Override public boolean ready() { return ready; }
    @Override public ArtifactInspection inspection() { return inspection; }
    @Override public PredictionProgress prediction() { return prediction; }
    @Override public List<RunExport> automaticExports() { return automaticExports; }
    @Override public RunCheckpoint completedCheckpoint() { return done ? completedCheckpoint : null; }
    @Override public void releaseCompletedCheckpoint() { completedCheckpoint = null; }
    @Override public synchronized void confirmStart() { if (ready) { confirmed = true; notifyAll(); } }
    @Override public synchronized CompletableFuture<StateSlice> readState(String name, long offset, int count) {
        if (runner == null || done)
            return CompletableFuture.failedFuture(new IllegalStateException("Live state unavailable; open a saved checkpoint after the run finishes"));
        return runner.readState(name, offset, count);
    }
    @Override public synchronized RunSnapshot snapshot() { return runner == null ? finalSnapshot : runner.snapshot(); }
    @Override public synchronized void pause() { paused = true; if (runner != null) runner.requestPause(); }
    @Override public synchronized void resume() { paused = false; if (runner != null) runner.resume(); }
    @Override public synchronized void stop() { stop = true; if (runner != null) runner.requestStop(); notifyAll(); }
    private synchronized void checkStopped() { if (stop) throw new CancellationException("Stopped"); }
    synchronized CompletableFuture<Path> save(char kind) {
        Path path = switch (kind) { case 'w' -> options.checkpoint(); case 'm' -> options.saveModel(); case 'i' -> options.saveInference(); default -> null; };
        if (path == null) return CompletableFuture.failedFuture(new IllegalStateException("No output path configured for " + kind));
        return save(kind, path, List.of());
    }

    @Override public synchronized CompletableFuture<Path> save(char kind, Path path, List<Path> otherTargets) {
        if (runner == null || done) return CompletableFuture.failedFuture(new IllegalStateException("Training is not accepting save commands"));
        if (kind != 'w' && kind != 'm' && kind != 'i')
            return CompletableFuture.failedFuture(new IllegalArgumentException("Unknown export kind"));
        var experiment = Experiment.find(options.modelOrRun());
        if (experiment != null && path.toAbsolutePath().normalize().startsWith(experiment.root()) && java.nio.file.Files.exists(path))
            return CompletableFuture.failedFuture(new IllegalArgumentException("Experiment files are immutable; choose a new snapshot name: " + path));
        var guards = new ArrayList<>(protectedInputs);
        guards.addAll(otherTargets);
        if (kind != 'w' && options.checkpoint() != null) guards.add(options.checkpoint());
        if (kind != 'm' && options.saveModel() != null) guards.add(options.saveModel());
        if (kind != 'i' && options.saveInference() != null) guards.add(options.saveInference());
        var saved = switch (kind) {
            case 'w' -> runner.saveRun(path, guards);
            case 'm' -> runner.saveModel(path, guards);
            default -> runner.saveInference(path, guards);
        };
        return kind != 'w' || experiment == null ? saved : saved.thenApply(destination -> {
            try {
                var checkpoint = StudioArtifact.loadSnapshot(destination);
                RunCheckpoints.save(destination, TrainingConfiguration.rebase(checkpoint, options.checkpoint(), destination));
                return destination;
            } catch (IOException failure) { throw new java.io.UncheckedIOException(failure); }
        });
    }
    @Override public void awaitCleanup() {
        boolean interrupted = false;
        for (;;) {
            try { worker.join(); break; }
            catch (InterruptedException failure) { interrupted = true; stop(); }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }
    private void execute() {
        try {
            options.validateOutputs(java.util.Set.of(), options.monitor());
            switch (options.command()) {
                case "train", "resume" -> train();
                case "predict" -> predict();
                case "inspect" -> inspect();
                case "preview" -> {
                    details = DataPreview.load(options.data(), options.pipeline(), options.model(), options.run(),
                            options.validationPreview(), options.seed(), options.shuffle(), options.view().limit()).lines();
                    status = "Preview complete (independent source; no native runtime opened)";
                }
                case "check" -> {
                    try (var prepared = RunPreparation.open(options)) { details = prepared.summary(); }
                    status = "Preflight complete (no native runtime opened)";
                }
                default -> throw new IllegalArgumentException("Unknown workflow");
            }
        } catch (CancellationException stopped) {
            if (optimizing) optimizationStatus = "Cancelled";
            status = "Stopped";
        } catch (IllegalArgumentException failure) {
            if (optimizing) optimizationStatus = "Failed: " + TuiView.diagnostic(failure);
            exitCode = 2;
            status = TuiView.diagnostic(failure);
        } catch (IOException | RuntimeException failure) {
            if (optimizing) optimizationStatus = "Failed: " + TuiView.diagnostic(failure);
            exitCode = 1;
            status = TuiView.diagnostic(failure);
        } catch (Error failure) {
            if (optimizing) optimizationStatus = "Failed: " + TuiView.diagnostic(failure);
            exitCode = 1;
            status = TuiView.diagnostic(failure);
            throw failure;
        } finally {
            synchronized (this) { runner = null; }
            done = true;
        }
    }
    private void train() throws IOException {
        trace = new RunTrace();
        try (var prepared = RunPreparation.open(options)) {
            options = prepared.options();
            details = targetDetails(prepared.summary());
            inspection = ArtifactInspection.from(prepared.model(), prepared.saved(),
                    options.run() == null ? options.model().toString() : options.run().toString());
            var guards = new ArrayList<>(prepared.protectedInputs());
            prepared.runOptions().monitor().flatMap(ValidationMonitor::bestCheckpoint).ifPresent(guards::add);
            protectedInputs = List.copyOf(guards);
            if (confirmBeforeStart) {
                synchronized (this) {
                    ready = true;
                    status = "Preflight ready — Enter starts native compilation; q cancels";
                    while (!confirmed && !stop) {
                        try { wait(); }
                        catch (InterruptedException interrupted) {
                            Thread.currentThread().interrupt();
                            throw new CancellationException("Stopped before compilation");
                        }
                    }
                    ready = false;
                    if (stop) throw new CancellationException("Stopped before compilation");
                }
            }
            optimize(prepared);
            status = "Compiling";
            try (var runtime = openRuntime(prepared);
                 var training = prepared.saved() != null
                         ? prepared.validation() == null
                             ? TrainingRunner.resume(runtime, prepared.saved(), prepared.source(), trace)
                             : TrainingRunner.resume(runtime, prepared.saved(), prepared.source(), prepared.validation(), trace)
                         : prepared.validation() == null
                             ? TrainingRunner.create(runtime, prepared.model(), prepared.source(), prepared.runOptions(), trace)
                             : TrainingRunner.create(runtime, prepared.model(), prepared.source(), prepared.validation(), prepared.runOptions(), trace)) {
                var configuration = new java.util.TreeMap<>(prepared.configuration());
                configuration.keySet().removeIf(key -> key.startsWith("optimization."));
                if (optimizationProfile.containsKey("execution.transition.status")) configuration.keySet().removeIf(key -> key.startsWith("execution.transition."));
                configuration.putAll(optimizationProfile);
                training.configuration(configuration);
                synchronized (this) {
                    runner = training;
                    if (paused) training.requestPause();
                    if (stop) training.requestStop();
                }
                status = "Training";
                try {
                    training.run();
                    finalSnapshot = training.snapshot();
                    completedCheckpoint = training.checkpoint();
                    status = finalSnapshot.phase().toString();
                    var autoProtected = new java.util.HashSet<>(prepared.protectedInputs());
                    autoProtected.remove(options.run()); // A saved best policy may replace its own resume input.
                    options.validateOutputs(autoProtected, prepared.runOptions().monitor().orElse(null));
                    var exports = new ArrayList<String>(details);
                    var experiment = Experiment.find(options.modelOrRun());
                    if (options.checkpoint() != null) {
                        Path destination = experiment == null ? options.checkpoint()
                                : SnapshotFiles.suggest(experiment.phase(options.modelOrRun()), SnapshotFiles.epochs(completedCheckpoint));
                        var checkpoint = TrainingConfiguration.rebase(completedCheckpoint, options.checkpoint(), destination);
                        automaticSave('w', destination, () -> {
                            if (experiment == null) RunCheckpoints.save(destination, checkpoint);
                            else SnapshotFiles.saveNew(destination, checkpoint);
                        });
                        exports.add("Saved run: " + destination);
                    }
                    if (options.saveModel() != null) {
                        automaticSave('m', options.saveModel(), () -> saveModelExport(experiment, options.saveModel(), completedCheckpoint.model()));
                        exports.add("Saved model: " + options.saveModel());
                    }
                    if (options.saveInference() != null) {
                        automaticSave('i', options.saveInference(),
                                () -> saveModelExport(experiment, options.saveInference(), completedCheckpoint.model().inferenceOnly()));
                        exports.add("Saved inference: " + options.saveInference());
                    }
                    details = List.copyOf(exports);
                } finally {
                    finalSnapshot = training.snapshot();
                    synchronized (this) { runner = null; }
                }
            }
        }
    }
    private static void saveModelExport(Experiment experiment, Path path, ModelArtifact model) throws IOException {
        if (experiment != null && path.toAbsolutePath().normalize().startsWith(experiment.root()))
            SnapshotFiles.saveNewModel(path, model);
        else Artifacts.save(path, model);
    }

    private void predict() throws IOException {
        checkStopped();
        trace = new RunTrace();
        details = targetDetails(List.of());
        var opened = ArtifactInspection.open(options.model());
        Path artifact = opened.options().modelOrRun();
        options.validateOutputs(java.util.Set.of(artifact), null);
        options = options.withArtifact(artifact, null);
        ModelArtifact model = opened.document().model();
        inspection = ArtifactInspection.from(model, null, artifact.toString());
        try (var source = BatchFiles.open(options.data())) {
            prediction = new PredictionProgress(0, source.batchesPerEpoch(), 0, source.examplesPerEpoch(), false);
            checkStopped();
            var signatures = source.inputSignatures();
            var shapes = checkPredictionSignatures(model, signatures);
            optimize(null);
            status = "Compiling prediction";
            try (var runtime = openRuntime(null)) {
                var builder = Execution.on(runtime, trace.context()).load(model).shapes(shapes);
                if (signatures.size() > 1) builder.polymorphic();
                try (var session = builder.compileInference()) {
                    if (!session.isPolymorphic() && !source.inputDescriptors().equals(session.inputDescriptors())) {
                        throw new IllegalArgumentException("Prediction data must exactly match inference inputs (no labels or conversions)");
                    }
                    status = "Predicting";
                    long batchCount = source.batchesPerEpoch();
                    long exampleCount = source.examplesPerEpoch();
                    Iterator<TrainingBatch> iterator = new Iterator<>() {
                        long emitted;
                        long examples;
                        @Override public boolean hasNext() { checkStopped(); return emitted < batchCount; }
                        @Override public TrainingBatch next() {
                            if (!hasNext()) throw new NoSuchElementException();
                            try {
                                TrainingBatch input = source.peek();
                                if (input == null) throw new IOException("Unexpected dataset boundary");
                                var result = new TrainingBatch(session.run(input.inputs()), input.examples());
                                source.advance();
                                emitted++;
                                examples = Math.addExact(examples, input.examples());
                                prediction = new PredictionProgress(emitted, batchCount, examples, exampleCount, false);
                                status = "Predicting batch " + emitted + "/" + batchCount;
                                checkStopped();
                                return result;
                            } catch (IOException failure) { throw new UncheckedIOException(failure); }
                        }
                    };
                    try {
                        if (session.isPolymorphic()) {
                            BatchFiles.writeVariable(options.output(), batchCount, () -> iterator);
                        } else {
                            var output = new Iterator<TrainingBatch>() {
                                TrainingBatch first = iterator.next();
                                @Override public boolean hasNext() { return first != null || iterator.hasNext(); }
                                @Override public TrainingBatch next() {
                                    if (first == null) return iterator.next();
                                    TrainingBatch result = first;
                                    first = null;
                                    return result;
                                }
                            };
                            var outputSignature = output.first.inputs().stream().map(HostValue::descriptor).toList();
                            BatchFiles.write(options.output(), outputSignature, batchCount, () -> output);
                        }
                    } catch (UncheckedIOException failure) {
                        throw failure.getCause();
                    }
                    var evaluated = prediction;
                    prediction = new PredictionProgress(evaluated.completedBatches(), evaluated.batches(), evaluated.completedExamples(), evaluated.examples(), true);
                    status = "Prediction complete";
                    var completed = new ArrayList<>(details);
                    completed.add("Saved predictions: " + options.output());
                    details = List.copyOf(completed);
                }
            }
        }
    }

    @Override public CliOptions admittedOptions() { return options; }

    static ShapeBindings checkPredictionSignatures(ModelArtifact model, List<List<TensorDescriptor>> signatures) {
        if (signatures.size() == 1) return checkPredictionInputs(model, signatures.getFirst());
        for (var signature : signatures) checkPredictionInputs(model, signature);
        return new ShapeBindings(model.program().dimensions());
    }

    static ShapeBindings checkPredictionInputs(ModelArtifact model, List<TensorDescriptor> actual) {
        var program = model.program();
        var structured = program.structuredInference().orElse(null);
        List<TensorDescriptor> expected;
        if (structured == null) {
            expected = ArtifactInspection.publicInputs(program.inference());
        } else {
            var root = structured.root();
            if (root.inputs().stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor))
                    || root.outputs().stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor))) {
                throw new IllegalArgumentException("Studio batch files require dense tensor ports. Use Java runValues for composite inputs or results.");
            }
            expected = root.inputs().stream().map(port -> ((ValueType.Tensor) port.type()).descriptor()).toList();
        }
        try {
            var shapes = ShapeBindings.infer(expected, actual, new ShapeBindings(program.dimensions()));
            if (structured == null && !GraphSpecializer.requiresRuntime(program.inference().graph())) inferenceGraph(model, shapes);
            return shapes;
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IllegalArgumentException("Prediction data must match inference inputs"
                    + " | Expected " + expected + " | Data " + actual + " | " + failure.getMessage(), failure);
        }
    }

    static List<TensorDescriptor> inferenceInputs(ModelArtifact model) {
        return ArtifactInspection.publicInputs(inferenceGraph(model));
    }

    static StatefulGraph inferenceGraph(ModelArtifact model) {
        return inferenceGraph(model, new ShapeBindings(model.program().dimensions()));
    }

    static StatefulGraph inferenceGraph(ModelArtifact model, ShapeBindings bindings) {
        var inference = model.program().inference();
        var graph = GraphSpecializer.specialize(inference.graph(), bindings);
        return new StatefulGraph(graph, inference.schema(), inference.bindings(), inference.forwardOutputCount());
    }

    @FunctionalInterface private interface SaveAction { void save() throws IOException; }
    private void automaticSave(char kind, Path destination, SaveAction action) throws IOException {
        var event = new RunExport(automaticExports.size(), kind, destination, RunExport.Status.PENDING, "Saving at end of run");
        var records = new ArrayList<>(automaticExports);
        records.add(event);
        automaticExports = List.copyOf(records);
        try {
            action.save();
            records.set(records.size() - 1, event.complete(destination));
        } catch (IOException | RuntimeException | Error failure) {
            records.set(records.size() - 1, event.fail(failure));
            throw failure;
        } finally { automaticExports = List.copyOf(records); }
    }

    private List<String> targetDetails(List<String> summary) {
        var lines = new ArrayList<>(summary);
        var target = options.runtimeOptions();
        lines.add("Compiler: " + target.provider().toUpperCase(java.util.Locale.ROOT));
        lines.add("Device type: " + target.deviceType().toUpperCase(java.util.Locale.ROOT));
        lines.add("Device ordinal: " + target.deviceOrdinal());
        if (target.deviceType().equals("metal")) lines.add(CliOptions.METAL_WARNING);
        if (!target.options().isEmpty()) lines.add(target.provider() + " options: " + new java.util.TreeMap<>(target.options()));
        return List.copyOf(lines);
    }

    /** Called only on the worker: UI surfaces receive detached native device metadata, never its owner. */
    private void optimize(RunPreparation prepared) throws IOException {
        optimizing = true;
        var base = details;
        var request = usingSavedProfile ? options.withOptimization(new io.github.pho001.synaptik.execution.RuntimeOptimization.Settings(
                options.optimization().autotuning(), options.optimization().budgetSeconds(), true), java.util.Map.of(), true) : options;
        var result = TuiOptimization.select(request, prepared, () -> { synchronized (this) { return stop; } }, message -> {
            optimizationStatus = message; status = message;
            var lines = new ArrayList<>(base); lines.add("Optimization status: " + message); details = List.copyOf(lines);
        });
        checkStopped(); selectedRuntime = result.selected(); optimizationProfile = result.configuration(); usingSavedProfile = result.cached();
        optimizationStatus = result.cached() ? "Using saved profile" : "Complete";
        var lines = new ArrayList<>(base); lines.addAll(result.describe());
        lines.addAll(io.github.pho001.synaptik.execution.RuntimeTransition.describe(optimizationProfile));
        int count = Integer.parseInt(optimizationProfile.getOrDefault("optimization.candidate.count", "0"));
        if (count > 0) lines.add("Candidate comparison:");
        for (int i = 0; i < count; i++) {
            String prefix = "optimization.candidate." + i + ".";
            lines.add(optimizationProfile.get(prefix + "target") + ": " + optimizationProfile.get(prefix + "status")
                    + (optimizationProfile.containsKey(prefix + "median-ns") ? " | " + String.format(java.util.Locale.ROOT, "%.3f ms", Long.parseLong(optimizationProfile.get(prefix + "median-ns")) / 1e6) : ""));
        }
        details = List.copyOf(lines);
        optimizing = false;
    }
    private DeviceRuntime openRuntime(RunPreparation prepared) throws IOException {
        DeviceRuntime runtime;
        try { runtime = Runtimes.open(selectedRuntime == null ? options.runtimeOptions() : selectedRuntime, trace.context()); }
        catch (RuntimeException | LinkageError unavailable) {
            if (prepared != null && prepared.saved() != null) throw new IllegalArgumentException(
                    "Saved profile unavailable. Use Change execution settings or Rebenchmark / retune before resuming. "
                            + TuiView.diagnostic(unavailable), unavailable);
            boolean automatic = options.runtimeOptions().provider().equals("auto") || java.util.Set.of("auto", "gpu").contains(options.runtimeOptions().deviceType());
            if (!usingSavedProfile || !automatic) throw unavailable;
            optimizationStatus = "Saved device unavailable; rebenchmarking";
            optimize(prepared);
            runtime = Runtimes.open(selectedRuntime, trace.context());
        }
        var lines = new ArrayList<>(details);
        lines.add("Actual backend/device: " + runtime.device());
        details = List.copyOf(lines);
        return runtime;
    }
    private void inspect() throws IOException {
        ArtifactInspection document = ArtifactInspection.load(options.model(), options.run());
        checkStopped();
        inspection = document;
        var lines = new ArrayList<>(document.summary());
        ViewOptions view = options.view();
        if (view.state() != null) {
            var entry = document.model().state().schema().entry(view.state());
            long offset = view.index() == null ? view.offset() : TensorValues.offset(entry.descriptor(), view.index());
            long total = entry.descriptor().shape().elementCount();
            if (offset > total) throw new IllegalArgumentException("State offset exceeds tensor size");
            int count = (int) Math.min(view.limit(), total - offset);
            lines.addAll(TensorValues.lines(StateSlice.from(document.model().state(), entry.name(), offset, count)));
        } else if (view.region() != null || view.node() >= 0) {
            var region = TuiScreens.findRegion(document, view.region() == null ? "inference" : view.region());
            lines.addAll(view.node() < 0 ? document.regionDetails(region) : document.nodeDetails(region, view.node()));
            for (var child : document.children(region)) lines.add("Child region: " + child.path());
        } else {
            var entries = document.states(view.filter(), view.dtype(), view.role());
            int from = (int) Math.min(view.offset(), entries.size());
            int end = Math.min(entries.size(), from + view.limit());
            lines.add("State results " + from + ".." + end + " of " + entries.size() + " (--offset/--limit page)");
            for (int i = from; i < end; i++) {
                var entry = entries.get(i);
                lines.add(entry.name() + " " + entry.role() + " " + entry.descriptor());
            }
            for (var root : document.roots()) lines.add("IR region: " + root.path());
        }
        details = List.copyOf(lines);
        status = "Inspection complete (no native runtime opened)";
    }
}
