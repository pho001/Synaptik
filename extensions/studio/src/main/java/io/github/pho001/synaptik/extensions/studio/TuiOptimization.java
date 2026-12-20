package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.profiling.RuntimeTransition;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.function.*;

/** Source sampling and terminal progress around the public measured-selection API. */
final class TuiOptimization {
    private TuiOptimization() {}
    static RuntimeOptimization.Result select(CliOptions options, RunPreparation prepared,
                                              BooleanSupplier cancelled, Consumer<String> progress) throws IOException {
        return select(options, prepared, null, cancelled, progress);
    }

    static RuntimeOptimization.Result select(CliOptions options, RunPreparation prepared, ModelArtifact predictionModel,
                                              BooleanSupplier cancelled, Consumer<String> progress) throws IOException {
        var workload = workload(options, prepared, predictionModel, cancelled);
        var experiment = Experiment.find(options.modelOrRun());
        Path cache = (experiment == null ? options.modelOrRun().toAbsolutePath().getParent().resolve(".synaptik") : experiment.root()).resolve("optimization-profiles");
        boolean resume = prepared != null && prepared.saved() != null;
        var result = resume && !options.runtimeExplicit() && !options.optimizationExplicit()
                ? RuntimeOptimization.restore(options.runtimeOptions(), options.optimization(), workload, options.optimizationProfile())
                : RuntimeOptimization.select(options.runtimeOptions(), options.optimization(), workload,
                    options.optimizationProfile(), cache, cancelled, progress);
        if (resume) {
            var saved = prepared.saved();
            var configuration = new TreeMap<>(result.configuration());
            saved.configuration().forEach((key, value) -> { if (key.startsWith("execution.transition.")) configuration.put(key, value); });
            var previous = RuntimeOptimization.savedSelection(saved.configuration()).orElseGet(() ->
                    TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", options.run().toString()), saved).runtimeOptions());
            if (!previous.equals(result.selected())) {
                var checked = RuntimeTransition.verify(previous, result.selected(), workload, cancelled, progress);
                configuration.keySet().removeIf(key -> key.startsWith("execution.transition."));
                configuration.putAll(checked.configuration());
                configuration.put("execution.transition.completed-batches", Long.toString(saved.progress().completedBatches()));
                configuration.put("execution.transition.checked-at", java.time.Instant.now().toString());
            }
            result = new RuntimeOptimization.Result(result.profile(), configuration, result.cached());
        }
        return result;
    }

    static List<String> describeTransition(Map<String, String> configuration) {
        var saved = RuntimeTransition.savedResult(configuration);
        if (saved.isEmpty()) return List.of();
        var result = saved.orElseThrow();
        var lines = new ArrayList<String>();
        lines.add("Backend transition:");
        lines.add("Verification: " + switch (result.status()) {
            case VERIFIED -> "Verified against previous backend";
            case REFERENCE_UNAVAILABLE -> "Target verified; reference unavailable";
        });
        if (configuration.containsKey("execution.transition.checked-at")) lines.add("Checked at: " + configuration.get("execution.transition.checked-at"));
        if (configuration.containsKey("execution.transition.completed-batches")) lines.add("After training batches: " + configuration.get("execution.transition.completed-batches"));
        for (String target : List.of("previous", "selected")) {
            String prefix = "execution.transition." + target + ".";
            lines.add((target.equals("previous") ? "Previous target: " : "New target: ")
                    + configuration.get(prefix + "provider") + " / " + configuration.get(prefix + "device") + " / device " + configuration.get(prefix + "ordinal"));
            var options = new TreeMap<String, String>();
            configuration.forEach((key, value) -> { if (key.startsWith(prefix + "option.")) options.put(key.substring((prefix + "option.").length()), value); });
            lines.add((target.equals("previous") ? "Previous parameters: " : "New parameters: ") + (options.isEmpty() ? "Compiler defaults" : options));
        }
        result.maximumAbsoluteError().ifPresent(error -> lines.add("Maximum absolute error: " + error));
        result.referenceFailure().ifPresent(reason -> lines.add("Reference unavailable: " + reason));
        lines.add("Probe: Private optimizer updates; original checkpoint and data cursors unchanged");
        lines.add("Tolerances: " + configuration.get("execution.transition.tolerances"));
        return List.copyOf(lines);
    }

    static List<String> describe(RuntimeOptimization.Profile profile, String status, boolean previous) {
        var lines = new ArrayList<String>();
        lines.add("Optimization status: " + status);
        if (profile == null) return lines;
        lines.add(previous ? "Previous profile:" : "Selected profile:");
        lines.add("Compiler: " + profile.selected().provider().toUpperCase(Locale.ROOT));
        lines.add("Device: " + profile.deviceName());
        lines.add("Profile: " + profile.name());
        var parameters = profile.selected().options();
        lines.add("Parameters: " + (parameters.isEmpty() ? "Compiler defaults" : new TreeMap<>(parameters)));
        var median = profile.medianBatchNanos();
        lines.add("Measured batch time: " + (median.isPresent() ? milliseconds(median.getAsLong()) : "Not measured (explicit target)"));
        lines.add("Preparation / warmup: " + String.format(Locale.ROOT, "%.3f s", profile.preparationNanos() / 1e9));
        return lines;
    }

    static void appendCandidates(List<String> lines, RuntimeOptimization.Profile profile, boolean showParameters) {
        if (profile == null || profile.attempts().isEmpty()) return;
        lines.add("Candidate comparison:");
        for (var attempt : profile.attempts()) {
            String status = switch (attempt.outcome()) {
                case MEASURED -> "Measured";
                case SKIPPED -> "Skipped: " + attempt.details();
                case UNAVAILABLE -> "Unavailable: " + attempt.details();
            };
            var median = attempt.medianBatchNanos();
            lines.add(attempt.target() + ": " + status + (median.isPresent() ? " | " + milliseconds(median.getAsLong()) : ""));
            if (showParameters && !attempt.parameters().isEmpty()) lines.add("Parameters: " + attempt.parameters());
        }
    }

    private static String milliseconds(long nanos) { return String.format(Locale.ROOT, "%.3f ms", nanos / 1e6); }

    private static RuntimeOptimization.Workload workload(CliOptions options, RunPreparation prepared,
                                                         ModelArtifact predictionModel, BooleanSupplier cancelled) throws IOException {
        ModelArtifact model;
        List<TrainingBatch> batches;
        List<TrainingBatch> validationBatches = List.of();
        String identity;
        if (prepared != null) {
            model = prepared.model();
            try (var opened = TrainingConfiguration.open(options, prepared.saved(), false)) {
                identity = opened.source().snapshot().identity(); batches = sample(opened.source(), cancelled, true);
            }
            if (prepared.validation() != null) try (var opened = TrainingConfiguration.open(options, prepared.saved(), true)) {
                identity += "/validation=" + opened.source().snapshot().identity(); validationBatches = sample(opened.source(), cancelled, true);
            }
        } else {
            model = predictionModel == null ? StudioArtifact.loadModel(options.model()) : predictionModel;
            try (var source = BatchFiles.open(options.data())) {
                identity = source.snapshot().identity(); batches = sample(source, cancelled, false);
            }
        }
        return new RuntimeOptimization.Workload(model, batches, prepared != null,
                prepared == null ? 1 : prepared.runOptions().accumulationSteps(), identity, validationBatches);
    }
    private static List<TrainingBatch> sample(BatchSource source, BooleanSupplier cancelled, boolean requireAllSignatures)
            throws IOException {
        var signatures = source.inputSignatures();
        // Prediction preflights all signatures separately; selection only measures a bounded sample.
        int sampleLimit = Math.min(signatures.size(), 64);
        var found = new HashSet<List<io.github.pho001.synaptik.tensor.TensorDescriptor>>();
        var batches = new ArrayList<TrainingBatch>();
        for (long i = 0; i < Math.min(source.batchesPerEpoch(), 256)
                && (requireAllSignatures ? !found.containsAll(signatures) : batches.size() < sampleLimit); i++) {
            if (cancelled.getAsBoolean()) throw new CancellationException("Optimization cancelled");
            var batch = source.peek(); if (batch == null) break;
            var signature = batch.inputs().stream().map(io.github.pho001.synaptik.execution.HostValue::descriptor).toList();
            if (found.add(signature)) batches.add(batch);
            source.advance();
        }
        if (requireAllSignatures && !found.containsAll(signatures))
            throw new IllegalArgumentException("Optimization needs a representative batch for every input signature (sampling limit: 256 batches)");
        return List.copyOf(batches);
    }
    static RuntimeOptimization.Result show(TuiConsole console, CliOptions options, boolean prediction, Consumer<String> observation) throws IOException {
        var cancelled = new AtomicBoolean(); var status = new AtomicReference<>("Checking optimization workload");
        var future = new CompletableFuture<RuntimeOptimization.Result>();
        var worker = Thread.ofPlatform().name("synaptik-optimization").start(() -> {
            try {
                if (prediction) future.complete(select(options, null, cancelled::get, status::set));
                else try (var prepared = RunPreparation.open(options)) { future.complete(select(prepared.options(), prepared, cancelled::get, status::set)); }
            } catch (Throwable failure) { future.completeExceptionally(failure); }
        });
        try {
            while (!future.isDone()) {
                observation.accept(status.get());
                var size = console.size();
                console.render(TuiView.page(List.of("DEVICE / Optimization", cancelled.get() ? "Cancelling; waiting for compiler cleanup..." : status.get(),
                        "", "Model weights, optimizer state and training cursors are unchanged.",
                        "The tuning budget limits additional profile searches.",
                        "Compatibility probes and an active compilation finish first."),
                        TuiShortcuts.of("Esc cancel", "Ctrl-C interrupt"), "Measuring a private model copy", 0, size.getColumns(), size.getRows()), null);
                var key = TuiScreens.read(console, 75);
                if (TuiScreens.back(key)) cancelled.set(true);
            }
            if (cancelled.get()) { observation.accept("Cancelled; previous profile retained"); return null; }
            try { return future.join(); }
            catch (CompletionException failure) {
                observation.accept("Failed: " + TuiView.diagnostic(failure.getCause()));
                if (failure.getCause() instanceof IOException io) throw io;
                if (failure.getCause() instanceof RuntimeException runtime) throw runtime;
                if (failure.getCause() instanceof Error error) throw error;
                throw new IOException(failure.getCause());
            }
        } finally {
            cancelled.set(true); boolean interrupted = false;
            while (worker.isAlive()) try { worker.join(); } catch (InterruptedException failure) { interrupted = true; }
            if (interrupted) Thread.currentThread().interrupt();
        }
    }
}
