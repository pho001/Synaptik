package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Runs confirmed interactive predictions on the thread owning the compiled inference session. */
final class InteractiveInference {
    record Device(RuntimeConfiguration target, RuntimeOptimization.Settings settings, Map<String, String> profile) {}

    @FunctionalInterface interface Work<T> {
        T run(BooleanSupplier cancelled, Consumer<String> progress) throws IOException;
    }

    @FunctionalInterface interface Predict<T> {
        T run(InferenceSession session) throws IOException;
    }

    private InteractiveInference() {}

    static <T> T infer(ArtifactInspection.Opened opened, Device device, HostValue example, int batch, String source,
                       BooleanSupplier cancelled, Consumer<String> progress, Predict<T> predict) throws IOException {
        var model = opened.document().model();
        var path = opened.options().modelOrRun();
        var shapes = Workflow.checkPredictionInputs(model, List.of(example.descriptor()));
        var project = Experiment.find(path);
        Path cache = (project == null ? path.toAbsolutePath().getParent().resolve(".synaptik") : project.root())
                .resolve("optimization-profiles");
        var workload = new RuntimeOptimization.Workload(model, List.of(new TrainingBatch(List.of(example), batch)),
                false, 1, source);
        var selected = RuntimeOptimization.select(device.target(), device.settings(), workload,
                device.profile(), cache, cancelled, progress);
        ExperimentData.check(cancelled);
        progress.accept("Compiling prediction");
        try (var runtime = Runtimes.open(selected.selected())) {
            var builder = Execution.on(runtime).load(model);
            if (model.program().structuredInference().isEmpty()) builder.constrainShapes(shapes);
            try (var session = builder.compileInference()) {
                ExperimentData.check(cancelled);
                return predict.run(session);
            }
        }
    }

    static <T> T run(TuiConsole console, String title, Work<T> work) throws IOException {
        var cancelled = new AtomicBoolean();
        var progress = new AtomicReference<>("Preparing prediction");
        var result = new CompletableFuture<T>();
        Thread worker = Thread.ofPlatform().name("synaptik-interactive-prediction").start(() -> {
            try { result.complete(work.run(cancelled::get, progress::set)); }
            catch (Throwable failure) { result.completeExceptionally(failure); }
        });
        var previousGlobal = console.setGlobalActions(null);
        var previousLocal = console.setActions(null);
        try {
            while (!result.isDone()) {
                var size = console.size();
                console.render(TuiView.page(List.of(title, cancelled.get() ? "Cancelling; waiting for resources to close..." : progress.get()),
                        TuiShortcuts.of("Esc cancel"), "", 0, size.getColumns(), size.getRows()), null);
                if (TuiScreens.back(TuiScreens.read(console, 75))) cancelled.set(true);
            }
            if (cancelled.get()) return null;
            try { return result.join(); }
            catch (CompletionException exception) {
                Throwable failure = exception.getCause();
                if (failure instanceof CancellationException) return null;
                if (failure instanceof IOException io) throw io;
                if (failure instanceof RuntimeException runtime) throw runtime;
                if (failure instanceof Error error) throw error;
                throw new IOException("Prediction failed", failure);
            }
        } finally {
            cancelled.set(true);
            boolean interrupted = false;
            for (;;) {
                try { worker.join(); break; }
                catch (InterruptedException ignored) { interrupted = true; }
            }
            console.setActions(previousLocal);
            console.setGlobalActions(previousGlobal);
            if (interrupted) Thread.currentThread().interrupt();
        }
    }
}
