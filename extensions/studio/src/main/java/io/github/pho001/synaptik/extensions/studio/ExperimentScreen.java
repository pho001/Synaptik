package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Reviews file creation, reports copy progress, and waits for cancellation cleanup. */
final class ExperimentScreen {
    private record Admission(ExperimentData.Plan plan) {}
    @FunctionalInterface interface Copy<T> { T run(BooleanSupplier cancelled, Consumer<ExperimentData.Progress> progress) throws IOException; }
    private ExperimentScreen() {}

    static Experiment create(TuiConsole console, ModelInspector model, ExperimentData.Source training, ExperimentData.Source validation) throws IOException {
        String name = model.options().modelOrRun().getFileName().toString().replaceFirst("\\.[^.]+$", "");
        Path initial = model.options().modelOrRun().toAbsolutePath().resolveSibling(name + "-experiment");
        String value = TuiScreens.prompt(console, "New experiment directory / model name", initial.toString(), true);
        if (value == null) return null;
        if (value.isBlank()) throw new IllegalArgumentException("Choose a new experiment directory");
        Path target = Path.of(value).toAbsolutePath().normalize();
        var plan = training.present() ? TuiScreens.load(console, "Inspect files for the experiment", () -> ExperimentData.plan(training, validation, target.resolve("data/v001"))) : null;
        if (training.present() && plan == null) return null;
        var content = new InspectorContent.Builder().section("New experiment files", List.of(
                new InspectorContent.Field("Directory", target.toString()),
                new InspectorContent.Field("Baseline model", "model.synmodel"),
                new InspectorContent.Field("Prepared data", plan == null ? "Not connected; attach data later" : plan.files() + " source files / " + plan.bytes() + " bytes copied into data/v001"),
                new InspectorContent.Note("Original files remain unchanged. Snapshot names include UTC date/time and completed epochs."),
                new InspectorContent.Note("The active snapshot changes only after you choose to use a training result."))).build();
        if (!review(console, "CREATE EXPERIMENT / new files", content, "Create experiment")) return null;
        return copy(console, "PREPARING EXPERIMENT FILES", target, (cancelled, progress) ->
                Experiment.create(target, model.document(), model.options().modelOrRun(), plan, cancelled, progress));
    }
    static CliOptions prepare(TuiConsole console, Experiment experiment, CliOptions options) throws IOException {
        var admission = TuiScreens.load(console, "Inspect experiment data version", () -> new Admission(experiment.dataPlan(options)));
        return admission == null ? null : prepareKnown(console, experiment, options, admission.plan());
    }
    static CliOptions prepareKnown(TuiConsole console, Experiment experiment, CliOptions options, ExperimentData.Plan plan) throws IOException {
        if (plan != null) {
            var content = new InspectorContent.Builder().section("New data version", List.of(
                    new InspectorContent.Field("Destination", plan.destination().toString()),
                    new InspectorContent.Field("Files", Integer.toString(plan.files())), new InspectorContent.Field("Source bytes", Long.toString(plan.bytes())),
                    new InspectorContent.Note("Copies training and optional validation sources, pipeline settings and vocabulary. Original files remain unchanged."),
                    new InspectorContent.Note("This phase and its Resume checkpoints will reuse this exact prepared version."))).build();
            if (!review(console, "PREPARE EXPERIMENT DATA / new files", content, "Copy data and check plan")) return null;
        }
        return copy(console, "PREPARING EXPERIMENT DATA", plan == null ? experiment.root() : plan.destination(),
                (cancelled, progress) -> experiment.attach(options, plan, cancelled, progress));
    }
    static boolean review(TuiConsole console, String title, InspectorContent details, String action) throws IOException {
        var sections = new java.util.ArrayList<>(details.sections());
        sections.addFirst(new InspectorContent.Section("Actions", List.of(new InspectorContent.Action("confirm", action), new InspectorContent.Action("cancel", "Back"))));
        var content = new InspectorContent(sections); var view = new ContentView(); boolean first = true;
        for (;;) {
            var size = console.size();
            if (first) { view.selectAction(content, "confirm", size.getColumns() - 1); first = false; }
            console.render(view.frame(title, "", content, TuiShortcuts.of("Enter select", "Up/Down choose", "Esc back"),
                    "Review the new files before creating them", size.getColumns(), size.getRows()), null);
            var key = TuiScreens.read(console, 100); if (TuiScreens.back(key)) return false;
            var selected = view.handle(key, content, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
            if (selected != null) return selected.equals("confirm");
        }
    }
    static <T> T copy(TuiConsole console, String title, Path destination, Copy<T> operation) throws IOException {
        return prepareFiles(console, title, destination, "Bytes copied", operation);
    }
    static <T> T prepareFiles(TuiConsole console, String title, Path destination, String counter, Copy<T> operation) throws IOException {
        var cancelled = new AtomicBoolean();
        var progress = new AtomicReference<>(new ExperimentData.Progress(0, 0, "Preparing files"));
        var result = new CompletableFuture<T>();
        var worker = Thread.ofPlatform().name("synaptik-experiment-files").start(() -> {
            try { result.complete(operation.run(cancelled::get, progress::set)); }
            catch (Throwable failure) { result.completeExceptionally(failure); }
        });
        var view = new ContentView(); TuiNavigation.Jump jump = null; boolean interrupted = false;
        try {
            while (!result.isDone()) {
                var size = console.size(); var current = progress.get();
                var content = new InspectorContent.Builder().section("File preparation", List.of(
                        new InspectorContent.Field("Stage", current.message()), new InspectorContent.Field(counter, current.bytes() + " / " + current.total()),
                        new InspectorContent.Field("Destination", destination.toString()),
                        new InspectorContent.Note(cancelled.get() ? "Cancelling and removing incomplete files..." : "Original data and existing snapshots remain unchanged."))).build();
                console.render(view.frame(title, "", content, TuiShortcuts.of("Esc cancel"), "New files are published after successful verification", size.getColumns(), size.getRows()), null);
                try {
                    var key = console.readKey(75);
                    if (TuiScreens.back(key)) cancelled.set(true);
                    if (key.kind() == TuiConsole.Kind.INTERRUPT || console.interruptionRequested()) { interrupted = true; cancelled.set(true); }
                } catch (TuiNavigation.Jump requested) { jump = requested; cancelled.set(true); }
            }
            if (interrupted) throw new TuiScreens.Interrupted();
            try { return result.join(); }
            catch (CompletionException | CancellationException failure) {
                if (jump != null) throw jump;
                Throwable cause = failure instanceof CompletionException ? failure.getCause() : failure;
                if (cause instanceof CancellationException) return null;
                if (cause instanceof IOException io) throw io;
                if (cause instanceof RuntimeException runtime) throw runtime;
                if (cause instanceof Error error) throw error;
                throw new IOException("File preparation failed", cause);
            }
        } finally {
            cancelled.set(true); boolean restore = false;
            for (;;) try { worker.join(); break; } catch (InterruptedException ignored) { restore = true; }
            if (restore) Thread.currentThread().interrupt();
        }
    }
}
