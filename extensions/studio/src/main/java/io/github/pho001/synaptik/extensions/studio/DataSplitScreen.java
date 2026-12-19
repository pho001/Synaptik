package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.data.sampling.SplitOrder;
import io.github.pho001.synaptik.execution.run.data.DataSplits;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/** Review of new physical files, cancellable publication and a durable completion receipt. */
final class DataSplitScreen {
    record Result(Path training, Path validation, boolean pipeline, List<String> receipt) {}
    private DataSplitScreen() {}
    static Result show(TuiConsole console, TuiForm form) throws IOException {
        boolean pipeline = !form.fieldValue("pipeline").isBlank();
        String source = form.fieldValue(pipeline ? "pipeline" : "data");
        if (source.isBlank()) throw new IllegalArgumentException("Choose a training source first");
        Path input = Path.of(source).toAbsolutePath();
        if (!pipeline && java.nio.file.Files.isRegularFile(TextSequences.vocabularyFor(input)))
            throw new IllegalArgumentException("Use Prepare text sequences / Validation by word (%) to split text before generating overlapping windows.");
        var fields = List.of(new LineEditor("20"), new LineEditor("0"),
                new LineEditor(input.resolveSibling("split-80-20").toString()), new LineEditor(""));
        var labels = List.of("Validation %", "Split seed", "New directory", "Sample axes per input (blank = detect)");
        boolean random = true;
        int selected = 0;
        String notice = "Original files are preserved. Split raw independent samples before augmentation.";
        var viewport = new TuiViewport();
        for (;;) {
            var inputs = new ArrayList<InspectorContent.Item>();
            int selectedItem = -1;
            for (int i = 0; i < fields.size(); i++) if (!pipeline || i != 3) {
                if (i == selected) selectedItem = inputs.size();
                inputs.add(new InspectorContent.Input(labels.get(i), fields.get(i).value(), i == selected ? fields.get(i).cursorCells() : -1));
            }
            if (selected == 4) selectedItem = inputs.size();
            inputs.add(new InspectorContent.Input("Order", (random ? "Random independent samples" : "Ordered: validation is the final segment") + " [Space]", -1));
            var content = new InspectorContent.Builder().section("Actions", List.of(new InspectorContent.Action("review", "Review new files")))
                    .section("Split settings", inputs)
                    .section("New data files", List.of(new InspectorContent.Field("Source", input.toString()),
                            new InspectorContent.Note("Creates new training and validation files. Original files are preserved."),
                            new InspectorContent.Note("Grouped data needs sets prepared by group. Ordered mode reserves the final segment for validation."))).build();
            var size = console.size(); int width = Math.max(0, size.getColumns() - 1), height = Math.max(0, size.getRows() - 3);
            String target = selected == 5 ? "section/Actions/0" : "section/Split settings/" + selectedItem;
            var rendered = content.render(Math.max(1, width), new java.util.BitSet(), -1, true, target);
            for (var entry : rendered.targets()) if (entry.key().equals(target)) viewport.reveal(entry.line(), height);
            viewport.clamp(rendered.lines().size(), height);
            var lines = new ArrayList<org.jline.utils.AttributedString>();
            lines.add(StudioView.styled("DATA / Create physical training and validation sets", width, TuiTheme.Role.ACCENT));
            for (int row = viewport.top(); row < rendered.lines().size() && row - viewport.top() < height; row++) lines.add(rendered.lines().get(row).columnSubSequence(0, width));
            while (lines.size() < size.getRows() - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.SURFACE));
            lines.add(TuiTheme.status(TuiView.clip(notice, width), width)); lines.add(TuiTheme.EMPTY);
            while (lines.size() > Math.max(0, size.getRows())) lines.removeLast();
            console.render(new TuiFrame(lines, TuiShortcuts.of("Enter commit/review", "Up/Down field", "F2 directory", "Space order", "Esc cancel"), "Create data sets"), null);
            var key = TuiScreens.read(console, 100);
            if (key.kind() == TuiConsole.Kind.ESCAPE || key.kind() == TuiConsole.Kind.EOF) return null;
            if (key.kind() == TuiConsole.Kind.UP || key.kind() == TuiConsole.Kind.DOWN) {
                int delta = key.kind() == TuiConsole.Kind.UP ? -1 : 1;
                do { selected = Math.floorMod(selected + delta, 6); } while (pipeline && selected == 3);
            } else if (key.kind() == TuiConsole.Kind.F2 && selected == 2) {
                var path = TuiFiles.choose(console, fields.get(2).value(), true); if (path != null) fields.get(2).set(path.toString());
            } else if (key.kind() == TuiConsole.Kind.ENTER && selected == 5) {
                try {
                    var axes = fields.get(3).value().isBlank() ? List.<Integer>of() : java.util.Arrays.stream(fields.get(3).value().split(",")).map(String::trim).map(Integer::parseInt).toList();
                    var request = new DataSplits.Request(input, pipeline, Path.of(fields.get(2).value()), Double.parseDouble(fields.getFirst().value()) / 100,
                            Long.parseLong(fields.get(1).value()), random ? SplitOrder.RANDOM : SplitOrder.ORDERED, axes);
                    var plan = TuiScreens.load(console, "Inspect split source and count samples", () -> DataSplits.plan(request));
                    if (plan == null) continue;
                    var review = new ArrayList<String>();
                    review.add("NEW FILES / " + plan.trainingSamples() + " training + " + plan.validationSamples() + " validation samples");
                    review.add("Training: " + plan.training()); review.add("Validation: " + plan.validation());
                    review.add(pipeline ? "Copies raw sample files, manifests and pipeline configuration to train/ and validation/." : "Creates two native batch files; rebatches individual samples with the original tensor signature.");
                    review.add("Source bytes: " + plan.sourceBytes() + " | additional output space required");
                    review.add("Originals remain unchanged. Resume will reopen these same output files without splitting again.");
                    if (pipeline) review.add("Training keeps its augmentation. Validation disables random horizontal image flips.");
                    if (!plan.sampleAxes().isEmpty()) review.add("Sample axes: " + plan.sampleAxes() + " | fixed batch size " + plan.batchSize() + " | counts rounded to whole batches");
                    TuiScreens.text(console, "REVIEW NEW DATA FILES", review);
                    var choice = TuiScreens.choose(console, "Create these new data files?", List.of("Create data sets", "Back to split settings"), value -> value);
                    if (!"Create data sets".equals(choice)) continue;
                    var created = create(console, plan);
                    if (created == null) { notice = "Cancelled. No output data sets were published."; continue; }
                    return new Result(created.training(), created.validation(), created.pipeline(), List.of(
                            "Created " + created.files() + " new files. Original source preserved.",
                            "Training (" + created.trainingSamples() + " samples): " + created.training(),
                            "Validation (" + created.validationSamples() + " samples): " + created.validation(),
                            "Resume reuses this split; no new data files are created."));
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | IllegalArgumentException failure) { notice = TuiView.diagnostic(failure); }
            } else if (key.kind() == TuiConsole.Kind.ENTER) {
                do { selected = (selected + 1) % 6; } while (pipeline && selected == 3);
            } else if (selected == 4 && key.kind() == TuiConsole.Kind.CHARACTER && key.character() == ' ') random = !random;
            else if (selected < 4) fields.get(selected).handle(key);
        }
    }
    private static DataSplits.Result create(TuiConsole console, DataSplits.Plan plan) throws IOException {
        var cancelled = new AtomicBoolean();
        var progress = new AtomicReference<>(new DataSplits.Progress(0, plan.samples(), "Checking source identity"));
        var future = new CompletableFuture<DataSplits.Result>();
        Thread worker = Thread.ofPlatform().name("synaptik-data-split").start(() -> {
            try { future.complete(DataSplits.create(plan, cancelled::get, progress::set)); }
            catch (Throwable failure) { future.completeExceptionally(failure); }
        });
        var view = new ContentView();
        TuiNavigation.Jump jump = null; boolean interrupted = false;
        try {
            while (!future.isDone()) {
                var size = console.size(); var current = progress.get();
                var content = new InspectorContent.Builder().section("Progress", List.of(
                        new InspectorContent.Field("Stage", current.message()),
                        new InspectorContent.Field("Samples", current.completed() + " / " + current.total()),
                        new InspectorContent.Field("Destination", plan.request().destination().toString()),
                        new InspectorContent.Note(cancelled.get() ? "Cancelling and removing incomplete files..." : "Original files are preserved."))).build();
                console.render(view.frame("CREATING NEW DATA FILES", "", content, TuiShortcuts.of("Esc cancel"),
                        "New sets become available together after completion", size.getColumns(), size.getRows()), null);
                try {
                    var key = console.readKey(75);
                    if (TuiScreens.back(key)) cancelled.set(true);
                    if (key.kind() == TuiConsole.Kind.INTERRUPT || console.interruptionRequested()) { interrupted = true; cancelled.set(true); }
                } catch (TuiNavigation.Jump requested) { jump = requested; cancelled.set(true); }
            }
            if (interrupted) throw new TuiScreens.Interrupted();
            // A completed atomic publication wins a late cancellation. Return its receipt to the caller.
            try { return future.join(); }
            catch (CancellationException failure) { if (jump != null) throw jump; return null; }
            catch (CompletionException failure) {
                if (jump != null) throw jump;
                if (failure.getCause() instanceof CancellationException) return null;
                if (failure.getCause() instanceof IOException io) throw io;
                if (failure.getCause() instanceof RuntimeException runtime) throw runtime;
                if (failure.getCause() instanceof Error error) throw error;
                throw new IOException("Data split failed", failure.getCause());
            }
        } finally {
            cancelled.set(true);
            boolean restore = false;
            for (;;) try { worker.join(); break; } catch (InterruptedException ignored) { restore = true; }
            if (restore) Thread.currentThread().interrupt();
        }
    }
}
