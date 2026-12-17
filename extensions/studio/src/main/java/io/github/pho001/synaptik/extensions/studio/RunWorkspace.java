package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.RunPhase;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Locale;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** One detached live/final presentation. It retains no run session, source or native resources. */
final class RunWorkspace {
    private boolean resultAvailable;
    private boolean managed;
    void managed(boolean value) { managed = value; }
    boolean managed() { return managed; }
    void resultAvailable(boolean value) { resultAvailable = value; }
    boolean resultAvailable() { return resultAvailable; }
    enum Tab { OVERVIEW, METRICS, TRACE, SAVES, OUTPUT, SETUP, RESULT }
    private CliOptions options;
    private final List<Tab> tabs;
    private final EnumMap<Tab, ContentView> documents = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, TuiViewport> positions = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, String> queries = new EnumMap<>(Tab.class);
    private Tab tab = Tab.OVERVIEW;
    private boolean startSelected;
    private int lastWidth = 80;
    private RunController.View view;

    RunWorkspace(CliOptions options) {
        this.options = options;
        tabs = prediction() ? List.of(Tab.OVERVIEW, Tab.TRACE, Tab.OUTPUT, Tab.SETUP)
                : List.of(Tab.OVERVIEW, Tab.METRICS, Tab.TRACE, Tab.SAVES, Tab.SETUP, Tab.RESULT);
    }
    void update(RunController.View value) { view = value; if (!value.ready()) startSelected = false; }
    RunController.View view() { return view; }
    CliOptions options() { return options; }
    void admittedOptions(CliOptions value) { if (value != null) options = value; }
    boolean prediction() { return options.command().equals("predict"); }
    boolean canPause() { return hasTrainingPhase(RunPhase.RUNNING); }
    boolean canContinue() { return hasTrainingPhase(RunPhase.PAUSED); }
    boolean canSaveTraining() { return canPause() || canContinue(); }
    private boolean hasTrainingPhase(RunPhase phase) {
        return !prediction() && !view.done() && !view.ready() && view.snapshot() != null && view.snapshot().phase() == phase;
    }
    boolean loadedCheckpoint() { return !prediction() && options.run() != null; }
    String startLabel() { return loadedCheckpoint() ? "Resume from training snapshot" : "Start after preflight"; }
    Tab tab() { return tab; }
    void showProgress() { tab = Tab.OVERVIEW; queries.remove(tab); positions.remove(tab); documents.remove(tab); startSelected = false; }
    void showResult() { tab = prediction() ? Tab.OUTPUT : Tab.RESULT; }
    List<Tab> tabs() { return tabs; }
    String selectedAction(int width) { return documentView().selectedAction(RunContent.of(this, width), width); }
    String query() { return queries.getOrDefault(tab, ""); }
    void search(String value) { queries.put(tab, value); positions.remove(tab); documentView().search(value); }
    boolean outputReady() { return prediction() && view.done() && view.exitCode() == 0 && view.prediction() != null && view.prediction().published(); }
    Path savedSnapshot() {
        for (int i = view.automaticExports().size() - 1; i >= 0; i--) {
            var item = view.automaticExports().get(i);
            if (item.kind() == 'w' && item.status() == RunExport.Status.SAVED) return item.destination();
        }
        for (int i = view.exports().size() - 1; i >= 0; i--) {
            var item = view.exports().get(i);
            if (item.kind() == 'w' && item.status() == RunExport.Status.SAVED) return item.destination();
        }
        return null;
    }
    Path resumePath() { Path saved = savedSnapshot(); return saved == null ? options.run() : saved; }
    static int contentHeight(int rows) { return Math.max(0, rows - 6); }

    private String controls(boolean live) {
        if (!live) return prediction() ? "v Preview output | n Configure prediction"
                : (savedSnapshot() == null ? "" : "w Save snapshot copy | ") + "r Restore checkpoint | n New training";
        if (view.done()) return prediction() ? "v Preview output | e Configure prediction"
                : (resultAvailable ? "a Review training result | " : "") + (loadedCheckpoint() ? "c Resume training snapshot | " : "")
                    + (savedSnapshot() == null ? "" : "w Save snapshot copy | ")
                    + (loadedCheckpoint() ? "e Next plan" : "e Continue from checkpoint | 4 Checkpoints");
        if (view.ready()) return "Enter " + startLabel() + " | s Cancel execution | Esc Overview";
        if (prediction()) return "s Stop prediction | v Output after completion";
        if (view.snapshot() == null) return "Preparing training | s Stop | e Next plan";
        return (view.snapshot().phase() == RunPhase.PAUSED ? "r Resume paused run" : "p Pause")
                + " | w Save snapshot | s Stop | e Next plan";
    }
    String name() { return prediction() ? "Prediction" : options.command().equals("resume") ? "Restored training run" : "Training run"; }
    String lifecycle() {
        if (view.exitCode() != 0) return "FAILED | exit " + view.exitCode() + " | " + view.status();
        if (view.done()) return (view.snapshot() != null && !prediction() ? view.snapshot().phase()
                : view.prediction() != null && view.prediction().published() ? "COMPLETED" : view.status()) + " | resources closed";
        if (view.ready()) return "PREFLIGHT READY | waiting to start";
        if (!prediction() && view.snapshot() != null) return view.snapshot().phase() + " | " + view.snapshot().metrics().stage();
        return view.status();
    }
    void handle(TuiConsole.Key key, int height, int width) {
        if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.BACK_TAB)
            tab = tabs.get(Math.floorMod(tabs.indexOf(tab) + (key.kind() == TuiConsole.Kind.TAB ? 1 : -1), tabs.size()));
        else if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() >= '1' && key.character() < '1' + tabs.size())
            tab = tabs.get(key.character() - '1');
        else documentView().handle(key, RunContent.of(this, width), width, height);
    }
    List<String> content(int width) {
        var result = rawContent(width);
        String needle = query().toLowerCase(Locale.ROOT);
        return needle.isEmpty() ? result : result.stream().filter(line -> line.toLowerCase(Locale.ROOT).contains(needle)).toList();
    }
    List<String> rawContent(int width) {
        return switch (tab) {
            case OVERVIEW -> overview(width);
            case METRICS -> view.snapshot() == null ? List.of("Metrics become available after training initialization.")
                    : TuiView.report(view.snapshot());
            case TRACE -> trace();
            case SAVES -> saves();
            case OUTPUT -> output();
            case SETUP -> setup();
            case RESULT -> view.done() ? overview(width) : List.of("Training result becomes available after the run finishes.");
        };
    }
    private List<String> overview(int width) {
        var lines = new ArrayList<String>();
        lines.add((loadedCheckpoint() ? "Loaded checkpoint: " : "Model: ") + options.modelOrRun());
        lines.add(prediction() ? "Inputs: " + options.data() : "Training source: " + (options.pipeline() == null ? options.data() : options.pipeline()));
        if (!prediction() && view.done()) lines.add(savedSnapshot() == null
                ? "No snapshot was saved for this run. Save during training or configure an end-of-run checkpoint."
                : "Latest saved snapshot: " + savedSnapshot());
        lines.add("");
        if (prediction()) {
            var progress = view.prediction();
            if (progress == null) lines.add(view.done() ? "No prediction batch was evaluated." : "Opening model and input batches...");
            else {
                lines.add("Evaluated batches " + progress.completedBatches() + "/" + progress.batches());
                lines.add(bar(progress.completedBatches(), progress.batches(), width));
                lines.add("Evaluated examples " + progress.completedExamples() + "/" + progress.examples());
                lines.add(progress.published() ? "Complete output file written." : "The complete output file has not been confirmed.");
            }
            lines.add(""); lines.add("Output: " + options.output());
            lines.add(outputReady() ? "v previews the saved predictions." : "Output preview is available after successful completion.");
        } else {
            var snapshot = view.snapshot();
            if (snapshot == null) {
                lines.add(view.done() ? "Closed before training telemetry became available."
                        : view.ready() ? "Setup checked. Enter starts native compilation. Esc opens Overview." : "Preparing sources and training program...");
                lines.add("Use Execution plan for preflight details and the selected device.");
            } else {
                long epochs = snapshot.options().epochs();
                lines.add("Epoch " + (snapshot.epoch() >= epochs ? epochs : snapshot.epoch() + 1) + "/" + epochs);
                long completed = snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
                lines.add("Completed epochs: " + completed + " | remaining: " + Math.max(0, epochs - completed));
                lines.add("Training batch progress " + snapshot.position() + "/" + snapshot.batchesPerEpoch());
                lines.add(bar(snapshot.position(), snapshot.batchesPerEpoch(), width));
                var progress = snapshot.progress();
                lines.add("Committed totals: " + progress.completedBatches() + " batches | " + progress.completedExamples() + " examples");
                snapshot.metrics().validation().ifPresent(validation -> {
                    lines.add("Validation batch progress " + validation.position() + "/" + validation.batchesPerEpoch());
                    lines.add(bar(validation.position(), validation.batchesPerEpoch(), width));
                });
                lines.add("");
                lines.addAll(LossChart.render(snapshot, width));
                lines.add("");
                metrics(lines, "Weighted training", snapshot.metrics().training());
                snapshot.metrics().validation().ifPresent(validation -> metrics(lines, "Weighted validation", validation.metrics()));
                lines.add("Last raw batch loss (diagnostic): " + (progress.lastLoss().isPresent() ? number(progress.lastLoss().getAsDouble()) : "-"));
                double seconds = progress.activeNanos() / 1e9;
                lines.add("Active " + number(seconds) + " s | training examples/s " + (seconds == 0 ? "-" : number(progress.completedExamples() / seconds)));
                snapshot.metrics().learningRate().ifPresent(rate -> lines.add("Next learning rate: " + number(rate.rate())));
                snapshot.metrics().accumulation().ifPresent(accumulation -> lines.add("Accumulation: " + accumulation.pendingBatches()
                        + " pending microbatches | " + accumulation.optimizerUpdates() + " optimizer updates"));
                snapshot.failure().ifPresent(failure -> lines.add("Failure: " + failure));
            }
        }
        return List.copyOf(lines);
    }
    private static void metrics(List<String> lines, String title, MetricProgress progress) {
        if (progress.totals().isEmpty()) return;
        lines.add(title + ":");
        for (var metric : progress.totals()) lines.add("  " + metric.name() + " = "
                + (metric.value().isPresent() ? number(metric.value().getAsDouble()) : "-") + " | count " + metric.count());
    }
    private List<String> trace() {
        var lines = new ArrayList<String>();
        lines.add("Phase durations overlap; they do not add up to wall time.");
        lines.add("Phase                         calls          ms        bytes     hits    fails  rejects");
        for (var phase : view.trace()) lines.add(String.format(Locale.ROOT, "%-28s %6d %11s %12d %8d %8d %8d",
                phase.phase(), phase.count(), number(phase.elapsedNanos() / 1e6), phase.bytes(), phase.cacheHits(), phase.failures(), phase.rejections()));
        if (view.trace().isEmpty()) lines.add("No phase timing has been published yet.");
        return List.copyOf(lines);
    }
    private List<String> saves() {
        var lines = new ArrayList<String>();
        lines.add("Interactive exports | pending: " + view.pendingExports() + " | most recent 64 requests");
        for (var item : view.exports()) receipt(lines, item);
        if (view.exports().isEmpty()) lines.add("No interactive exports requested.");
        lines.add(""); lines.add("Automatic end-of-run targets:");
        target(lines, "Training snapshot", options.checkpoint()); target(lines, "Model file", options.saveModel()); target(lines, "Inference", options.saveInference());
        if (options.checkpoint() == null && options.saveModel() == null && options.saveInference() == null) lines.add("None configured.");
        for (var item : view.automaticExports()) receipt(lines, item);
        var monitor = view.snapshot() == null ? options.monitor() : view.snapshot().options().monitor().orElse(null);
        if (monitor != null && monitor.bestCheckpoint().isPresent())
            lines.add("Best-checkpoint policy target: " + monitor.bestCheckpoint().orElseThrow() + " (decisions shown in Metrics)");
        lines.add(""); lines.add("PENDING is a request. SAVED confirms the owner's successful reply.");
        lines.add("Use a training snapshot (.synmodel) for Resume: model/embeddings, optimizer, progress, data/pipeline configuration and runtime.");
        lines.add(!view.done() ? "w saves a full training snapshot at a safe batch boundary; training can continue."
                : savedSnapshot() == null ? "No saved snapshot is available to copy."
                : "w saves a copy of the latest confirmed snapshot; it does not recreate unsaved training state.");
        return List.copyOf(lines);
    }
    private static void receipt(List<String> lines, RunExport item) {
        lines.add("[" + item.status() + "] " + RunController.exportName(item.kind()) + " -> " + item.destination());
        lines.add("  " + item.message());
    }
    private static void target(List<String> lines, String name, Path path) { if (path != null) lines.add(name + ": " + path + " (configured target)"); }
    private List<String> output() {
        var lines = new ArrayList<String>();
        lines.add("Prediction destination: " + options.output()); lines.add("");
        var progress = view.prediction();
        lines.add(progress != null && progress.published() ? "Complete output file written." : "No complete output has been confirmed for this execution.");
        if (progress != null) {
            lines.add("Evaluated batches: " + progress.completedBatches() + "/" + progress.batches());
            lines.add("Evaluated examples: " + progress.completedExamples() + "/" + progress.examples());
        }
        lines.add(outputReady() ? "v opens an independent bounded preview of the saved file."
                : "Preview requires successful completion and owner cleanup.");
        lines.add("A previous file at the same path is not treated as this execution's result.");
        return List.copyOf(lines);
    }
    private List<String> setup() {
        var lines = new ArrayList<String>();
        lines.add("Workflow: " + options.command());
        lines.add("Model / checkpoint: " + options.modelOrRun());
        lines.add("Input source: " + (options.pipeline() == null ? options.data() : options.pipeline()));
        if (options.validationData() != null || options.validationPipeline() != null)
            lines.add("Validation source: " + (options.validationPipeline() == null ? options.validationData() : options.validationPipeline()));
        if (options.run() != null) lines.add("Restore optimizer, sampler and policies; Resume may increase the total target epochs. Continue paused run is a separate control.");
        if (prediction()) lines.add("Prediction input slots must exactly match inference; labels and implicit conversions are not accepted.");
        lines.add(""); lines.addAll(view.details());
        return List.copyOf(lines);
    }
    StudioWorkspace.DetailContent details(boolean live) {
        var lines = new ArrayList<String>();
        lines.add(name()); lines.add(lifecycle()); lines.add("");
        lines.add(switch (tab) {
            case OVERVIEW -> prediction() ? "Counts describe evaluated input batches. Only completion of the whole write confirms the output file."
                    : "Progress uses committed training telemetry. Validation has its own cursor. Opening Model or Data does not pause this run.";
            case METRICS -> "Named metrics use their stored numerator and contributing count. The raw batch-loss mean is a separate diagnostic, not a substitute for weighted loss.";
            case TRACE -> "Phase times can overlap. Bytes and cache/failure/rejection counters come from the published trace.";
            case SAVES -> "Interactive saves happen at owner-safe boundaries. Ordinary stop/leave waits for pending exports; an export failure cancels ordinary leaving.";
            case OUTPUT -> "v previews this prediction's successfully written output after cleanup. Preview does not rerun prediction.";
            case SETUP -> "Inputs and device selection belong to this execution. Replacement data or another checkpoint requires a new workflow.";
            case RESULT -> "Completed training, saved checkpoints and the decision about using the result.";
        });
        lines.add("");
        if (!live) lines.add("Final report retained in this Studio session. It holds no native owner.");
        else if (view.done()) lines.add("Resources are closed. e configures further training; Esc returns to Overview.");
        else if (view.ready()) lines.add("Enter starts compilation here. Esc returns to Overview; the prepared run stays available.");
        else lines.add(prediction() ? "s requests cooperative stop." : "p pauses, r continues this paused run, s stops. e opens the next training plan. F4 lists actions.");
        if (!prediction() && !live) lines.add("r configures checkpoint restore; it does not resume a closed in-memory run.");
        if (live && loadedCheckpoint() && view.done())
            lines.add("c prepares training from the loaded checkpoint: " + options.run() + ". Review target epochs before starting.");
        var sections = new ArrayList<>(documentView().details(RunContent.of(this, lastWidth), lastWidth).sections());
        sections.addAll(ReportContent.of("Run", lines).sections());
        return new StudioWorkspace.DetailContent(List.of(this, tab, live, documentView().selectionKey()), prediction() ? "Prediction details" : "Run details", new InspectorContent(sections));
    }
    List<String> homeDetails() {
        String next = view.done() ? prediction() ? "Open Predict to view the final report and saved output." : "Open Training to view the final report. e configures further continuation."
                : view.ready() ? "Training has not started. Select Start training now on Overview, or open Training and press Enter."
                : prediction() ? "Open Predict to see current progress."
                : view.snapshot() != null && view.snapshot().phase() == RunPhase.PAUSED
                    ? "Training is paused. Select Continue paused training on Overview, or open Training and press r."
                    : "Open Training to see current progress. Navigating between sections leaves this run active.";
        return List.of(name(), lifecycle(), "", "Model / checkpoint: " + options.modelOrRun(),
                prediction() ? "Output: " + options.output() : "Pending exports: " + view.pendingExports(), "", next);
    }
    TuiFrame frame(int columns, int rows, boolean live, String notice) {
        int width = Math.max(0, columns - 1), height = contentHeight(rows);
        lastWidth = width;
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled((prediction() ? "PREDICT" : "TRAINING") + " / " + name() + (live ? "" : " | final report"), width, TuiTheme.Role.ACCENT));
        var labels = new AttributedStringBuilder(); int selectedEnd = 0;
        for (var item : tabs) {
            String label = item == Tab.OVERVIEW ? "Progress" : item == Tab.SAVES ? "Checkpoints" : item == Tab.SETUP ? "Execution plan"
                    : item == Tab.OUTPUT ? "Result" : item.name().charAt(0) + item.name().substring(1).toLowerCase(Locale.ROOT);
            labels.style(TuiTheme.style(item == tab ? TuiTheme.Role.SELECTED : TuiTheme.Role.MUTED))
                    .append(" " + (tabs.indexOf(item) + 1) + " " + label + " ");
            if (item == tab) selectedEnd = labels.columnLength();
        }
        int start = Math.max(0, selectedEnd - width);
        lines.add(labels.toAttributedString().columnSubSequence(start, start + width));
        lines.add(StudioView.styled(lifecycle(), width, view.exitCode() != 0 ? TuiTheme.Role.ERROR
                : view.ready() ? TuiTheme.Role.WARNING : view.done() ? TuiTheme.Role.SUCCESS : TuiTheme.Role.MUTED));
        lines.add(StudioView.styled(controls(live), width, TuiTheme.Role.ACCENT));
        var content = RunContent.of(this, width);
        if (tab == Tab.OVERVIEW && view.ready() && !startSelected) { documentView().selectAction(content, "start", width); startSelected = true; }
        lines.addAll(documentView().lines(content, width, height));
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        lines.add(TuiTheme.status(TuiView.clip(notice.isEmpty() ? view.notice() : notice, width), width));
        lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        return new TuiFrame(lines, shortcuts(live), name() + " / " + lifecycle()).withNavigationLeft(documentView().navigationLeft(content, width))
                .withHelp(switch (tab) {
                    case OVERVIEW -> view().ready() ? "Review preflight and confirm the start in this view."
                            : "Follow progress and inspect the current run state.";
                    case METRICS -> "Review loss and validation values measured during training.";
                    case TRACE -> "Inspect compiler and runtime events for this run.";
                    case SAVES -> "Check which snapshots and model files were saved or are still pending.";
                    case OUTPUT -> "Open the saved prediction output to inspect its values.";
                    case SETUP -> "Review the source, compiler, device and save destinations used for this run.";
                    case RESULT -> "Review the final report and decide whether to use the latest training snapshot.";
                });
    }
    private TuiShortcuts shortcuts(boolean live) {
        var keys = new ArrayList<String>();
        if (live && loadedCheckpoint() && view.done()) keys.add("c start/resume loaded checkpoint");
        if (!prediction() && view.done() && savedSnapshot() != null) keys.add("w save snapshot copy");
        if (resultAvailable) keys.add("a review training result");
        if (!live) {
            keys.add(prediction() ? "n configure prediction" : "r restore checkpoint");
            if (!prediction()) keys.add("n configure training");
        } else if (!view.done()) {
            if (!prediction()) {
                if (view.ready()) keys.add("Enter start/action/fold");
                else if (view.snapshot() != null)
                    keys.addAll(List.of(view.snapshot().phase() == RunPhase.PAUSED ? "r resume paused run" : "p pause",
                            "w save snapshot (.synmodel)", "m save model", "i save inference"));
            }
            keys.add("s stop");
        }
        keys.addAll(List.of("Tab/S-Tab tabs", "1-" + tabs.size() + " tab", "/ find"));
        if (prediction()) keys.add("v preview saved output");
        if (live) {
            if (!prediction()) keys.add("e edit next training plan");
            keys.add("t inspect model");
            if (!prediction()) keys.addAll(List.of("b preview training data", "B preview validation data", "l load artifact after cleanup"));
        }
        keys.addAll(List.of("Esc/q back", "Up/Down select", "Enter/Space fold", "PgUp/PgDn scroll", "Home/End edges"));
        return TuiShortcuts.of(keys.toArray(String[]::new));
    }
    private ContentView documentView() { return documents.computeIfAbsent(tab, ignored -> new ContentView()); }
    private TuiViewport viewport() { return positions.computeIfAbsent(tab, ignored -> new TuiViewport()); }
    private static String number(double value) { return String.format(Locale.ROOT, "%.6g", value); }
    static String bar(long value, long total, int columns) {
        int width = Math.max(0, Math.min(48, columns - 9));
        double ratio = total <= 0 ? 0 : Math.max(0, Math.min(1, (double) value / total));
        boolean complete = total > 0 && value >= total;
        int filled = complete ? width : Math.max(0, Math.min(width - 1, (int) Math.floor(width * ratio)));
        int percent = complete ? 100 : Math.min(99, (int) (ratio * 100));
        return "[" + "#".repeat(filled) + ".".repeat(width - filled) + "] " + percent + "%";
    }
}
