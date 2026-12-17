package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.StateSlice;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/** Terminal interaction for one run; lifecycle commands and presentation state live in RunController. */
final class TuiRunScreen {
    @FunctionalInterface interface Completion { void review(TuiRunScreen screen) throws IOException; }
    private Completion completion;
    private boolean completionShown;
    TuiRunScreen onCompletion(Completion value) { completion = value; return this; }
    io.github.pho001.synaptik.execution.run.RunCheckpoint completedCheckpoint() { return run.completedCheckpoint(); }
    void releaseCompletedCheckpoint() { run.releaseCompletedCheckpoint(); }
    java.util.Map<String, String> optimizationProfile() { return run.optimizationProfile(); }
    String optimizationStatus() { return run.optimizationStatus(); }
    Path artifact() { return options.modelOrRun(); }
    Path finalSavedSnapshot() {
        for (var item : run.automaticExports()) if (item.kind() == 'w' && item.status() == RunExport.Status.SAVED) return item.destination();
        return null;
    }
    @FunctionalInterface interface OpenConfigured {
        void open(TuiForm form, String notice) throws IOException;
    }
    private static final TuiShortcuts ACTIONS = TuiShortcuts.of("Enter select action", "Esc/q back",
            "Up/Down select", "PgUp/PgDn page", "Home/End edges");
    private record RunAction(char key, String label) {}

    private final TuiConsole console;
    private final TuiNavigation navigation;
    private final RunSession run;
    private final CliOptions options;
    private final OpenConfigured openConfigured;
    private final RunController controller;
    private final RunWorkspace workspace;
    private boolean managed, started, inputEnded;
    boolean inputEnded() { return inputEnded; }
    void managed() { managed = true; workspace.managed(true); }
    RunWorkspace workspace() { refresh(); return workspace; }
    void refresh() {
        if (!started) return;
        controller.refresh();
        workspace.admittedOptions(run.admittedOptions());
        workspace.update(controller.view());
        workspace.resultAvailable(run.completedCheckpoint() != null);
    }
    void start() { if (!started) { started = true; run.start(); refresh(); } }
    boolean done() { return run.done(); }
    void close() {
        if (managed && started && !console.interruptionRequested() && controller.view().pendingExports() > 0) {
            var previousGlobal = console.setGlobalActions(null);
            var previousActions = console.setActions(null);
            var previousWorkspace = console.setWorkspace(null);
            try {
                controller.stop();
                while (!run.done() && controller.view().pendingExports() > 0 && !console.interruptionRequested()) {
                    refresh();
                    var size = console.size();
                    console.render(TuiView.page(List.of("Closing Studio", "Waiting for pending exports before stopping the owner.", controller.view().notice()),
                            TuiShortcuts.of("Ctrl-C interrupt"), "Closing after confirmed saves", 0, size.getColumns(), size.getRows()), null);
                    if (console.readKey(75).kind() == TuiConsole.Kind.INTERRUPT) controller.interrupt();
                }
            } finally {
                console.setWorkspace(previousWorkspace); console.setActions(previousActions); console.setGlobalActions(previousGlobal);
            }
        }
        try { run.stop(); run.awaitCleanup(); } finally { refresh(); }
    }
    TuiScreens.StateReader stateReader() { return (name, offset, count) -> run.ready()
            ? CompletableFuture.completedFuture(StateSlice.from(run.inspection().model().state(), name, offset, count))
            : run.readState(name, offset, count); }
    ArtifactInspection inspection() { return run.inspection(); }
    void action(char action) throws IOException { perform(action); }
    void notice(String value) { controller.notice(value); }


    TuiRunScreen(TuiConsole console, TuiNavigation navigation, RunSession run, CliOptions options,
                 OpenConfigured openConfigured) {
        this.console = console;
        this.navigation = navigation;
        this.run = run;
        this.options = options;
        this.openConfigured = openConfigured;
        workspace = new RunWorkspace(options);
        controller = new RunController(run, !workspace.prediction());
    }
    RunWorkspace report() { return workspace.view() != null && workspace.view().done() ? workspace : null; }

    int show() throws IOException {
        var previous = console.setActions(this::openActions);
        var previousDetails = console.setDetails(new StudioWorkspace.Details(() -> workspace.details(true)));
        var previousPoll = console.setPoll(this::refresh);
        try {
            start();
            for (;;) {
                controller.refresh();
                var size = console.size();
                var view = controller.view();
                workspace.update(view);
                workspace.resultAvailable(run.completedCheckpoint() != null);
                console.render(workspace.frame(size.getColumns(), size.getRows(), true, ""), null);
                if (completion != null && !completionShown && view.done() && completedCheckpoint() != null && view.snapshot() != null
                        && (view.snapshot().phase() == io.github.pho001.synaptik.execution.run.RunPhase.COMPLETED
                            || view.snapshot().phase() == io.github.pho001.synaptik.execution.run.RunPhase.EARLY_STOPPED)) {
                    completionShown = true; completion.review(this); continue;
                }
                if (controller.finished()) return controller.exitCode();
                var key = console.readKey(75);
                if (console.interruptionRequested() || key.kind() == TuiConsole.Kind.INTERRUPT) {
                    controller.interrupt();
                    continue;
                }
                if (key.kind() == TuiConsole.Kind.EOF) {
                    inputEnded = true;
                    controller.endOfInput();
                    continue;
                }
                if (controller.leaving()) continue;
                if (managed && key.kind() == TuiConsole.Kind.CHARACTER && key.character() == 'e') openPlan();
                if (TuiScreens.back(key)) {
                    if (managed) return controller.exitCode();
                    if (run.done()) return controller.exitCode();
                    if (run.ready()) { controller.cancelBeforeStart(); continue; }
                    String choice = TuiScreens.choose(console, "Leave the active run?",
                            workspace.prediction() ? List.of("Keep running", "Stop prediction")
                                    : List.of("Keep running", "Stop without an additional save", "Save training snapshot, then stop"), value -> value);
                    if (choice == null || choice.equals("Keep running")) continue;
                    if (choice.equals("Save training snapshot, then stop")) {
                        try { if (!requestSave('w')) continue; }
                        catch (IOException | IllegalArgumentException failure) {
                            controller.notice(TuiView.diagnostic(failure));
                            continue;
                        }
                    }
                    controller.leaveAfterSaves();
                    continue;
                }
                if (key.kind() == TuiConsole.Kind.ENTER) {
                    String action = workspace.selectedAction(Math.max(0, size.getColumns() - 1));
                    if (action != null) {
                        switch (action) {
                            case "start" -> perform('\n');
                            case "result" -> perform('a');
                            case "preview-output" -> perform('v');
                            case "plan" -> openPlan();
                            case "pause" -> perform('p');
                            case "continue" -> perform('r');
                            case "save" -> perform('w');
                            case "save-stop" -> {
                                try { if (requestSave('w')) controller.stop(); }
                                catch (IOException | RuntimeException failure) { controller.notice(TuiView.diagnostic(failure)); }
                            }
                            case "stop" -> perform('s');
                            default -> throw new IllegalStateException("Unknown run action " + action);
                        }
                        continue;
                    }
                }
                workspace.handle(key, RunWorkspace.contentHeight(size.getRows()), Math.max(0, size.getColumns() - 1));
                if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                    String query = TuiScreens.prompt(console, "Find in " + workspace.tab() + " (empty clears)", workspace.query(), false);
                    if (query != null) workspace.search(query);
                } else if (key.kind() == TuiConsole.Kind.CHARACTER) perform((char) key.character());
            }
        } finally {
            console.setActions(previous);
            console.setDetails(previousDetails);
            console.setPoll(previousPoll);
            if (!managed) close();
            else refresh();
        }
    }

    private void openPlan() {
        throw new TuiNavigation.Jump(workspace.prediction() ? TuiNavigation.Section.PREDICT : TuiNavigation.Section.TRAINING, TuiNavigation.View.PLAN);
    }

    private void openActions() throws IOException {
        int selected = 0;
        var viewport = new TuiViewport();
        for (;;) {
            controller.refresh();
            var view = controller.view();
            workspace.update(view);
            var actions = runActions();
            List<String> labels = actions.stream().map(RunAction::label).toList();
            selected = Math.min(selected, labels.size() - 1);
            List<String> body = TuiView.runActionsBody(view, labels, selected, workspace.prediction());
            var size = console.size();
            int height = Math.max(1, size.getRows() - 2);
            viewport.reveal(3 + selected, height);
            console.render(TuiView.page(body, ACTIONS, view.notice(), viewport.top(), size.getColumns(), size.getRows()), null);
            var key = TuiScreens.read(console, 75);
            if (TuiScreens.back(key)) {
                if (controller.stoppingAfterSaves() && key.kind() != TuiConsole.Kind.EOF) {
                    controller.notice("Waiting for pending exports before stopping; this menu stays open until the request is delivered");
                    continue;
                }
                return;
            }
            if (controller.stoppingAfterSaves() && key.kind() == TuiConsole.Kind.ENTER) {
                controller.notice("Waiting for pending exports before delivering stop");
                continue;
            }
            switch (key.kind()) {
                case UP -> selected = Math.floorMod(selected - 1, labels.size());
                case DOWN -> selected = (selected + 1) % labels.size();
                case HOME -> selected = 0;
                case END -> selected = labels.size() - 1;
                case PAGE_UP -> selected = Math.max(0, selected - height);
                case PAGE_DOWN -> selected = Math.min(labels.size() - 1, selected + height);
                case ENTER -> perform(actions.get(selected).key());
                default -> { }
            }
        }
    }

    private List<RunAction> runActions() {
        var actions = new java.util.ArrayList<RunAction>();
        if (workspace.prediction()) {
            if (!run.done()) actions.add(new RunAction('s', "Stop prediction"));
            actions.add(new RunAction('t', "Inspect source model"));
            if (workspace.outputReady()) actions.add(new RunAction('v', "Preview saved predictions"));
            return actions;
        }
        if (run.ready()) actions.add(new RunAction('\n', workspace.startLabel()));
        if (workspace.canPause()) actions.add(new RunAction('p', "Pause current run"));
        if (workspace.canContinue()) actions.add(new RunAction('r', "Continue current paused run"));
        if (!run.done()) actions.add(new RunAction('s', run.ready() ? "Cancel preflight" : "Stop current run cooperatively"));
        if (workspace.canSaveTraining()) actions.addAll(List.of(new RunAction('w', "Save training snapshot"),
                new RunAction('m', "Save model file"), new RunAction('i', "Export inference model")));
        if (run.done()) actions.add(new RunAction('l', "Load model / saved run (owner closed)"));
        actions.add(new RunAction('t', run.done() ? "Inspect model structure" : "Inspect model / live state"));
        actions.add(new RunAction('b', "Preview training data"));
        if (options.validationData() != null || options.validationPipeline() != null)
            actions.add(new RunAction('B', "Preview validation data"));
        if (run.done() && workspace.savedSnapshot() != null) actions.add(new RunAction('w', "Save snapshot copy (.synmodel)"));
        if (run.done() && workspace.loadedCheckpoint()) actions.add(new RunAction('c', "Resume from training snapshot"));
        if (completion != null && completedCheckpoint() != null)
            actions.add(new RunAction('a', "Review training result / choose active snapshot"));
        return actions;
    }

    private void perform(char action) throws IOException {
        try {
            switch (action) {
                case '\n' -> controller.confirmStart();
                case 'c' -> startLoadedCheckpoint();
                case 'a' -> { if (completion != null && completedCheckpoint() != null) completion.review(this); }
                case 'p' -> controller.pause();
                case 'r' -> controller.resume();
                case 's' -> stop();
                case 'w', 'm', 'i' -> requestSave(action);
                case 't' -> inspect();
                case 'v' -> previewOutput();
                case 'l' -> {
                    if (!run.done()) controller.notice("Stop this run and wait for owner cleanup before loading another artifact or replacing data");
                    else {
                        run.awaitCleanup();
                        openConfigured.open(new TuiForm("inspect", options), "Load a stored model or run; use its Actions menu to configure training.");
                    }
                }
                case 'b', 'B' -> {
                    if (workspace.prediction()) { controller.notice("Use Data for an independent source preview; prediction has no training/validation cursor"); break; }
                    var location = navigation.enter(TuiNavigation.Task.PREVIEW, TuiNavigation.Stage.CONTENT);
                    var previous = console.setActions(this::openActions);
                    try { TuiScreens.preview(console, options, action == 'B'); }
                    finally { console.setActions(previous); location.close(); }
                }
                default -> { }
            }
        } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
        catch (IOException | RuntimeException failure) { controller.notice(TuiView.diagnostic(failure)); }
    }

    private void stop() throws IOException {
        if (!managed || workspace.prediction() || run.ready() || run.done() || run.snapshot() == null
                || run.snapshot().progress().completedBatches() == 0 || controller.view().pendingExports() > 0) {
            controller.stop();
            return;
        }
        String choice = TuiScreens.choose(console, "STOP TRAINING / Save current progress before stopping?",
                List.of("Keep running", "Save training snapshot, then stop", "Stop without an additional save"), value -> value);
        if ("Stop without an additional save".equals(choice)
                || "Save training snapshot, then stop".equals(choice) && requestSave('w')) controller.stop();
    }

    private void startLoadedCheckpoint() throws IOException {
        if (!workspace.loadedCheckpoint()) { controller.notice("Load a training snapshot to start restored training"); return; }
        if (run.ready()) { controller.confirmStart(); return; }
        if (!run.done()) { controller.notice("A run is active. Stop it before restoring a checkpoint; r continues a paused run."); return; }
        run.awaitCleanup();
        var restored = CliOptions.parse("resume", "--run", options.run().toString());
        openConfigured.open(new TuiForm("resume", restored),
                "Resume from training snapshot. Review target epochs, then confirm start after preflight.");
    }

    private void inspect() throws IOException {
        ArtifactInspection document = run.inspection();
        if (document == null) { controller.notice("Artifact metadata is still loading"); return; }
        var location = navigation.enter(TuiNavigation.Task.INSPECT, TuiNavigation.Stage.CONTENT);
        var previous = console.setActions(this::openActions);
        try {
            new ModelScreen(console, new ModelInspector(document, ViewOptions.defaults()), (name, offset, count) -> run.ready()
                            ? CompletableFuture.completedFuture(StateSlice.from(document.model().state(), name, offset, count))
            : workspace.prediction() ? CompletableFuture.completedFuture(StateSlice.from(document.model().state(), name, offset, count))
                            : run.readState(name, offset, count),
                    workspace.prediction() ? "stored inference-model state; prediction does not update model state"
                            : "stored state before start; live committed values after start; unavailable after owner closes", null, null).show();
        } finally { console.setActions(previous); location.close(); }
    }

    private void previewOutput() throws IOException {
        workspace.update(controller.view());
        if (!workspace.outputReady()) { controller.notice("Prediction output is available after successful completion and owner cleanup"); return; }
        run.awaitCleanup();
        var location = navigation.enter(TuiNavigation.Task.PREVIEW, TuiNavigation.Stage.CONTENT);
        try { TuiScreens.preview(console, CliOptions.parse("preview", "--data", options.output().toString()), false); }
        finally { location.close(); }
    }

    private boolean requestSave(char kind) throws IOException {
        if (kind == 'w' && run.done()) {
            workspace.update(controller.view());
            Path source = workspace.savedSnapshot();
            Path destination = SavedCheckpoint.promptCopy(console, workspace);
            if (destination == null) return false;
            controller.snapshotCopied(source, destination);
            return true;
        }
        if (!controller.canSave()) return false;
        Path configured = switch (kind) {
            case 'w' -> options.checkpoint();
            case 'm' -> options.saveModel();
            default -> options.saveInference();
        };
        if (kind == 'w' && Experiment.find(options.modelOrRun()) != null) {
            var experiment = Experiment.find(options.modelOrRun());
            var snapshot = run.snapshot();
            long epochs = snapshot == null ? 0 : snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
            configured = SnapshotFiles.suggest(experiment.phase(options.modelOrRun()), epochs);
        }
        var artifactKind = kind == 'w' ? StudioArtifact.TRAINING_SNAPSHOT : StudioArtifact.MODEL_FILE;
        Path destination = TuiScreens.prompt(console,
                "Save " + RunController.exportName(kind) + " now (does not change automatic end-of-run targets)",
                configured == null ? "" : configured.toString(),
                value -> TuiFiles.chooseDestination(console, value, artifactKind), value -> {
                    if (value.isBlank()) throw new IllegalArgumentException("Choose an output file");
                    Path path = Path.of(value);
                    artifactKind.requireName(path);
                    if (java.nio.file.Files.exists(path, java.nio.file.LinkOption.NOFOLLOW_LINKS)
                            && !TuiFiles.confirmReplacement(console, path))
                        throw new IllegalArgumentException("Choose a new file or confirm replacement.");
                    return path;
                });
        return destination != null && controller.save(kind, destination);
    }
}
