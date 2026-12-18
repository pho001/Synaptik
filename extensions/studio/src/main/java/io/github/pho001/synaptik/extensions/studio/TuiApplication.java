package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;

/** One Studio session owns the active experiment, shared drafts and background execution. */
final class TuiApplication {
    private static final String IMPORT_ONNX = "Import ONNX...";
    private enum BuilderEntry { CREATE, EDIT, EDIT_AS_NEW, TRAINING_PROGRAM, REPAIR_INPUT }
    private record BuilderRequest(BuilderEntry entry, int inputPort, ModelStructure use) {
        BuilderRequest(BuilderEntry entry, int inputPort) { this(entry, inputPort, null); }
    }
    private final TuiConsole console;
    private final TuiNavigation navigation = new TuiNavigation();
    private final StudioWorkspace workspace = new StudioWorkspace(navigation);
    private final RunSession.Factory runs;
    private ModelInspector model;
    private Experiment experiment;
    private TuiForm plan = new TuiForm("train"), prediction = new TuiForm("predict");
    private ConfigurationEditor dataEditor, planEditor, predictionEditor;
    private DataInspector data;
    private TuiRunScreen training, predicting;
    private TuiForm.Draft trainingPlanAtLaunch;
    private TuiRunScreen resultDecidedFor;
    private Path savedResult;
    private TuiNavigation.Section section = TuiNavigation.Section.HOME;
    private boolean showPlan = true, showPredictionPlan = true;
    private TuiNavigation.Section dataBack = TuiNavigation.Section.HOME;
    private boolean fineTuningPlan;
    private Boolean fineTuningReset;
    private boolean resultReviewOpen;
    private boolean buildingDraft;
    private BuilderRequest builderRequest;
    private TuiNavigation.Section builderOrigin;
    private ModelBuilderScreen builderDraft;
    private boolean builderReturnsToPlan;
    private String notice = "F2 opens models, snapshots and ONNX files. Left at the content edge or Shift-F6 focuses navigation.";
    private List<String> splitReceipt = List.of();

    TuiApplication(TuiConsole console) { this(console, Workflow::new); }
    TuiApplication(TuiConsole console, RunSession.Factory runs) { this.console = console; this.runs = runs; }

    int run(CliOptions initial) throws IOException {
        return run(initial, null);
    }

    /** Starts with an already admitted document, or uses normal file admission if none was supplied. */
    int run(CliOptions initial, ArtifactInspection.Opened admitted) throws IOException {
        workspace.enableNavigation(this::activity);
        var previousWorkspace = console.setWorkspace(workspace);
        var previousDetails = console.setDetails(new StudioWorkspace.Details(this::experimentDetails));
        var previousActions = console.setGlobalActions(this::actions);
        var previousPoll = console.setPoll(this::refresh);
        try {
            if (initial != null) initialize(initial, admitted);
            for (;;) {
                workspace.destination(section);
                var task = switch (section) {
                    case HOME -> null; case MODEL -> TuiNavigation.Task.INSPECT; case DATA -> TuiNavigation.Task.PREVIEW;
                    case TRAINING -> plan.command().equals("resume") ? TuiNavigation.Task.RESUME : TuiNavigation.Task.TRAIN;
                    case PREDICT -> TuiNavigation.Task.PREDICT;
                };
                var scope = task == null ? null : navigation.enter(task, TuiNavigation.Stage.CONTENT);
                try {
                    try { showSection(); }
                    catch (TuiNavigation.Jump jump) { navigate(jump); }
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | RuntimeException failure) { notice = TuiView.diagnostic(failure); section = TuiNavigation.Section.HOME; }
                finally { if (scope != null) scope.close(); }
                if (section == null) return 0;
            }
        } finally {
            try { if (training != null) training.close(); }
            finally {
                try { if (predicting != null) predicting.close(); }
                finally { console.setPoll(previousPoll); console.setGlobalActions(previousActions); console.setDetails(previousDetails); console.setWorkspace(previousWorkspace); }
            }
        }
    }

    private void showSection() throws IOException {
        switch (section) {
            case HOME -> overview();
            case MODEL -> model();
            case DATA -> edit(dataEditor(), false);
            case TRAINING -> {
                if (training != null && !showPlan) {
                    if (training.show() == 130) throw new TuiScreens.Interrupted();
                    section = training.inputEnded() ? null : TuiNavigation.Section.HOME;
                } else edit(planEditor(), true);
            }
            case PREDICT -> {
                if (predicting != null && !showPredictionPlan) {
                    if (predicting.show() == 130) throw new TuiScreens.Interrupted();
                    section = predicting.inputEnded() ? null : TuiNavigation.Section.HOME;
                } else edit(predictionEditor(), true);
            }
        }
    }

    private void navigate(TuiNavigation.Jump jump) throws IOException {
        if (jump.action != null) {
            try { jump.action.open(); }
            catch (TuiNavigation.Jump next) { navigate(next); }
            return;
        }
        if (jump.section == TuiNavigation.Section.TRAINING) {
            showPlan = training == null || jump.view == TuiNavigation.View.PLAN;
            if (!showPlan) {
                if (jump.view == TuiNavigation.View.RESULT) training.workspace().showResult();
                else if (jump.view == TuiNavigation.View.PROGRESS) training.workspace().showProgress();
            }
        }
        if (jump.section == TuiNavigation.Section.PREDICT) {
            showPredictionPlan = predicting == null || jump.view == TuiNavigation.View.PLAN;
            if (!showPredictionPlan) {
                if (jump.view == TuiNavigation.View.RESULT) predicting.workspace().showResult();
                else if (jump.view == TuiNavigation.View.PROGRESS) predicting.workspace().showProgress();
            }
        }
        section = jump.section;
    }

    private void initialize(CliOptions options, ArtifactInspection.Opened admitted) throws IOException {
        if (options.modelOrRun() != null && !List.of("train", "resume", "predict").contains(options.command())) {
            Path requested = options.modelOrRun();
            var opened = admitted != null ? admitted
                    : TuiScreens.load(console, "Open experiment", () -> ArtifactInspection.open(requested));
            if (opened != null) {
                Path document = opened.options().modelOrRun();
                options = options.run() == null ? options.withArtifact(document, null) : options.withArtifact(null, document);
                if (options.run() != null && opened.document().run() == null) throw TrainingConfiguration.noRun(document);
                adopt(new ModelInspector(opened.document(), options.withArtifact(opened.options().model(), opened.options().run())));
            }
        }
        switch (options.command()) {
            case "inspect" -> section = TuiNavigation.Section.MODEL;
            case "preview" -> { copySources(options); section = TuiNavigation.Section.DATA; }
            case "train", "resume" -> { plan = new TuiForm(options.command(), options); resetEditors(); launch(options, false); }
            case "predict" -> { prediction = new TuiForm("predict", options); launch(options, true); }
            case "check" -> {
                var checked = options.run() != null && model != null && model.document().run() != null
                        ? TrainingConfiguration.resolve(options, model.document().run()) : TrainingConfiguration.resolve(options);
                plan = new TuiForm(options.run() == null ? "train" : "resume", checked);
                resetEditors(); section = TuiNavigation.Section.TRAINING; check();
            }
            default -> throw new IllegalArgumentException("Unknown workflow");
        }
    }

    private void refresh() {
        if (training != null) {
            training.refresh();
            if (sameArtifact(plan, training)) {
                plan.optimizationStatus(training.optimizationStatus());
                if (!training.optimizationProfile().isEmpty()) plan.optimizationProfile(training.optimizationProfile(), training.optimizationStatus());
            }
            if (model == null && training.inspection() != null) {
                var executingPlan = plan;
                adopt(new ModelInspector(training.inspection(), training.workspace().options()));
                if (executingPlan.command().equals("train") && model.document().run() != null) plan = executingPlan;
            }
        }
        if (predicting != null) predicting.refresh();
        if (predicting != null && sameArtifact(prediction, predicting) && !predicting.optimizationProfile().isEmpty()) prediction.optimizationProfile(predicting.optimizationProfile(), predicting.optimizationStatus());
    }
    private static boolean sameArtifact(TuiForm form, TuiRunScreen screen) {
        String value = form.fieldValue("run"); if (value.isBlank()) value = form.fieldValue("model");
        try { return !value.isBlank() && screen.artifact() != null && Path.of(value).toAbsolutePath().normalize().equals(screen.artifact().toAbsolutePath().normalize()); }
        catch (java.nio.file.InvalidPathException invalid) { return false; }
    }
    private String activity() {
        refresh();
        return (model == null ? "No model file open" : StudioArtifact.of(model.document()).badge() + " " + modelName())
                + (training == null ? "" : " | " + training.workspace().lifecycle())
                + (predicting != null && !predicting.done() ? " | prediction running" : "");
    }
    private void resetEditors() { dataEditor = null; planEditor = null; data = null; }
    private void copySources(CliOptions options) {
        plan.copySources(options);
        plan.rememberDraft();
        resetEditors();
    }
    private void adopt(ModelInspector next) {
        var project = Experiment.find(next.options().modelOrRun());
        var restoredOptions = next.options();
        if (project != null && next.document().run() == null) {
            try { restoredOptions = project.modelOptions(restoredOptions); }
            catch (IOException failure) { throw new java.io.UncheckedIOException(failure); }
        }
        var nextPlan = TuiForm.forArtifact(next.document().run() == null ? "train" : "resume", restoredOptions, next.document());
        var nextPrediction = new TuiForm("predict");
        nextPrediction.value("model", next.options().modelOrRun());
        nextPrediction.runtimeConfiguration(nextPlan.runtimeConfiguration(), true);
        nextPrediction.optimizationConfiguration(nextPlan.optimizationSettings(), nextPlan.optimizationProfile(), true);
        nextPrediction.rememberDraft();
        boolean structured = next.document().model().program().structuredInference().isPresent();
        if (next.initial().state() == null && next.initial().region() == null && next.initial().node() < 0)
            next.tab(structured ? ModelInspector.Tab.IO : ModelInspector.Tab.DIAGRAM);
        model = next;
        experiment = project;
        plan = nextPlan;
        prediction = nextPrediction;
        fineTuningPlan = false;
        fineTuningReset = null;
        predictionEditor = null; showPredictionPlan = true; splitReceipt = List.of(); resetEditors();
        notice = next.document().run() != null ? "Training snapshot opened. Resume uses the saved data split and samplers."
                : next.document().model().program().statefulTraining().isPresent()
                        ? "Captured training model opened. Use the Java statefulTraining API to advance its algorithms."
                : structured ? "Structured model opened. Use the Java runValues API for sequence and optional ports."
                : capturedInferenceOnly() ? "Inference model opened. Open Predict to run it."
                : "Model file opened. Configure shared data and the training plan.";
    }
    private void open() throws IOException {
        open(null);
    }

    private void open(StudioArtifact kind) throws IOException {
        var opened = chooseArtifact(kind);
        if (opened != null) activateArtifact(opened);
    }

    private boolean confirmSetupReplacement() throws IOException {
        if (!plan.draftChanged() && !prediction.draftChanged()) return true;
        return "Discard settings and switch model".equals(TuiScreens.choose(console, "Unsaved workspace settings",
                List.of("Keep current model and settings", "Discard settings and switch model"), value -> value));
    }

    private boolean confirmArtifactReplacement() throws IOException {
        return confirmSetupReplacement() && (builderDraft == null || builderDraft.leave());
    }

    private void keepPredictionSettings(TuiForm previous, Path previousModel) {
        String selected = previous.fieldValue("model");
        if (selected.isBlank() || previousModel != null && selected.equals(previousModel.toString())) {
            boolean changed = previous.draftChanged();
            previous.value("model", model.options().modelOrRun());
            if (!changed) previous.rememberDraft();
        }
        prediction = previous;
    }

    private boolean discardSuspendedDraft() throws IOException {
        if (builderDraft == null || buildingDraft) return true;
        if (!builderDraft.leave()) return false;
        setBuilderDraft(null);
        builderReturnsToPlan = false;
        return true;
    }

    private ArtifactInspection.Opened chooseArtifact(StudioArtifact kind) throws IOException {
        if (active()) { notice = "A run is active. Stop it and wait for cleanup before replacing the experiment."; return null; }
        String initial = model == null ? "" : model.options().modelOrRun().toString();
        for (;;) {
            var path = kind == null ? TuiFiles.chooseModelSource(console, initial) : TuiFiles.chooseArtifact(console, initial, kind);
            if (path == null) return null;
            try {
                if (kind == null && StudioArtifact.named(path) == StudioArtifact.ONNX_MODEL) return importOnnx(path);
                var opened = TuiScreens.load(console, "Read model file", () -> {
                    var candidate = ArtifactInspection.open(path);
                    if (kind == StudioArtifact.TRAINING_SNAPSHOT && candidate.document().run() == null)
                        throw TrainingConfiguration.noRun(path);
                    return candidate;
                });
                return opened != null && confirmArtifactReplacement() ? opened : null;
            } catch (IOException | IllegalArgumentException failure) {
                TuiScreens.text(console, "Cannot open source", List.of(TuiView.diagnostic(failure)));
                initial = path.toString();
            }
        }
    }

    private ArtifactInspection.Opened chooseOnnxImport() throws IOException {
        if (active()) {
            TuiScreens.text(console, IMPORT_ONNX, List.of("Stop the active run before importing a model."));
            return null;
        }
        return TuiScreens.prompt(console, "Import ONNX file (.onnx) / F2 browses", "",
                path -> TuiFiles.chooseArtifact(console, path, StudioArtifact.ONNX_MODEL), selected -> {
                    if (selected.isBlank()) throw new IllegalArgumentException("Choose an .onnx file");
                    return importOnnx(Path.of(selected).toAbsolutePath().normalize());
                });
    }

    private ArtifactInspection.Opened importOnnx(Path source) throws IOException {
        ArtifactInspection.requireOnnxPath(source);
        var converted = TuiScreens.load(console, "Read ONNX model", () -> Onnx.read(source));
        if (converted == null || !confirmArtifactReplacement()) return null;
        String filename = source.getFileName().toString();
        var suggested = source.resolveSibling(filename.substring(0, filename.length() - StudioArtifact.ONNX_MODEL.extension().length()) + ".synmodel");
        return TuiScreens.prompt(console, "Save imported ONNX as a new .synmodel / F2 browses", suggested.toString(),
                path -> TuiFiles.chooseDestination(console, path, StudioArtifact.MODEL_FILE), destination -> {
                    if (destination.isBlank()) throw new IllegalArgumentException("Choose a .synmodel filename");
                    var path = Path.of(destination);
                    StudioArtifact.MODEL_FILE.requireName(path);
                    return TuiScreens.commit(console, "Save imported ONNX model",
                            () -> ArtifactInspection.publishedModel(path, converted, SnapshotFiles.saveNewModel(path, converted)));
                });
    }

    private void activateArtifact(ArtifactInspection.Opened opened) {
        adopt(new ModelInspector(opened.document(), opened.options()));
        setBuilderDraft(null);
        builderReturnsToPlan = false;
        section = TuiNavigation.Section.MODEL;
    }
    private boolean active() { return training != null && !training.done() || predicting != null && !predicting.done(); }
    private String modelName() { return experiment == null ? model.name() : experiment.name() + " / " + model.name(); }
    private String latestTrainingSummary() {
        if (training == null || training.workspace().view().snapshot() == null) return "";
        var snapshot = training.workspace().view().snapshot();
        long completed = snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
        return "Latest training: " + completed + "/" + snapshot.options().epochs() + " epochs"
                + (pendingResult() ? " | awaiting acceptance" : " | " + snapshot.phase());
    }

    private StudioWorkspace.DetailContent experimentDetails() {
        var lines = new ArrayList<String>();
        lines.add("Active experiment"); lines.add("");
        lines.add(model == null ? "No model file or training snapshot open"
                : StudioArtifact.of(model.document()).label() + ": " + model.options().modelOrRun());
        lines.add("Training source: " + source(false)); lines.add("Validation source: " + source(true));
        lines.add(plan.command().equals("resume") ? plan.epochSummary() : "Target epochs: " + plan.fieldValue("epochs"));
        lines.add("Compiler / device: " + plan.runtimeSummary());
        if (experiment != null) {
            try { lines.addAll(experiment.describe(model.options().modelOrRun())); }
            catch (IOException failure) { lines.add("Experiment metadata: " + TuiView.diagnostic(failure)); }
        }
        lines.add("");
        if (training != null) { lines.addAll(training.workspace().homeDetails()); lines.add(""); }
        lines.addAll(splitReceipt);
        return new StudioWorkspace.DetailContent(this, "Experiment", lines);
    }
    private void overview() throws IOException {
        var contentView = new ContentView();
        boolean primarySelected = false;
        ExitDialog exit = null;
        for (;;) {
            refresh();
            var builder = new InspectorContent.Builder();
            var actions = new ArrayList<InspectorContent.Item>(List.of(new InspectorContent.Action("0", primaryLabel())));
            for (String action : availableActions()) {
                if (switch (action) {
                    case IMPORT_ONNX, "New Model...", "Open…", "Go to Model", "Go to Data", "Go to Predict",
                            "Go to Training results", "View prediction results", "Create experiment directory / copy prepared data...",
                            "Open experiment snapshot...", "Fine-tune with new data...", "Resume from training snapshot",
                            "Start new run from these weights" -> true;
                    case "Edit model..." -> model == null || model.document().run() == null;
                    case "Edit as New Model..." -> model != null && model.document().run() != null;
                    default -> false;
                } && !(action.equals("Open…") && model == null && builderDraft == null)
                        && !(action.equals("Go to Predict") && predictionOnly())
                        && !(action.equals("Go to Data") && primaryLabel().equals("Configure data for training")))
                    actions.add(new InspectorContent.Action(action, action, actionRole(action)));
            }
            builder.section("Actions", actions);
            var experimentItems = new ArrayList<InspectorContent.Item>();
            if (model != null) {
                var kind = StudioArtifact.of(model.document());
                experimentItems.add(new InspectorContent.Note(kind.label() + " · " + modelName(), kind.role()));
            }
            experimentItems.add(new InspectorContent.Field("Run", training == null ? "Not started" : training.workspace().lifecycle()));
            builder.section("Experiment", experimentItems);
            if (model != null && model.document().run() != null) builder.section("Active snapshot", List.of(
                    new InspectorContent.Field("Completed epochs", Long.toString(SnapshotFiles.epochs(model.document().run()))),
                    new InspectorContent.Field("Saved target epochs", Long.toString(model.document().run().options().epochs()))));
            if (model != null && !predictionOnly() || builderDraft != null || plan.draftChanged())
                builder.section("Training plan", List.of(new InspectorContent.Field("Target epochs", plan.fieldValue("epochs")),
                        new InspectorContent.Field("Compiler / device", plan.runtimeSummary())));
            if (training != null && training.workspace().view().snapshot() != null) {
                var last = training.workspace().view().snapshot();
                long completed = last.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(last.epoch());
                builder.section("Latest training", List.of(new InspectorContent.Field("Completed epochs", completed + " / " + last.options().epochs()),
                        new InspectorContent.Field("Run source", String.valueOf(training.artifact())),
                        new InspectorContent.Field("Result", pendingResult() ? "Awaiting acceptance; active snapshot unchanged"
                                : resultDecidedFor == training ? "Decision recorded; training report retained" : training.workspace().lifecycle())));
            }
            ReportContent.of("Optimization", plan.optimizationDetails()).sections().forEach(value -> builder.section(value.title(), value.items()));
            if (experiment != null) {
                var metadata = ReportContent.of("Experiment directory", experiment.describe(model.options().modelOrRun()));
                metadata.sections().forEach(value -> builder.section(value.title(), value.items()));
            }
            builder.section("Data sources", List.of(new InspectorContent.Field("Training", source(false)), new InspectorContent.Field("Validation", source(true))));
            if (!splitReceipt.isEmpty()) ReportContent.of("Created data files", splitReceipt).sections().forEach(value -> builder.section(value.title(), value.items()));
            var content = builder.build();
            var size = console.size();
            if (!primarySelected) { contentView.selectAction(content, "0", size.getColumns() - 1); primarySelected = true; }
            String summary = latestTrainingSummary();
            var frame = contentView.frame("EXPERIMENT / Overview", summary, content,
                    TuiShortcuts.of("Enter activate/fold", "Up/Down select", "PgUp/PgDn scroll", "F2 open file", "Esc exit"),
                    training != null && !training.done() && training.workspace().view().ready() ? "Preflight complete. Training has not started. Select Review preflight." : notice,
                    size.getColumns(), size.getRows()).withNavigationLeft(contentView.navigationLeft(content, size.getColumns() - 1))
                    .withHelp(model == null ? "Open a model file to inspect or start training. Open a training snapshot to resume."
                            : "The first action follows the current training state. Use Model to inspect the active file or Training to open its plan.");
            if (exit != null) frame = exit.frame(frame, size.getColumns(), size.getRows());
            console.render(frame, null);
            var key = TuiScreens.read(console, 100);
            if (key.kind() == TuiConsole.Kind.EOF) { section = null; return; }
            if (exit != null) {
                switch (exit.handle(key)) {
                    case QUIT -> {
                        exit = null;
                        if ((plan.draftChanged() || prediction.draftChanged())
                                && !"Discard settings and quit".equals(TuiScreens.choose(console, "Unsaved workspace settings",
                                List.of("Keep working", "Discard settings and quit"), value -> value))) continue;
                        if (!discardSuspendedDraft()) continue;
                        if (pendingResult() && savedTrainingResult(training) == null) {
                            reviewTrainingResult(training);
                            if (pendingResult()) continue;
                        }
                        section = null; return;
                    }
                    case CANCEL -> exit = null;
                    case PENDING -> { }
                }
                continue;
            }
            if (TuiScreens.back(key)) { exit = new ExitDialog(); continue; }
            if (key.kind() == TuiConsole.Kind.F2) { open(); if (section != TuiNavigation.Section.HOME) return; }
            else {
                String action = contentView.handle(key, content, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - (summary.isEmpty() ? 3 : 4)));
                if (action == null) continue;
                if (action.equals("0")) activateTraining();
                else performAction(action, null);
                if (section != TuiNavigation.Section.HOME) return;
            }
        }
    }
    private boolean openSnapshot() throws IOException {
        if (active()) throw new IllegalStateException("Finish the current execution before replacing its model.");
        var project = experiment;
        if (project == null) return false;
        var root = project.root();
        var directory = root.resolve("snapshots");
        var snapshots = TuiScreens.load(console, "List experiment snapshots", () -> {
            if (!java.nio.file.Files.isDirectory(directory)) return List.<Path>of();
            try (var files = java.nio.file.Files.walk(directory)) {
                return files.filter(path -> StudioArtifact.named(path) == StudioArtifact.MODEL_FILE
                                && java.nio.file.Files.isRegularFile(path, java.nio.file.LinkOption.NOFOLLOW_LINKS))
                        .sorted(java.util.Comparator.comparing((Path path) -> path.getFileName().toString()).reversed())
                        .filter(StudioArtifact::canResume)
                        .limit(FileBrowser.MAX_ENTRIES).toList();
            }
        });
        if (snapshots == null) return false;
        if (snapshots.isEmpty()) { notice = "No training snapshots have been saved in this experiment."; return false; }
        Path activePath = project.active();
        var selected = TuiScreens.choose(console, "EXPERIMENT SNAPSHOTS", snapshots,
                path -> (path.equals(activePath) ? "[Active] " : "") + root.relativize(path),
                path -> TuiTheme.Role.TRAINING_SNAPSHOT);
        if (selected == null || !confirmArtifactReplacement()) return false;
        var opened = TuiScreens.load(console, "Open experiment snapshot", () -> {
            var candidate = ArtifactInspection.open(selected);
            if (candidate.document().run() == null) throw TrainingConfiguration.noRun(selected);
            return candidate;
        });
        if (opened == null) return false;
        if (!selected.equals(activePath)) {
            var action = TuiScreens.choose(console, "Use this snapshot for the session or the experiment?",
                    List.of("Open for this session", "Make active in this experiment"), value -> value);
            if (action == null) return false;
            if (action.equals("Make active in this experiment")) project.use(selected);
        }
        activateArtifact(opened);
        return true;
    }
    private String primaryLabel() {
        if (predicting != null && !predicting.done()) return "View prediction progress";
        if (training != null && (!training.done() || pendingResult())) {
            var view = training.workspace().view();
            if (view.done()) return pendingResult() ? "Review training result / choose active snapshot" : "View training results";
            if (view.ready()) return "Review preflight";
            return "View training progress";
        }
        if (model == null) return builderDraft == null ? "Open…" : "Open training plan";
        if (predictionOnly()) return "Open Predict";
        if (needsTrainingModel()) return "Open training plan";
        return plan.command().equals("resume") ? "Open resume plan" : source(false).equals("Not selected") ? "Configure data for training" : "Open training plan";
    }
    private void activateTraining() throws IOException {
        if (predicting != null && !predicting.done()) {
            showPredictionPlan = false;
            section = TuiNavigation.Section.PREDICT;
            return;
        }
        if (training == null || training.done() && !pendingResult()) {
            if (predictionOnly()) { openPredictionPlan(); return; }
            if (model == null && builderDraft == null) { open(); return; }
            if (model == null) { showPlan = true; section = TuiNavigation.Section.TRAINING; return; }
            if (needsTrainingModel()) { showPlan = true; section = TuiNavigation.Section.TRAINING; return; }
            if (!plan.command().equals("resume") && source(false).equals("Not selected")) { section = TuiNavigation.Section.DATA; return; }
            showPlan = true;
        } else {
            var view = training.workspace().view();
            if (view.done() && pendingResult()) { reviewTrainingResult(training); return; }
            training.workspace().showProgress();
            showPlan = false;
        }
        section = TuiNavigation.Section.TRAINING;
    }
    private void openPredictionPlan() {
        showPredictionPlan = predicting == null || predicting.done();
        section = TuiNavigation.Section.PREDICT;
    }
    private String source(boolean validation) {
        String prefix = validation ? "validation-" : "";
        String value = plan.fieldValue(prefix + "pipeline");
        if (value.isBlank()) value = plan.fieldValue(prefix + "data");
        return value.isBlank() ? validation ? "None" : "Not selected" : value;
    }

    private void model() throws IOException {
        BuilderRequest request = builderRequest;
        var origin = builderOrigin;
        builderRequest = null;
        builderOrigin = null;
        if (request != null && (request.entry() == BuilderEntry.CREATE || request.entry() == BuilderEntry.EDIT_AS_NEW)
                && !discardSuspendedDraft()) { section = origin; return; }
        if (request != null) {
            if (request.entry() == BuilderEntry.TRAINING_PROGRAM || request.entry() == BuilderEntry.REPAIR_INPUT)
                builderReturnsToPlan = true;
            if (builderDraft == null)
                setBuilderDraft(request.entry() == BuilderEntry.CREATE ? ModelBuilderScreen.create(console)
                        : ModelBuilderScreen.open(console, model, request.entry() != BuilderEntry.EDIT_AS_NEW));
            if (builderDraft == null && !builderReturnsToPlan && origin != TuiNavigation.Section.MODEL) {
                section = origin;
                return;
            }
        }
        if (builderDraft != null || builderReturnsToPlan) {
            ArtifactInspection.Opened opened;
            buildingDraft = true;
            try {
                opened = builderDraft == null ? null : builderDraft.show(request == null ? -1 : request.inputPort(),
                        request == null ? null : request.use(), request != null && request.entry() == BuilderEntry.TRAINING_PROGRAM);
                setBuilderDraft(null);
            } catch (TuiNavigation.Jump jump) {
                if (jump.section == null) { setBuilderDraft(null); builderReturnsToPlan = false; }
                else notice = "Model draft kept. Open Model to continue editing.";
                throw jump;
            }
            finally { buildingDraft = false; planEditor = null; }
            if (opened != null) {
                var previousModel = model == null ? null : model.options().modelOrRun();
                boolean sameFile = opened.options().modelOrRun().equals(previousModel);
                boolean keepPlan = model == null || sameFile;
                if (keepPlan || confirmSetupReplacement()) {
                    var previousPlan = plan;
                    var previousPrediction = prediction;
                    var receipt = splitReceipt;
                    adopt(new ModelInspector(opened.document(), opened.options()));
                    if (keepPlan) {
                        boolean changed = previousPlan.draftChanged();
                        plan = previousPlan;
                        plan.value("model", opened.document().model().program().training().isPresent() ? opened.options().model() : "");
                        if (!changed) plan.rememberDraft();
                        plan.optimizationProfile(java.util.Map.of(), "Waiting for confirmed start");
                        splitReceipt = receipt;
                        keepPredictionSettings(previousPrediction, previousModel);
                    }
                    if (sameFile) notice = "Model changes saved.";
                    else if (opened.document().run() != null) notice = "New model version saved with its run. Resume uses the saved data and samplers.";
                    else if (opened.document().model().program().training().isPresent())
                        notice = "New model version saved. Configure data and open the training plan.";
                    else notice = "New model version saved. Edit as New Model opens its definition.";
                } else {
                    notice = "New model version saved to " + opened.options().modelOrRun() + ". Current model kept.";
                }
            }
            if (builderReturnsToPlan) {
                builderReturnsToPlan = false;
                showPlan = true;
                section = TuiNavigation.Section.TRAINING;
                return;
            }
            if (model == null) { section = TuiNavigation.Section.HOME; return; }
        }
        if (model == null) { open(); if (model == null) { section = TuiNavigation.Section.HOME; return; } }
        var inspected = model;
        var live = training != null && !training.done() && training.inspection() == inspected.document();
        var screen = new ModelScreen(console, inspected, live ? training.stateReader() : null,
                live ? "live committed training state" : "stored artifact state", current -> {
            open(); return model;
        }, null);
        try {
            boolean editable = !active() && !pendingResult();
            screen.show(editable ? this::openInputEditor : null, editable ? this::openModelEditor : null);
            section = TuiNavigation.Section.HOME;
        }
        finally { if (model == inspected) model = screen.current(); }
    }

    private void openBuilder(BuilderEntry entry) {
        openBuilder(new BuilderRequest(entry, -1));
    }

    private void openInputEditor(int port) {
        openBuilder(new BuilderRequest(BuilderEntry.EDIT, port));
        throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL);
    }
    private void openModelEditor(ModelStructure use) {
        openBuilder(new BuilderRequest(BuilderEntry.EDIT, -1, use));
        throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL);
    }

    private void openTrainingProgram() {
        if (!canConfigureTrainingProgram()) {
            if (model == null) throw new IllegalArgumentException("Open or create a model before configuring its training program.");
            if (model.document().run() == null) throw new IllegalArgumentException("This model has no editable NN definition. Open Predict to run inference.");
            throw new IllegalArgumentException("This checkpoint uses its saved training program. Edit as New Model opens a new definition.");
        }
        openBuilder(BuilderEntry.TRAINING_PROGRAM);
    }

    private boolean canConfigureTrainingProgram() {
        if (!plan.command().equals("train") || fineTuningPlan) return false;
        return builderDraft != null ? builderDraft.hasEditableDefinition()
                : model != null && model.document().run() == null && hasDeclaredDefinition();
    }

    private boolean hasDeclaredDefinition() {
        return StudioArtifact.hierarchy(model.document().model())
                .filter(root -> !root.layer().kind().equals("Captured")).isPresent();
    }

    private boolean capturedInferenceOnly() {
        return model != null && model.document().model().program().training().isEmpty() && !hasDeclaredDefinition();
    }

    private boolean predictionOnly() {
        return capturedInferenceOnly() && (builderDraft == null || !builderDraft.hasEditableDefinition());
    }

    private String trainingProgramAction() {
        boolean configured = usesTrainingDraft() ? builderDraft.hasTrainingProgram()
                : model != null && model.document().run() == null && model.document().model().program().training().isPresent();
        return configured ? "Edit training program..." : "Configure training program...";
    }

    private void setBuilderDraft(ModelBuilderScreen value) {
        if (builderDraft != value) planEditor = null;
        builderDraft = value;
    }

    private void openBuilder(BuilderRequest request) {
        if (active()) throw new IllegalStateException("Finish the active execution before opening a model draft");
        if (pendingResult()) throw new IllegalStateException("Review the training result before replacing or editing its model.");
        builderRequest = request;
        builderOrigin = section;
        section = TuiNavigation.Section.MODEL;
    }
    private static Map<String, String> buttons(String... pairs) {
        var result = new LinkedHashMap<String, String>();
        for (int i = 0; i < pairs.length; i += 2) result.put(pairs[i], pairs[i + 1]);
        return result;
    }
    private ConfigurationEditor dataEditor() {
        if (dataEditor == null) {
            var actions = buttons("$actionTextSequences", "Prepare text sequences...",
                    "$actionPreview", "Preview training data", "$actionValidation", "Preview validation data",
                    "$actionSplit", "Create training / validation files...", "$actionPlan", "Open training plan");
            var textTraining = plan.fieldValue("data");
            if (!textTraining.isBlank() && !plan.command().equals("resume")
                    && java.nio.file.Files.isRegularFile(TextSequences.vocabularyFor(Path.of(textTraining))))
                actions.put("$actionTextValidation", "Prepare text validation with training vocabulary...");
            if (plan.command().equals("resume")) {
                actions.put("$actionLocateTraining", "Locate saved training data...");
                if (model != null && model.document().run() != null && model.document().run().validationSource().isPresent())
                    actions.put("$actionLocateValidation", "Locate saved validation data...");
            }
            if (experiment != null && model != null && model.document().run() != null && !fineTuningPlan) actions.put("$actionFineTune", "Fine-tune with new data...");
            dataEditor = new ConfigurationEditor(plan, "DATA / Shared training and validation sources", List.of(ConfigurationEditor.Section.DATA), actions)
                    .summary(() -> List.of(plan.command().equals("resume")
                            ? "Resume keeps its saved data version. Choose Fine-tune with new data to start another phase."
                            : "New training and fine-tuning phases prepare their own immutable data version."));
        }
        return dataEditor;
    }
    private ConfigurationEditor planEditor() {
        if (planEditor == null) planEditor = new ConfigurationEditor(plan,
                "TRAINING / " + (fineTuningPlan ? "Fine-tuning with new data" : plan.command().equals("resume") ? "Continue from training snapshot" : "New training plan"),
                List.of(ConfigurationEditor.Section.OPTIONS, ConfigurationEditor.Section.OUTPUTS, ConfigurationEditor.Section.POLICIES, ConfigurationEditor.Section.RUNTIME),
                planActions()).primaryAction("$submit").summary(() -> List.of("File: " + (model == null ? "F2 opens model files and training snapshots" : modelName()),
                        "Training program: " + trainingProgramSummary(),
                        "Training source: " + source(false), "Validation source: " + source(true), trainingState()))
                .visibleActions(action -> switch (action) {
                    case "$actionProgress" -> training != null;
                    case "$actionResult" -> training != null && training.done();
                    default -> true;
                });
        return planEditor;
    }
    private Map<String, String> planActions() {
        if (predictionOnly()) return buttons("$submit", "Open Predict", "$actionProgress", "Open training progress",
                "$actionResult", "Open training result");
        var actions = buttons("$actionData", "Edit shared data");
        if (canConfigureTrainingProgram())
            actions.put("$actionTrainingProgram", trainingProgramAction());
        actions.putAll(buttons("$actionCheck", "Check plan", "$submit", trainingActionLabel(),
                "$actionProgress", "Open training progress", "$actionResult", "Open training result"));
        return actions;
    }
    private ConfigurationEditor predictionEditor() {
        if (predictionEditor == null) predictionEditor = new ConfigurationEditor(prediction, "PREDICT / Input and output",
                List.of(ConfigurationEditor.Section.DATA, ConfigurationEditor.Section.OUTPUTS, ConfigurationEditor.Section.RUNTIME),
                buttons("$actionModel", "Change source model", "$actionPreviewPrediction", "Preview prediction input",
                        "$submit", "Run prediction", "$actionPredictions", "Open prediction results",
                        "$actionGenerateText", "Generate text...", "$actionCamera", "Camera prediction..."))
                .primaryAction("$submit").summary(() -> List.of("Model: " + prediction.fieldValue("model")))
                .visibleActions(action -> !action.equals("$actionPredictions") || predicting != null && predicting.done());
        return predictionEditor;
    }
    private String trainingActionLabel() {
        if (needsTrainingModel()) return builderDraft != null && builderDraft.hasTrainingProgram()
                ? "Save model & review training..." : "Configure, save & review training...";
        return fineTuningPlan ? "Review fine-tuning plan..." : plan.command().equals("resume") ? "Review & resume..." : "Review & start...";
    }
    private String trainingProgramSummary() {
        if (usesTrainingDraft()) return builderDraft.trainingSummary();
        return model == null ? "Choose a model" : ModelBuilderScreen.trainingSummary(model.document().model());
    }

    private String trainingState() {
        if (fineTuningPlan) return "Stored model weights · " + (Boolean.TRUE.equals(fineTuningReset)
                ? "fresh optimizer" : "optimizer from the starting model") + " · new data and epoch counters";
        if (plan.command().equals("resume")) return "Saved weights, optimizer and data position from the selected snapshot";
        if (needsTrainingModel()) {
            if (builderDraft != null) return builderDraft.trainingWeights();
            boolean retainsSavedWeights = model.document().model().program().source().isPresent();
            return retainsSavedWeights ? "Saved model weights · optimizer and training counters start fresh"
                    : "Fresh weights and optimizer from the edited model definition";
        }
        return "Weights from the model file · optimizer and training counters start fresh";
    }
    private boolean usesTrainingDraft() {
        return builderDraft != null && needsTrainingModel();
    }

    private boolean needsTrainingModel() {
        if (!plan.command().equals("train") || fineTuningPlan) return false;
        return builderDraft != null && (builderDraft.dirty() || model == null)
                || model != null && model.document().model().program().training().isEmpty();
    }
    private boolean replaceablePreflight() {
        return training != null && !training.done() && training.workspace().view().ready()
                && (predicting == null || predicting.done());
    }
    private void edit(ConfigurationEditor editor, boolean executable) throws IOException {
        var previousDetails = console.setDetails(new StudioWorkspace.Details(() -> {
            var details = editor.details();
            if (editor != dataEditor || splitReceipt.isEmpty()) return details;
            var lines = new ArrayList<>(details.lines()); lines.add(""); lines.addAll(splitReceipt);
            return new StudioWorkspace.DetailContent(details.key(), details.title(), lines);
        }));
        try {
            for (;;) {
                var size = console.size();
                String context = editor == planEditor && replaceablePreflight()
                        ? "Training has not started. " + trainingActionLabel() + " checks the edited plan again before starting."
                        : active() ? "Editing next execution only; current run keeps its inputs and settings."
                        : editor == predictionEditor ? "Prediction model: "
                            + (prediction.fieldValue("model").isBlank() ? "Choose a source model" : prediction.fieldValue("model")) + " | " + notice
                        : executable ? "Artifact: " + (model == null ? "F2 opens a model" : modelName()) + " | " + notice : notice;
                console.render(editor.frame(size.getColumns(), size.getRows(), context), editor.cursor(size.getColumns(), size.getRows()));
                var key = TuiScreens.read(console, 100);
                if (key.kind() == TuiConsole.Kind.EOF) { section = null; return; }
                if (key.kind() == TuiConsole.Kind.ESCAPE) {
                    section = editor == dataEditor ? dataBack : TuiNavigation.Section.HOME;
                    dataBack = TuiNavigation.Section.HOME;
                    return;
                }
                var prepared = replaceablePreflight() && editor.form() == plan ? training : null;
                var reviewedInputs = prepared == null ? List.<String>of() : plan.inputValues();
                try {
                    if (key.kind() == TuiConsole.Kind.F2) {
                        if (editor.selectedPath()) {
                            var path = TuiFiles.chooseField(console, editor.selectedValue(), editor.selectedName());
                            if (path != null) { editor.selectedValue(path.toString()); data = null; }
                        } else if (editor.form() == prediction) choosePredictionModel();
                        else { open(); return; }
                    } else if (key.kind() == TuiConsole.Kind.F3 && editor.canPreview()) preview(editor.selectedName().startsWith("validation-"));
                    else if (key.kind() == TuiConsole.Kind.F5 && editor.canCheck()) check();
                    else if (key.kind() == TuiConsole.Kind.ENTER && editor.button()) {
                        switch (editor.buttonAction()) {
                            case "$submit" -> { if (start(editor.form() == prediction)) return; }
                            case "$actionExecution" -> {
                                if (active()) { notice = "Stop the active execution before changing its execution settings."; continue; }
                                editor.form().unlockExecutionSettings();
                                notice = "Execution settings unlocked. Resume preserves training state and verifies a changed backend before continuing.";
                            }
                            case "$actionProfile" -> {
                                var lines = new ArrayList<>(editor.form().optimizationDetails());
                                var profile = editor.form().optimizationProfile();
                                int count = Integer.parseInt(profile.getOrDefault("optimization.candidate.count", "0"));
                                if (count > 0) lines.add("Candidate comparison:");
                                for (int i = 0; i < count; i++) {
                                    String prefix = "optimization.candidate." + i + ".";
                                    lines.add(profile.get(prefix + "target") + ": " + profile.get(prefix + "status"));
                                    if (profile.containsKey(prefix + "median-ns")) lines.add("Measured batch time: " + String.format(java.util.Locale.ROOT, "%.3f ms", Long.parseLong(profile.get(prefix + "median-ns")) / 1e6));
                                    if (profile.containsKey(prefix + "parameters")) lines.add("Parameters: " + profile.get(prefix + "parameters"));
                                }
                                TuiScreens.text(console, "DEVICE / Selected profile", lines);
                            }
                            case "$actionRetune" -> {
                                if (active()) { notice = "Stop the active execution before benchmarking so timings can be compared fairly."; continue; }
                                editor.form().retune();
                                io.github.pho001.synaptik.execution.RuntimeOptimization.Result tuned;
                                try { tuned = TuiOptimization.show(console, editor.options(), editor.form() == prediction, editor.form()::optimizationStatus); }
                                finally { editor.form().cancelRetune(); }
                                if (tuned != null) {
                                    var settings = editor.form().options().optimization();
                                    editor.form().optimizationConfiguration(new io.github.pho001.synaptik.execution.RuntimeOptimization.Settings(settings.autotuning(), settings.budgetSeconds(), false), tuned.configuration(), true);
                                    editor.form().optimizationProfile(tuned.configuration(), "Complete");
                                    notice = "Optimization complete. Profile selected for this plan; it will be stored with the checkpoint.";
                                } else { editor.form().cancelRetune(); notice = "Optimization cancelled; model and training progress are unchanged."; }
                            }
                            case "$actionModel" -> choosePredictionModel();
                            case "$actionData" -> { dataBack = TuiNavigation.Section.TRAINING; section = TuiNavigation.Section.DATA; return; }
                            case "$actionTrainingProgram" -> { openTrainingProgram(); return; }
                            case "$actionPlan" -> { showPlan = true; section = TuiNavigation.Section.TRAINING; return; }
                            case "$actionFineTune" -> { fineTune(); return; }
                            case "$actionCheck" -> check();
                            case "$actionPreview" -> preview(false);
                            case "$actionValidation" -> preview(true);
                            case "$actionPreviewPrediction" -> previewPrediction();
                            case "$actionGenerateText" -> interactivePrediction(false);
                            case "$actionCamera" -> interactivePrediction(true);
                            case "$actionSplit" -> split();
                            case "$actionTextSequences" -> prepareTextSequences(false);
                            case "$actionTextValidation" -> prepareTextSequences(true);
                            case "$actionLocateTraining" -> locateSavedData(false);
                            case "$actionLocateValidation" -> locateSavedData(true);
                            case "$actionProgress" -> { if (training == null) notice = "No execution yet. Check the plan, then start."; else { showPlan = false; return; } }
                            case "$actionResult" -> {
                                if (training == null || !training.done()) notice = "The training result becomes available after the run finishes.";
                                else { training.workspace().showResult(); showPlan = false; return; }
                            }
                            case "$actionPredictions" -> {
                                if (predicting != null && predicting.done()) {
                                    predicting.workspace().showResult();
                                    showPredictionPlan = false;
                                    return;
                                }
                            }
                            default -> { }
                        }
                    } else if (key.kind() == TuiConsole.Kind.ENTER) editor.nextField();
                    else if (key.kind() != TuiConsole.Kind.TIMEOUT) editor.handle(key, size.getRows() - 5);
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (RunPreparation.InputMismatch failure) {
                    editor.failure(failure);
                    if (editor == planEditor && reviewInputMismatch(failure)) return;
                }
                catch (IOException | RuntimeException failure) {
                    editor.failure(failure);
                    if (editor != dataEditor && editor.errorField() != null && List.of("data", "pipeline", "validation-data", "validation-pipeline").contains(editor.errorField())) {
                        dataEditor().failure(failure); section = TuiNavigation.Section.DATA; return;
                    }
                } finally {
                    if (prepared != null && training == prepared && !reviewedInputs.equals(plan.inputValues())) {
                        training = null;
                        prepared.close();
                        notice = "Plan changed. Review the updated plan before starting training.";
                    }
                }
            }
        } finally { console.setDetails(previousDetails); }
    }

    private void locateSavedData(boolean validation) throws IOException {
        String field = plan.sourceField(validation);
        if (field.equals("none")) field = "validation-data";
        var path = TuiFiles.chooseField(console, plan.fieldValue(field), field);
        if (path == null) return;
        plan.value(field, path);
        data = null;
        notice = "Saved data location selected. Review the plan to verify the checkpoint's source identity.";
    }

    private boolean reviewInputMismatch(RunPreparation.InputMismatch failure) throws IOException {
        var actions = new ArrayList<String>();
        int port = failure.inputIndex.orElse(-1);
        if (port >= 0 && model != null && model.document().run() == null && !active()
                && model.document().model().program().source().isEmpty()
                && port < model.document().model().program().inputNames().size())
            actions.add("Open model input " + port + "...");
        boolean validation = failure.phase == Execution.Phase.EVALUATION;
        String preview = validation ? "Preview validation data" : "Preview training data";
        actions.add(preview);
        actions.add("Back to plan");
        var choice = TuiScreens.choose(console, failure.getMessage(), actions, value -> value);
        if (preview.equals(choice)) {
            preview(validation);
        } else if (choice != null && choice.startsWith("Open model input ")) {
            openBuilder(new BuilderRequest(BuilderEntry.REPAIR_INPUT, port));
            return true;
        }
        return false;
    }
    private void choosePredictionModel() throws IOException {
        var path = TuiFiles.chooseArtifact(console, prediction.fieldValue("model"));
        if (path == null) return;
        var opened = TuiScreens.load(console, "Open prediction model", () -> ArtifactInspection.open(path));
        if (opened == null) return;
        prediction.value("model", opened.options().modelOrRun());
        prediction.optimizationProfile(Map.of(), "Waiting for confirmed start");
        notice = "Prediction model: " + opened.options().modelOrRun();
    }

    private void previewPrediction() throws IOException {
        var modelPath = prediction.fieldValue("model");
        var dataPath = prediction.fieldValue("data");
        if (modelPath.isBlank() || dataPath.isBlank()) throw new IllegalArgumentException("Select a model and prediction input file first.");
        var options = CliOptions.parse("preview", "--model", modelPath, "--data", dataPath);
        var preview = TuiScreens.load(console, "Check prediction input", () -> new DataInspector(options, false, DataPreview.loadPrediction(options)));
        if (preview != null) new DataScreen(console, preview, null, null).show();
    }

    private void interactivePrediction(boolean camera) throws IOException {
        if (active()) throw new IllegalStateException("Finish the current execution before opening another prediction session.");
        String source = prediction.fieldValue("model");
        Path path = source.isBlank() ? TuiFiles.chooseArtifact(console, "") : Path.of(source);
        if (path == null) return;
        var opened = TuiScreens.load(console, "Open prediction model", () -> ArtifactInspection.open(path));
        if (opened == null) return;
        if (source.isBlank()) prediction.value("model", opened.options().modelOrRun());
        var saved = opened.document().run();
        var typedSource = saved != null ? TrainingConfiguration.savedSource(saved, opened.options().modelOrRun(), false)
                : model != null && model.options().modelOrRun().equals(opened.options().modelOrRun()) ? draftSource(false) : null;
        var device = new InteractiveInference.Device(prediction.runtimeConfiguration(), prediction.optimizationSettings(), prediction.optimizationProfile());
        if (camera) {
            Map<String, String> preprocessing = Map.of();
            if (typedSource != null && typedSource.pipeline() != null) {
                if (!typedSource.frozen().isEmpty()) preprocessing = typedSource.frozen();
                else {
                    var loaded = TuiScreens.load(console, "Read training image settings", () -> typedSource.config().configuration());
                    if (loaded == null) return;
                    preprocessing = loaded;
                }
            }
            CameraPredictionScreen.show(console, opened, device, preprocessing);
        } else {
            Path vocabulary = typedSource == null || typedSource.data() == null ? null : TextSequences.vocabularyFor(typedSource.data());
            GenerateTextScreen.show(console, opened, device, vocabulary != null && java.nio.file.Files.isRegularFile(vocabulary) ? vocabulary : null);
        }
    }
    private void preview(boolean validation) throws IOException {
        var args = new ArrayList<String>(List.of("preview"));
        String prefix = validation ? "validation-" : "";
        for (String name : List.of("data", "pipeline")) {
            var value = plan.fieldValue(prefix + name);
            if (!value.isBlank()) { args.add("--" + name); args.add(value); }
        }
        var draft = fineTuningReset == null ? null : model.document().model();
        if (fineTuningPlan && draft == null) { args.add("--model"); args.add(plan.fieldValue("model")); }
        else if (model != null && draft == null) {
            args.add(model.options().run() == null ? "--model" : "--run"); args.add(model.options().modelOrRun().toString());
        }
        if (validation) args.add("--validation");
        var options = CliOptions.parse(args.toArray(String[]::new));
        var preview = data != null && samePreview(data.options(), options) && data.validation() == validation ? data
                : TuiScreens.load(console, "Independent data preview", () -> DataInspector.load(options, validation, draft));
        if (preview != null) data = new DataScreen(console, preview, null, current -> TuiScreens.load(console, "Refresh independent preview", () -> DataInspector.load(options, validation, draft))).show();
    }
    private static boolean samePreview(CliOptions a, CliOptions b) {
        return java.util.Objects.equals(a.data(), b.data()) && java.util.Objects.equals(a.pipeline(), b.pipeline())
                && java.util.Objects.equals(a.model(), b.model()) && java.util.Objects.equals(a.run(), b.run())
                && a.seed() == b.seed() && a.shuffle() == b.shuffle() && a.validationPreview() == b.validationPreview();
    }
    private void check() throws IOException {
        if (predictionOnly()) {
            planEditor().failure(new IllegalArgumentException("This model is inference-only. Open Predict to run it."));
            return;
        }
        var options = planEditor().options();
        var draft = fineTuningReset == null ? null : model.document().model();
        var report = TuiScreens.load(console, "Check training plan", () -> { try (var prepared = RunPreparation.open(options, draft)) { return prepared.summary(); } });
        if (report != null) { planEditor().checked(); TuiScreens.text(console, "PLAN CHECK / no native runtime opened", report); notice = "Plan check passed. Select " + trainingActionLabel() + " to open preflight."; }
    }
    private boolean start(boolean predict) throws IOException {
        if (!predict && pendingResult()) { reviewTrainingResult(training); return false; }
        if (!predict && predictionOnly()) { openPredictionPlan(); return true; }
        if (active() && (predict || !replaceablePreflight()))
            throw new IllegalStateException(predicting != null && !predicting.done()
                    ? "Prediction is running. Open View prediction progress to follow or stop it."
                    : "Training is active. Open Training progress to follow, save or stop it.");
        if (!predict && needsTrainingModel() && !saveTrainingModel()) return true;
        var options = predict ? predictionEditor().options() : planEditor().options();
        if (!predict && experiment != null) {
            var draftOptions = options;
            var draft = fineTuningReset == null ? null : model.document().model();
            var checked = TuiScreens.load(console, "Check model and data before preparing experiment files", () -> {
                try (var prepared = RunPreparation.open(draftOptions, draft)) { return prepared.options(); }
            });
            if (checked == null) return false;
            options = fineTuningReset == null ? ExperimentScreen.prepare(console, experiment, options) : prepareFineTuning(checked);
            if (options == null) return false;
            plan = new TuiForm(plan.command(), options);
            if (options.run() != null) plan.rememberRun(model.document().run());
            resetEditors();
        }
        if (!predict && options.checkpoint() == null) {
            Path input = options.modelOrRun().toAbsolutePath();
            Path destination = SnapshotFiles.suggest(input.getParent(), options.epochs());
            // A suggested destination is made explicit in the review before execution.
            (predict ? prediction : plan).value("checkpoint", destination);
            options = predict ? predictionEditor().options() : planEditor().options();
        }
        var existingOutputs = new LinkedHashSet<Path>();
        var monitor = options.monitor();
        for (Path path : new Path[] {options.checkpoint(), options.saveModel(), options.saveInference(), options.output(),
                monitor == null ? null : monitor.bestCheckpoint().orElse(null)})
            if (path != null && java.nio.file.Files.exists(path, java.nio.file.LinkOption.NOFOLLOW_LINKS)) existingOutputs.add(path);
        for (Path path : existingOutputs)
            if (!TuiFiles.confirmReplacement(console, path)) return false;
        launch(options, predict);
        return true;
    }

    private boolean saveTrainingModel() throws IOException {
        if (builderDraft == null) {
            var draft = ModelBuilderScreen.open(console, model, true);
            if (draft == null) return false;
            setBuilderDraft(draft);
        }
        var opened = builderDraft.saveForTraining();
        if (opened == null) {
            planEditor = null;
            return false;
        }
        var previousPlan = plan;
        var previousPrediction = prediction;
        var previousModel = model == null ? null : model.options().modelOrRun();
        var receipt = splitReceipt;
        adopt(new ModelInspector(opened.document(), opened.options()));
        keepPredictionSettings(previousPrediction, previousModel);
        plan = previousPlan;
        var path = opened.options().modelOrRun();
        plan.value("model", path);
        plan.optimizationProfile(java.util.Map.of(), "Waiting for confirmed start");
        splitReceipt = receipt;
        setBuilderDraft(null);
        builderReturnsToPlan = false;
        notice = "Training model saved: " + path;
        return true;
    }
    private void launch(CliOptions options, boolean predict) {
        if (predict) {
            if (predicting != null) predicting.close();
            predicting = new TuiRunScreen(console, navigation, runs.create(options, false), options, this::openConfigured);
            predicting.managed(); predicting.start(); showPredictionPlan = false; section = TuiNavigation.Section.PREDICT;
        } else {
            if (training != null) { training.releaseCompletedCheckpoint(); training.close(); }
            savedResult = null;
            trainingPlanAtLaunch = plan.draft();
            training = new TuiRunScreen(console, navigation, runs.create(options, true), options, this::openConfigured).onCompletion(this::reviewTrainingResult);
            training.managed(); training.start(); showPlan = false; section = TuiNavigation.Section.TRAINING;
        }
    }
    private void openConfigured(TuiForm form, String message) throws IOException {
        notice = message;
        if (form.command().equals("inspect")) { open(); return; }
        if (form.command().equals("resume")) {
            if (active()) { notice = "An execution is active. Stop it before restoring a checkpoint."; return; }
            Path source = Path.of(form.fieldValue("run"));
            var opened = TuiScreens.load(console, "Load checkpoint for training", () -> ArtifactInspection.open(source));
            if (opened == null) return;
            if (opened.document().run() == null) throw TrainingConfiguration.noRun(source);
            if (!confirmArtifactReplacement()) return;
            activateArtifact(opened);
            plan.focus("epochs"); notice = message;
        } else { plan = form; resetEditors(); }
        throw new TuiNavigation.Jump(TuiNavigation.Section.TRAINING, TuiNavigation.View.PLAN);
    }
    private void split() throws IOException {
        if (active() || plan.command().equals("resume")) {
            notice = "Saved runs reuse their existing split. Creating another split requires a new experiment from a model artifact."; return;
        }
        var result = DataSplitScreen.show(console, plan);
        if (result != null) {
            splitReceipt = result.receipt();
            plan.value(result.pipeline() ? "pipeline" : "data", result.training());
            plan.value(result.pipeline() ? "validation-pipeline" : "validation-data", result.validation());
            notice = "Data files created. Training and Resume will use these fixed sources.";
            dataEditor = null; planEditor = null; data = null;
            throw new TuiNavigation.Jump(TuiNavigation.Section.DATA);
        }
    }
    private void prepareTextSequences(boolean validation) throws IOException {
        if (active() || plan.command().equals("resume")) {
            notice = "Prepare new data from a new training plan or a fine-tuning phase.";
            return;
        }
        String current = plan.fieldValue(validation ? "validation-data" : "data");
        String source = current.endsWith(".tsv") || current.endsWith(".txt") ? current : "";
        Path vocabulary = null;
        if (validation) {
            String trainingSource = plan.fieldValue("data");
            if (trainingSource.isBlank()) throw new IllegalArgumentException("Attach prepared text training data first.");
            vocabulary = TextSequences.vocabularyFor(Path.of(trainingSource));
            if (!java.nio.file.Files.isRegularFile(vocabulary))
                throw new IllegalArgumentException("Choose prepared text training data with its vocabulary file.");
        } else if (fineTuningPlan) {
            var saved = TrainingConfiguration.savedSource(model.document().run(), model.options().modelOrRun(), false);
            if (saved.data() != null) {
                Path candidate = TextSequences.vocabularyFor(saved.data());
                if (java.nio.file.Files.isRegularFile(candidate)) vocabulary = candidate;
            }
        }
        var result = TextSequenceScreen.show(console, source, vocabulary, validation);
        if (result == null) return;
        var receipt = new ArrayList<String>();
        receipt.add((validation ? "Validation: " : "Training: ") + result.batches());
        receipt.add("Character vocabulary (" + result.vocabularySize() + " IDs): " + result.vocabulary());
        plan.value(validation ? "validation-data" : "data", result.batches());
        if (result.validation() != null) {
            plan.value("validation-data", result.validation());
            receipt.add("Validation: " + result.validation());
        }
        splitReceipt = List.copyOf(receipt);
        notice = "Text sequences created and attached as " + (validation ? "validation" : "training") + " data.";
        dataEditor = null; planEditor = null; data = null;
        throw new TuiNavigation.Jump(TuiNavigation.Section.DATA);
    }
    private List<String> availableActions() {
        var choices = new ArrayList<>(List.of("Go to Overview"));
        if (!active()) choices.addAll(List.of("Open…", StudioArtifact.MODEL_FILE.openLabel(), IMPORT_ONNX,
                StudioArtifact.TRAINING_SNAPSHOT.openLabel(), "New Model..."));
        if (model != null || builderDraft != null) choices.add("Go to Model");
        choices.add("Go to Data");
        if (training != null || builderDraft != null || !predictionOnly()) choices.add("Go to Training plan");
        if (training != null) choices.add("Go to Training progress");
        if (training != null && training.done()) choices.add("Go to Training results");
        choices.add("Go to Predict");
        if (predicting != null) choices.add(predicting.done() ? "View prediction results" : "View prediction progress");
        if (model != null) {
            choices.add("Save or export active file...");
            if (model.document().run() != null && !active()) {
                choices.add("Resume from training snapshot");
                if (experiment == null) choices.add("Start new run from these weights");
            }
            if (!active() && experiment == null) choices.add("Create experiment directory / copy prepared data...");
            if (!active() && model.document().run() != null) choices.add("Fine-tune with new data...");
            if (!active() && experiment != null) choices.add("Open experiment snapshot...");
        }
        if (!active() && !buildingDraft && canConfigureTrainingProgram()) choices.add(trainingProgramAction());
        if (pendingResult()) choices.add("Review training result / choose active snapshot");
        if (training != null && !training.done()) {
            var run = training.workspace();
            choices.add(run.view().ready() ? "Cancel preflight" : "Stop training");
            if (run.canPause()) choices.add("Pause training");
            if (run.canContinue()) choices.add("Continue paused training");
            if (run.canSaveTraining())
                choices.addAll(List.of("Save live training snapshot", "Save live model file", "Export live inference model"));
        }
        if (predicting != null && !predicting.done()) choices.add("Stop prediction");
        if (!active() && !pendingResult()) {
            if (!buildingDraft && (builderDraft != null || model != null && model.document().run() == null))
                choices.add("Edit model...");
            if (model != null) choices.add("Edit as New Model...");
        }
        return choices;
    }

    private static TuiTheme.Role actionRole(String value) {
        return switch (value) {
            case "Go to Model", "New Model...", "Edit model...", "Edit as New Model...",
                    "Open…", "Open model file...", IMPORT_ONNX, "Save live model file", "Export live inference model" -> TuiTheme.Role.MODEL_FILE;
            case "Open training snapshot...", "Resume from training snapshot", "Save live training snapshot",
                    "Open experiment snapshot...",
                    "Review training result / choose active snapshot" -> TuiTheme.Role.TRAINING_SNAPSHOT;
            case "Go to Data" -> TuiTheme.Role.TRAINING_DATA;
            default -> TuiTheme.Role.ACCENT;
        };
    }

    private void actions() throws IOException {
        var choices = availableActions();
        TuiConsole.Actions local = console.localActions();
        if (local != null) choices.add("Actions for this view...");
        String selected = TuiScreens.choose(console, "STUDIO ACTIONS / / filters", choices, value -> value, TuiApplication::actionRole);
        if (selected == null) return;
        if (buildingDraft && switch (selected) {
            case "New Model...", "Edit model...", "Edit as New Model...", "Resume from training snapshot",
                    "Create experiment directory / copy prepared data...", "Fine-tune with new data...", "Start new run from these weights",
                    "Review training result / choose active snapshot" -> true;
            default -> false;
        }) throw new TuiNavigation.Jump(() -> performAction(selected, local));
        performAction(selected, local);
    }

    private void performAction(String selected, TuiConsole.Actions local) throws IOException {
        switch (selected) {
            case "Go to Overview" -> throw new TuiNavigation.Jump(TuiNavigation.Section.HOME);
            case "Go to Model" -> throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL);
            case "Go to Data" -> throw new TuiNavigation.Jump(TuiNavigation.Section.DATA);
            case "Go to Training plan" -> throw new TuiNavigation.Jump(TuiNavigation.Section.TRAINING, TuiNavigation.View.PLAN);
            case "Go to Training progress" -> throw new TuiNavigation.Jump(TuiNavigation.Section.TRAINING, TuiNavigation.View.PROGRESS);
            case "Go to Training results" -> throw new TuiNavigation.Jump(TuiNavigation.Section.TRAINING, TuiNavigation.View.RESULT);
            case "Go to Predict" -> throw new TuiNavigation.Jump(TuiNavigation.Section.PREDICT, TuiNavigation.View.PLAN);
            case "View prediction progress" -> throw new TuiNavigation.Jump(TuiNavigation.Section.PREDICT, TuiNavigation.View.PROGRESS);
            case "View prediction results" -> throw new TuiNavigation.Jump(TuiNavigation.Section.PREDICT, TuiNavigation.View.RESULT);
            case "Open…", "Open model file...", "Open training snapshot..." -> {
                var kind = switch (selected) {
                    case "Open model file..." -> StudioArtifact.MODEL_FILE;
                    case "Open training snapshot..." -> StudioArtifact.TRAINING_SNAPSHOT;
                    default -> null;
                };
                var opened = chooseArtifact(kind);
                if (opened != null)
                    throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL, () -> activateArtifact(opened));
            }
            case IMPORT_ONNX -> {
                var opened = chooseOnnxImport();
                if (opened != null) throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL, () -> activateArtifact(opened));
            }
            case "New Model..." -> { openBuilder(BuilderEntry.CREATE); throw new TuiNavigation.Jump(section); }
            case "Edit model..." -> { openBuilder(BuilderEntry.EDIT); throw new TuiNavigation.Jump(section); }
            case "Edit as New Model..." -> { openBuilder(BuilderEntry.EDIT_AS_NEW); throw new TuiNavigation.Jump(section); }
            case "Configure training program...", "Edit training program..." -> { openTrainingProgram(); throw new TuiNavigation.Jump(section); }
            case "Pause training" -> training.action('p');
            case "Continue paused training" -> training.action('r');
            case "Stop training" -> training.action('s');
            case "Cancel preflight" -> training.action('s');
            case "Stop prediction" -> predicting.action('s');
            case "Save live training snapshot" -> training.action('w');
            case "Save live model file" -> training.action('m');
            case "Export live inference model" -> training.action('i');
            case "Resume from training snapshot" -> openConfigured(new TuiForm("resume",
                    CliOptions.parse("resume", "--run", model.options().modelOrRun().toString())),
                    "Review the snapshot's target epochs, then confirm start after preflight.");
            case "Start new run from these weights" -> {
                if (!confirmSetupReplacement()) return;
                plan = TuiForm.forArtifact("train", model.options(), model.document());
                resetEditors();
                notice = "New run from saved weights. Choose data; the optimizer, sampler and progress start fresh.";
                throw new TuiNavigation.Jump(TuiNavigation.Section.TRAINING, TuiNavigation.View.PLAN);
            }
            case "Save or export active file..." -> save();
            case "Create experiment directory / copy prepared data..." -> { createExperiment(); throw new TuiNavigation.Jump(section); }
            case "Open experiment snapshot..." -> {
                if (openSnapshot()) throw new TuiNavigation.Jump(TuiNavigation.Section.MODEL);
            }
            case "Fine-tune with new data..." -> { fineTune(); throw new TuiNavigation.Jump(section, TuiNavigation.View.PLAN); }
            case "Review training result / choose active snapshot" -> {
                var previous = model;
                reviewTrainingResult(training);
                if (section == TuiNavigation.Section.MODEL && previous != model) throw new TuiNavigation.Jump(section);
            }
            case "Actions for this view..." -> { if (local != null) local.open(); }
            default -> { }
        }
    }
    private boolean pendingResult() { return training != null && training.done() && training.completedCheckpoint() != null; }
    private boolean createExperiment() throws IOException {
        if (model == null) { open(); if (model == null) return false; }
        if (active()) throw new IllegalStateException("Wait for training cleanup before creating an experiment");
        if (pendingResult()) { reviewTrainingResult(training); if (pendingResult()) return false; }
        if (experiment != null) return true;
        if (!discardSuspendedDraft()) return false;
        var drafts = new java.util.HashMap<String, String>();
        for (String name : plan.names()) if (!TuiForm.path(name)) drafts.put(name, plan.fieldValue(name));
        boolean trainingConfigured = model.document().model().program().training().isPresent();
        var trainingSource = draftSource(false);
        var validationSource = draftSource(true);
        var unattached = new ExperimentData.Source(null, null);
        var created = ExperimentScreen.create(console, model, trainingConfigured ? trainingSource : unattached,
                trainingConfigured ? validationSource : unattached);
        if (created == null) return false;
        var opened = TuiScreens.commit(console, "Open prepared experiment", () -> ArtifactInspection.open(created.active()));
        var previousPrediction = prediction;
        var previousModel = model.options().modelOrRun();
        adopt(new ModelInspector(opened.document(), opened.options()));
        keepPredictionSettings(previousPrediction, previousModel);
        drafts.forEach(plan::value);
        if (!trainingConfigured) {
            plan.value("data", trainingSource.data());
            plan.value("pipeline", trainingSource.pipeline());
            plan.value("validation-data", validationSource.data());
            plan.value("validation-pipeline", validationSource.pipeline());
        }
        notice = "Experiment created: " + created.root() + (trainingConfigured && trainingSource.present()
                ? ". Prepared data copied." : ".");
        section = TuiNavigation.Section.HOME; return true;
    }
    private ExperimentData.Source draftSource(boolean validation) {
        String prefix = validation ? "validation-" : "";
        String batches = plan.fieldValue(prefix + "data"), pipeline = plan.fieldValue(prefix + "pipeline");
        var frozen = new java.util.TreeMap<String, String>();
        if (!pipeline.isBlank() && model != null && model.document().run() != null) {
            var saved = model.document().run(); String savedPrefix = validation ? "validation." : "training.";
            Path original = TrainingConfiguration.path(saved.configuration(), savedPrefix + "pipeline", model.options().modelOrRun());
            if (Path.of(pipeline).toAbsolutePath().normalize().equals(original)) saved.configuration().forEach((key, value) -> {
                if (key.startsWith(savedPrefix + "property.")) frozen.put(key.substring((savedPrefix + "property.").length()), value);
            });
        }
        return new ExperimentData.Source(batches.isBlank() ? null : Path.of(batches), pipeline.isBlank() ? null : Path.of(pipeline), frozen);
    }
    private void fineTune() throws IOException {
        if (active()) throw new IllegalStateException("Wait for the active execution to finish before fine-tuning");
        if (pendingResult()) { reviewTrainingResult(training); if (pendingResult()) return; }
        if (model == null || model.document().run() == null) throw new IllegalArgumentException("Choose a training snapshot to fine-tune");
        if (fineTuningPlan) { section = TuiNavigation.Section.DATA; return; }
        String choice = TuiScreens.choose(console, "FINE-TUNING / optimizer state for the new phase", List.of(
                "Reset optimizer, accumulation and learning-rate progress; keep model weights",
                "Preserve optimizer state; start fresh data and epoch counters"), value -> value);
        if (choice == null) return;
        if (plan.draftChanged() && !"Discard settings and start fine-tuning".equals(TuiScreens.choose(console,
                "Unsaved training plan", List.of("Keep current plan", "Discard settings and start fine-tuning"), value -> value))) return;
        if (experiment == null && !createExperiment()) return;
        if (!discardSuspendedDraft()) return;
        fineTuningReset = choice.startsWith("Reset");
        plan = new TuiForm("train");
        plan.value("model", model.options().modelOrRun());
        fineTuningPlan = true; resetEditors(); showPlan = true;
        notice = "Fine-tuning draft. Attach training and optional validation data, then review the plan.";
        section = TuiNavigation.Section.DATA;
    }

    private CliOptions prepareFineTuning(CliOptions options) throws IOException {
        Path parent = model.options().modelOrRun();
        var project = experiment;
        var sourceModel = model.document().model();
        boolean reset = fineTuningReset;
        var files = TuiScreens.load(console, "Review new fine-tuning data", () -> project.newDataPlan(options, parent));
        if (files == null) return null;
        var review = new InspectorContent.Builder().section("New fine-tuning phase", List.of(
                new InspectorContent.Field("Starting snapshot", parent.toString()),
                new InspectorContent.Field("Optimizer", reset ? "Reset captured training state" : "Preserve captured training state"),
                new InspectorContent.Field("Training", source(false)), new InspectorContent.Field("Validation", source(true)),
                new InspectorContent.Field("Data destination", files.destination().toString()),
                new InspectorContent.Field("Data files", files.files() + " files / " + files.bytes() + " bytes"),
                new InspectorContent.Note("Creates a new phase with its own initialized model and prepared data."))).build();
        if (!ExperimentScreen.review(console, "FINE-TUNING / review new files", review, "Create phase and copy data")) return null;
        var prepared = ExperimentScreen.copy(console, "PREPARING FINE-TUNING PHASE", files.destination(), (cancelled, progress) -> {
            ExperimentData.check(cancelled);
            Path phase = project.createFineTuning(parent, sourceModel, reset);
            try {
                return project.attach(options.withArtifact(phase.resolve("model.synmodel"), null), files, cancelled, progress);
            } catch (IOException | RuntimeException | Error failure) {
                try { Experiment.removeTree(phase); }
                catch (IOException cleanup) { failure.addSuppressed(cleanup); }
                throw failure;
            }
        });
        if (prepared != null) fineTuningReset = null;
        return prepared;
    }
    private void reviewTrainingResult(TuiRunScreen owner) throws IOException {
        if (owner != training || owner.completedCheckpoint() == null || resultReviewOpen) return;
        resultReviewOpen = true;
        try { reviewTrainingResultOpen(owner); }
        finally { resultReviewOpen = false; }
    }
    private void reviewTrainingResultOpen(TuiRunScreen owner) throws IOException {
        var checkpoint = owner.completedCheckpoint();
        var options = owner.workspace().options();
        var project = Experiment.find(options.modelOrRun());
        Path saved = savedTrainingResult(owner);
        var decision = TrainingResultScreen.show(console, checkpoint, owner.artifact(),
                model == null ? null : model.options().modelOrRun(), saved, project != null);
        if (decision == TrainingResultScreen.Decision.LATER) { notice = "Training result retained. Use Review training result when ready."; owner.notice(notice); return; }
        if (decision == TrainingResultScreen.Decision.DISCARD) {
            owner.releaseCompletedCheckpoint(); resultDecidedFor = owner;
            notice = "Unapplied result discarded. Active model, saved snapshots, prepared data and training report are kept."; owner.notice(notice); return;
        }
        if (decision == TrainingResultScreen.Decision.USE && plan.draftChanged() && !plan.draft().equals(trainingPlanAtLaunch)
                && !"Discard settings and use result".equals(TuiScreens.choose(console, "Unsaved training plan",
                List.of("Keep current plan", "Discard settings and use result"), value -> value))) return;
        boolean export = decision == TrainingResultScreen.Decision.EXPORT;
        Path phase = project == null ? null : project.phase(options.modelOrRun());
        Path destination = export || project != null && saved != null && (!saved.startsWith(phase) || !project.contains(saved)) ? null : saved;
        if (destination == null) {
            Path directory = project == null || export ? options.modelOrRun().toAbsolutePath().getParent() : phase;
            String title = switch (decision) {
                case USE -> "Save and use training snapshot / creates a new file";
                case SAVE -> "Save training result / creates a new file";
                default -> "Export result copy / creates a new file";
            };
            Path suggested = SnapshotFiles.suggest(directory, SnapshotFiles.epochs(checkpoint));
            Path chosen = TuiScreens.prompt(console, title, suggested.toString(),
                    value -> TuiFiles.chooseDestination(console, value, StudioArtifact.TRAINING_SNAPSHOT), value -> {
                        if (value.isBlank()) throw new IllegalArgumentException("Choose a snapshot file");
                        Path path = Path.of(value).toAbsolutePath().normalize();
                        StudioArtifact.TRAINING_SNAPSHOT.requireName(path);
                        if (project != null && !export && (!path.startsWith(phase) || !project.contains(path)))
                            throw new IllegalArgumentException("Choose a file inside this phase (" + project.root().relativize(phase) + "), or use Export copy.");
                        return TuiScreens.commit(console, "Save completed training snapshot",
                                () -> SnapshotFiles.saveNew(path, RunFiles.rebase(
                                        checkpoint, Workflow.checkpointAnchor(options), path)));
                    });
            if (chosen == null) return;
            destination = chosen;
            if (!export) savedResult = chosen;
        }
        if (decision != TrainingResultScreen.Decision.USE) {
            notice = (export ? "Exported training snapshot copy: " : "Training result saved: ") + destination;
            owner.notice(notice);
            return;
        }
        if (!discardSuspendedDraft()) return;
        Path file = destination;
        var previousGlobal = console.setGlobalActions(null);
        var previousActions = console.setActions(null);
        var previousWorkspace = console.setWorkspace(null);
        ArtifactInspection.Opened opened;
        try {
            // Complete the accepted file/pointer update before another navigation action can replace the experiment.
            opened = TuiScreens.commit(console, "Use completed training snapshot", () -> {
                var loaded = ArtifactInspection.open(file);
                if (project != null) project.use(file);
                return loaded;
            });
        } finally {
            console.setWorkspace(previousWorkspace); console.setActions(previousActions); console.setGlobalActions(previousGlobal);
        }
        var previousPrediction = prediction;
        Path previousModel = model == null ? null : model.options().modelOrRun();
        adopt(new ModelInspector(opened.document(), opened.options()));
        keepPredictionSettings(previousPrediction, previousModel);
        owner.releaseCompletedCheckpoint(); resultDecidedFor = owner;
        notice = "Active training snapshot updated: " + file + ". Completed training report retained.";
        owner.notice(notice);
    }

    private Path savedTrainingResult(TuiRunScreen owner) {
        return savedResult == null ? owner.finalSavedSnapshot() : savedResult;
    }
    private void save() throws IOException {
        var kinds = model.document().run() == null ? List.of('m', 'i', 'o') : List.of('w', 'm', 'i', 'o');
        var code = TuiScreens.choose(console, "SAVE / choose file type", kinds, value -> switch (value) {
            case 'w' -> "Model with saved run (.synmodel) · Resume";
            case 'm' -> "Model file (.synmodel) · Structure and weights";
            case 'o' -> "Export ONNX (.onnx) · Choose profile";
            default -> "Inference export (.synmodel) · Inference graph and its state";
        }, value -> (value == 'w' ? StudioArtifact.TRAINING_SNAPSHOT
                : value == 'o' ? StudioArtifact.ONNX_MODEL : StudioArtifact.MODEL_FILE).role());
        if (code == null) return;
        var onnx = code == 'o' ? TuiScreens.choose(console, "ONNX EXPORT / Choose domain and scope", List.of(
                Onnx.ExportOptions.DEFAULT, new Onnx.ExportOptions(true, false),
                new Onnx.ExportOptions(false, true), new Onnx.ExportOptions(true, true)), TuiApplication::onnxProfile)
                : Onnx.ExportOptions.DEFAULT;
        if (onnx == null) return;
        var kind = code == 'w' ? StudioArtifact.TRAINING_SNAPSHOT : code == 'o' ? StudioArtifact.ONNX_MODEL : StudioArtifact.MODEL_FILE;
        var source = model.options().modelOrRun().toAbsolutePath();
        String filename = source.getFileName().toString();
        String stem = filename.substring(0, filename.lastIndexOf('.')) + (code == 'i' ? "-inference" : "-export");
        Path suggested = source.resolveSibling(stem + kind.extension());
        for (int suffix = 2; java.nio.file.Files.exists(suggested); suffix++)
            suggested = source.resolveSibling(stem + "-" + suffix + kind.extension());
        String format = code == 'o' ? "ONNX export" : RunController.exportName(code);
        String title = code == 'o' ? "Export ONNX to .onnx · " + onnxProfile(onnx)
                : "Export " + format + " to " + kind.extension();
        var saved = TuiScreens.prompt(console, title + " / F2 browses", suggested.toString(),
                value -> TuiFiles.chooseDestination(console, value, kind), value -> {
                    if (value.isBlank()) throw new IllegalArgumentException("Choose a destination");
                    Path path = Path.of(value).toAbsolutePath().normalize();
                    kind.requireName(path);
                    boolean replace = java.nio.file.Files.exists(path, java.nio.file.LinkOption.NOFOLLOW_LINKS);
                    if (replace) SnapshotFiles.requireReplaceable(path);
                    String version = !replace ? null : code == 'o' ? ""
                            : TuiScreens.load(console, "Read destination version", () -> Artifacts.versionToken(path));
                    if (replace && version == null) return null;
                    if (replace && !TuiFiles.confirmReplacement(console, path))
                        throw new IllegalArgumentException("Choose a new file or confirm replacement.");
                    return TuiScreens.commit(console, "Save " + format,
                            () -> model.document().saveAs(model.options(), code, path, version, onnx));
                });
        if (saved != null) {
            notice = "Saved " + format + ": " + saved.path();
            if (!saved.omittedPhases().isEmpty()) notice += " · Omitted: " + String.join(", ", saved.omittedPhases());
            if (code != 'w' && model.document().run() != null) notice += " · Native run checkpoint state not exported.";
            if (section == TuiNavigation.Section.MODEL) model.actionNotice = notice;
        }
    }

    private static String onnxProfile(Onnx.ExportOptions options) {
        return (options.allowSynaptikDomain() ? "Allow Synaptik domain" : "Standard ONNX")
                + (options.inferenceOnly() ? " · Inference only" : " · Preserve phases");
    }
}
