package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.execution.RuntimeOptimization;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.Set;

/** Workflow fields, line editing and CLI admission; ConfigurationEditor owns presentation. */
final class TuiForm {
    private final String command;
    private final List<String> names;
    private final List<LineEditor> values;
    private final Map<String, String> sourceDrafts = new HashMap<>();
    private String trainingSource = "data", validationSource = "none";
    private int focus;
    private RuntimeConfiguration retainedTarget = RuntimeConfiguration.defaults();
    private CompilerChoices compilerChoices;
    private boolean runtimeTouched;
    private RuntimeOptimization.Settings retainedOptimization = RuntimeOptimization.Settings.defaults();
    private Map<String, String> optimizationProfile = Map.of();
    private RuntimeOptimization.Profile savedProfile;
    private boolean optimizationTouched, refreshOptimization;
    private String optimizationStatus = "Waiting for confirmed start";
    private boolean executionSettingsUnlocked;
    record Draft(List<String> fields, String trainingSource, String validationSource, Map<String, String> alternateSources) {}
    private Draft initialDraft;
    record SavedProgress(String path, long completed, long target, long epoch, long position, String stage) {}
    private SavedProgress savedProgress;

    void rememberRun(io.github.pho001.synaptik.execution.run.RunCheckpoint saved) {
        savedProgress = new SavedProgress(value("run"), saved.metrics().lastEpoch()
                .map(epoch -> Math.addExact(epoch.epoch(), 1)).orElse(saved.source().epoch()),
                saved.options().epochs(), saved.source().epoch(), saved.source().position(), saved.metrics().stage().name());
    }
    SavedProgress savedProgress() {
        return savedProgress != null && savedProgress.path().equals(value("run")) ? savedProgress : null;
    }
    String epochSummary() {
        var saved = savedProgress();
        if (saved == null) return "Completed epochs: choose a checkpoint to show progress.";
        String prefix = "Completed epochs: " + saved.completed();
        long target;
        try { target = value("epochs").isBlank() ? saved.target() : Long.parseLong(value("epochs")); }
        catch (NumberFormatException invalid) { return prefix + " | target: invalid"; }
        if (target < saved.target()) return prefix + " | target must be >= " + saved.target();
        return prefix + " | target: " + target + " | remaining: " + Math.max(0, target - saved.completed());
    }
    private static final Set<String> RUNTIME = Set.of("runtime", "backend", "device", "allocator", "memory-fraction", "preallocate");

    TuiForm(String command) {
        this.command = command;
        List<String> fields = switch (command) {
            case "train" -> List.of("model", "data", "pipeline", "validation-data", "validation-pipeline",
                    "epochs", "seed", "shuffle", "start-paused", "checkpoint", "save-model", "save-inference",
                    "monitor", "monitor-mode", "min-delta", "patience", "best-checkpoint",
                    "plateau", "plateau-mode", "plateau-factor", "plateau-patience", "plateau-min-delta", "plateau-min-rate", "accumulation-steps");
            case "resume" -> List.of("run", "epochs", "data", "pipeline", "validation-data", "validation-pipeline",
                    "start-paused", "checkpoint", "save-model", "save-inference");
            case "predict" -> List.of("model", "data", "output");
            case "inspect" -> List.of("model", "run", "filter", "dtype", "role", "state", "index", "offset", "limit", "region", "node");
            case "preview" -> List.of("data", "pipeline", "model", "run", "validation", "limit", "seed", "shuffle");
            case "check" -> List.of("model", "run", "data", "pipeline", "validation-data", "validation-pipeline", "epochs", "seed", "shuffle");
            default -> throw new IllegalArgumentException("Unknown form");
        };
        names = new ArrayList<>(fields);
        if (Set.of("train", "resume", "predict").contains(command))
            names.addAll(List.of("backend", "runtime", "autotune", "tuning-budget", "device", "allocator", "memory-fraction", "preallocate"));
        values = new ArrayList<>();
        for (String name : names) values.add(new LineEditor(switch (name) {
            case "epochs" -> command.equals("resume") ? "" : "1";
            case "shuffle", "start-paused", "validation", "preallocate" -> "false";
            case "runtime", "backend", "autotune" -> "auto";
            case "tuning-budget" -> "30";
            case "device" -> "0";
            case "allocator" -> "platform";
            case "memory-fraction" -> "1";
            default -> "";
        }));
        rememberDraft();
    }

    TuiForm(String command, CliOptions initial) {
        this(command);
        if (!command.equals("resume")) value("model", initial.model());
        if (!command.equals("train") && !command.equals("predict")) value("run", initial.run());
        copySources(initial);
        value("checkpoint", initial.checkpoint());
        value("save-model", initial.saveModel());
        value("save-inference", initial.saveInference());
        value("output", initial.output());
        value("epochs", initial.epochs() > 0 ? initial.epochs() : null);
        value("seed", initial.seed());
        value("shuffle", initial.shuffle());
        value("start-paused", initial.startPaused());
        value("accumulation-steps", initial.accumulationSteps());
        value("validation", initial.validationPreview());
        value("limit", initial.view().limit());
        if (initial.monitor() != null) {
            var monitor = initial.monitor();
            value("monitor", monitor.metric());
            value("monitor-mode", monitor.direction().name().toLowerCase(java.util.Locale.ROOT));
            value("min-delta", monitor.minDelta());
            value("patience", monitor.patience().isPresent() ? monitor.patience().getAsLong() : null);
            value("best-checkpoint", monitor.bestCheckpoint().orElse(null));
        }
        if (initial.plateau() != null) {
            var plateau = initial.plateau();
            value("plateau", plateau.metric());
            value("plateau-mode", plateau.direction().name().toLowerCase(java.util.Locale.ROOT));
            value("plateau-factor", plateau.factor());
            value("plateau-patience", plateau.patience());
            value("plateau-min-delta", plateau.minDelta());
            value("plateau-min-rate", plateau.minRate());
        }
        runtimeConfiguration(initial.runtimeOptions(), initial.runtimeExplicit());
        optimizationConfiguration(initial.optimization(), initial.optimizationProfile(), initial.optimizationExplicit());
        focus = visible().getFirst();
        rememberDraft();
    }

    void runtimeConfiguration(RuntimeConfiguration target, boolean explicit) {
        retainedTarget = target;
        value("runtime", retainedTarget.provider());
        value("backend", retainedTarget.deviceType());
        value("device", retainedTarget.deviceOrdinal());
        value("allocator", retainedTarget.options().getOrDefault("allocator", "platform"));
        value("memory-fraction", retainedTarget.options().getOrDefault("memory-fraction", "1"));
        value("preallocate", retainedTarget.options().getOrDefault("preallocate", "false"));
        runtimeTouched = explicit;
    }

    RuntimeConfiguration runtimeConfiguration() { return runtimeTarget(); }
    RuntimeOptimization.Settings optimizationSettings() {
        if (!names.contains("autotune")) return retainedOptimization;
        try { return new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.valueOf(value("autotune").toUpperCase(java.util.Locale.ROOT)),
                Integer.parseInt(value("tuning-budget")), refreshOptimization); }
        catch (IllegalArgumentException invalid) { throw new IllegalArgumentException("Invalid --autotune or --tuning-budget: " + invalid.getMessage(), invalid); }
    }
    void optimizationConfiguration(RuntimeOptimization.Settings settings, Map<String, String> profile, boolean explicit) {
        retainedOptimization = settings; refreshOptimization = settings.refresh();
        value("autotune", settings.autotuning().name().toLowerCase(java.util.Locale.ROOT)); value("tuning-budget", settings.budgetSeconds());
        optimizationTouched = explicit;
        retainProfile(profile);
        optimizationStatus = savedProfile != null ? "Saved profile; compatibility checked on start" : "Waiting for confirmed start";
    }
    void optimizationProfile(Map<String, String> profile, String status) {
        retainProfile(profile);
        optimizationStatus = status;
    }
    private void retainProfile(Map<String, String> profile) {
        if (optimizationProfile == profile) return;
        optimizationProfile = Map.copyOf(profile);
        savedProfile = RuntimeOptimization.savedProfile(optimizationProfile).orElse(null);
    }
    void optimizationStatus(String status) { optimizationStatus = status; }
    Map<String, String> optimizationProfile() { return optimizationProfile; }
    boolean executionSettingsLocked() { return command.equals("resume") && savedProgress() != null && !executionSettingsUnlocked; }
    void unlockExecutionSettings() { executionSettingsUnlocked = true; }
    boolean readOnly(String field) {
        return executionSettingsLocked() && (RUNTIME.contains(field) || Set.of("autotune", "tuning-budget").contains(field));
    }
    List<String> optimizationDetails() { return optimizationDetails(false); }

    List<String> optimizationDetails(boolean showCandidates) {
        boolean changed = savedProfile != null &&
                (!value("runtime").equals(savedProfile.requestedProvider())
                || !value("backend").equals(savedProfile.requestedDevice())
                || !value("autotune").equalsIgnoreCase(savedProfile.settings().autotuning().name())
                || !value("tuning-budget").equals(Integer.toString(savedProfile.settings().budgetSeconds())));
        var lines = TuiOptimization.describe(savedProfile,
                refreshOptimization ? "Rebenchmark requested" : changed ? "Settings changed; profile will be re-evaluated" : optimizationStatus, changed);
        if (executionSettingsLocked()) {
            lines.add("Resume policy: Keep saved compiler, device and profile; no automatic replacement.");
            lines.add("Change execution settings to edit, or Rebenchmark / retune to measure again.");
        }
        lines.addAll(io.github.pho001.synaptik.execution.RuntimeTransition.describe(optimizationProfile));
        if (showCandidates) TuiOptimization.appendCandidates(lines, savedProfile, true);
        return List.copyOf(lines);
    }
    void retune() { refreshOptimization = true; optimizationTouched = true; }
    void cancelRetune() { refreshOptimization = false; }

    String runtimeSummary() {
        return value("runtime").toUpperCase(java.util.Locale.ROOT) + " / "
                + (value("backend").equals("metal") ? "GPU" : value("backend").toUpperCase(java.util.Locale.ROOT)) + " / device " + value("device");
    }

    static TuiForm forArtifact(String command, CliOptions initial, ArtifactInspection document) {
        if (command.equals("resume") && document.run() != null) {
            var resume = CliOptions.parse("resume", "--run", initial.modelOrRun().toString());
            if (initial.runtimeExplicit()) resume = resume.withRuntimeOptions(initial.runtimeOptions());
            initial = TrainingConfiguration.resolve(resume, document.run());
        }
        if (command.equals("train")) initial = initial.withArtifact(initial.modelOrRun(), null);
        if (command.equals("train") && !initial.runtimeExplicit())
            initial = initial.withRuntimeOptions(new RuntimeConfiguration("auto", "auto", 0, java.util.Map.of()));
        TuiForm form = new TuiForm(command, initial);
        if (command.equals("resume") && document.run() != null) form.rememberRun(document.run());
        if (command.equals("train") && document.model().program().training().isEmpty()) form.value("model", "");
        form.rememberDraft();
        return form;
    }

    void value(String name, Object value) {
        int index = names.indexOf(name);
        if (index >= 0) {
            String text = value == null ? "" : value.toString();
            if (!text.isBlank()) selectSourceFor(name);
            values.get(index).set(text);
            if (RUNTIME.contains(name)) runtimeTouched = true;
            if (name.equals("autotune") || name.equals("tuning-budget")) optimizationTouched = true;
        }
    }

    String sourceField(boolean validation) { return validation ? validationSource : trainingSource; }

    void copySources(CliOptions options) {
        trainingSource = "data";
        validationSource = "none";
        value("data", options.data());
        value("pipeline", options.pipeline());
        value("validation-data", options.validationData());
        value("validation-pipeline", options.validationPipeline());
        sourceDrafts.clear();
    }

    private void selectSourceFor(String field) {
        switch (field) {
            case "data", "pipeline" -> selectSource(false, field);
            case "validation-data", "validation-pipeline" -> selectSource(true, field);
            default -> { }
        }
    }

    void cycleSource(boolean validation, int direction) {
        var choices = validation ? List.of("none", "validation-data", "validation-pipeline")
                : List.of("data", "pipeline");
        selectSource(validation, choices.get(Math.floorMod(choices.indexOf(sourceField(validation)) + direction, choices.size())));
    }

    private void selectSource(boolean validation, String next) {
        String previous = sourceField(validation);
        if (previous.equals(next)) return;
        int old = names.indexOf(previous);
        if (old >= 0) {
            sourceDrafts.put(previous, value(previous));
            values.get(old).set("");
        }
        if (validation) validationSource = next; else trainingSource = next;
        int selected = names.indexOf(next);
        if (selected >= 0 && value(next).isEmpty()) values.get(selected).set(sourceDrafts.getOrDefault(next, ""));
    }

    void focus(String name) {
        int index = names.indexOf(name);
        if (index >= 0 && visible().contains(index)) focus = index;
    }
    String command() { return command; }
    String selectedName() { return names.get(focus); }
    String selectedValue() { return values.get(focus).value(); }
    void selectedValue(String value) { value(selectedName(), value); }
    List<String> names() { return List.copyOf(names); }
    List<String> inputValues() { return values.stream().map(LineEditor::value).toList(); }
    Draft draft() {
        var alternate = new HashMap<>(sourceDrafts);
        alternate.remove(trainingSource);
        alternate.remove(validationSource);
        alternate.values().removeIf(String::isBlank);
        return new Draft(inputValues(), trainingSource, validationSource, Map.copyOf(alternate));
    }
    void rememberDraft() { initialDraft = draft(); }
    boolean draftChanged() { return !draft().equals(initialDraft); }
    List<String> visibleNames() { return visible().stream().map(names::get).toList(); }
    String fieldValue(String name) { return value(name); }
    int cursorCells(String name) { return values.get(names.indexOf(name)).cursorCells(); }
    boolean cursorAtStart(String name) { return values.get(names.indexOf(name)).atStart(); }
    static boolean path(String name) { return PATHS.contains(name); }
    static boolean toggle(String name) { return name.equals("runtime") || BOOLEAN.contains(name) || ENUMERATIONS.containsKey(name); }

    private static final Set<String> PATHS = Set.of("model", "run", "data", "pipeline", "validation-data",
            "validation-pipeline", "output", "checkpoint", "save-model", "save-inference", "best-checkpoint");
    private static final Set<String> BOOLEAN = Set.of("shuffle", "start-paused", "validation", "preallocate");
    private static final Map<String, List<String>> ENUMERATIONS = Map.of(
            "backend", List.of("auto", "cpu", "gpu"), "autotune", List.of("auto", "on", "off"), "allocator", List.of("platform", "bfc"));

    record CompilerChoices(List<String> ids, String error) {}

    CompilerChoices compilerChoices() {
        if (compilerChoices == null) {
            try {
                var ids = new ArrayList<String>();
                ids.add("auto");
                for (RuntimeDescriptor provider : Runtimes.catalog()) ids.add(provider.id());
                compilerChoices = new CompilerChoices(List.copyOf(ids), null);
            } catch (IllegalArgumentException | IllegalStateException | ServiceConfigurationError failure) {
                compilerChoices = new CompilerChoices(List.of(), TuiView.diagnostic(failure));
            }
        }
        return compilerChoices;
    }
    private static final Set<String> MONITOR = Set.of("monitor-mode", "min-delta", "patience", "best-checkpoint");

    private String value(String name) {
        int index = names.indexOf(name);
        return index < 0 ? "" : values.get(index).value();
    }

    private boolean graftAllocator() {
        String provider = value("runtime"), device = value("backend");
        return provider.equals("xla") && (device.equals("metal") || device.equals("gpu"))
                && !(provider.equals(retainedTarget.provider()) && device.equals(retainedTarget.deviceType())
                        && retainedTarget.options().containsKey("library"));
    }

    private List<Integer> visible() {
        var result = new ArrayList<Integer>();
        for (int i = 0; i < names.size(); i++) {
            String name = names.get(i);
            if (name.equals("data") && !value("pipeline").isBlank()
                    || name.equals("pipeline") && !value("data").isBlank()
                    || name.equals("validation-data") && !value("validation-pipeline").isBlank()
                    || name.equals("validation-pipeline") && !value("validation-data").isBlank()
                    || (name.equals("seed") || name.equals("shuffle")) && (!value("pipeline").isBlank() || !value("run").isBlank())
                    || name.equals("epochs") && !command.equals("resume") && !value("run").isBlank()
                    || name.equals("model") && !value("run").isBlank()
                    || name.equals("run") && !value("model").isBlank()
                    || name.equals("offset") && !value("index").isBlank()
                    || name.equals("index") && !value("offset").isBlank()
                    || MONITOR.contains(name) && value("monitor").isBlank()
                    || name.startsWith("plateau-") && value("plateau").isBlank()
                    || name.equals("allocator") && !graftAllocator()
                    || (name.equals("memory-fraction") || name.equals("preallocate"))
                            && (!graftAllocator() || !value("allocator").equals("bfc"))) continue;
            result.add(i);
        }
        return result;
    }

    void handle(TuiConsole.Key key) {
        String previousField = selectedName(), previousValue = selectedValue();
        List<Integer> visible = visible();
        int selected = visible.indexOf(focus);
        if (readOnly(previousField) && !Set.of(TuiConsole.Kind.TAB, TuiConsole.Kind.BACK_TAB, TuiConsole.Kind.UP, TuiConsole.Kind.DOWN).contains(key.kind())) return;
        switch (key.kind()) {
            case TAB, DOWN -> focus = visible.get((selected + 1) % visible.size());
            case BACK_TAB, UP -> focus = visible.get(Math.floorMod(selected - 1, visible.size()));
            case CHARACTER -> {
                if (key.character() == ' ' && BOOLEAN.contains(selectedName()))
                    values.get(focus).set(value(selectedName()).equals("true") ? "false" : "true");
                else if (key.character() == ' ' && toggle(selectedName())) {
                    List<String> choices = selectedName().equals("runtime")
                            ? compilerChoices().ids() : ENUMERATIONS.get(selectedName());
                    if (!choices.isEmpty()) values.get(focus).set(choices.get((choices.indexOf(selectedValue()) + 1) % choices.size()));
                }
                else values.get(focus).handle(key);
            }
            default -> values.get(focus).handle(key);
        }
        if (!previousValue.equals(value(previousField)) && !value(previousField).isBlank()) selectSourceFor(previousField);
        if (RUNTIME.contains(previousField) && !previousValue.equals(value(previousField))) runtimeTouched = true;
        if ((previousField.equals("autotune") || previousField.equals("tuning-budget")) && !previousValue.equals(value(previousField))) optimizationTouched = true;
    }

    void restoreConfiguration(io.github.pho001.synaptik.execution.run.RunCheckpoint saved) {
        var initial = CliOptions.parse(command, "--run", value("run"));
        var restored = new TuiForm(command, TrainingConfiguration.resolve(initial, saved));
        for (String name : names) value(name, restored.fieldValue(name));
        trainingSource = restored.trainingSource;
        validationSource = restored.validationSource;
        sourceDrafts.clear();
        rememberRun(saved);
        executionSettingsUnlocked = false;
        retainedTarget = restored.retainedTarget;
        optimizationConfiguration(restored.retainedOptimization, restored.optimizationProfile, false);
        runtimeTouched = false;
        focus = visible().getFirst();
    }

    CliOptions options() {
        var args = new ArrayList<String>();
        args.add(command);
        for (int i : visible()) {
            String name = names.get(i);
            String value = values.get(i).value();
            if (RUNTIME.contains(name) || name.equals("autotune") || name.equals("tuning-budget")) continue;
            if (BOOLEAN.contains(name)) {
                if (value.equals("true")) args.add("--" + name);
                else if (!value.equals("false")) throw new IllegalArgumentException(name + " must be true or false");
            } else if (!value.isEmpty()) {
                args.add("--" + name);
                args.add(value);
            }
        }
        CliOptions parsed = CliOptions.parse(args.toArray(String[]::new));
        parsed = parsed.withOptimization(optimizationSettings(), optimizationProfile, optimizationTouched);
        if (!names.contains("runtime")) return parsed.withRuntimeOptions(retainedTarget);
        if (command.equals("resume") && !runtimeTouched) return parsed;
        return parsed.withRuntimeOptions(runtimeTarget());
    }

    private RuntimeConfiguration runtimeTarget() {
        String provider = value("runtime"), deviceType = value("backend");
        var selectedOptions = new java.util.HashMap<String, String>();
        if (provider.equals(retainedTarget.provider()) && deviceType.equals(retainedTarget.deviceType()))
            selectedOptions.putAll(retainedTarget.options());
        if (graftAllocator()) {
            selectedOptions.keySet().removeAll(Set.of("allocator", "memory-fraction", "preallocate"));
            // Do not turn the displayed default into an explicit Graft-only constraint on autotuning.
            if (value("allocator").equals("bfc")) {
                selectedOptions.put("allocator", "bfc");
                selectedOptions.put("memory-fraction", value("memory-fraction"));
                String preallocate = value("preallocate");
                if (!Set.of("true", "false").contains(preallocate))
                    throw new IllegalArgumentException("preallocate must be true or false");
                if (preallocate.equals("true")) selectedOptions.put("preallocate", "true");
            }
        }
        int ordinal;
        try { ordinal = Integer.parseInt(value("device")); }
        catch (NumberFormatException invalid) { throw new IllegalArgumentException("--device must be a nonnegative 32-bit ordinal", invalid); }
        return CliOptions.validateRuntime(new RuntimeConfiguration(provider, deviceType, ordinal, selectedOptions));
    }
}
