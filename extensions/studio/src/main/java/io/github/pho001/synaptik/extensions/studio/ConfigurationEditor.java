package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.Locale;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Grouped UI over the existing CLI form; admission remains delegated to that form on the I/O worker. */
final class ConfigurationEditor {
    enum Section {
        MODEL("Model", "Choose the stored program used by this workflow."),
        DATA("Data", "Choose a batch file or a pipeline; their formats stay explicit."),
        OPTIONS("Plan", "Run settings; Resume can increase the total target epochs."),
        POLICIES("Validation", "Validation monitoring and learning-rate plateau policy."),
        RUNTIME("Device", "Auto measures supported compiler/device combinations for this model."),
        OUTPUTS("Outputs", "Choose destinations for training snapshots, model files or predictions.");
        final String label, description;
        Section(String label, String description) { this.label = label; this.description = description; }
    }
    private static final Map<Section, Set<String>> GROUPS = Map.of(
            Section.MODEL, Set.of("model", "run"),
            Section.DATA, Set.of("data", "pipeline", "validation-data", "validation-pipeline", "seed", "shuffle"),
            Section.POLICIES, Set.of("monitor", "monitor-mode", "min-delta", "patience", "best-checkpoint", "plateau",
                    "plateau-mode", "plateau-factor", "plateau-patience", "plateau-min-delta", "plateau-min-rate"),
            Section.RUNTIME, Set.of("runtime", "backend", "autotune", "tuning-budget", "device", "allocator", "memory-fraction", "preallocate"),
            Section.OUTPUTS, Set.of("output", "checkpoint", "save-model", "save-inference"));
    private static final String ARTIFACT = "$artifact", SOURCE = "$source", VALIDATION = "$validation";
    private final TuiForm form;
    private String title;
    private Map<String, String> buttons = Map.of("$submit", "Review and start");
    private String primaryAction;
    ConfigurationEditor primaryAction(String action) {
        if (!buttons.containsKey(action)) throw new IllegalArgumentException("Unknown action: " + action);
        primaryAction = action;
        return this;
    }
    private java.util.function.Supplier<List<String>> summary = List::of;
    ConfigurationEditor summary(java.util.function.Supplier<List<String>> value) { summary = value; return this; }
    private java.util.function.Predicate<String> visibleAction = action -> true;
    ConfigurationEditor visibleActions(java.util.function.Predicate<String> value) { visibleAction = value; return this; }
    ConfigurationEditor(TuiForm form, String title, List<Section> sections, Map<String, String> buttons) {
        this(form); this.title = title; this.sections = List.copyOf(sections); this.section = sections.getFirst();
        this.buttons = java.util.Collections.unmodifiableMap(new java.util.LinkedHashMap<>(buttons)); 
    }
    private static final Set<String> DEVICE_ACTIONS = Set.of("$actionRetune", "$actionProfile", "$actionExecution");
    boolean button() { return buttons.containsKey(selectedName()) || DEVICE_ACTIONS.contains(selectedName()); }
    String buttonAction() { return selectedName(); }

    private List<Section> sections;
    private final EnumMap<Section, String> selections = new EnumMap<>(Section.class);
    private final EnumMap<Section, TuiViewport> viewports = new EnumMap<>(Section.class);
    private final Map<String, String> drafts = new HashMap<>();
    private Section section;
    private String artifact;
    private String error = "", errorField;
    private final EnumMap<Section, Set<String>> collapsed = new EnumMap<>(Section.class);
    private TuiConsole.Cursor renderedCursor;
    private int renderedSelection;
    boolean heading() { return selectedName().startsWith("$section/"); }
    private Set<String> collapsed() { return collapsed.computeIfAbsent(section, ignored -> new java.util.HashSet<>()); }
    private Map<String, List<String>> groups() {
        var groups = new java.util.LinkedHashMap<String, List<String>>();
        var actions = new ArrayList<>(buttons.keySet().stream().filter(action -> !action.equals(primaryAction))
                .filter(visibleAction).toList());
        if (section == Section.RUNTIME) {
            if (form.executionSettingsLocked()) actions.add("$actionExecution");
            actions.add("$actionRetune"); actions.add("$actionProfile");
        }
        if (form.command().equals("predict")) {
            var modes = List.of("$actionGenerateText", "$actionCamera").stream().filter(actions::remove).toList();
            if (!modes.isEmpty() && section == Section.DATA) groups.put("Other prediction modes", modes);
        }
        if (!actions.isEmpty()) groups.put("Actions", actions);
        for (String field : fields()) if (!buttons.containsKey(field) && !DEVICE_ACTIONS.contains(field)) {
            String name = switch (section) {
                case DATA -> field.equals(VALIDATION) || field.startsWith("validation-") ? "Validation source"
                        : Set.of("seed", "shuffle").contains(field) ? "Sampling" : form.command().equals("predict") ? "Input source" : "Training source";
                case OPTIONS -> field.equals("epochs") ? "Epochs" : "Run settings";
                case POLICIES -> field.startsWith("plateau") ? "Learning rate plateau" : "Validation monitor";
                case OUTPUTS -> form.command().equals("predict") ? "Prediction output" : "Save destinations";
                case RUNTIME -> field.equals("runtime") ? "Compiler" : Set.of("backend", "device").contains(field) ? "Device"
                        : Set.of("autotune", "tuning-budget").contains(field) ? "Autotuning" : "Memory";
                case MODEL -> "Artifact";
            };
            groups.computeIfAbsent(name, ignored -> new ArrayList<>()).add(field);
        }
        return groups;
    }
    private List<String> navigation() {
        var rows = new ArrayList<String>();
        if (primaryAction != null) rows.add(primaryAction);
        groups().forEach((name, fields) -> { rows.add("$section/" + name); if (!collapsed().contains(name)) rows.addAll(fields); });
        return rows;
    }

    ConfigurationEditor(TuiForm form) {
        this.form = form;
        artifact = !form.fieldValue("run").isBlank() ? "run" : form.command().equals("preview") && form.fieldValue("model").isBlank() ? "none" : "model";
        sections = java.util.Arrays.stream(Section.values()).filter(value -> form.names().stream().anyMatch(name -> group(name) == value)).toList();
        section = group(form.selectedName());
        selections.put(section, form.selectedName());
    }
    TuiForm form() { return form; }
    Section section() { return section; }
    List<Section> sections() { return sections; }
    String error() { return error; }
    String errorField() { return errorField; }
    boolean canCheck() { return Set.of("train", "resume", "check").contains(form.command()); }
    boolean canPreview() { return form.names().contains("data") && !form.command().equals("predict"); }
    String selectedName() {
        var rows = navigation();
        String selected = selections.get(section);
        if (selected == null || !rows.contains(selected)) {
            selected = fields().stream().filter(rows::contains).findFirst().orElse(rows.getFirst());
            selections.put(section, selected);
        }
        return selected;
    }
    String selectedValue() { return value(selectedName()); }
    boolean selectedPath() { return TuiForm.path(selectedName()); }
    void selectedValue(String value) { if (!form.readOnly(selectedName())) { form.value(selectedName(), value); clearError(); } }

    List<String> fields() {
        var visible = new ArrayList<>(form.visibleNames().stream().filter(name -> group(name) == section).toList());
        if (section == Section.MODEL && form.names().containsAll(List.of("model", "run"))) {
            visible.removeAll(List.of("model", "run"));
            visible.addFirst(ARTIFACT);
            if (!artifact.equals("none")) visible.add(1, artifact);
        }
        if (section == Section.DATA) {
            String source = form.sourceField(false), validation = form.sourceField(true);
            if (form.names().contains("pipeline")) {
                visible.removeAll(List.of("data", "pipeline"));
                visible.addFirst(source); visible.addFirst(SOURCE);
            }
            if (form.names().contains("validation-data")) {
                visible.removeAll(List.of("validation-data", "validation-pipeline"));
                int position = form.names().contains("pipeline") ? 2 : 1;
                visible.add(Math.min(position, visible.size()), VALIDATION);
                if (!validation.equals("none")) visible.add(Math.min(position + 1, visible.size()), validation);
            }
            if (source.equals("pipeline") || artifact.equals("run") || form.command().equals("resume")) visible.removeAll(List.of("seed", "shuffle"));
        }
        if (visible.isEmpty()) visible.add("$restored");
        visible.addAll(buttons.keySet());
        if (section == Section.RUNTIME) {
            if (form.executionSettingsLocked()) visible.add("$actionExecution");
            visible.add("$actionRetune"); visible.add("$actionProfile");
        }
        return List.copyOf(visible);
    }
    private static Section group(String name) {
        return GROUPS.entrySet().stream().filter(entry -> entry.getValue().contains(name)).map(Map.Entry::getKey).findFirst().orElse(Section.OPTIONS);
    }
    void select(Section value) { if (sections.contains(value)) section = value; }
    private boolean navigationLeft() {
        String field = selectedName();
        if (heading()) return collapsed().contains(field.substring("$section/".length()));
        return field.startsWith("$") || form.readOnly(field) || TuiForm.toggle(field) || form.cursorAtStart(field);
    }
    void handle(TuiConsole.Key key, int height) {
        var fields = navigation();
        int index = fields.indexOf(selectedName());
        switch (key.kind()) {
            case TAB, BACK_TAB -> section = sections.get(Math.floorMod(sections.indexOf(section)
                    + (key.kind() == TuiConsole.Kind.BACK_TAB ? -1 : 1), sections.size()));
            case PAGE_UP, PAGE_DOWN -> selections.put(section, fields.get(Math.clamp(index
                    + (key.kind() == TuiConsole.Kind.PAGE_UP ? -1 : 1) * Math.max(1, height), 0, fields.size() - 1)));
            case DOWN -> selections.put(section, fields.get((index + 1) % fields.size()));
            case UP -> selections.put(section, fields.get(Math.floorMod(index - 1, fields.size())));
            default -> {
                String selected = selectedName();
                if (selected.startsWith("$section/")) {
                    if (key.kind() == TuiConsole.Kind.ENTER || key.kind() == TuiConsole.Kind.CHARACTER && key.character() == ' '
                            || key.kind() == TuiConsole.Kind.LEFT || key.kind() == TuiConsole.Kind.RIGHT) {
                        String name = selected.substring("$section/".length());
                        if (key.kind() == TuiConsole.Kind.RIGHT || collapsed().contains(name) && key.kind() != TuiConsole.Kind.LEFT) collapsed().remove(name);
                        else collapsed().add(name);
                    }
                } else if (selected.startsWith("$")) {
                    if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == ' '
                            || key.kind() == TuiConsole.Kind.LEFT || key.kind() == TuiConsole.Kind.RIGHT) {
                        cycle(selected, key.kind() == TuiConsole.Kind.LEFT ? -1 : 1); clearError();
                    }
                } else {
                    form.focus(selected);
                    String before = form.fieldValue(selected);
                    form.handle(key);
                    if (!before.equals(form.fieldValue(selected))) clearError();
                }
            }
        }

    }
    private void cycle(String field, int direction) {
        if (field.equals(SOURCE)) {
            form.cycleSource(false, direction);
        } else if (field.equals(VALIDATION)) {
            form.cycleSource(true, direction);
        } else if (field.equals(ARTIFACT)) {
            artifact = switchChoice(artifact, form.command().equals("preview") ? List.of("none", "model", "run") : List.of("model", "run"), direction);
        }
    }
    private String switchChoice(String current, List<String> choices, int direction) {
        if (!current.equals("none")) { drafts.put(current, form.fieldValue(current)); form.value(current, ""); }
        String next = choices.get(Math.floorMod(choices.indexOf(current) + direction, choices.size()));
        if (!next.equals("none")) form.value(next, drafts.getOrDefault(next, ""));
        return next;
    }
    private String value(String field) {
        return switch (field) {
            case SOURCE -> form.sourceField(false).equals("pipeline") ? "Pipeline configuration" : "Batch file";
            case VALIDATION -> switch (form.sourceField(true)) {
                case "none" -> "None";
                case "validation-pipeline" -> "Pipeline configuration";
                default -> "Batch file";
            };
            case ARTIFACT -> artifact.equals("none") ? "None" : artifact.equals("run") ? "Saved run" : "Model artifact";
            case "backend" -> form.fieldValue(field).equals("metal") ? "GPU" : form.fieldValue(field).equals("auto") ? "Auto" : form.fieldValue(field).toUpperCase(Locale.ROOT);
            case "runtime" -> form.fieldValue(field).equals("auto") ? "Auto" : form.fieldValue(field).toUpperCase(Locale.ROOT);
            case "autotune" -> form.fieldValue(field).isEmpty() ? "" : form.fieldValue(field).substring(0, 1).toUpperCase(Locale.ROOT) + form.fieldValue(field).substring(1);
            case "$actionRetune" -> "Rebenchmark / retune...";
            case "$actionExecution" -> "Change execution settings...";
            case "$actionProfile" -> "View selected profile / comparison...";
            case "$restored" -> "Restored from the saved run";
            default -> buttons.getOrDefault(field, form.fieldValue(field));
        };
    }
    static String label(String field) {
        if (field.startsWith("$section/")) return field.substring("$section/".length());
        if (field.equals("$submit") || field.startsWith("$action")) return "Action";
        return switch (field) {
            case SOURCE -> "Source type"; case VALIDATION -> "Validation source"; case ARTIFACT -> "Artifact type";
            case "$restored" -> "Run plan";
            case "epochs" -> "Target epochs";
            case "runtime" -> "Compiler"; case "backend" -> "Device type"; case "device" -> "Device ordinal";
            case "autotune" -> "Autotuning"; case "tuning-budget" -> "Tuning budget (s)";
            case "data", "validation-data" -> field.startsWith("validation") ? "Validation batches" : "Batch file";
            case "pipeline", "validation-pipeline" -> field.startsWith("validation") ? "Validation pipeline" : "Pipeline file";
            case "model" -> "Model file"; case "run" -> "Training snapshot";
            case "checkpoint" -> "Training snapshot (.synmodel)";
            case "save-model" -> "Model file (.synmodel)";
            case "save-inference" -> "Inference export (.synmodel)";
            default -> field.substring(0, 1).toUpperCase(Locale.ROOT) + field.substring(1).replace('-', ' ');
        };
    }
    void restoreConfiguration(io.github.pho001.synaptik.execution.run.RunCheckpoint saved) {
        form.restoreConfiguration(saved);
        artifact = "run";
        clearError();
    }
    CliOptions options() {
        boolean savedSource = (form.command().equals("resume") || form.command().equals("check"))
                && !form.fieldValue("run").isBlank() && form.fieldValue("data").isBlank() && form.fieldValue("pipeline").isBlank();
        if (!savedSource) requireSelection(form.sourceField(false));
        requireSelection(form.sourceField(true));
        if (form.names().containsAll(List.of("model", "run")) && !artifact.equals("none")) requireSelection(artifact);
        var options = form.options();
        if (!savedSource && !(options.command().equals("resume") && options.run() != null
                && java.nio.file.Files.isRegularFile(options.run()))) return options;
        try { return TrainingConfiguration.resolve(options); }
        catch (java.io.IOException failure) { throw new java.io.UncheckedIOException(failure); }
    }
    private void requireSelection(String field) {
        if (form.names().contains(field) && form.fieldValue(field).isBlank()) throw new FieldFailure(field, "Choose " + label(field).toLowerCase(Locale.ROOT));
    }
    CliOptions previewOptions() {
        boolean validationPreview = selectedName().equals(VALIDATION) || selectedName().startsWith("validation-")
                || form.command().equals("preview") && form.fieldValue("validation").equals("true");
        String batch = validationPreview && !form.command().equals("preview") ? "validation-data" : "data";
        String pipeline = validationPreview && !form.command().equals("preview") ? "validation-pipeline" : "pipeline";
        var args = new ArrayList<String>(List.of("preview"));
        for (String field : List.of(batch, pipeline, "model", "run")) {
            String value = form.fieldValue(field);
            if (!value.isBlank()) { args.add("--" + (field.equals(batch) ? "data" : field.equals(pipeline) ? "pipeline" : field)); args.add(value); }
        }
        if (validationPreview) args.add("--validation");
        if (!validationPreview && form.fieldValue("pipeline").isBlank() && form.fieldValue("run").isBlank()) {
            if (!form.fieldValue("seed").isBlank()) { args.add("--seed"); args.add(form.fieldValue("seed")); }
            if (form.fieldValue("shuffle").equals("true")) args.add("--shuffle");
        }
        if (!form.fieldValue("limit").isBlank()) { args.add("--limit"); args.add(form.fieldValue("limit")); }
        return CliOptions.parse(args.toArray(String[]::new));
    }
    void failure(Throwable failure) {
        error = TuiView.diagnostic(failure);
        errorField = failure instanceof FieldFailure field ? field.field : form.names().stream()
                .sorted(java.util.Comparator.comparingInt(String::length).reversed())
                .filter(name -> error.contains("--" + name) || error.contains("Invalid " + name) || error.contains(name + " must "))
                .findFirst().orElse(null);
        if (errorField != null) {
            Section target = group(errorField);
            section = target;
            if (fields().contains(errorField)) selections.put(section, errorField);
        }
    }
    private void clearError() { error = ""; errorField = null; }
    void checked() { clearError(); }
    StudioWorkspace.DetailContent details() {
        String field = selectedName();
        if (heading()) return new StudioWorkspace.DetailContent(List.of(this, field), label(field), new InspectorContent.Builder()
                .section("Section", List.of(new InspectorContent.Field("Name", label(field)),
                        new InspectorContent.Note("Enter or Space expands or collapses this section. Up/Down selects a section, field or action."))).build());
        var lines = new ArrayList<String>();
        lines.add(label(field)); lines.add(""); lines.add("Value: " + value(field)); lines.add("");
        if (form.command().equals("resume")) {
            lines.add(form.epochSummary());
            var saved = form.savedProgress();
            if (saved != null) lines.add("Saved cursor: epoch " + (saved.epoch() + 1) + ", training batch "
                    + saved.position() + " | " + saved.stage());
            lines.add("");
        }
        if (field.equals(primaryAction)) lines.add(form.command().equals("predict")
                ? "Enter validates the input and output paths and opens prediction progress."
                : "Enter checks this plan and opens Progress. Confirm start there to begin training from these settings.");
        else if (field.equals("$actionExecution")) lines.add("Unlock compiler, device and tuning settings for this Resume. The next start checks the new target on a private training state and records the transition. Weights, optimizer and data cursors are retained.");
        else if (field.equals("$actionRetune")) lines.add("Benchmarks a private model copy now and saves the profile. Training does not start. Escape cancels after the active compilation returns.");
        else if (field.equals("$actionProfile")) lines.add("Open the saved optimization profile and measured candidate comparison. This is read-only and does not start compilation or training.");
        else if (buttons.containsKey(field)) lines.add("Enter activates this action. Editing a field never starts a run.");
        else lines.add(help(field));
        if (field.equals("epochs") && primaryAction != null) lines.add("Enter commits the target and selects " + value(primaryAction) + ". Press Enter again to open preflight.");
        if (selectedPath()) lines.add("F2 opens the file browser. Ctrl-U clears this path.");
        var compilerChoices = field.equals("runtime") ? form.compilerChoices() : null;
        if (form.readOnly(field)) lines.add("Saved setting (read-only). Select Change execution settings to edit. Resume retains the saved profile without a new search.");
        else if (field.startsWith("$") || TuiForm.toggle(field) && (compilerChoices == null || compilerChoices.error() == null))
            lines.add("Space cycles the available choices.");
        if (!error.isEmpty()) { lines.add(""); lines.add("Last check: " + error); }
        lines.add(""); lines.add("Tab/Shift-Tab changes sections. Up/Down changes fields. Enter commits a field. Select a labeled action to start or open a view.");
        var content = new InspectorContent.Builder();
        if (compilerChoices != null) {
            var compilers = new ArrayList<InspectorContent.Item>();
            if (compilerChoices.error() != null) {
                compilers.add(new InspectorContent.Note("Cannot read compiler catalog: " + compilerChoices.error(), TuiTheme.Role.ERROR));
            } else {
                var installed = compilerChoices.ids();
                var selected = form.fieldValue("runtime");
                for (String id : installed) compilers.add(new InspectorContent.Field(id.equals("auto") ? "Auto" : id.toUpperCase(Locale.ROOT),
                        id.equals(selected) ? "Selected" : "Installed"));
                if (!installed.contains(selected)) compilers.add(new InspectorContent.Note(
                        "Selected compiler is not installed: " + selected, TuiTheme.Role.ERROR));
                compilers.add(new InspectorContent.Note("This list shows installed compilers. Device and operation support is checked when starting execution."));
            }
            content.section("Available compilers", compilers);
        }
        ReportContent.of("Setting", lines).sections().forEach(value -> content.section(value.title(), value.items()));
        if (section == Section.RUNTIME) ReportContent.of("Optimization", form.optimizationDetails()).sections().forEach(value -> content.section(value.title(), value.items()));
        return new StudioWorkspace.DetailContent(List.of(this, field), "Field details", content.build());
    }
    private String help(String field) {
        return switch (field) {
            case SOURCE, "data", "pipeline" -> "Batch files contain fixed tensor types, shapes and batch sizes. A pipeline defines its reader, batch size, tokenizer/transforms and sampler in its Properties file. Switching type keeps separate path drafts.";
            case VALIDATION, "validation-data", "validation-pipeline" -> "Optional evaluation data. A restored run requires the same validation contract as its checkpoint. F3 previews the selected validation source independently.";
            case ARTIFACT, "model", "run" -> form.command().equals("preview")
                    ? "None previews the raw source. A training-capable model checks the training signature, including targets; Validation uses its evaluation signature. A saved run restores the corresponding preview cursor."
                    : "A model supplies the captured program. A saved run also restores optimizer, sampler, progress and run policies. Optimizer settings and weights come from the stored model."
                            + (canCheck() ? " F5 checks the training setup." : "");
            case "epochs" -> "Total target epochs, including completed epochs. Resume: leave empty to keep the saved target, or increase it (6 to 9 adds 3).";
            case "seed", "shuffle" -> "Sampling for fixed batch files in a new run. Pipeline configuration and saved runs own their sampler settings.";
            case "limit" -> "Maximum displayed values per tensor, from 1 to 256. Previews do not advance a live training cursor.";
            case "validation" -> "Compare this source with the model's evaluation signature and, for saved runs, restore the saved validation cursor.";
            case "start-paused" -> "Keep the existing interactive start/pause controls. Native training still requires confirmation after preflight.";
            case "accumulation-steps" -> "Positive microbatch window. Values above one require an artifact captured with gradient accumulation support; gradients use SUM.";
            case "runtime" -> "Auto compares installed compilers on representative model batches. An explicit compiler restricts the search. The requested selection and measured profile are saved for Resume. Compilation starts only after confirmation or Rebenchmark / retune.";
            case "backend" -> "Auto compares CPU and GPU targets. CPU or GPU restricts the search; explicit GPU fails if no compatible GPU target is available. The actual device and technology (e.g. Metal) are shown in Selected profile.";
            case "autotune" -> "Auto reuses a valid profile, otherwise benchmarks compiler defaults. On also searches supported compiler optimization profiles. Off benchmarks defaults only. Rebenchmark / retune refreshes the profile without changing model or training progress.";
            case "tuning-budget" -> "Seconds available for additional profile searches (1..3600). Compatibility probes and a compilation already in progress finish before the budget is checked. Cancelling waits for compiler cleanup.";
            case "allocator", "memory-fraction", "preallocate" -> "XLA Metal only: BFC exposes fraction and preallocation. The fraction is not a universal RAM cap. These settings are not sent to IREE.";
            case "device" -> "Nonnegative backend device ordinal. Metal currently accepts only ordinal zero.";
            default -> section == Section.POLICIES ? "Monitoring and plateau require validation data and a compatible captured evaluation program. Empty optional fields keep the existing defaults; saved runs restore their policies."
                    : section == Section.OUTPUTS ? "Optional automatic save destination, except prediction output which is required. Input identity and output collisions are checked before execution."
                    : "Uses the existing command option --" + field + ". Empty optional fields keep its default.";
        };
    }
    private TuiTheme.Role actionRole(String field) {
        return switch (field) {
            case "$actionData", "$actionPreview", "$actionValidation", "$actionTextSequences", "$actionTextValidation",
                    "$actionSplit", "$actionLocateTraining", "$actionLocateValidation" -> TuiTheme.Role.TRAINING_DATA;
            case "$actionModel" -> TuiTheme.Role.MODEL_FILE;
            case "$submit" -> form.command().equals("resume") ? TuiTheme.Role.TRAINING_SNAPSHOT : TuiTheme.Role.ACCENT;
            default -> TuiTheme.Role.ACCENT;
        };
    }

    private InspectorContent.Rendered renderFields(int width) {
        var sections = new ArrayList<InspectorContent.Section>();
        var folds = new java.util.BitSet();
        String selected = selectedName(), selectedTarget = "";
        int index = 0;
        for (var group : groups().entrySet()) {
            String key = "section/" + group.getKey();
            if (selected.equals("$section/" + group.getKey())) selectedTarget = key;
            if (collapsed().contains(group.getKey())) folds.set(index);
            var items = new ArrayList<InspectorContent.Item>();
            for (String field : group.getValue()) {
                if (selected.equals(field)) selectedTarget = key + "/" + items.size();
                if (buttons.containsKey(field) || DEVICE_ACTIONS.contains(field))
                    items.add(new InspectorContent.Action(field, value(field), actionRole(field)));
                else {
                    boolean editable = selected.equals(field) && !field.startsWith("$") && !TuiForm.toggle(field) && !form.readOnly(field);
                    String value = value(field);
                    if (value.isEmpty() && !editable) value = "Not configured";
                    if (form.readOnly(field)) value += "  (saved)";
                    else if (field.startsWith("$") || TuiForm.toggle(field)) value += "  [Space]";
                    items.add(new InspectorContent.Input(label(field), value, editable ? form.cursorCells(field) : -1));
                }
            }
            sections.add(new InspectorContent.Section(group.getKey(), items));
            index++;
        }
        var context = ReportContent.of("Context", summary.get());
        if (section == Section.RUNTIME) sections.addAll(ReportContent.of("Optimization", form.optimizationDetails()).sections());
        sections.addAll(context.sections());
        var rendered = new InspectorContent(sections).render(Math.max(1, width), folds, -1, true, selectedTarget);
        renderedSelection = -1;
        for (var target : rendered.targets()) if (target.key().equals(selectedTarget)) { renderedSelection = target.line(); break; }
        return rendered;
    }
    TuiFrame frame(int columns, int rows, String notice) {
        int width = Math.max(0, columns - 1), height = Math.max(0, rows - headerRows(rows) - 2);
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled(title == null ? "SYNAPTIK / " + form.command() + " | setup" : title, width, TuiTheme.Role.ACCENT));
        var tabs = new AttributedStringBuilder(); int selectedStart = 0, selectedEnd = 0;
        for (var value : sections) {
            if (value == section) selectedStart = tabs.columnLength();
            tabs.style(TuiTheme.style(value == section ? TuiTheme.Role.SELECTED : TuiTheme.Role.MUTED)).append(" " + value.label + " ");
            if (value == section) selectedEnd = tabs.columnLength();
        }
        int start = Math.max(0, selectedEnd - width);
        lines.add(tabs.toAttributedString().columnSubSequence(Math.min(start, selectedStart), Math.min(start, selectedStart) + width));
        if (form.command().equals("resume") && rows >= 7) lines.add(StudioView.styled(form.epochSummary(), width, TuiTheme.Role.ACCENT));
        else lines.add(StudioView.styled(section.description, width, TuiTheme.Role.MUTED));
        if (primaryAction != null) {
            boolean selected = selectedName().equals(primaryAction);
            var role = actionRole(primaryAction);
            var style = !selected ? TuiTheme.style(role) : role == TuiTheme.Role.ACCENT
                    ? TuiTheme.style(TuiTheme.Role.SELECTED) : TuiTheme.selected(role);
            var action = new AttributedStringBuilder().style(style)
                    .append((selected ? "> " : "  ") + "[ " + value(primaryAction) + " ]");
            if (!selected) action.style(TuiTheme.style(TuiTheme.Role.MUTED));
            action.append(form.command().equals("predict") ? "  Check inputs, then run" : "  Preflight, then confirm start");
            lines.add(action.toAttributedString().columnSubSequence(0, width));
        }
        var content = renderFields(width);
        if (content.cursor() != null) viewport().reveal(content.cursor().row(), height);
        else if (renderedSelection >= 0) viewport().reveal(renderedSelection, height);
        viewport().clamp(content.lines().size(), height);
        for (int row = viewport().top(); row < content.lines().size() && row - viewport().top() < height; row++)
            lines.add(content.lines().get(row).columnSubSequence(0, width));
        renderedCursor = content.cursor() == null ? null : new TuiConsole.Cursor(headerRows(rows) + content.cursor().row() - viewport().top(), content.cursor().column());
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.SURFACE));
        boolean metal = form.fieldValue("backend").equals("metal");
        String status = !error.isEmpty() ? "Error: " + error : !notice.isEmpty() ? notice : metal ? CliOptions.METAL_WARNING : section.description;
        lines.add(TuiTheme.status(TuiView.clip(status, width), width)); lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        var keys = new ArrayList<>(List.of("Enter commit/action/fold", "Tab/S-Tab tabs", "Up/Down select", "PgUp/PgDn scroll",
                selectedPath() ? "F2 browse " + label(selectedName())
                        : form.command().equals("predict") ? "F2 choose prediction model" : "F2 open…"));
        if (canPreview()) keys.add("F3 preview data");
        if (canCheck()) keys.add("F5 check setup");
        keys.addAll(List.of("Space choice/fold", "Ctrl-U clear", "Esc back", "Left/Right edit", "Home/End edges"));
        return new TuiFrame(lines, TuiShortcuts.of(keys.toArray(String[]::new)), "SETUP / " + form.command() + " / " + section.label)
                .withNavigationLeft(navigationLeft()).withHelp(section == Section.DATA && form.command().equals("predict")
                        ? "Choose a batch input or use Generate text or Camera prediction. Set the output path for a batch run."
                        : section.description);
    }
    TuiConsole.Cursor cursor(int columns, int rows) {
        if (renderedCursor == null || renderedCursor.row() < headerRows(rows) || renderedCursor.row() >= rows - 2
                || renderedCursor.column() >= Math.max(0, columns - 1)) return null;
        return renderedCursor;
    }
    void nextField() {
        if (heading()) handle(new TuiConsole.Key(TuiConsole.Kind.ENTER, 0), 1);
        else if (primaryAction != null && selectedName().equals("epochs")) selections.put(section, primaryAction);
        else handle(new TuiConsole.Key(TuiConsole.Kind.DOWN, 0), 1);
    }
    private int headerRows(int rows) { return primaryAction == null ? 3 : 4; }
    private TuiViewport viewport() { return viewports.computeIfAbsent(section, ignored -> new TuiViewport()); }
    private static final class FieldFailure extends IllegalArgumentException {
        private static final long serialVersionUID = 1L;
        final String field;
        FieldFailure(String field, String message) { super(message); this.field = field; }
    }
}
