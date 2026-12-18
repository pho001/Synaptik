package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.jline.utils.AttributedString;

/** One editable revision with a diagram, selectable inspector actions and bounded undo history. */
final class ModelBuilderScreen {
    private static final TuiShortcuts KEYS = TuiShortcuts.of("t Configure training", "w Save", "W Save As",
            "Arrows select", "Shift-Arrows select group", "R repeat",
            "Tab next block", "Enter edit", "a add layer", "x remove", "g open block", "Backspace parent",
            "h/j/k/l pan", "PgUp/PgDn page", "Esc clear/back",
            "v preflight", "u/U undo/redo");
    private static final TuiShortcuts NATIVE_KEYS = TuiShortcuts.of("t Configure training", "w Save", "W Save As",
            "Arrows select", "Shift-Arrows select group", "R repeat", "Tab next use", "Enter edit",
            "a add layer", "x remove", "g open block", "Backspace parent", "h/j/k/l pan", "PgUp/PgDn page",
            "Esc clear/back", "v preflight", "u/U undo/redo");
    private static final TuiShortcuts AUTHORED_KEYS = TuiShortcuts.of("t Configure training", "w Save", "W Save As",
            "Arrows select", "Tab next use", "Enter edit", "x remove", "g open block", "Backspace parent",
            "h/j/k/l pan", "PgUp/PgDn page", "Esc back", "v preflight", "u/U undo/redo");
    private static final int HISTORY_LIMIT = 32;
    private static final List<DataType> INPUT_TYPES = List.of(
            DataType.FLOAT32, DataType.FLOAT64, DataType.INT32, DataType.INT64, DataType.BOOL);
    private record Version(ModelRevision revision, boolean dirty, ModelArtifact training, Objective objective, boolean fresh) {}
    private record RemovalEligibility(ModelRevision revision, UUID use, boolean allowed) {}
    private record WidthEligibility(ModelRevision revision, UUID use, boolean allowed) {}
    private record Preview(ModelRevision.Built built, ModelArtifact training) {}
    private record PublicationSource(String title, ModelStructure.Anchor anchor) {}
    private record NativeInput(int position, String name, ModelStructure.Anchor anchor) {
        String title() { return "Input " + position + " · " + name; }
    }
    private record NativeEdge(int publication, UUID consumer, int operand, ValueId inlet, ValueId source,
                              TensorDescriptor descriptor, String label) {}
    private record NativeLayer(String name, Model model, int output, List<ModelStructure.Anchor> auxiliary) {}
    private record NativeEdges(ModelRevision revision, ModelStructure use, List<NativeEdge> before,
                               List<NativeEdge> after, List<NativeEdge> reconnectable) {}
    private record NativeTransform(ModelRevision revision, ModelStructure use, Operation operation) {}
    private record Objective(int output, Loss loss, String optimizer, double rate) {}
    private static final String TRAINING = "studio.training.";
    private enum Loss {
        MSE("Mean squared error", null),
        DENSE("Cross entropy with dense targets", null),
        INDEX32("Cross entropy with INT32 class indices", DataType.INT32),
        INDEX64("Cross entropy with INT64 class indices", DataType.INT64);

        final String title;
        final DataType indexType;
        Loss(String title, DataType indexType) { this.title = title; this.indexType = indexType; }
        Tensor losses(Tensor prediction, Tensor target) {
            return this == MSE ? prediction.meanSquaredError(target, LossReduction.NONE)
                    : prediction.categoricalCrossEntropyWithLogits(target, -1, LossReduction.NONE);
        }
        TensorDescriptor target(TensorDescriptor output) {
            if (indexType == null) return output;
            var dims = output.shape().dimensions();
            if (dims.isEmpty()) throw new IllegalArgumentException("Class logits need a class axis");
            return new TensorDescriptor(indexType, Shape.ofDimensions(dims.subList(0, dims.size() - 1).toArray(Dimension[]::new)));
        }
    }

    private final TuiConsole console;
    private final Path source;
    private final String sourceVersion;
    private final ModelArtifact base;
    private final EditableModelFile editableFile;
    private final ArrayDeque<Version> undo = new ArrayDeque<>(), redo = new ArrayDeque<>();
    private final TuiViewport viewport = new TuiViewport();
    private Version version;
    private RemovalEligibility removalEligibility;
    private WidthEligibility widthEligibility;
    private NativeEdges edgeEligibility;
    private NativeTransform transform;
    private List<Integer> scopePath = List.of();
    private MermaidDiagram diagram;
    private MermaidCanvas canvas;
    private ModelRevision.Built preflight;
    private int selected, groupAnchor = -1, left, nextName = 1;
    private String pendingAction, notice = "", validation = "";
    private boolean horizontal;
    private boolean entered;

    private ModelBuilderScreen(TuiConsole console, ModelRevision revision, ArtifactInspection document, Path source,
                               EditableModelFile editableFile) {
        this.console = console;
        this.source = source;
        sourceVersion = document == null ? null : document.version();
        base = document == null ? null : document.model();
        this.editableFile = editableFile;
        version = new Version(revision, false, null, savedObjective(base), base == null);
    }

    static ModelBuilderScreen open(TuiConsole console, ModelInspector current, boolean editCurrent) throws IOException {
        var base = current.document().model();
        var source = current.options().modelOrRun();
        var draft = TuiScreens.load(console, "Open editable model definition", () -> {
            var revision = ModelRevision.open(base);
            boolean authored = revision.authoredSource().isPresent();
            var editable = authored && !editCurrent ? null : EditableModelFile.verify(source, current.document(), revision);
            return new OpenedRevision(new ModelBuilderScreen(console, revision, current.document(), source, editCurrent ? editable : null),
                    !authored && editable == null && !revision.definition().layer().kind().equals("Captured")
                            && !base.program().inference().schema().entries().isEmpty());
        });
        if (draft == null) return null;
        if (draft.confirmReset() && !"Open editor with fresh weights".equals(TuiScreens.choose(console,
                "EDIT ARCHITECTURE / New version will initialize fresh weights",
                List.of("Back", "Open editor with fresh weights"), value -> value))) return null;
        return draft.screen();
    }

    private record OpenedRevision(ModelBuilderScreen screen, boolean confirmReset) {}

    static ModelBuilderScreen create(TuiConsole console) throws IOException {
        TensorDescriptor input = inputDescriptor(console);
        if (input == null) return null;
        var precision = input.dataType() == DataType.FLOAT64 ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
        return new ModelBuilderScreen(console, ModelRevision.createNative(List.of(input), precision), null, null, null);
    }

    private static TensorDescriptor inputDescriptor(TuiConsole console) throws IOException {
        DataType type = TuiScreens.choose(console, "MODEL BUILDER / input data type", INPUT_TYPES, DataType::name);
        if (type == null) return null;
        Shape shape = inputShape(console, "Input shape", null);
        return shape == null ? null : new TensorDescriptor(type, shape);
    }

    private static Shape inputShape(TuiConsole console, String title, Shape previous) throws IOException {
        List<String> labels = previous == null ? List.of() : previous.dimensions().stream().map(dimension -> switch (dimension) {
            case StaticDimension size -> Long.toString(size.size());
            case DynamicDimension dynamic -> dynamic.symbol();
            case ExpressionDimension expression -> expression.toString();
        }).toList();
        String initial = previous == null ? "1, 4" : labels.isEmpty() ? "[]" : String.join(", ", labels);
        return TuiScreens.prompt(console, title + " (comma-separated dimensions, [] for scalar)", initial, text -> {
            if (previous != null && initial.equals(text.strip())) return previous;
            if (text.strip().equals("[]")) return Shape.scalar();
            var dimensions = new ArrayList<Dimension>();
            int start = 0, parentheses = 0;
            for (int i = 0; i <= text.length(); i++) {
                if (i == text.length() || text.charAt(i) == ',' && parentheses == 0) {
                    String part = text.substring(start, i).strip();
                    int axis = dimensions.size();
                    if (axis < labels.size() && labels.get(axis).equals(part)) dimensions.add(previous.dimension(axis));
                    else {
                        try { dimensions.add(new StaticDimension(Long.parseLong(part))); }
                        catch (IllegalArgumentException invalid) {
                            throw new IllegalArgumentException("Dimension " + (axis + 1)
                                    + " needs a non-negative integer. Use [] for a scalar.");
                        }
                    }
                    start = i + 1;
                } else if (text.charAt(i) == '(') parentheses++;
                else if (text.charAt(i) == ')') parentheses--;
            }
            return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
        });
    }

    ArtifactInspection.Opened show(int inputPort, ModelStructure target, boolean configureTraining) throws IOException {
        var previous = console.setDetails(new StudioWorkspace.Details(this::details, action -> pendingAction = action));
        try {
            if (!entered) {
                check();
                selectFirstBlock();
                entered = true;
            }
            if (inputPort >= 0 && !captured()) selectModelInput(inputPort);
            else if (target != null) selectTarget(target);
            if (configureTraining) pendingAction = "training";
            for (;;) {
                try {
                    if (pendingAction != null) {
                        String action = pendingAction;
                        pendingAction = null;
                        action(action);
                        continue;
                    }
                    render();
                    var key = TuiScreens.read(console, 100);
                    if (pendingAction != null) continue;
                    if (key.kind() == TuiConsole.Kind.EOF) return null;
                    if (key.kind() == TuiConsole.Kind.ESCAPE && groupAnchor >= 0) {
                        groupAnchor = -1;
                        notice = "";
                    } else if (TuiScreens.back(key)) {
                        if (!scopePath.isEmpty()) up();
                        else if (leave()) return null;
                    } else if (key.kind() == TuiConsole.Kind.ENTER) edit();
                    else if (key.kind() == TuiConsole.Kind.BACKSPACE) up();
                    else if (key.kind() == TuiConsole.Kind.CHARACTER) {
                        switch (key.character()) {
                            case 'a' -> add();
                            case 'x' -> remove();
                            case 'R' -> repeat();
                            case 'g' -> action("dive");
                            case 'v' -> check();
                            case 't' -> prepareTraining();
                            case 'u' -> history(undo, redo, "Undo");
                            case 'U' -> history(redo, undo, "Redo");
                            case 'h', 'j', 'k', 'l' -> pan(key.character());
                            case 'd' -> { horizontal = !horizontal; layout(); }
                            case 'w', 'W' -> {
                                var opened = save(key.character() == 'W' || saveAsOnly());
                                if (opened != null) return opened;
                            }
                            default -> { }
                        }
                    } else navigate(key);
                } catch (TuiNavigation.Jump jump) {
                    if (jump.section != null) {
                        if (jump.section != TuiNavigation.Section.MODEL || jump.action != null) throw jump;
                        continue;
                    }
                    if (leave()) throw jump;
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | RuntimeException failure) { notice = TuiView.diagnostic(failure); }
            }
        } finally { console.setDetails(previous); }
    }

    private void selectModelInput(int port) throws IOException {
        if (authored()) {
            notice = "This authored edit preserves the saved input signature.";
            return;
        }
        if (port >= root().layer().inputs().size()) {
            notice = "Input " + port + " is no longer in the model draft.";
            return;
        }
        if (!scopePath.isEmpty()) {
            scopePath = List.of();
            layout();
        }
        groupAnchor = -1;
        selected = root().layer().kind().equals("Wired") ? port : 0;
        reveal();
        pendingAction = "input-type/" + port;
    }

    boolean dirty() { return version.dirty() || training() != null; }
    boolean hasEditableDefinition() { return !captured(); }
    private ModelArtifact trainingDefinition() {
        if (training() != null) return training();
        if (preflight != null && (authored() || version.dirty())) return preflight.artifact();
        return version.dirty() ? null : base;
    }

    boolean hasTrainingProgram() {
        var definition = trainingDefinition();
        return definition != null && definition.program().training().isPresent();
    }

    String trainingSummary() {
        var definition = trainingDefinition();
        return definition == null ? "Not configured" : trainingSummary(definition);
    }

    String trainingWeights() {
        if (preflight == null) return "Check model preflight to see which weights can be retained.";
        boolean retained = preflight.retained().stream().anyMatch(entry -> entry.role() == StateRole.PARAMETER);
        boolean initialized = preflight.initialized().stream().anyMatch(entry -> entry.role() == StateRole.PARAMETER);
        if (retained) return initialized ? "Saved and freshly initialized model weights · optimizer and training counters start fresh"
                : "Saved model weights · optimizer and training counters start fresh";
        if (initialized) return "Fresh weights and optimizer from the edited model definition";
        return "No model weights to carry forward · optimizer and training counters start fresh";
    }

    ArtifactInspection.Opened saveForTraining() throws IOException {
        if (preflight == null) {
            check();
            if (preflight == null) throw new IllegalArgumentException(validation);
        }
        if (!hasTrainingProgram()) {
            notice = "";
            prepareTraining();
            if (!hasTrainingProgram()) {
                if (!notice.isBlank()) throw new IllegalArgumentException(notice);
                return null;
            }
        }
        return save(saveAsOnly());
    }

    boolean leave() throws IOException {
        if (!dirty()) return true;
        var workspace = console.setWorkspace(null);
        var globalActions = console.setGlobalActions(null);
        var localActions = console.setActions(null);
        try {
            String choice = TuiScreens.choose(console, "Leave the model draft?", List.of("Keep editing", "Discard draft"), value -> value);
            return "Discard draft".equals(choice);
        } finally {
            console.setActions(localActions);
            console.setGlobalActions(globalActions);
            console.setWorkspace(workspace);
        }
    }

    private ModelStructure root() { return version.revision().definition(); }
    private ModelStructure scope() { return ModelBuilderDraft.at(root(), scopePath); }
    private boolean captured() { return root().layer().kind().equals("Captured"); }
    private boolean authored() { return version.revision().authoredSource().isPresent(); }
    private boolean nativeRoot() { return scopePath.isEmpty() && authored() && root().layer().kind().equals("Wired"); }
    private boolean saveAsOnly() { return version.fresh() || editableFile == null; }
    private ModelArtifact training() { return version.training(); }
    private boolean capturedWithState() {
        return captured() && base != null && (base.program().statefulTraining().isPresent()
                || !base.program().inference().schema().entries().isEmpty());
    }

    private void check() throws IOException {
        preflight = null;
        validation = "";
        try {
            preflight = TuiScreens.load(console, "Check model structure and state",
                    () -> version.revision().build(authored() || capturedWithState()));
            if (preflight == null) validation = "Preflight cancelled. Press v to check.";
        } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
        catch (IllegalArgumentException invalid) {
            validation = invalid.getMessage() == null ? TuiView.diagnostic(invalid) : invalid.getMessage();
        }
        catch (RuntimeException failure) { validation = TuiView.diagnostic(failure); }
        if (preflight != null && !captured() && !authored()) {
            ModelStructure normalized = StudioArtifact.hierarchy(preflight.artifact()).orElseThrow();
            version = new Version(version.revision().withDefinition(normalized), version.dirty(), training(), version.objective(), version.fresh());
        }
        while (!scopeExists()) scopePath = scopePath.subList(0, scopePath.size() - 1);
        layout();
    }

    private boolean scopeExists() {
        try { scope(); return true; } catch (IndexOutOfBoundsException missing) { return false; }
    }

    private void layout() throws IOException {
        ModelStructure current = scope();
        diagram = null;
        canvas = null;
        try {
            ModelStructure visible = current;
            if (current.layer().kind().equals("Repeat") && "shared".equals(current.attributes().get("sharing"))
                    && current.children().size() > 1) {
                visible = new ModelStructure(current.layer(), List.of(current.children().getFirst()), current.attributes());
            }
            var schema = preflight == null ? null : preflight.artifact().state().schema();
            diagram = authored() ? NnDiagrams.authoredOutline(visible, false, schema) : NnDiagrams.of(visible, false, schema);
            selected = Math.min(selected, Math.max(0, diagram.nodes().size() - 1));
            canvas = TuiScreens.load(console, "Lay out model", () -> MermaidRenderer.render(diagram, horizontal));
        } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
        catch (RuntimeException failure) {
            canvas = null;
            notice = TuiView.diagnostic(failure);
        }
        reveal();
    }

    private void selectFirstBlock() {
        if (diagram == null || scope().layer().kind().equals("Repeat")) return;
        for (int i = 0; i < diagram.nodes().size(); i++) if (diagram.nodes().get(i).target() instanceof MermaidDiagram.Block block
                && (!version.fresh() || !nativeRoot() || nativeUse(block.structure()))) {
            selected = i;
            reveal();
            return;
        }
    }

    private MermaidDiagram.Target selectedTarget() {
        return diagram == null || diagram.nodes().isEmpty() ? null : diagram.nodes().get(selected).target();
    }

    private int child() {
        if (selectedTarget() instanceof MermaidDiagram.Block block) {
            return scope().children().indexOf(block.structure());
        }
        return -1;
    }

    private ModelStructure selection() { return child() < 0 ? scope() : scope().children().get(child()); }

    private List<ModelStructure> selectedGroup() {
        if (groupAnchor < 0) return List.of();
        int focus = child();
        if (focus < 0) return List.of();
        return scope().children().subList(Math.min(groupAnchor, focus), Math.max(groupAnchor, focus) + 1);
    }

    private void render() {
        var size = console.size();
        var group = selectedGroup();
        String status = (training() == null ? "Preflight passed | t Configure training" : "Fresh training program ready")
                + " | " + saveShortcut();
        if (!validation.isEmpty()) status = "Draft | " + validation;
        if (!group.isEmpty()) status = group.size() + " layers selected | R repeat group | Esc clear";
        if (!notice.isEmpty()) status = notice;
        boolean authored = authored();
        var keys = authored ? (nativeRoot() ? NATIVE_KEYS : AUTHORED_KEYS) : KEYS;
        String versionLabel = source != null && saveAsOnly() && !captured()
                ? "  ·  New version / " + (authored && !version.fresh() ? "saved weights" : "fresh weights") : "";
        var body = new ArrayList<>(List.of("MODEL BUILDER" + (version.dirty() ? " *" : ""),
                (source == null ? "New model" : source.getFileName().toString()) + "  /  " + scope().layer().name() + versionLabel));
        if (canvas == null) body.add("Diagram unavailable. Inspector actions remain available.");
        else {
            int height = Math.max(1, size.getRows() - 4);
            for (int y = viewport.top(); y < Math.min(canvas.height(), viewport.top() + height); y++) body.add("");
        }
        var page = TuiView.page(body, keys, status, 0, size.getColumns(), size.getRows());
        var rows = new ArrayList<AttributedString>(page.lines());
        if (canvas != null && !diagram.nodes().isEmpty()) {
            Set<Integer> marked = group.isEmpty() ? Set.of() : IntStream.range(0, diagram.nodes().size())
                    .filter(i -> diagram.nodes().get(i).target() instanceof MermaidDiagram.Block block && group.contains(block.structure()))
                    .boxed().collect(java.util.stream.Collectors.toUnmodifiableSet());
            for (int y = viewport.top(), row = 2; y < canvas.height() && row < rows.size() - 2; y++, row++)
                rows.set(row, MermaidScreen.diagramLine(canvas, y, selected, left, Math.max(1, size.getColumns() - 3), marked));
        }
        console.render(new TuiFrame(rows, keys, page.title())
                .withHelp(nativeRoot() ? "Press a to add a layer to a publication or Shift-Arrows then R to repeat a chain. Dotted links show declared order."
                        : authored ? "Select an authored use, then press Enter or F6 to edit. Dotted links show declared order, not graph connections."
                        : "Select a block, then press F6 to edit its settings and connections. Press v to check the model.")
                .withNavigationLeft(groupAnchor < 0 && neighbor(TuiConsole.Kind.LEFT) == selected), null);
    }

    private void navigate(TuiConsole.Key key) {
        if (canvas == null || diagram.nodes().isEmpty()) return;
        switch (key.kind()) {
            case TAB -> selected = (selected + 1) % diagram.nodes().size();
            case BACK_TAB -> selected = Math.floorMod(selected - 1, diagram.nodes().size());
            case LEFT, RIGHT, UP, DOWN -> selected = neighbor(key.kind());
            case SHIFT_LEFT, SHIFT_UP -> { extendGroup(-1); return; }
            case SHIFT_RIGHT, SHIFT_DOWN -> { extendGroup(1); return; }
            case PAGE_UP, PAGE_DOWN -> {
                viewport.handle(key, canvas.height(), Math.max(1, console.size().getRows() - 4));
                return;
            }
            default -> { return; }
        }
        groupAnchor = -1;
        notice = "";
        reveal();
    }

    private void extendGroup(int direction) {
        int from = child();
        var scope = scope();
        if (from < 0 || !canWire(scope) && !(nativeRoot() && nativeUse(scope.children().get(from)))) {
            notice = "Select a layer in a sequence or wired scope to start a group.";
            return;
        }
        int next = from + direction;
        if (next < 0 || next >= scope.children().size()) return;
        var target = scope.children().get(next);
        if (nativeRoot() && !nativeUse(target)) return;
        if (groupAnchor < 0) groupAnchor = from;
        if (nativeRoot()) selectUse(target.useId().orElseThrow());
        else selectName(target.layer().name());
        if (next == groupAnchor) groupAnchor = -1;
        notice = "";
    }

    private void pan(int direction) {
        if (canvas == null) return;
        var size = console.size();
        if (direction == 'j' || direction == 'k') {
            var key = new TuiConsole.Key(direction == 'j' ? TuiConsole.Kind.DOWN : TuiConsole.Kind.UP, 0);
            viewport.handle(key, canvas.height(), Math.max(1, size.getRows() - 4));
        } else {
            int limit = Math.max(0, canvas.width() - Math.max(1, size.getColumns() - 3));
            left = Math.clamp(left + (direction == 'l' ? 8 : -8), 0, limit);
        }
    }

    private int neighbor(TuiConsole.Kind direction) {
        return canvas == null ? selected : canvas.neighbor(selected, direction);
    }

    private void reveal() {
        if (canvas == null || diagram.nodes().isEmpty()) return;
        var box = canvas.box(selected);
        int height = Math.max(1, console.size().getRows() - 4);
        int width = Math.max(1, console.size().getColumns() - 3);
        viewport.reveal(box.bottom(), height);
        viewport.reveal(box.height() <= height ? box.y() : box.centerY(), height);
        if (box.x() < left) left = box.x();
        else if (box.x() + Math.min(box.width(), width) > left + width)
            left = Math.max(0, box.x() + Math.min(box.width(), width) - width);
    }

    private StudioWorkspace.DetailContent details() {
        var node = selection();
        var block = node.layer();
        var view = new InspectorContent.Builder();
        var group = selectedGroup();
        if (!group.isEmpty()) {
            var layers = group.stream().<InspectorContent.Item>map(layer -> new InspectorContent.Field(
                    layer.layer().kind(), ModelBuilderDraft.local(scope(), layer.layer().name()))).toList();
            view.section("Selected layers (" + group.size() + ")", layers);
            view.section("Actions", List.of(new InspectorContent.Action("repeat", "Repeat group")));
            return new StudioWorkspace.DetailContent(List.of(scopePath, groupAnchor, selected, root()), "Block inspector", view.build());
        }
        var properties = new ArrayList<InspectorContent.Item>();
        boolean authored = authored();
        if (authored) {
            var repeat = node.layer().kind().equals("Repeat")
                    ? node.useId().flatMap(version.revision()::repeatSettings).orElse(null) : null;
            boolean body = insideAuthoredRepeat();
            if (body)
                properties.add(new InspectorContent.Note("Repeat settings apply to the complete body. This iteration is read-only."));
            else if (repeat != null) {
                if (repeat.count() == 0)
                    properties.add(new InspectorContent.Note("Zero-count identity has no body. Undo restores the previous body before saving."));
                else {
                    properties.add(new InspectorContent.Action("repeat-count", "Count · " + repeat.count()));
                    properties.add(new InspectorContent.Action("repeat-sharing",
                            "Share weights and state · " + (repeat.shared() ? "Yes" : "No")));
                }
            }
            if (!body && node.useId().isPresent()) {
                String axis = node.attributes().get("axis");
                if (node.anchor().isPresent()) {
                    if (axis != null && (block.kind().equalsIgnoreCase("gather") || block.kind().equalsIgnoreCase("gatherElements")))
                        properties.add(new InspectorContent.Action("gather-axis", "axis · " + axis));
                    if (node.attributes().containsKey("reductionPrecision")) {
                        properties.add(new InspectorContent.Action("reduction-axes", "Axes · " + node.attributes().get("axes")));
                        properties.add(new InspectorContent.Action("reduction-keep-dimensions", "Keep dimensions · "
                                + keepDimensionsLabel(Boolean.parseBoolean(node.attributes().get("keepDimensions")))));
                    }
                    var stride = spatialStride(node);
                    if (stride != null)
                        properties.add(new InspectorContent.Action("spatial-stride", "Stride · " + stride.value(node.attributes())));
                    if (node.attributes().containsKey("normalizationPrecision")) {
                        properties.add(new InspectorContent.Action("epsilon", "Epsilon · " + node.attributes().get("epsilon")));
                        if (block.kind().equals("BatchNorm"))
                            properties.add(new InspectorContent.Action("momentum", "Momentum · " + node.attributes().get("momentum")));
                    }
                    String probability = node.attributes().get("probability");
                    if (probability != null && block.kind().equals("Dropout"))
                        properties.add(new InspectorContent.Action("probability", "Probability · " + probability));
                    switch (shapeOperation(node)) {
                        case IndexOperation.Permute permute ->
                                properties.add(new InspectorContent.Action("transform-axes", "Axes · " + permute.axes()));
                        case IndexOperation.Tile tile ->
                                properties.add(new InspectorContent.Action("transform-repeats", "Repeats · " + tile.repeats()));
                        case IndexOperation.Pad pad ->
                                properties.add(new InspectorContent.Action("transform-padding", "Padding · " + pad.before() + " / " + pad.after()));
                        case Operation.Reshape _ when block.kind().equalsIgnoreCase("flatten") ->
                                properties.add(new InspectorContent.Action("transform-axes", "Axes · " + flattenAxes(node)));
                        case Operation.Reshape _, Operation.Expand _ -> {
                            if (block.kind().equalsIgnoreCase("reshape") || block.kind().equalsIgnoreCase("expand"))
                                properties.add(new InspectorContent.Action("transform-shape", "Target shape · " + block.outputs().getFirst().shape()));
                        }
                        case null, default -> {}
                    }
                    switch (block.kind()) {
                        case "Linear" -> {
                            if (nativeRoot() && editableLinearWidth(node))
                                properties.add(new InspectorContent.Action("linear-width", "outFeatures · " + linearWidth(node)));
                        }
                        case "RotaryPositions" -> properties.add(new InspectorContent.Action("base",
                                "Base · " + node.attributes().get("base")));
                        case "LearnedPositions" -> {
                            var capacity = node.attributes().get("maxLength");
                            properties.add(node.anchor().orElseThrow().region().isEmpty()
                                    ? new InspectorContent.Action("position-capacity", "Capacity · " + capacity)
                                    : new InspectorContent.Field("Capacity", capacity));
                        }
                        case "leakyRelu" -> properties.add(new InspectorContent.Action("activation-parameter",
                                "Negative slope · " + node.attributes().get("negativeSlope")));
                        case "elu" -> properties.add(new InspectorContent.Action("activation-parameter",
                                "Alpha · " + node.attributes().get("alpha")));
                        case "softmax", "logSoftmax" -> properties.add(new InspectorContent.Action("activation-axis", "axis · " + axis));
                        case "gelu", "geluTanhApproximation" -> properties.add(new InspectorContent.Action("gelu-approximation",
                                "GELU approximation · " + geluLabel(block.kind().equals("geluTanhApproximation"))));
                        default -> {}
                    }
                }
                properties.add(new InspectorContent.Action("rename-use", "Rename use…"));
            }
        } else {
            for (var option : new TreeMap<>(node.attributes()).entrySet()) {
                String key = option.getKey();
                if (key.contains("/") || key.startsWith("studio.") || BuilderInitializers.attribute(key)
                        || List.of("configuration", "lengthAware", "skipInput", "order", "name", "precision").contains(key)) continue;
                String name = switch (key) { case "count" -> "Count"; case "sharing" -> "Share weights"; default -> key; };
                String value = key.equals("sharing") ? option.getValue().equals("shared") ? "Yes" : "No" : option.getValue();
                properties.add(new InspectorContent.Action("field/" + key, name + " · " + value));
            }
        }
        view.section(block.name() + " / " + block.kind(), properties);
        var ports = new ArrayList<InspectorContent.Item>();
        if (child() >= 0) {
            var edges = nativeRoot() ? nativeEdges() : null;
            var connections = edges == null ? List.<NativeEdge>of() : edges.reconnectable();
            for (int i = 0; i < block.inputs().size(); i++) {
                String label = ModelDetails.inputName(node, i, ModelBuilderDraft.inputLabel(block.kind(), i))
                        + " · " + ModelDetails.tensor(block.inputs().get(i));
                if (canWire(scope())) {
                    String reference = node.attributes().get("input/" + i);
                    String source = reference == null && scope().layer().kind().equals("Sequential") ? "previous" : ModelBuilderDraft.displayRef(reference);
                    ports.add(new InspectorContent.Action("input/" + i, label + " ← " + source));
                } else if (reconnectablePort(connections, i) != null)
                    ports.add(new InspectorContent.Action("native-input/" + i, "Connect " + label));
                else ports.add(new InspectorContent.Note(label));
            }
            for (int i = 0; i < block.outputs().size(); i++)
                ports.add(new InspectorContent.Field(ModelDetails.outputName(node, i, "Output " + i), ModelDetails.tensor(block.outputs().get(i))));
            if (canWire(scope()) && scope().layer().kind().equals("Wired") && !ModelBuilderDraft.fixedInputs(block.kind())) {
                ports.add(new InspectorContent.Action("add-block-input", "Add block input"));
                if (block.inputs().size() > 1) ports.add(new InspectorContent.Action("remove-block-input", "Remove last block input"));
            }
        } else {
            boolean editInputType = !authored || blankNative();
            var names = scopePath.isEmpty() && authored
                    ? requiredInputNames(version.revision().authoredSource().orElseThrow()) : List.<String>of();
            for (int i = 0; i < block.inputs().size(); i++) {
                var input = block.inputs().get(i);
                if (scopePath.isEmpty() && !captured() && (!authored || input.shape().isRanked())) {
                    String role = authored ? names.get(i) : "";
                    var signature = (role.isEmpty() ? "" : role + " · ") + ModelDetails.tensor(input);
                    ports.add(new InspectorContent.Action("input-shape/" + i, "Edit input " + i + " shape · " + signature));
                    if (editInputType)
                        ports.add(new InspectorContent.Action("input-type/" + i, "Edit input " + i + " data type · " + input.dataType()));
                } else ports.add(new InspectorContent.Field(ModelDetails.inputName(node, i, "Input " + i), ModelDetails.tensor(input)));
            }
            var publications = nativeRoot() ? version.revision().editablePublications() : List.of();
            for (int i = 0; i < block.outputs().size(); i++) {
                if (scopePath.isEmpty() && authored && block.kind().equals("Wired") && preflight != null) {
                    var name = preflight.artifact().program().outputNames().get(i);
                    ports.add(new InspectorContent.Action("publication/" + i,
                            "Connect output " + i + " · " + name + " · " + ModelDetails.tensor(block.outputs().get(i))));
                    ports.add(new InspectorContent.Action("publication-layer/" + i, "Insert on output " + i + " · " + name));
                    if (publications.contains(i))
                        ports.add(new InspectorContent.Action("add-layer/" + i, "Add layer to output " + i + " · " + name));
                } else {
                    String label = ModelDetails.outputName(node, i, "Output " + i) + " · " + ModelDetails.tensor(block.outputs().get(i));
                    ports.add(captured() && !capturedWithState() || canWire(scope()) ? new InspectorContent.Action("output/" + i, label
                            + " ← " + ModelBuilderDraft.displayRef(node.attributes().get("output/" + i))) : new InspectorContent.Note(label));
                }
            }
            if (scopePath.isEmpty() && (nativeRoot() || canWire(scope()))) {
                ports.add(new InspectorContent.Action("add-input", "Add model input"));
                ports.add(new InspectorContent.Action("add-output", "Add model output"));
            }
        }
        view.section("Ports", ports);
        if (!captured()) {
            boolean model = child() < 0 && scopePath.isEmpty();
            if (!authored) view.section("Initialization", BuilderInitializers.actions(node, scope(), model));
            else if (!insideAuthoredRepeat()) view.section("Initialization",
                    BuilderInitializers.nativeActions(version.revision(), node.useId().orElse(null), model));
        }
        var actions = new ArrayList<InspectorContent.Item>();
        if (equationTarget() != null) actions.add(new InspectorContent.Action("dive", "Open logical cell equations"));
        else if (child() >= 0 && !node.children().isEmpty()) actions.add(new InspectorContent.Action("dive", "Open block"));
        if (captured()) {
            actions.add(new InspectorContent.Note(version.revision().importDiagnostic()));
            actions.add(new InspectorContent.Action("replace", "Start a fresh NN definition from these inputs"));
        } else {
            actions.add(new InspectorContent.Action("training", "Configure training…"));
            if (canWire(scope()) || nativeRoot() && !version.revision().editablePublications().isEmpty())
                actions.add(new InspectorContent.Action("add", "Add layer"));
            if (nativeRoot() && child() >= 0) {
                if (!nativeEdges(true).isEmpty()) actions.add(new InspectorContent.Action("insert-before", "Insert layer before…"));
                if (!nativeEdges(false).isEmpty()) actions.add(new InspectorContent.Action("insert-after", "Insert layer after…"));
            }
            if (child() >= 0 && canWire(scope())) {
                if (!block.inputs().isEmpty()) actions.add(new InspectorContent.Action("insert-before", "Insert layer before…"));
                if (!block.outputs().isEmpty()) actions.add(new InspectorContent.Action("insert-after", "Insert layer after…"));
                actions.add(new InspectorContent.Action("remove", "Remove layer"));
                actions.add(new InspectorContent.Action("repeat", "Repeat layer"));
            } else if (nativeRoot() && child() >= 0 && nativeUse(node)) {
                if (canRemoveSelectedUse()) actions.add(new InspectorContent.Action("remove", "Remove layer"));
                if (block.inputs().size() == 1 && block.inputs().equals(block.outputs()) && !block.kind().equals("Repeat"))
                    actions.add(new InspectorContent.Action("repeat", "Repeat layer"));
            } else if (authored && canRemoveSelectedUse()) {
                actions.add(new InspectorContent.Action("remove", "Remove layer"));
            }
            if (base != null && !authored) actions.add(new InspectorContent.Note("Saving an edit initializes fresh model weights."));
        }
        view.section("Actions", actions);
        if (preflight != null) {
            var transfer = new ArrayList<InspectorContent.Item>();
            transfer.add(new InspectorContent.Field("Retained", Integer.toString(preflight.retained().size())));
            transfer.add(new InspectorContent.Field("Initialized", Integer.toString(preflight.initialized().size())));
            if (training() != null) transfer.add(new InspectorContent.Field("Training", training().program().training().orElseThrow().optimizer().toString()));
            view.section("New version state", transfer);
            if (child() >= 0) {
                var names = new java.util.HashSet<>(block.stateNames());
                var state = new ArrayList<InspectorContent.Item>();
                preflight.retained().stream().filter(entry -> names.contains(entry.name())).limit(32)
                        .forEach(entry -> state.add(new InspectorContent.Field(entry.name(), "retained")));
                preflight.initialized().stream().filter(entry -> names.contains(entry.name())).limit(32)
                        .forEach(entry -> state.add(new InspectorContent.Field(entry.name(), "initialized")));
                view.section("Selected block state", state);
            }
        } else if (!validation.isBlank()) view.section("Preflight", List.of(new InspectorContent.Note(validation, TuiTheme.Role.ERROR)));
        return new StudioWorkspace.DetailContent(List.of(scopePath, selected, root()), "Block inspector", view.build());
    }

    private boolean canWire(ModelStructure scope) {
        return !authored() && (scope.layer().kind().equals("Wired") || scope.layer().kind().equals("Sequential")
                && scope.layer().inputs().size() == 1 && scope.layer().outputs().size() == 1
                && scope.children().stream().allMatch(node -> node.layer().inputs().size() == 1 && node.layer().outputs().size() == 1));
    }

    private void edit() throws IOException {
        List<InspectorContent.Action> actions = details().inspector().sections().stream().flatMap(section -> section.items().stream())
                .filter(InspectorContent.Action.class::isInstance).map(InspectorContent.Action.class::cast).toList();
        String title = groupAnchor < 0 ? "Edit " + selection().layer().name() : "Selected layers";
        var action = TuiScreens.choose(console, title, actions, InspectorContent.Action::label);
        if (action != null) action(action.id());
    }

    private void action(String action) throws IOException {
        notice = "";
        switch (action) {
            case "training" -> prepareTraining();
            case "add" -> add();
            case "insert-before" -> insert(true);
            case "insert-after" -> insert(false);
            case "remove" -> remove();
            case "repeat" -> repeat();
            case "repeat-count" -> editRepeat(true);
            case "repeat-sharing" -> editRepeat(false);
            case "add-input" -> addInput();
            case "add-output" -> addOutput();
            case "add-block-input" -> changeBlockPortCount(true);
            case "remove-block-input" -> changeBlockPortCount(false);
            case "dive" -> dive();
            case "gather-axis" -> authoredAxis(false);
            case "activation-axis" -> authoredAxis(true);
            case "activation-parameter" -> authoredNumber(selection().layer().kind().equals("leakyRelu") ? "negativeSlope" : "alpha");
            case "epsilon", "momentum", "probability", "base" -> authoredNumber(action);
            case "position-capacity" -> editPositionCapacity();
            case "gelu-approximation" -> geluApproximation();
            case "reduction-axes" -> reductionOptions(false);
            case "reduction-keep-dimensions" -> reductionOptions(true);
            case "spatial-stride" -> editSpatialStride();
            case "rename-use" -> renameUse();
            case "linear-width" -> editLinearWidth();
            case "transform-axes", "transform-repeats", "transform-padding", "transform-shape" -> editShapeOperation();
            case "replace" -> {
                String confirmed = TuiScreens.choose(console, "NEW MODEL / Keep input signatures and start with an empty definition",
                        List.of("Back", "Start a fresh NN definition"), value -> value);
                if (!"Start a fresh NN definition".equals(confirmed)) return;
                var policy = PrecisionPolicy.valueOf(root().attributes().get("precision"));
                var next = ModelRevision.createNative(root().layer().inputs(), base.program().inputNames(), policy);
                remember(new Version(next, true, null, null, true));
                scopePath = List.of();
                selected = left = 0;
                check();
            }
            default -> {
                if (action.startsWith("field/")) field(action.substring("field/".length()));
                else if (action.startsWith("initialization/")) editInitialization(action.substring("initialization/".length()));
                else if (action.startsWith("input-shape/")) editModelInput(Integer.parseInt(action.substring("input-shape/".length())), true);
                else if (action.startsWith("input-type/")) editModelInput(Integer.parseInt(action.substring("input-type/".length())), false);
                else if (action.startsWith("publication/")) rewirePublication(Integer.parseInt(action.substring("publication/".length())));
                else if (action.startsWith("publication-layer/")) insertPublicationLayer(Integer.parseInt(action.substring("publication-layer/".length())));
                else if (action.startsWith("add-layer/")) addNativeAtPublication(Integer.parseInt(action.substring("add-layer/".length())));
                else if (action.startsWith("native-input/")) rewireNativeInput(Integer.parseInt(action.substring("native-input/".length())));
                else if (action.startsWith("input/")) connection(false, Integer.parseInt(action.substring("input/".length())));
                else if (action.startsWith("output/")) connection(true, Integer.parseInt(action.substring("output/".length())));
            }
        }
    }

    private void insertPublicationLayer(int index) throws IOException {
        var revision = version.revision();
        var draft = revision.authoredSource().orElseThrow();
        var name = preflight.artifact().program().outputNames().get(index);
        var activation = BuilderLayerCatalog.chooseActivation(console, name);
        if (activation == null) return;
        var layerName = nextBlockName(activation.kind().toLowerCase(Locale.ROOT));
        var builder = Model.builder().precision(draft.precision()).inputExact(root().layer().outputs().get(index)).named(layerName);
        activation.append().accept(builder);
        applyAuthored(revision.withLayerAtPublication(index, builder.build()), null, null);
        selectName(layerName);
    }

    private void rewirePublication(int index) throws IOException {
        var revision = version.revision();
        var source = revision.authoredSource().orElseThrow();
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);
        var publications = source.computation().graph().forwardOutputs().subList(0, source.outputNames().size());
        var current = ports.producer(publications.get(index));
        var previous = current != null && current.operation() instanceof GraphOperation.Alias ? current.inputs().getFirst() : null;
        var choices = new ArrayList<PublicationSource>();
        var inputs = new HashMap<ValueId, ModelStructure.Anchor>();
        for (var child : source.structure().children()) {
            if (!child.layer().kind().equals("ScopeInput")) continue;
            var anchor = child.anchor().orElse(null);
            if (anchor == null || !anchor.region().isEmpty()) continue;
            var alias = ports.producer(anchor.result());
            if (alias != null && alias.operation() instanceof GraphOperation.Alias) {
                if (anchor.result().equals(previous)) inputs.put(alias.inputs().getFirst(), anchor);
                else inputs.putIfAbsent(alias.inputs().getFirst(), anchor);
            }
        }
        for (var input : nativeInputs(source)) {
            var value = input.anchor().result();
            var anchor = value.equals(previous) ? null : inputs.get(value);
            choices.add(new PublicationSource(input.title(), anchor == null ? input.anchor() : anchor));
        }
        publicationUses(source.structure(), publications, choices);
        var counts = new HashMap<String, Integer>();
        int selected = -1;
        for (int i = 0; i < choices.size(); i++) {
            var choice = choices.get(i);
            counts.merge(choice.title(), 1, Integer::sum);
            if (selected < 0 && choice.anchor().result().equals(previous)) selected = i;
        }
        if (selected >= 0) choices.addFirst(choices.remove(selected));
        else choices.addFirst(new PublicationSource("Keep current connection", null));
        String name = preflight.artifact().program().outputNames().get(index);
        var choice = TuiScreens.choose(console, "Connect output " + index + " / " + name, choices, candidate ->
                counts.getOrDefault(candidate.title(), 0) > 1
                        ? candidate.title() + " · value #" + candidate.anchor().result().value() : candidate.title());
        if (choice != null && choice.anchor() != null) applyAuthored(revision.withPublication(index, choice.anchor()), null, null);
    }

    private static void publicationUses(ModelStructure scope, List<ValueId> publications,
                                        List<PublicationSource> choices) {
        for (var child : scope.children()) {
            if (child.layer().kind().equals("ScopeInput")) continue;
            child.anchor().filter(anchor -> anchor.region().isEmpty() && !publications.contains(anchor.result()))
                    .ifPresent(anchor -> choices.add(new PublicationSource(child.layer().name() + " · " + child.layer().kind(), anchor)));
            publicationUses(child, publications, choices);
        }
    }

    private void authoredAxis(boolean activation) throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / axis", node.attributes().get("axis"), text -> {
            int axis;
            try { axis = Integer.parseInt(text.strip()); }
            catch (NumberFormatException invalid) {
                throw new IllegalArgumentException(node.layer().name() + ".axis: Enter a signed integer.");
            }
            return activation ? version.revision().withActivationAxis(id, axis) : version.revision().withGatherAxis(id, axis);
        });
        if (next != null) applyAuthored(next, id, null);
    }

    private void authoredNumber(String option) throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / " + option, node.attributes().get(option), text -> {
            double value;
            try { value = Double.parseDouble(text.strip()); }
            catch (NumberFormatException invalid) {
                throw new IllegalArgumentException(node.layer().name() + "." + option + ": Enter a number.");
            }
            var revision = version.revision();
            return switch (option) {
                case "negativeSlope", "alpha" -> revision.withActivationParameter(id, value);
                case "epsilon" -> revision.withNormalizationEpsilon(id, value);
                case "momentum" -> revision.withBatchNormMomentum(id, value);
                case "probability" -> revision.withDropoutProbability(id, value);
                case "base" -> revision.withRotaryBase(id, value);
                default -> throw new AssertionError(option);
            };
        });
        if (next != null) applyAuthored(next, id, null);
    }

    private void editPositionCapacity() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / Capacity",
                node.attributes().get("maxLength"), text -> {
                    String error = node.layer().name() + ".maxLength: Enter a positive integer.";
                    long capacity;
                    try { capacity = Long.parseLong(text.strip()); }
                    catch (NumberFormatException invalid) { throw new IllegalArgumentException(error, invalid); }
                    return version.revision().withPositionCapacity(id, capacity);
                });
        if (next != null) applyAuthored(next, id, null);
    }

    private void geluApproximation() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        boolean current = node.layer().kind().equals("geluTanhApproximation");
        Boolean tanh = TuiScreens.choose(console, "Edit " + node.layer().name() + " / GELU approximation",
                List.of(current, !current), ModelBuilderScreen::geluLabel);
        if (tanh != null) applyAuthored(version.revision().withGeluApproximation(id, tanh), id, null);
    }

    private static String geluLabel(boolean tanh) { return tanh ? "Tanh approximation" : "Exact"; }

    private void reductionOptions(boolean editKeepDimensions) throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        String title = "Edit " + node.layer().name() + " / ";
        String axes = node.attributes().get("axes");
        boolean keepDimensions = Boolean.parseBoolean(node.attributes().get("keepDimensions"));
        ModelRevision next;
        if (editKeepDimensions) {
            var choice = TuiScreens.choose(console, title + "Keep dimensions", List.of(keepDimensions, !keepDimensions),
                    ModelBuilderScreen::keepDimensionsLabel);
            if (choice == null || choice == keepDimensions) return;
            next = version.revision().withReductionAxes(id, parseReductionAxes(axes), choice);
        } else {
            next = TuiScreens.prompt(console, title + "Axes (e.g. [-1, 0] or [])", axes,
                    text -> version.revision().withReductionAxes(id, parseReductionAxes(text), keepDimensions));
        }
        if (next != null) applyAuthored(next, id, null);
    }

    private static String keepDimensionsLabel(boolean keepDimensions) { return keepDimensions ? "Yes" : "No"; }

    private static int[] parseReductionAxes(String text) {
        text = text.strip();
        String error = "Enter a bracketed list of signed integer axes, such as [-1, 0] or [].";
        if (!text.startsWith("[") || !text.endsWith("]")) throw new IllegalArgumentException(error);
        String contents = text.substring(1, text.length() - 1).strip();
        if (contents.isEmpty()) return new int[0];
        String[] parts = contents.split(",", -1);
        int[] axes = new int[parts.length];
        try {
            for (int i = 0; i < parts.length; i++) axes[i] = Integer.parseInt(parts[i].strip());
        } catch (NumberFormatException invalid) {
            throw new IllegalArgumentException(error, invalid);
        }
        return axes;
    }

    private record SpatialStride(List<String> keys, boolean pooling) {
        String value(Map<String, String> attributes) {
            return keys.stream().map(attributes::get).collect(Collectors.joining(", "));
        }

        String axes() {
            return switch (keys.size()) {
                case 1 -> "W";
                case 2 -> "H, W";
                case 3 -> "D, H, W";
                default -> IntStream.range(0, keys.size()).mapToObj(i -> "axis " + i).collect(Collectors.joining(", "));
            };
        }
    }

    private static SpatialStride spatialStride(ModelStructure node) {
        var attributes = node.attributes();
        boolean pooling = attributes.containsKey("poolingPrecision");
        List<String> keys;
        if (pooling) {
            keys = attributes.containsKey("strideDepth") ? List.of("strideDepth", "strideHeight", "strideWidth")
                    : attributes.containsKey("strideHeight") ? List.of("strideHeight", "strideWidth") : List.of("strideWidth");
        } else {
            keys = switch (node.layer().kind()) {
                case "Conv1d" -> List.of("stride");
                case "Conv2d" -> List.of("strideHeight", "strideWidth");
                case "Conv3d" -> List.of("strideDepth", "strideHeight", "strideWidth");
                case "ConvTranspose" -> IntStream.range(0, node.layer().inputs().getFirst().shape().rank() - 2)
                        .mapToObj(i -> "axis." + i + ".stride").toList();
                default -> List.of();
            };
            if (keys.isEmpty() || node.stateUses().stream().noneMatch(use -> use.role().equals("weight"))) return null;
        }
        return attributes.keySet().containsAll(keys) ? new SpatialStride(keys, pooling) : null;
    }

    private void editSpatialStride() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var stride = spatialStride(node);
        int rank = stride.keys().size();
        String axes = stride.axes();
        var next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / Stride (" + axes + ")",
                stride.value(node.attributes()), text -> {
                    String[] parts = text.split(",", -1);
                    String error = "Enter positive integer strides in " + axes + " order.";
                    if (parts.length != rank) throw new IllegalArgumentException(error);
                    var strides = new long[rank];
                    for (int i = 0; i < rank; i++) {
                        try { strides[i] = Long.parseLong(parts[i].strip()); }
                        catch (NumberFormatException invalid) { throw new IllegalArgumentException(error, invalid); }
                        if (strides[i] <= 0) throw new IllegalArgumentException(error);
                    }
                    return stride.pooling() ? version.revision().withPoolingStride(id, strides)
                            : version.revision().withConvolutionStride(id, strides);
                });
        if (next != null) applyAuthored(next, id, null);
    }

    private Operation shapeOperation(ModelStructure use) {
        if (!nativeRoot() || !use.attributes().containsKey("transformPrecision")) return null;
        var anchor = use.anchor().filter(a -> a.region().isEmpty()).orElse(null);
        if (anchor == null) return null;
        var revision = version.revision();
        if (transform == null || transform.revision() != revision || transform.use() != use) {
            var ports = new AuthoredPorts(revision.authoredSource().orElseThrow().graph());
            var node = ports.producer(anchor.result());
            while (node != null && node.operation() instanceof GraphOperation.Alias)
                node = ports.producer(node.inputs().getFirst());
            var operation = node != null && node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : null;
            transform = new NativeTransform(revision, use, operation);
        }
        return transform.operation();
    }

    private static String flattenAxes(ModelStructure use) {
        return "[" + use.attributes().get("startAxis") + ", " + use.attributes().get("endAxis") + "]";
    }

    private void editShapeOperation() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var revision = version.revision();
        var title = "Edit " + node.layer().name() + " / ";
        ModelRevision next;
        switch (shapeOperation(node)) {
            case IndexOperation.Permute permute -> next = TuiScreens.prompt(console, title + "Axes", permute.axes().toString(),
                    text -> revision.withTransformAxes(id, parseReductionAxes(text)));
            case IndexOperation.Tile tile -> next = TuiScreens.prompt(console, title + "Repeats", tile.repeats().toString(),
                    text -> revision.withTileRepeats(id, parseExtents(text, tile.repeats().size())));
            case IndexOperation.Pad pad -> {
                var before = TuiScreens.prompt(console, title + "Padding before", pad.before().toString(),
                        text -> parseExtents(text, pad.before().size()));
                if (before == null) return;
                var after = TuiScreens.prompt(console, title + "Padding after", pad.after().toString(),
                        text -> parseExtents(text, pad.after().size()));
                if (after == null) return;
                var scalar = pad.constantValue();
                String initial = scalarText(scalar);
                next = TuiScreens.prompt(console, title + "Padding value", initial, text -> revision.withPadding(id, before, after,
                        initial.equals(text.strip()) ? scalar : parseScalar(text, scalar.dataType())));
            }
            case Operation.Reshape _ when node.layer().kind().equalsIgnoreCase("flatten") ->
                    next = TuiScreens.prompt(console, title + "Axes", flattenAxes(node),
                            text -> revision.withTransformAxes(id, parseReductionAxes(text)));
            case Operation.Reshape _, Operation.Expand _ -> {
                var shape = inputShape(console, title + "Target shape", node.layer().outputs().getFirst().shape());
                next = shape == null ? null : revision.withTransformShape(id, shape);
            }
            case null, default -> throw new IllegalArgumentException("Select a configurable native shape transform.");
        }
        if (next != null) applyAuthored(next, id, null);
    }

    private static long[] parseExtents(String text, int count) {
        text = text.strip();
        String error = "Enter " + count + " non-negative integers in brackets.";
        if (!text.startsWith("[") || !text.endsWith("]")) throw new IllegalArgumentException(error);
        String contents = text.substring(1, text.length() - 1).strip();
        String[] parts = contents.isEmpty() ? new String[0] : contents.split(",", -1);
        if (parts.length != count) throw new IllegalArgumentException(error);
        var extents = new long[count];
        for (int i = 0; i < count; i++) {
            try { extents[i] = Long.parseLong(parts[i].strip()); }
            catch (NumberFormatException invalid) { throw new IllegalArgumentException(error, invalid); }
            if (extents[i] < 0) throw new IllegalArgumentException(error);
        }
        return extents;
    }

    private static String scalarText(ScalarValue scalar) {
        return switch (scalar.dataType()) {
            case BOOL -> Boolean.toString(scalar.booleanValue());
            case INT32 -> Integer.toString(scalar.int32Value());
            case INT64 -> Long.toString(scalar.int64Value());
            default -> Double.toString(CastValueConversions.convert(scalar, DataType.FLOAT64).float64Value());
        };
    }

    private static ScalarValue parseScalar(String text, DataType type) {
        String value = text.strip();
        return switch (type) {
            case BOOL -> switch (value) {
                case "true" -> ScalarValue.bool(true);
                case "false" -> ScalarValue.bool(false);
                default -> throw new IllegalArgumentException("Enter true or false.");
            };
            case INT32 -> ScalarValue.int32(Integer.parseInt(value));
            case INT64 -> ScalarValue.int64(Long.parseLong(value));
            default -> CastValueConversions.convert(ScalarValue.float64(Double.parseDouble(value)), type);
        };
    }

    private boolean editableLinearWidth(ModelStructure node) {
        var revision = version.revision();
        var id = node.useId().orElseThrow();
        if (widthEligibility == null || widthEligibility.revision() != revision || !widthEligibility.use().equals(id)) {
            boolean allowed = false;
            var outputs = node.layer().outputs();
            if (node.anchor().filter(a -> a.region().isEmpty()).isPresent() && outputs.size() == 1) {
                var shape = outputs.getFirst().shape();
                if (shape.isRanked() && shape.rank() > 0) {
                    var width = shape.dimension(shape.rank() - 1).staticSize();
                    if (width.isPresent()) {
                        try {
                            // At the existing width the typed editor verifies the affine binding without rebuilding it.
                            revision.withLinearWidth(id, width.getAsLong());
                            allowed = true;
                        } catch (IllegalArgumentException ignored) {
                            // A label alone does not establish an authored affine boundary.
                        }
                    }
                }
            }
            widthEligibility = new WidthEligibility(revision, id, allowed);
        }
        return widthEligibility.allowed();
    }

    private static long linearWidth(ModelStructure node) {
        var output = node.layer().outputs().getFirst().shape();
        return output.dimension(output.rank() - 1).staticSize().orElseThrow();
    }

    private void editLinearWidth() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / outFeatures",
                Long.toString(linearWidth(node)), text -> {
                    long width;
                    try { width = Long.parseLong(text.strip()); }
                    catch (NumberFormatException invalid) { throw new IllegalArgumentException("Enter a positive output width."); }
                    return version.revision().withLinearWidth(id, width);
                });
        if (next != null) applyAuthored(next, id, null);
    }

    private void renameUse() throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        String name = TuiScreens.prompt(console, "Rename " + node.layer().name(), node.layer().name(), text -> {
            String label = text.strip();
            StateEntry.validateName(label);
            return label;
        });
        if (name != null) applyAuthored(version.revision().withUseName(id, name), id, name);
    }

    private void applyAuthored(ModelRevision next, UUID use, String renamed) throws IOException {
        if (next == version.revision()) return;
        var pending = training();
        var preview = TuiScreens.load(console, "Check model structure and state", () -> {
            var built = next.build(true);
            var prepared = pending == null || renamed == null ? null
                    : ModelRevision.open(pending).withUseName(use, renamed).build(true).artifact();
            return new Preview(built, prepared);
        });
        applyPreview(next, use, preview);
    }

    private void editInitialization(String field) throws IOException {
        boolean model = child() < 0 && scopePath.isEmpty();
        if (!authored()) {
            replaceSelection(BuilderInitializers.edit(console, selection(), field, model));
            return;
        }
        var use = model ? null : selection().useId().orElseThrow();
        var prior = version.revision();
        var next = BuilderInitializers.editNative(console, prior, use, field, model);
        if (next == prior) return;
        var objective = training() == null ? null : version.objective();
        var preview = TuiScreens.load(console, "Check cold initialization and preserve saved state", () -> {
            var built = next.build(true);
            var prepared = objective == null ? null : trainingArtifact(built, objective,
                    objective.loss().target(built.model().orElseThrow().outputDescriptors().get(objective.output())));
            return new Preview(built, prepared);
        });
        applyPreview(next, use, preview);
    }

    private void applyPreview(ModelRevision next, UUID use, Preview preview) throws IOException {
        if (preview == null) return;
        remember(new Version(next, true, preview.training(), version.objective(), version.fresh()));
        preflight = preview.built();
        validation = "";
        layout();
        if (use != null) selectUse(use);
    }

    private void field(String name) throws IOException {
        ModelStructure node = selection();
        String value = node.attributes().getOrDefault(name, "");
        String next;
        if (name.equals("sharing")) {
            next = TuiScreens.choose(console, "Share weights across repeat instances?", List.of("factory", "shared"),
                    choice -> choice.equals("shared") ? "Yes · one set of weights" : "No · independent weights");
        } else {
            next = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / " + name, value, false);
        }
        if (next != null && !next.equals(value)) replaceSelection(ModelBuilderDraft.attribute(node, name, next.strip()));
    }

    private void connection(boolean output, int port) throws IOException {
        if (captured()) {
            capturedConnection(port);
            return;
        }
        var wired = ModelBuilderDraft.wiredSequence(scope());
        int index = child();
        var sources = ModelBuilderDraft.sources(wired, output ? wired.children().size() : index);
        String title = output ? "Source for model output " + port
                : "Source for layer " + ModelBuilderDraft.inputLabel(selection().layer().kind(), port).toLowerCase(Locale.ROOT);
        var from = TuiScreens.choose(console, title, sources, ModelBuilderDraft.Source::label);
        if (from == null) return;
        if (output) replaceScope(ModelBuilderDraft.attribute(wired, "output/" + port, from.reference()));
        else {
            var revised = ModelBuilderDraft.attribute(wired.children().get(index), "input/" + port, from.reference());
            replaceScope(ModelBuilderDraft.replace(wired, List.of(index), revised));
        }
    }

    private void capturedConnection(int port) throws IOException {
        if (capturedWithState()) { notice = "Start a fresh NN definition to edit this model."; return; }
        var inference = base.program().inference();
        var graph = inference.graph().graph();
        var choices = new ArrayList<ModelBuilderDraft.Source>();
        for (int i = 0; i < inference.forwardOutputCount(); i++) {
            var id = inference.graph().forwardOutputs().get(i);
            choices.add(new ModelBuilderDraft.Source("captured:" + i,
                    "Captured output " + i + " · " + ModelDetails.tensor(graph.value(id).descriptor())));
        }
        choices.add(new ModelBuilderDraft.Source("", "Enter a captured graph value ID..."));
        var from = TuiScreens.choose(console, "Source for model output " + port, choices, ModelBuilderDraft.Source::label);
        if (from == null) return;
        String reference = from.reference();
        if (reference.isEmpty()) {
            String id = TuiScreens.prompt(console, "Inference graph value ID (numeric)", "", false);
            if (id == null) return;
            reference = "value:" + Integer.parseInt(id.strip());
        }
        apply(ModelBuilderDraft.attribute(root(), "output/" + port, reference));
    }

    private void addInput() throws IOException {
        var added = inputDescriptor(console);
        if (added == null) return;
        if (nativeRoot()) {
            var draft = version.revision().authoredSource().orElseThrow();
            var used = new java.util.HashSet<>(requiredInputNames(draft));
            draft.inputs().forEach(input -> used.add(input.name()));
            if (preflight != null) preflight.artifact().program().inputDefaults().forEach(input -> used.add(input.name()));
            var name = portName("New model input name", "input_", draft.inputs().size(), used);
            if (name != null) applyAuthored(version.revision().withDataInput(name, added), null, null);
            return;
        }
        var wired = ModelBuilderDraft.wiredSequence(root());
        var inputs = new ArrayList<>(wired.layer().inputs());
        inputs.add(added);
        updateInputs(wired, inputs);
    }

    private void editModelInput(int port, boolean shape) throws IOException {
        var root = root();
        var layer = root.layer();
        var current = layer.inputs().get(port);
        String title = "Input " + port;
        TensorDescriptor changed;
        if (shape) {
            Shape value = inputShape(console, title + " shape", current.shape());
            if (value == null || value.equals(current.shape())) return;
            if (authored()) {
                var shapes = new ArrayList<>(layer.inputs().stream().map(TensorDescriptor::shape).toList());
                shapes.set(port, value);
                applyAuthored(version.revision().withInputShapes(shapes), null, null);
                return;
            }
            changed = new TensorDescriptor(current.dataType(), value);
        } else {
            var types = new ArrayList<>(INPUT_TYPES);
            types.remove(current.dataType());
            types.addFirst(current.dataType());
            DataType value = TuiScreens.choose(console, title + " data type", types, DataType::name);
            if (value == null) return;
            changed = new TensorDescriptor(value, current.shape());
        }
        if (changed.equals(current)) return;
        var inputs = new ArrayList<>(layer.inputs());
        inputs.set(port, changed);
        if (authored()) {
            if (!blankNative()) throw new IllegalArgumentException("Only a blank model can change the input data type.");
            var revision = version.revision();
            var draft = revision.authoredSource().orElseThrow();
            var precision = base == null ? inputPrecision(inputs) : draft.precision();
            var next = ModelRevision.createNative(inputs, draft.inputs().stream().map(Model.DataInput::name).toList(), precision)
                    .withInitializationSettings(revision.initializationSettings());
            applyAuthored(next, null, null);
        } else updateInputs(root, inputs);
    }

    private static PrecisionPolicy inputPrecision(List<TensorDescriptor> inputs) {
        return inputs.stream().anyMatch(input -> input.dataType() == DataType.FLOAT64)
                ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
    }

    private void updateInputs(ModelStructure root, List<TensorDescriptor> inputs) throws IOException {
        var layer = root.layer();
        var revised = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames()),
                root.children(), root.attributes());
        // A new model derives its default precision from its inputs. Imports retain their declared policy.
        if (base == null) {
            var precision = inputs.stream().anyMatch(input -> input.dataType() == DataType.FLOAT64)
                    ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
            revised = ModelBuilderDraft.attribute(revised, "precision", precision.name());
        }
        apply(revised);
    }

    private void addOutput() throws IOException {
        if (nativeRoot()) {
            var draft = version.revision().authoredSource().orElseThrow();
            var sources = nativeSources(draft);
            var source = TuiScreens.choose(console, "Source for new model output", sources, PublicationSource::title);
            if (source == null) return;
            var used = new java.util.HashSet<>(publicationNames(draft));
            used.addAll(draft.outputNames());
            var name = portName("New model output name", "output_", draft.outputNames().size(), used);
            if (name != null) applyAuthored(version.revision().withOutput(name, source.anchor()), null, null);
            return;
        }
        var wired = ModelBuilderDraft.wiredSequence(root());
        var layer = wired.layer();
        var used = new java.util.HashSet<String>();
        for (int i = 0; i < layer.outputs().size(); i++) used.add(wired.attributes().get("output/" + i));
        var available = ModelBuilderDraft.sources(wired, wired.children().size()).stream()
                .filter(candidate -> !used.contains(candidate.reference())).toList();
        if (available.isEmpty()) { notice = "Add a block or input to publish another output."; return; }
        var source = TuiScreens.choose(console, "Source for new model output", available, ModelBuilderDraft.Source::label);
        if (source == null) return;
        var outputs = new ArrayList<>(layer.outputs());
        int port = outputs.size();
        outputs.add(layer.inputs().getFirst());
        apply(ModelBuilderDraft.attribute(new ModelStructure(new LayerInfo(layer.name(), layer.kind(), layer.inputs(), outputs, layer.stateNames()),
                wired.children(), wired.attributes()), "output/" + port, source.reference()));
    }

    private void changeBlockPortCount(boolean add) throws IOException {
        if (!canWire(scope())) return;
        var block = selection();
        var layer = block.layer();
        if (ModelBuilderDraft.fixedInputs(layer.kind())) return;
        var inputs = new ArrayList<>(layer.inputs());
        if (add) inputs.add(inputs.getFirst()); else inputs.removeLast();
        var next = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames()),
                block.children(), block.attributes());
        replaceSelection(add ? next : ModelBuilderDraft.attribute(next, "input/" + inputs.size(), null));
    }

    private void add() throws IOException {
        if (nativeRoot()) {
            var index = choosePublication("Add layer / choose publication");
            if (index != null) addNativeAtPublication(index);
            return;
        }
        var scope = scope();
        if (!canWire(scope)) { notice = "Select a sequence or wired scope to add a layer."; return; }
        var wired = ModelBuilderDraft.wiredSequence(scope);
        var layer = chooseLayer(wired.layer().outputs().getFirst());
        if (layer == null) return;
        replaceScope(ModelBuilderDraft.append(wired, layer));
        selectName(layer.layer().name());
    }

    private void insert(boolean before) throws IOException {
        if (nativeRoot()) {
            var options = nativeEdges(before);
            if (options.isEmpty()) return;
            var edge = options.size() == 1 ? options.getFirst() : TuiScreens.choose(console,
                    before ? "Insert layer before / choose input" : "Insert layer after / choose connection",
                    options, edgeLabel(options));
            if (edge != null) insertNative(edge);
            return;
        }
        int index = child();
        var scope = scope();
        if (index < 0 || !canWire(scope)) return;
        var wired = ModelBuilderDraft.wiredSequence(scope);
        var options = before ? ModelBuilderDraft.before(wired, index) : ModelBuilderDraft.after(wired, index);
        if (options.isEmpty()) return;
        var insertion = options.size() == 1 ? options.getFirst() : TuiScreens.choose(console,
                before ? "Insert layer before / choose input" : "Insert layer after / choose connection",
                options, ModelBuilderDraft.Insertion::label);
        if (insertion == null) return;
        var layer = chooseLayer(insertion.input());
        if (layer == null) return;
        replaceScope(ModelBuilderDraft.insert(wired, insertion, layer));
        selectName(layer.layer().name());
    }

    private Integer choosePublication(String title) throws IOException {
        var choices = version.revision().editablePublications();
        if (choices.isEmpty()) { notice = "This scope has no editable publication."; return null; }
        if (choices.size() == 1) return choices.getFirst();
        var names = publicationNames(version.revision().authoredSource().orElseThrow());
        return TuiScreens.choose(console, title, choices, i -> "Output " + i + " · " + names.get(i));
    }

    private void addNativeAtPublication(int index) throws IOException {
        var draft = version.revision().authoredSource().orElseThrow();
        insertNative(publicationEdge(draft, new AuthoredPorts(draft.graph()), index));
    }

    private NativeEdge publicationEdge(Model.Source draft, AuthoredPorts ports, int index) {
        var value = draft.computation().graph().forwardOutputs().get(index);
        var source = ports.producer(value).inputs().getFirst();
        return new NativeEdge(index, null, -1, null, source, draft.graph().value(source).descriptor(),
                "Output " + index + " · " + publicationNames(draft).get(index));
    }

    private List<NativeEdge> nativeEdges(boolean before) {
        var edges = nativeEdges();
        if (edges == null) return List.of();
        return before ? edges.before() : edges.after();
    }

    private NativeEdges nativeEdges() {
        var selected = selection();
        if (child() < 0 || !nativeUse(selected)) return null;
        var revision = version.revision();
        if (edgeEligibility == null || edgeEligibility.revision() != revision || edgeEligibility.use() != selected)
            edgeEligibility = nativeEdges(revision, selected);
        return edgeEligibility;
    }

    private NativeEdges nativeEdges(ModelRevision revision, ModelStructure selected) {
        var draft = revision.authoredSource().orElseThrow();
        var ports = new AuthoredPorts(draft.graph());
        var before = new ArrayList<NativeEdge>();
        var after = new ArrayList<NativeEdge>();
        nativeInlets(revision, selected, draft, ports, null, before);
        var reconnectable = new ArrayList<NativeEdge>();
        for (var edge : before) {
            try {
                // Check the typed reconnect path with its current operand; this changes no graph or state.
                revision.withOperand(edge.consumer(), edge.operand(), new ModelStructure.Anchor(List.of(), edge.source()));
                reconnectable.add(edge);
            } catch (IllegalArgumentException ignored) {
                // Some direct edges are safe for insertion but have no authored reconnect operation.
            }
        }
        var results = new java.util.HashSet<ValueId>();
        for (var result : nativeOutputDeclarations(selected))
            results.add(result.anchor().orElseThrow().result());
        for (int i : revision.editablePublications()) {
            var edge = publicationEdge(draft, ports, i);
            if (results.contains(edge.source())) after.add(edge);
        }
        for (var use : root().children())
            if (use != selected && nativeUse(use)) nativeInlets(revision, use, draft, ports, results, after);
        return new NativeEdges(revision, selected, before, after, reconnectable);
    }

    private static boolean nativeUse(ModelStructure use) {
        return use.useId().isPresent() && !List.of("ScopeInput", "ScopeOutput", "BlockOutput").contains(use.layer().kind());
    }

    private static void nativeInlets(ModelRevision revision, ModelStructure use, Model.Source draft,
                                     AuthoredPorts ports, Set<ValueId> from, List<NativeEdge> edges) {
        var id = use.useId().orElseThrow();
        var inlets = use.children().stream().filter(node -> node.layer().kind().equals("ScopeInput")).toList();
        var direct = inlets.isEmpty() && use.anchor().filter(a -> a.region().isEmpty()).isPresent()
                ? ports.inputs(use) : List.<ValueId>of();
        int arity = use.layer().inputs().size();
        if ((inlets.isEmpty() ? direct.size() : inlets.size()) != arity) return;
        for (int i = 0; i < arity; i++) {
            var inlet = (inlets.isEmpty() ? use : inlets.get(i)).anchor().orElse(null);
            if (inlet == null || !inlet.region().isEmpty()) continue;
            ValueId source;
            if (inlets.isEmpty()) source = direct.get(i);
            else {
                var node = ports.producer(inlet.result());
                if (node == null || !(node.operation() instanceof GraphOperation.Alias)) continue;
                source = node.inputs().getFirst();
            }
            if (from != null && !from.contains(source) || !revision.canInsertBeforeUse(id, i)) continue;
            var descriptor = draft.graph().value(source).descriptor();
            edges.add(new NativeEdge(-1, id, i, inlet.result(), source, descriptor,
                    use.layer().name() + " · " + AuthoredPorts.inputRole(use, i) + " · " + ModelDetails.tensor(descriptor)));
        }
    }

    private static java.util.function.Function<NativeEdge, String> edgeLabel(List<NativeEdge> options) {
        var counts = new HashMap<String, Integer>();
        options.forEach(edge -> counts.merge(edge.label(), 1, Integer::sum));
        return edge -> counts.get(edge.label()) == 1 ? edge.label()
                : edge.label() + " · inlet #" + edge.inlet().value() + " / operand " + edge.operand();
    }

    private static NativeEdge reconnectablePort(List<NativeEdge> edges, int operand) {
        for (var edge : edges) if (edge.operand() == operand) return edge;
        return null;
    }

    private void rewireNativeInput(int operand) throws IOException {
        var use = selection();
        var edges = nativeEdges();
        var edge = edges == null ? null : reconnectablePort(edges.reconnectable(), operand);
        if (edge == null) return;
        var revision = version.revision();
        var draft = revision.authoredSource().orElseThrow();
        var graph = draft.graph();
        var ports = new AuthoredPorts(graph);
        var choices = new ArrayList<PublicationSource>();
        choices.add(new PublicationSource("Keep current connection", null));
        for (var source : nativeSources(draft)) {
            var value = source.anchor().result();
            if (!edge.source().equals(value) && graph.value(value).descriptor().equals(edge.descriptor())
                    && !dependsOn(value, edge.inlet(), ports)) choices.add(source);
        }
        var choice = TuiScreens.choose(console, "Connect " + use.layer().name() + " / "
                + ModelBuilderDraft.inputLabel(use.layer().kind(), operand), choices, PublicationSource::title);
        if (choice != null && choice.anchor() != null)
            applyAuthored(revision.withOperand(edge.consumer(), operand, choice.anchor()), edge.consumer(), null);
    }

    private void insertNative(NativeEdge edge) throws IOException {
        var revision = version.revision();
        var draft = revision.authoredSource().orElseThrow();
        var layer = chooseNativeLayer(draft, edge);
        if (layer == null) return;
        var next = edge.publication() >= 0
                ? revision.withBlockAtPublication(edge.publication(), layer.name(), layer.model(), layer.output(), layer.auxiliary())
                : revision.withBlockBeforeUse(edge.consumer(), edge.operand(), layer.name(), layer.model(), layer.output(), layer.auxiliary());
        applyAuthored(next, null, null);
        if (version.revision() == next) selectName(layer.name());
    }

    private NativeLayer chooseNativeLayer(Model.Source draft, NativeEdge edge) throws IOException {
        String kind = BuilderLayerCatalog.choose(console);
        if (kind == null) return null;
        String name = nextBlockName(kind.toLowerCase(Locale.ROOT));
        var inputs = new ArrayList<>(List.of(edge.descriptor()));
        var auxiliary = new ArrayList<ModelStructure.Anchor>();
        var graph = draft.graph();
        var ports = new AuthoredPorts(graph);
        List<PublicationSource> sources = null;
        for (int i = 0;; i++) {
            var roles = NativeBuilderLayers.sides(kind, inputs, draft.precision());
            if (i >= roles.size()) break;
            var role = roles.get(i);
            if (sources == null) sources = nativeSources(draft);
            var choices = new ArrayList<PublicationSource>();
            if (role.optional()) choices.add(new PublicationSource("None", null));
            for (var source : sources) {
                var value = source.anchor().result();
                if (role.compatible().test(graph.value(value).descriptor())
                        && (edge.inlet() == null || !dependsOn(value, edge.inlet(), ports))) choices.add(source);
            }
            if (choices.isEmpty())
                throw new IllegalArgumentException(kind + " needs a compatible " + role.role() + " · add a model input first.");
            if (role.optional() && choices.size() == 1) continue;
            var source = TuiScreens.choose(console, "Choose " + kind + " " + role.role(), choices, PublicationSource::title);
            if (source == null) return null;
            if (source.anchor() == null) continue;
            auxiliary.add(source.anchor());
            inputs.add(graph.value(source.anchor().result()).descriptor());
        }
        var model = NativeBuilderLayers.build(kind, name, inputs, draft.precision());
        if (!model.inputDescriptors().equals(inputs))
            throw new IllegalArgumentException(kind + " needs inputs " + model.inputDescriptors());
        var compatible = IntStream.range(0, model.outputDescriptors().size())
                .filter(i -> edge.publication() >= 0 || model.outputDescriptors().get(i).equals(edge.descriptor())).boxed().toList();
        if (compatible.isEmpty()) throw new IllegalArgumentException(
                kind + " cannot preserve the descriptor required at " + edge.label());
        Integer output = compatible.size() == 1 ? compatible.getFirst() : TuiScreens.choose(console,
                "Choose " + kind + " output", compatible, i -> "Output " + i + " · "
                        + model.source().orElseThrow().outputNames().get(i) + " · " + ModelDetails.tensor(model.outputDescriptors().get(i)));
        return output == null ? null : new NativeLayer(name, model, output, auxiliary);
    }

    private static boolean dependsOn(ValueId value, ValueId inlet, AuthoredPorts ports) {
        var visit = new ArrayDeque<ValueId>();
        var seen = new java.util.HashSet<ValueId>();
        visit.push(value);
        while (!visit.isEmpty()) {
            var current = visit.pop();
            if (current.equals(inlet)) return true;
            if (!seen.add(current)) continue;
            var producer = ports.producer(current);
            if (producer != null) visit.addAll(producer.inputs());
        }
        return false;
    }

    private List<String> publicationNames(Model.Source draft) {
        return preflight == null ? draft.outputNames() : preflight.artifact().program().outputNames();
    }

    private List<String> requiredInputNames(Model.Source draft) {
        return preflight == null ? draft.inputs().stream().map(Model.DataInput::name).toList()
                : preflight.artifact().program().inputNames();
    }

    private List<NativeInput> nativeInputs(Model.Source draft) {
        var program = preflight == null ? null : preflight.artifact().program();
        var occupied = new java.util.BitSet();
        if (program != null) program.inputDefaults().forEach(input -> occupied.set(input.position()));
        var names = requiredInputNames(draft);
        var required = new ArrayList<NativeInput>(names.size());
        for (int index = 0, position = 0; index < names.size(); index++, position++) {
            position = occupied.nextClearBit(position);
            var value = draft.graph().inputs().get(draft.inputs().get(index).graphInputIndex());
            required.add(new NativeInput(position, names.get(index), new ModelStructure.Anchor(List.of(), value)));
        }
        return required;
    }

    private List<PublicationSource> nativeSources(Model.Source draft) {
        var choices = new ArrayList<PublicationSource>();
        var seen = new java.util.HashSet<ValueId>();
        for (var input : nativeInputs(draft)) {
            seen.add(input.anchor().result());
            choices.add(nativeSource(input.title(), input.anchor(), draft));
        }
        var ports = new AuthoredPorts(draft.graph());
        for (var use : draft.structure().children()) {
            if (!nativeUse(use) && !use.layer().kind().equals("BlockOutput")) continue;
            addNativeOutputs(use, draft, ports, choices, seen);
        }
        var counts = new HashMap<String, Integer>();
        choices.forEach(choice -> counts.merge(choice.title(), 1, Integer::sum));
        choices.replaceAll(choice -> counts.get(choice.title()) == 1 ? choice
                : new PublicationSource(choice.title() + " · value #" + choice.anchor().result().value(), choice.anchor()));
        return choices;
    }

    private static List<ModelStructure> nativeOutputDeclarations(ModelStructure use) {
        var result = new ArrayList<ModelStructure>();
        if (use.anchor().filter(a -> a.region().isEmpty()).isPresent()) result.add(use);
        int outputCount = use.layer().outputs().size();
        var children = use.children();
        boolean tuple = use.anchor().isEmpty() && outputCount > 1 && use.attributes().containsKey("blockBoundary")
                && children.size() >= outputCount;
        if (tuple) {
            var primary = children.getFirst();
            if (primary.layer().kind().equals(use.layer().kind())
                    && primary.layer().outputs().equals(use.layer().outputs().subList(0, 1))
                    && children.subList(1, outputCount).stream().allMatch(port -> port.layer().kind().equals("BlockOutput"))
                    && primary.anchor().filter(a -> a.region().isEmpty()).isPresent()) result.add(primary);
        }
        for (var child : children) {
            if (switch (child.layer().kind()) {
                case "ScopeOutput", "BlockOutput", "TopKOutput" -> child.anchor().filter(a -> a.region().isEmpty()).isPresent();
                default -> false;
            }) result.add(child);
        }
        return result;
    }

    private static void addNativeOutputs(ModelStructure use, Model.Source draft, AuthoredPorts ports,
                                         List<PublicationSource> choices, Set<ValueId> seen) {
        var results = nativeOutputDeclarations(use);
        var aliases = new HashMap<ValueId, ValueId>();
        for (var declaration : results) {
            // Prefer a boundary alias only when it wraps another verified result of this same block.
            if (!declaration.layer().kind().equals("ScopeOutput")) continue;
            var result = declaration.anchor().orElseThrow().result();
            var marker = ports.producer(result);
            if (marker != null && marker.operation() instanceof GraphOperation.Alias)
                aliases.putIfAbsent(marker.inputs().getFirst(), result);
        }
        var names = new HashMap<ValueId, String>();
        for (var declaration : results) {
            if (declaration.layer().kind().equals("ScopeOutput")) continue;
            var alias = aliases.get(declaration.anchor().orElseThrow().result());
            if (alias != null) names.put(alias, declaration.layer().name());
        }
        for (var declaration : results) {
            var anchor = declaration.anchor().orElseThrow();
            if ((declaration.layer().kind().equals("ScopeOutput") || !aliases.containsKey(anchor.result()))
                    && seen.add(anchor.result()))
                choices.add(nativeSource(names.getOrDefault(anchor.result(), declaration.layer().name()), anchor, draft));
        }
    }

    private static PublicationSource nativeSource(String name, ModelStructure.Anchor anchor, Model.Source draft) {
        return new PublicationSource(name + " · " + ModelDetails.tensor(draft.graph().value(anchor.result()).descriptor()), anchor);
    }

    private String portName(String title, String prefix, int start, Set<String> existing) throws IOException {
        int suffix = start;
        while (existing.contains(prefix + suffix)) suffix++;
        return TuiScreens.prompt(console, title, prefix + suffix, text -> {
            String name = text.strip();
            if (name.isEmpty() || existing.contains(name)) throw new IllegalArgumentException("Enter a new port name.");
            return name;
        });
    }

    private boolean blankNative() {
        if (!nativeRoot() || !version.fresh()) return false;
        var draft = version.revision().authoredSource().orElseThrow();
        if (draft.inputs().size() != draft.outputNames().size()
                || draft.structure().children().stream().anyMatch(ModelBuilderScreen::nativeUse)) return false;
        var ports = new AuthoredPorts(draft.graph());
        var outputs = draft.computation().graph().forwardOutputs();
        for (int i = 0; i < draft.inputs().size(); i++) {
            if (!draft.outputNames().get(i).equals("output_" + i)) return false;
            var input = draft.graph().inputs().get(draft.inputs().get(i).graphInputIndex());
            var value = outputs.get(i);
            while (!value.equals(input)) {
                var alias = ports.producer(value);
                if (alias == null || !(alias.operation() instanceof GraphOperation.Alias)) return false;
                value = alias.inputs().getFirst();
            }
        }
        return true;
    }

    private ModelStructure chooseLayer(TensorDescriptor input) throws IOException {
        String kind = BuilderLayerCatalog.choose(console);
        if (kind == null) return null;
        String name = nextBlockName(kind.toLowerCase(Locale.ROOT));
        return ModelBuilderDraft.node(name, kind, input);
    }

    private static boolean hasName(ModelStructure node, String name) {
        return node.layer().name().equals(name) || node.layer().name().endsWith("/" + name)
                || node.children().stream().anyMatch(child -> hasName(child, name));
    }

    private String nextBlockName(String kind) {
        String local;
        do { local = kind + "-" + nextName++; } while (hasName(root(), local));
        String scopeName = scope().layer().name();
        return scopeName.substring(0, scopeName.lastIndexOf('/') + 1) + local;
    }

    private UUID selectedRootUse() {
        int index = scopePath.isEmpty() ? child() : -1;
        return index < 0 ? null : root().children().get(index).useId().orElse(null);
    }

    private boolean canRemoveSelectedUse() {
        var use = selectedRootUse();
        if (use == null) {
            removalEligibility = null;
            return false;
        }
        var revision = version.revision();
        if (removalEligibility == null || removalEligibility.revision() != revision || !removalEligibility.use().equals(use))
            removalEligibility = new RemovalEligibility(revision, use, revision.canRemoveUse(use));
        return removalEligibility.allowed();
    }

    private void remove() throws IOException {
        if (groupAnchor >= 0) { notice = "Press Esc to clear the selection before removing a layer."; return; }
        if (authored()) {
            var use = selectedRootUse();
            if (use == null) { notice = "Select an authored layer directly in the model root."; return; }
            var next = version.revision().withoutUse(use);
            var siblings = root().children();
            int index = child();
            var neighbor = index + 1 < siblings.size() ? siblings.get(index + 1)
                    : index > 0 ? siblings.get(index - 1) : null;
            applyAuthored(next, neighbor == null ? null : neighbor.useId().orElse(null), null);
            return;
        }
        if (child() < 0 || !canWire(scope())) { notice = "Select a layer in a sequence or wired scope."; return; }
        replaceScope(ModelBuilderDraft.remove(scope(), child()));
    }

    private boolean insideAuthoredRepeat() {
        var scope = root();
        for (int index : scopePath) {
            scope = scope.children().get(index);
            if (scope.layer().kind().equals("Repeat")
                    && scope.useId().flatMap(version.revision()::repeatSettings).isPresent()) return true;
        }
        return false;
    }

    private void editRepeat(boolean editCount) throws IOException {
        var node = selection();
        var id = node.useId().orElseThrow();
        var settings = version.revision().repeatSettings(id).orElseThrow();
        int count = settings.count();
        boolean shared = settings.shared();
        if (editCount) {
            var updated = TuiScreens.prompt(console, "Edit " + node.layer().name() + " / Count",
                    Integer.toString(count), value -> new ModelRevision.RepeatSettings(Integer.parseInt(value.strip()), settings.shared()).count());
            if (updated == null) return;
            count = updated;
        } else {
            var updated = repeatSharing();
            if (updated == null) return;
            shared = updated;
        }
        var next = new ModelRevision.RepeatSettings(count, shared);
        if (next.equals(settings)) return;
        if (count == 0) {
            String replace = "Replace with a zero-count identity";
            if (!replace.equals(TuiScreens.choose(console, "Zero repetitions remove the body and its exclusive state",
                    List.of("Back", replace), value -> value))) return;
        } else if (!settings.shared() && settings.count() > 1 && (shared || count < settings.count())
                && !node.layer().stateNames().isEmpty()) {
            String change = "Apply and drop unused iteration state";
            if (!change.equals(TuiScreens.choose(console, "This change removes independent iteration state",
                    List.of("Back", change), value -> value))) return;
        }
        applyAuthored(version.revision().withRepeatSettings(id, next), id, null);
    }

    private Boolean repeatSharing() throws IOException {
        return TuiScreens.choose(console, "Share weights and state across repetitions?", List.of(false, true),
                value -> value ? "Yes · shared weights and state" : "No · independent weights and state");
    }

    private void repeat() throws IOException {
        if (nativeRoot() && child() >= 0 && nativeUse(selection())) {
            var layers = groupAnchor < 0 ? List.of(selection()) : selectedGroup();
            var uses = layers.stream().map(layer -> layer.useId().orElseThrow()).toList();
            var shared = repeatSharing();
            if (shared == null) return;
            String name = nextBlockName("repeat");
            applyAuthored(version.revision().withRepeatedUses(uses, name, new ModelRevision.RepeatSettings(2, shared)), null, null);
            selectName(name);
            return;
        }
        if (child() < 0 || !canWire(scope())) { notice = "Select a layer to repeat."; return; }
        if (groupAnchor < 0) {
            replaceSelection(ModelBuilderDraft.repeat(selection()));
            return;
        }
        int focus = child();
        String name = nextBlockName("repeat");
        replaceScope(ModelBuilderDraft.repeatGroup(scope(), Math.min(groupAnchor, focus), Math.max(groupAnchor, focus), name));
        selectName(name);
    }

    private ModelStructure equationTarget() {
        return selectedTarget() instanceof MermaidDiagram.Computation computation
                ? computation.detail().filter(LayerDiagrams::supports).orElse(null) : null;
    }

    private void openEquations(ModelStructure block) throws IOException {
        var snapshot = preflight.artifact();
        var description = ArtifactInspection.from(snapshot, null, "Model draft");
        MermaidScreen.layerEquations(console, description, (name, offset, count) -> CompletableFuture.completedFuture(
                StateSlice.from(snapshot.state(), name, offset, count)), "model draft state", block);
    }

    private void dive() throws IOException {
        var equation = equationTarget();
        if (equation != null) {
            if (preflight != null) openEquations(equation);
            return;
        }
        int index = child();
        var block = selection();
        var container = scope();
        if (index == 0 && block.attributes().containsKey("blockBoundary")
                && container.attributes().containsKey("blockBoundary") && container.anchor().isEmpty()
                && LayerDiagrams.terminal(container))
            block = container;
        if (LayerDiagrams.terminal(block)) {
            if (preflight != null) openEquations(block);
            return;
        }
        if (index < 0) return;
        if (block.children().isEmpty()) {
            if (preflight != null && LayerDiagrams.supports(block)) openEquations(block);
            return;
        }
        var next = new ArrayList<>(scopePath);
        next.add(index);
        if (ModelBuilderDraft.isRepeatGroup(block)
                || block.layer().kind().equals("Repeat") && "shared".equals(block.attributes().get("sharing"))) {
            var children = block.children();
            for (int i = 0; i < children.size(); i++) {
                if (authored() && !nativeUse(children.get(i))) continue;
                next.add(i);
                break;
            }
        }
        scopePath = List.copyOf(next);
        groupAnchor = -1;
        selected = left = 0;
        layout();
        selectFirstBlock();
    }

    private void up() throws IOException {
        if (scopePath.isEmpty()) return;
        var parent = scopePath.subList(0, scopePath.size() - 1);
        var block = ModelBuilderDraft.at(root(), parent);
        boolean groupBody = ModelBuilderDraft.isRepeatGroup(block);
        if (groupBody) parent = parent.subList(0, parent.size() - 1);
        scopePath = List.copyOf(parent);
        groupAnchor = -1;
        selected = left = 0;
        layout();
        if (groupBody) selectName(block.layer().name());
    }

    private void replaceScope(ModelStructure replacement) throws IOException {
        apply(ModelBuilderDraft.replace(root(), scopePath, replacement));
    }

    private void replaceSelection(ModelStructure replacement) throws IOException {
        int index = child();
        if (index < 0) replaceScope(replacement);
        else {
            var path = new ArrayList<>(scopePath);
            path.add(index);
            apply(ModelBuilderDraft.replace(root(), path, replacement));
            selectName(replacement.layer().name());
        }
    }

    private void selectName(String name) {
        if (diagram == null) return;
        for (int i = 0; i < diagram.nodes().size(); i++) {
            if (diagram.nodes().get(i).target() instanceof MermaidDiagram.Block block && block.structure().layer().name().equals(name)) {
                selected = i;
                reveal();
                return;
            }
        }
    }

    private void selectTarget(ModelStructure target) throws IOException {
        if (!authored()) {
            selectName(target.layer().name());
            return;
        }
        var id = target.useId().orElse(null);
        if (id == null) return;
        var path = new ArrayList<Integer>();
        if (!pathToUse(root(), id, path)) {
            notice = "The selected use is no longer in the model draft.";
            return;
        }
        var scope = path.isEmpty() ? List.<Integer>of() : List.copyOf(path.subList(0, path.size() - 1));
        if (!scopePath.equals(scope)) {
            scopePath = scope;
            groupAnchor = -1;
            selected = left = 0;
            layout();
        }
        if (path.isEmpty()) {
            selected = 0;
            reveal();
        } else selectUse(id);
    }

    private static boolean pathToUse(ModelStructure tree, UUID id, List<Integer> path) {
        if (tree.useId().filter(id::equals).isPresent()) return true;
        for (int i = 0; i < tree.children().size(); i++) {
            path.add(i);
            if (pathToUse(tree.children().get(i), id, path)) return true;
            path.removeLast();
        }
        return false;
    }

    private void selectUse(UUID id) {
        if (diagram == null) return;
        for (int i = 0; i < diagram.nodes().size(); i++) {
            if (diagram.nodes().get(i).target() instanceof MermaidDiagram.Block block
                    && block.structure().useId().filter(id::equals).isPresent()) {
                selected = i;
                reveal();
                return;
            }
        }
    }

    private void apply(ModelStructure root) throws IOException {
        if (root.equals(root())) return;
        remember(new Version(version.revision().withDefinition(root), true, null, version.objective(), version.fresh()));
        check();
    }

    private void remember(Version next) {
        undo.addLast(version);
        if (undo.size() > HISTORY_LIMIT) undo.removeFirst();
        redo.clear();
        version = next;
        groupAnchor = -1;
        notice = "";
    }

    private void history(ArrayDeque<Version> from, ArrayDeque<Version> to, String action) throws IOException {
        if (from.isEmpty()) return;
        var previousRoot = root();
        var use = authored() ? selection().useId().orElse(null) : null;
        to.addLast(version);
        version = from.removeLast();
        boolean preserveSelection = false;
        if (authored() && !previousRoot.layer().kind().equals("Captured")) preserveSelection = restoreAuthoredScope(previousRoot);
        else scopePath = List.of();
        if (!preserveSelection) selected = left = 0;
        groupAnchor = -1;
        notice = "";
        check();
        if (preserveSelection && use != null) selectUse(use);
        else if (authored() && !preserveSelection) selectFirstBlock();
        if (validation.isEmpty() && (authored() || !previousRoot.layer().kind().equals(root().layer().kind())))
            notice = action + (dirty() ? " · Draft state restored" : " · Saved state restored");
    }

    private boolean restoreAuthoredScope(ModelStructure previousRoot) {
        if (scopePath.isEmpty()) return true;
        var path = new ArrayList<Integer>();
        for (int depth = scopePath.size(); depth > 0; depth--) {
            var id = ModelBuilderDraft.at(previousRoot, scopePath.subList(0, depth)).useId().orElse(null);
            if (id != null && pathToUse(root(), id, path)) {
                boolean sameScope = depth == scopePath.size();
                scopePath = List.copyOf(path);
                return sameScope;
            }
        }
        scopePath = List.of();
        return false;
    }

    private void prepareTraining() throws IOException {
        if (preflight == null) { notice = "Resolve model preflight before defining training."; return; }
        var model = preflight.model().orElse(null);
        if (model == null) { notice = "Replace the captured block to define training."; return; }
        if (model.trainableParameters().isEmpty()) { notice = "Add a trainable parameter before defining training."; return; }
        var objective = version.objective();
        if (!version.fresh() && base != null && objective == null) {
            String useDefinition = "Use this NN definition for new training";
            String choice = TuiScreens.choose(console,
                    "Saved prediction can verify the import. Original training behavior may differ.",
                    List.of("Back", useDefinition), action -> action);
            if (!useDefinition.equals(choice)) return;
        }
        var outputs = model.outputDescriptors();
        List<Integer> available = IntStream.range(0, outputs.size()).filter(i -> outputs.get(i).dataType().isFloating()).boxed().toList();
        if (available.isEmpty()) { notice = "Publish a floating-point model output before defining training."; return; }
        if (objective != null) {
            var revised = editObjective(objective, outputs, available);
            if (revised != null) captureObjective(revised, outputs);
            return;
        }
        Integer selectedOutput = available.size() == 1 ? available.getFirst()
                : TuiScreens.choose(console, "Prediction port for the new objective", available, port -> "Output " + port + " · " + outputs.get(port));
        if (selectedOutput == null) return;
        Loss loss = TuiScreens.choose(console, "Choose a loss for the new training program", List.of(Loss.values()), item -> item.title);
        if (loss == null) return;
        String optimizer = TuiScreens.choose(console, "Initialize a new optimizer", List.of("AdamW", "SGD"), value -> value);
        if (optimizer == null) return;
        Double rate = learningRate(0.001);
        if (rate == null) return;
        captureObjective(new Objective(selectedOutput, loss, optimizer, rate), outputs);
    }

    private Objective editObjective(Objective current, List<TensorDescriptor> outputs, List<Integer> available) throws IOException {
        var next = current;
        if (!available.contains(next.output())) next = new Objective(available.getFirst(), next.loss(), next.optimizer(), next.rate());
        for (;;) {
            var target = next.loss().target(outputs.get(next.output()));
            var fields = List.of("Apply · Target " + ModelDetails.tensor(target),
                    "Output " + next.output() + " · " + ModelDetails.tensor(outputs.get(next.output())),
                    "Loss · " + next.loss().title, "Optimizer · " + next.optimizer(), "Learning rate · " + next.rate());
            Integer choice = TuiScreens.choose(console, "EDIT TRAINING PROGRAM", List.of(0, 1, 2, 3, 4), fields::get);
            if (choice == null) return null;
            switch (choice) {
                case 0 -> { return next; }
                case 1 -> {
                    Integer port = TuiScreens.choose(console, "Prediction port for the new objective", available,
                            index -> "Output " + index + " · " + ModelDetails.tensor(outputs.get(index)));
                    if (port != null) next = new Objective(port, next.loss(), next.optimizer(), next.rate());
                }
                case 2 -> {
                    var loss = TuiScreens.choose(console, "Choose a loss for the new training program", List.of(Loss.values()), item -> item.title);
                    if (loss != null) next = new Objective(next.output(), loss, next.optimizer(), next.rate());
                }
                case 3 -> {
                    String name = TuiScreens.choose(console, "Initialize a new optimizer", List.of("AdamW", "SGD"), value -> value);
                    if (name != null) next = new Objective(next.output(), next.loss(), name, next.rate());
                }
                case 4 -> {
                    Double rate = learningRate(next.rate());
                    if (rate != null) next = new Objective(next.output(), next.loss(), next.optimizer(), rate);
                }
                default -> throw new IllegalStateException("Unknown training program field");
            }
        }
    }

    private Double learningRate(double initial) throws IOException {
        return TuiScreens.prompt(console, "Learning rate", initial == 0.001 ? "0.001" : Double.toString(initial), text -> {
            double value = Double.parseDouble(text.strip());
            if (!Double.isFinite(value) || value <= 0) throw new IllegalArgumentException("Enter a positive, finite learning rate.");
            return value;
        });
    }

    private void captureObjective(Objective next, List<TensorDescriptor> outputs) throws IOException {
        var target = next.loss().target(outputs.get(next.output()));
        var training = TuiScreens.load(console, "Capture new training and validation programs",
                () -> trainingArtifact(preflight, next, target));
        if (training == null) return;
        version = new Version(version.revision(), version.dirty(), training, next, version.fresh());
        redo.clear();
        notice = "New " + next.optimizer() + " program ready | target " + target + " | " + saveShortcut();
    }

    private ModelArtifact trainingArtifact(ModelRevision.Built built, Objective next, TensorDescriptor target) {
        var optimizer = next.optimizer().equals("SGD") ? new Sgd(next.rate()) : new AdamW(next.rate(), .9, .999, 1e-8, .01);
        var prepared = built.prepareTraining(next.output(), target, next.loss()::losses, optimizer,
                base != null && !version.fresh());
        var program = prepared.program();
        var metadata = program.metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new TreeMap<>(metadata.properties());
        properties.put(TRAINING + "loss", next.loss().name());
        properties.put(TRAINING + "output", Integer.toString(next.output()));
        return new ModelArtifact(program.withMetadata(new ModelMetadata(
                metadata.graphName(), metadata.producerName(), metadata.producerVersion(), metadata.sourceDomain(),
                metadata.sourceVersion(), metadata.document(), properties, metadata.graphDocument(), metadata.graphProperties())),
                prepared.state(), prepared.storedValues());
    }

    private static Objective savedObjective(ModelArtifact base) {
        if (base == null || base.program().training().isEmpty()) return null;
        var metadata = base.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of);
        if (!metadata.containsKey(TRAINING + "loss"))
            metadata = StudioArtifact.hierarchy(base).map(ModelStructure::attributes).orElseGet(Map::of);
        if (!metadata.containsKey(TRAINING + "loss")) return null;
        var optimizer = base.program().training().orElseThrow().optimizer();
        String name = switch (optimizer) { case Sgd ignored -> "SGD"; case AdamW ignored -> "AdamW"; default -> null; };
        if (name == null) return null;
        try {
            return new Objective(Integer.parseInt(metadata.getOrDefault(TRAINING + "output", "")),
                    Loss.valueOf(metadata.get(TRAINING + "loss")), name, optimizer.learningRate());
        } catch (IllegalArgumentException invalid) { return null; }
    }

    static String trainingSummary(ModelArtifact artifact) {
        if (artifact.program().statefulTraining().isPresent())
            return "Captured stateful training · " + artifact.program().statefulTraining().orElseThrow().algorithms().size() + " algorithms";
        if (artifact.program().training().isEmpty()) return "Not configured";
        var recipe = savedObjective(artifact);
        return recipe == null ? "Captured program · " + artifact.program().training().orElseThrow().optimizer()
                : recipe.loss().title + " · Output " + recipe.output() + " · " + recipe.optimizer() + " · Learning rate " + recipe.rate();
    }

    private String saveShortcut() { return saveAsOnly() ? "w Save As" : "w Save changes"; }

    private ArtifactInspection.Opened save(boolean saveAs) throws IOException {
        if (capturedWithState()) { notice = "Start a fresh NN definition to save an edited model."; return null; }
        saveAs |= saveAsOnly();
        if (preflight == null) { notice = "Resolve preflight before saving. " + validation; return null; }
        if (!saveAs && !dirty()) { notice = "Model is already saved."; return null; }
        boolean hadTraining = version.fresh() ? version.objective() != null
                : base != null && base.program().training().isPresent();
        if (hadTraining && training() == null && preflight.artifact().program().training().isEmpty()) {
            String configure = "Configure training";
            String inference = "Save for inference";
            String choice = TuiScreens.choose(console, "The edited model needs a training program for its new definition",
                    List.of(configure, inference, "Keep editing"), value -> value);
            if (configure.equals(choice)) {
                prepareTraining();
                if (training() == null) return null;
            } else if (!inference.equals(choice)) return null;
        }
        if (!saveAs) return publish(null);
        String suggested;
        if (source == null) suggested = Path.of("model.synmodel").toAbsolutePath().toString();
        else {
            var experiment = Experiment.find(source);
            Path directory = experiment == null ? source.toAbsolutePath().getParent() : experiment.root().getParent();
            suggested = directory.resolve(source.getFileName().toString().replaceFirst("\\.[^.]+$", "") + "-edited.synmodel").toString();
        }
        String location = TuiScreens.prompt(console, "Save new version as .synmodel (F2 browses)", suggested,
                value -> TuiFiles.chooseDestination(console, value, StudioArtifact.MODEL_FILE), value -> value);
        if (location == null || location.isBlank()) return null;
        Path destination = Path.of(location).toAbsolutePath().normalize();
        if (!destination.getFileName().toString().endsWith(".synmodel"))
            throw new IllegalArgumentException("Choose a .synmodel filename for the new version");
        return publish(destination);
    }

    private ArtifactInspection.Opened publish(Path destination) throws IOException {
        ModelArtifact artifact = training() == null ? preflight.artifact() : training();
        var global = console.setGlobalActions(null);
        var local = console.setActions(null);
        var workspace = console.setWorkspace(null);
        try {
            return TuiScreens.commit(console, destination == null ? "Save model changes" : "Save new model version", () -> {
                var current = artifact.program().structure().isEmpty() ? artifact : ArtifactMigration.promoteDefinition(artifact);
                return destination == null ? editableFile.save(current)
                        : ArtifactInspection.publishRevisionAs(destination, current, source, sourceVersion);
            });
        } finally {
            console.setWorkspace(workspace); console.setActions(local); console.setGlobalActions(global);
        }
    }
}
