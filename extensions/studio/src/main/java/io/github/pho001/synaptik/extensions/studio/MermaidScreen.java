package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.IntConsumer;
import java.util.function.Consumer;
import java.util.stream.IntStream;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;
import org.jline.utils.AttributedStyle;

/** Cached Mermaid layout with metadata-only navigation and explicit state readback. */
final class MermaidScreen {
    private static final int PAGE_SIZE = 24;
    private static final TuiShortcuts NN_SHORTCUTS = TuiShortcuts.of("Esc/q back", "Enter details", "g dive",
            "Tab/S-Tab select", "j find", "s state", "d direction", "w references",
            "Arrows select", "Shift-Arrows pan", "PgUp/PgDn page", "Home/End edges");
    private static final TuiShortcuts IR_SHORTCUTS = TuiShortcuts.of("Esc/q back", "Enter details", "g dive",
            "Tab/S-Tab select", "j find", "s state", "d direction", "n next page", "p previous page",
            "Arrows select", "Shift-Arrows pan", "PgUp/PgDn page", "Home/End edges");
    private static final String EDIT_INPUT_TYPE = "Edit input data type…";
    private record Entry(String label, ModelStructure block, ArtifactInspection.Region region) {}
    private record Drawing(MermaidDiagram diagram, MermaidCanvas canvas) {
        List<String> lines() { return canvas.lines(); }
    }

    private ModelInspector modelOwner;
    private IntConsumer editInput;
    private Consumer<ModelStructure> editModel;
    private boolean tabChanged;
    static MermaidScreen model(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader, String source) throws IOException {
        var block = StudioArtifact.hierarchy(document.model()).orElse(null);
        if (block != null) {
            boolean leafDiagram = block.children().isEmpty() && LayerDiagrams.supports(block);
            return new MermaidScreen(console, document, reader, source, leafDiagram ? null : block,
                    null, null, leafDiagram ? LayerDiagrams.of(block) : null);
        }
        if (document.roots().isEmpty()) return null;
        var region = document.roots().getFirst();
        return new MermaidScreen(console, document, reader, source, null, region, new IrDiagrams(document, region), null);
    }
    boolean showModel(ModelInspector owner, IntConsumer editInput, Consumer<ModelStructure> editModel) throws IOException {
        modelOwner = owner; tabChanged = false;
        this.editInput = editInput;
        this.editModel = editModel;
        if (drawing != null && owner.tree() != null && !owner.tree().visibleNodes().isEmpty()) {
            var structure = owner.tree().selectedStructure();
            for (int i = 0; i < drawing.diagram().nodes().size(); i++)
                if (drawing.diagram().nodes().get(i).target() instanceof MermaidDiagram.Block value && value.structure() == structure) {
                    selected = i; reveal(); break;
                }
        }
        run(); return tabChanged;
    }
    private final TuiConsole console;
    private final ArtifactInspection document;
    private final TuiScreens.StateReader reader;
    private final String source;
    private final ModelStructure block;
    private final ArtifactInspection.Region region;
    private final IrDiagrams ir;
    private final MermaidDiagram internal;
    private final TuiViewport viewport = new TuiViewport();
    private Drawing drawing;
    private boolean horizontal;
    private boolean stateLinks;
    private int firstNode;
    private int selected;
    private int left;
    private String notice = "";
    private StudioWorkspace.DetailContent cachedDetails;
    private Drawing detailDrawing;
    private int detailSelection = -1;

    private MermaidScreen(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                          String source, ModelStructure block, ArtifactInspection.Region region, IrDiagrams ir, MermaidDiagram internal) {
        this.console = console;
        this.document = document;
        this.reader = reader;
        this.source = source;
        this.block = block;
        this.region = region;
        this.ir = ir;
        this.internal = internal;
    }

    static void choose(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                       String source) throws IOException {
        var entries = new ArrayList<Entry>();
        StudioArtifact.hierarchy(document.model()).ifPresent(block -> entries.add(new Entry("Declared NN composition", block, null)));
        for (var region : document.roots()) entries.add(new Entry("Captured IR / " + region.path(), null, region));
        Entry entry = TuiScreens.choose(console, "MERMAID / choose a declared NN scope or captured IR region", entries, Entry::label);
        if (entry == null) return;
        if (entry.block() != null) nn(console, document, reader, source, entry.block());
        else ir(console, document, reader, source, entry.region());
    }

    static void nn(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                   String source, ModelStructure block) throws IOException {
        if (block.children().isEmpty() && LayerDiagrams.supports(block))
            layerEquations(console, document, reader, source, block);
        else new MermaidScreen(console, document, reader, source, block, null, null, null).run();
    }

    static void layerEquations(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                               String source, ModelStructure block) throws IOException {
        internal(console, document, reader, source, LayerDiagrams.of(block));
    }

    static void ir(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                   String source, ArtifactInspection.Region region) throws IOException {
        IrDiagrams ir = TuiScreens.load(console, "Indexing captured IR / " + region.path(), () -> new IrDiagrams(document, region));
        if (ir != null) new MermaidScreen(console, document, reader, source, null, region, ir, null).run();
    }

    private static void internal(TuiConsole console, ArtifactInspection document, TuiScreens.StateReader reader,
                                 String source, MermaidDiagram diagram) throws IOException {
        new MermaidScreen(console, document, reader, source, null, null, null, diagram).run();
    }

    private void run() throws IOException {
        if (drawing == null && !layout(false, false, 0)) return;
        var previousDetails = console.setDetails(new StudioWorkspace.Details(this::selectionDetails));
        try {
            for (;;) {
                var size = console.size();
                frame(size.getColumns(), size.getRows());
                TuiConsole.Key key = TuiScreens.read(console, 100);
                if (TuiScreens.back(key)) return;
                if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.BACK_TAB) {
                    if (modelOwner != null) {
                        if (target() instanceof MermaidDiagram.Block value && modelOwner.tree() != null) modelOwner.tree().select(value.structure());
                        modelOwner.handle(key, 1); tabChanged = true; return;
                    }
                    int count = drawing.diagram().nodes().size();
                    if (count != 0) {
                        selected = Math.floorMod(selected + (key.kind() == TuiConsole.Kind.TAB ? 1 : -1), count);
                        notice = "";
                        reveal();
                    }
                } else if (key.kind() == TuiConsole.Kind.UP || key.kind() == TuiConsole.Kind.DOWN
                        || key.kind() == TuiConsole.Kind.LEFT || key.kind() == TuiConsole.Kind.RIGHT) moveSelection(key.kind());
                else if (key.kind() == TuiConsole.Kind.ENTER) details();
                else if (key.kind() == TuiConsole.Kind.CHARACTER) {
                    if (modelOwner != null && key.character() >= '1' && key.character() <= '6') {
                        modelOwner.handle(key, 1);
                        if (modelOwner.tab() != ModelInspector.Tab.DIAGRAM) { tabChanged = true; return; }
                    }
                    switch (key.character()) {
                        case 'e' -> editSelectedUse();
                        case 'j' -> jump();
                        case 'g' -> dive();
                        case 's' -> state();
                        case 'd' -> layout(!horizontal, stateLinks, firstNode);
                        case 'w' -> {
                            if (block != null) layout(horizontal, !stateLinks, firstNode);
                            else notice = "w applies to declared NN references; IR edges remain actual value dependencies";
                        }
                        case 'n' -> {
                            if (ir != null && firstNode + PAGE_SIZE < ir.nodeCount()) layout(horizontal, stateLinks, firstNode + PAGE_SIZE);
                        }
                        case 'p' -> {
                            if (ir != null && firstNode > 0) layout(horizontal, stateLinks, Math.max(0, firstNode - PAGE_SIZE));
                        }
                        default -> { }
                    }
                } else {
                    key = switch (key.kind()) {
                        case SHIFT_UP -> new TuiConsole.Key(TuiConsole.Kind.UP, 0);
                        case SHIFT_DOWN -> new TuiConsole.Key(TuiConsole.Kind.DOWN, 0);
                        case SHIFT_LEFT -> new TuiConsole.Key(TuiConsole.Kind.LEFT, 0);
                        case SHIFT_RIGHT -> new TuiConsole.Key(TuiConsole.Kind.RIGHT, 0);
                        default -> key;
                    };
                    viewport.handle(key, drawing.lines().size(), diagramHeight(size.getRows()));
                    if (key.kind() == TuiConsole.Kind.LEFT) left = Math.max(0, left - 8);
                    else if (key.kind() == TuiConsole.Kind.RIGHT) left = (int) Math.min(Integer.MAX_VALUE - 1L, (long) left + 8);
                    else if (key.kind() == TuiConsole.Kind.HOME) left = 0;
                }
            }
        } finally { console.setDetails(previousDetails); }
    }

    private boolean authored() { return document.model().program().source().isPresent(); }

    private void editSelectedUse() {
        if (editModel == null) return;
        var use = target() instanceof MermaidDiagram.Block value ? value.structure() : null;
        if (use != null && authored() && use.useId().isEmpty()) {
            notice = "This declaration has no editable authored identity: " + use.layer().name();
        } else editModel.accept(use);
    }

    private MermaidDiagram diagram(boolean showStateLinks, int first) {
        if (internal != null) return internal;
        if (block == null) return ir.page(first, PAGE_SIZE);
        var schema = document.model().state().schema();
        return authored() ? NnDiagrams.authoredOutline(block, showStateLinks, schema)
                : NnDiagrams.of(block, showStateLinks, schema);
    }

    /** Only semantic view changes reach the renderer; idle, pan, resize and selection reuse Drawing. */
    private boolean layout(boolean nextHorizontal, boolean nextStateLinks, int nextFirst) throws IOException {
        Drawing next;
        try {
            next = TuiScreens.load(console, "Rendering Mermaid diagram on worker...", () -> {
                MermaidDiagram diagram = diagram(nextStateLinks, nextFirst);
                if (diagram.nodes().size() > 256 || diagram.edges().size() > 1024)
                    throw new IllegalArgumentException("Diagram exceeds the display budget (256 nodes / 1024 edges). Dive into a smaller scope or use an IR page.");
                return new Drawing(diagram, MermaidRenderer.render(diagram, nextHorizontal));
            });
        } catch (RuntimeException failure) {
            if (failure instanceof TuiScreens.Interrupted) throw failure;
            if (drawing == null && modelOwner != null) {
                modelOwner.tab(modelOwner.tree() == null ? ModelInspector.Tab.GRAPHS : ModelInspector.Tab.STRUCTURE);
                modelOwner.actionNotice = "Diagram unavailable. Browse the model here.";
                tabChanged = true;
                return false;
            }
            TuiScreens.text(console, "MERMAID / unable to render this scope", List.of(TuiView.diagnostic(failure)));
            return drawing != null;
        }
        if (next == null) return drawing != null;
        drawing = next;
        horizontal = nextHorizontal;
        stateLinks = nextStateLinks;
        if (firstNode != nextFirst) selected = 0;
        firstNode = nextFirst;
        selected = Math.min(selected, Math.max(0, next.diagram().nodes().size() - 1));
        left = 0;
        viewport.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), next.lines().size(), diagramHeight(console.size().getRows()));
        notice = "";
        reveal();
        return true;
    }

    private static int diagramHeight(int rows) { return Math.max(1, rows - 5); }

    private void reveal() {
        if (drawing.diagram().nodes().isEmpty()) return;
        var size = console.size();
        var box = drawing.canvas().box(selected);
        int height = diagramHeight(size.getRows());
        viewport.reveal(box.bottom(), height);
        viewport.reveal(height >= box.height() ? box.y() : box.centerY(), height);
        int column = box.x();
        int width = Math.max(1, size.getColumns() - 3);
        int badgeWidth = Math.min(width, box.width());
        if (column < left) left = column;
        else if ((long) column + badgeWidth > (long) left + width) left = Math.max(0, column + badgeWidth - width);
    }

    private void frame(int columns, int rows) {
        if (modelOwner != null && !modelOwner.actionNotice.isEmpty()) {
            notice = modelOwner.actionNotice;
            modelOwner.actionNotice = "";
        }
        int height = diagramHeight(rows);
        int width = Math.max(0, columns - 3);
        var body = new ArrayList<String>(height + 2);
        body.add("MERMAID / " + drawing.diagram().title() + " / " + (horizontal ? "LR" : "TD"));
        String edit = editModel == null ? "" : document.run() == null ? "[e] Edit model  ·  " : "[e] Edit as new model  ·  ";
        body.add(edit + drawing.diagram().note());
        body.add(MermaidCanvas.LEGEND);
        int marked = drawing.diagram().nodes().isEmpty() ? -1 : drawing.canvas().box(selected).y() + 1;
        for (int row = viewport.top(); row < drawing.lines().size() && row - viewport.top() < height; row++)
            body.add((row == marked ? "> " : "  ") + TuiView.window(drawing.lines().get(row), left, width));
        String selection = drawing.diagram().nodes().isEmpty() ? "No selectable nodes" : "Selected N" + selected;
        String page = internal != null ? " | logical internal operations" : ir == null ? " | state links " + (stateLinks ? "on" : "off")
                : " | ops " + (ir.nodeCount() == 0 ? "0" : (firstNode + 1) + "-" + Math.min(ir.nodeCount(), firstNode + PAGE_SIZE))
                        + "/" + ir.nodeCount() + " (n/p pages)";
        TuiFrame plain = TuiView.page(body,
                ir == null ? NN_SHORTCUTS : IR_SHORTCUTS,
                selection + (notice.isEmpty() ? "" : " | " + notice) + page + (horizontal ? " | LR" : " | TD")
                        + " | row " + viewport.top() + " col " + left
                        + (notice.isEmpty() && !drawing.diagram().nodes().isEmpty() ? " | " + drawing.diagram().nodes().get(selected).label() : ""),
                0, columns, rows);
        var styled = new ArrayList<AttributedString>(plain.lines());
        for (int row = viewport.top(), at = 3; row < drawing.lines().size() && at < rows - 2; row++, at++)
            styled.set(at, diagramLine(drawing.canvas(), row, selected, left, width));
        if (modelOwner != null && !styled.isEmpty()) styled.set(0, modelOwner.tabs(Math.max(0, columns - 1)));
        var keys = modelOwner == null ? plain.shortcuts() : TuiShortcuts.of(
                editableInput(target()) ? "Enter input actions" : "Enter details",
                "Tab/S-Tab model tabs", "Arrows select", "g dive", "Shift-Arrows pan", "j find", "s state", "d direction", "Esc back");
        console.render(new TuiFrame(styled, keys, plain.title()).withNavigationLeft(neighbor(TuiConsole.Kind.LEFT) == selected)
                .withHelp("Use the arrows to select a node. Enter opens its details. Press g when internal wiring is available."), null);
    }

    static AttributedString diagramLine(MermaidCanvas canvas, int row, int selected, int left, int width) {
        return diagramLine(canvas, row, selected, left, width, Set.of());
    }

    static AttributedString diagramLine(MermaidCanvas canvas, int row, int selected, int left, int width, Set<Integer> group) {
        boolean marked = row == canvas.box(selected).y() + 1;
        return new AttributedStringBuilder()
                .style(TuiTheme.style(marked ? TuiTheme.Role.ACCENT : TuiTheme.Role.TEXT))
                .append(marked ? "> " : "  ")
                // JLine's current style overrides attributes on appended strings, including their RGB colors.
                .style(AttributedStyle.DEFAULT)
                .append(canvas.line(row, selected, group).columnSubSequence(left, left + width)).toAttributedString();
    }

    private StudioWorkspace.DetailContent selectionDetails() {
        if (detailDrawing == drawing && detailSelection == selected && cachedDetails != null) return cachedDetails;
        detailDrawing = drawing;
        detailSelection = selected;
        var target = target();
        cachedDetails = target == null
                ? new StudioWorkspace.DetailContent(new Object(), "Details", List.of("No selectable nodes in this scope."))
                : new StudioWorkspace.DetailContent(new Object(), "N" + selected + " / Details",
                        ModelDetails.connections(ModelDetails.target(document, target), drawing.diagram(), selected));
        return cachedDetails;
    }

    private MermaidDiagram.Target target() {
        return drawing.diagram().nodes().isEmpty() ? null : drawing.diagram().nodes().get(selected).target();
    }

    private void moveSelection(TuiConsole.Kind direction) {
        if (drawing.diagram().nodes().isEmpty()) return;
        selected = neighbor(direction); notice = ""; reveal();
    }
    private int neighbor(TuiConsole.Kind direction) {
        return drawing.canvas().neighbor(selected, direction);
    }

    private void jump() throws IOException {
        List<Integer> nodes = IntStream.range(0, drawing.diagram().nodes().size()).boxed().toList();
        Integer next = TuiScreens.choose(console, "Diagram nodes / / searches labels", nodes,
                node -> "N" + node + ": " + drawing.diagram().nodes().get(node).label());
        if (next != null) { selected = next; notice = ""; reveal(); }
    }

    private void details() throws IOException {
        var target = target();
        if (target == null) return;
        switch (target) {
            case MermaidDiagram.Block value -> TuiScreens.structureDetails(console, new NnStructureTree(value.structure()), document, reader, source);
            case MermaidDiagram.Operation value -> TuiScreens.structured(console, value.region().path() + " / node " + value.nodeIndex(),
                    ModelDetails.operation(document, value.region(), value.nodeIndex()));
            case MermaidDiagram.Computation value -> TuiScreens.structured(console, "INTERNAL / " + value.name(),
                    ModelDetails.target(document, value));
            case MermaidDiagram.State ignored -> state();
            case MermaidDiagram.Port value -> {
                if (value.stateName().isPresent()) state();
                else TuiScreens.structured(console, "Transient IR value metadata", ModelDetails.target(document, value));
            }
            case MermaidDiagram.Boundary value -> {
                if (editableInput(value)) {
                    String action = TuiScreens.choose(console, value.name(), List.of(EDIT_INPUT_TYPE, "View input details"), label -> label);
                    if (action == null) return;
                    if (action.equals(EDIT_INPUT_TYPE)) {
                        editInput(value);
                        return;
                    }
                }
                TuiScreens.structured(console, "Declared boundary", ModelDetails.target(document, value));
            }
        }
    }

    private boolean editableInput(MermaidDiagram.Target target) {
        return editInput != null && target instanceof MermaidDiagram.Boundary input
                && input.firstInput() >= 0 && !input.descriptors().isEmpty();
    }

    private void editInput(MermaidDiagram.Boundary input) throws IOException {
        if (input.descriptors().size() == 1) {
            editInput.accept(input.firstInput());
            return;
        }
        var ports = IntStream.range(0, input.descriptors().size()).boxed().toList();
        Integer port = TuiScreens.choose(console, "Choose a model input", ports,
                index -> "Input " + (input.firstInput() + index) + " · " + ModelDetails.tensor(input.descriptors().get(index)));
        if (port != null) editInput.accept(input.firstInput() + port);
    }

    private void state() throws IOException {
        String name = switch (target()) {
            case MermaidDiagram.State value -> value.name();
            case MermaidDiagram.Port value -> value.stateName().orElse(null);
            case null, default -> null;
        };
        if (name == null) { notice = "No proven canonical state for this target; transient activations are not stored"; return; }
        TuiScreens.tensor(console, document.model().state().schema().entry(name), reader, ViewOptions.defaults(), source);
    }

    private void dive() throws IOException {
        var target = target();
        if (target instanceof MermaidDiagram.Block value) {
            if (value.structure() == block) { notice = "Already displaying this NN scope; select a declared child to dive"; return; }
            nn(console, document, reader, source, value.structure());
        }
        else if (target instanceof MermaidDiagram.Operation value) {
            String prefix = value.region().path() + "/node/" + value.nodeIndex() + "/";
            var children = document.children(value.region()).stream().filter(child -> child.path().startsWith(prefix)).toList();
            if (children.isEmpty()) {
                if (LayerDiagrams.supports(value.region(), value.nodeIndex()))
                    internal(console, document, reader, source, LayerDiagrams.of(value.region(), value.nodeIndex()));
                else notice = "Selected operation has no nested IR regions";
                return;
            }
            var child = TuiScreens.choose(console, "Actual child IR regions", children, ArtifactInspection.Region::path);
            if (child != null) ir(console, document, reader, source, child);
        } else if (target instanceof MermaidDiagram.Computation value) {
            var detail = value.detail().filter(LayerDiagrams::supports);
            if (detail.isPresent()) layerEquations(console, document, reader, source, detail.orElseThrow());
            else notice = "Primitive logical operation; Enter opens its equation";
        }
        else notice = "Select an NN block or structured IR operation to dive";
    }
}
