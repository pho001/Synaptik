package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Locale;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Persistent selection, folding, filters and detached inspection values; no state reads or terminal I/O. */
final class ModelInspector {
    enum Tab { STRUCTURE, IO, STATE, SUMMARY, GRAPHS, DIAGRAM }
    private static final TuiShortcuts STRUCTURE_KEYS = structureKeys(null);
    private static final TuiShortcuts CHILD_DIAGRAM_KEYS = structureKeys("g child diagram");
    private static final TuiShortcuts INTERNAL_DIAGRAM_KEYS = structureKeys("g internal wiring");
    private static final TuiShortcuts STATE_KEYS = TuiShortcuts.of("Enter values", "Tab/S-Tab tabs", "1-6 tab",
            "/ find", "d dtype", "r role", "Up/Down select", "PgUp/PgDn page", "Left/Right pan", "Home/End edges", "Esc/q back");
    private static final TuiShortcuts GRAPH_KEYS = TuiShortcuts.of("Enter browse", "Tab/S-Tab tabs", "1-6 tab",
            "/ find", "g diagram", "Up/Down select", "PgUp/PgDn page", "Left/Right pan", "Home/End edges", "Esc/q back");
    private static final TuiShortcuts DOCUMENT_KEYS = TuiShortcuts.of("Enter/Space fold", "Tab/S-Tab tabs", "/ find",
            "Up/Down select", "PgUp/PgDn scroll", "Home/End edges", "Esc/q back");
    private static final TuiShortcuts TEXT_KEYS = TuiShortcuts.of("Tab/S-Tab tabs", "1-6 tab", "/ find",
            "Up/Down scroll", "PgUp/PgDn page", "Left/Right pan", "Home/End edges", "Esc/q back");
    private final ArtifactInspection document;
    private final CliOptions options;
    private final ViewOptions initial;
    private final NnStructureTree tree;
    private final List<String> summary;
    private final List<String> signature;
    private final EnumMap<Tab, ContentView> documents = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, InspectorContent> content = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, TuiViewport> positions = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, String> queries = new EnumMap<>(Tab.class);
    private Tab tab = Tab.STRUCTURE;
    String actionNotice = "";
    private List<StateEntry> states;
    private List<ArtifactInspection.Region> graphs;
    private DataType dtype;
    private StateRole role;
    private int selectedState;
    private int selectedGraph;
    private StudioWorkspace.DetailContent detail;
    private boolean initialOpened;

    private static TuiShortcuts structureKeys(String diagramAction) {
        var entries = new ArrayList<>(List.of("Enter details"));
        if (diagramAction != null) entries.add(diagramAction);
        entries.addAll(List.of("Tab/S-Tab tabs", "/ find", "Space fold", "+ expand", "- collapse", "s linked state", "Up/Down select",
                "PgUp/PgDn page", "Left/Right pan", "Home/End edges", "1-6 tab", "Esc/q back"));
        return TuiShortcuts.of(entries.toArray(String[]::new));
    }

    ModelInspector(ArtifactInspection document, CliOptions options) {
        this(document, options, options.view());
    }
    ModelInspector(ArtifactInspection document, ViewOptions initial) { this(document, null, initial); }
    private ModelInspector(ArtifactInspection document, CliOptions options, ViewOptions initial) {
        this.document = document;
        this.options = options;
        this.initial = initial;
        tree = StudioArtifact.hierarchy(document.model()).map(NnStructureTree::new).orElse(null);
        summary = document.summary();
        signature = document.signature();
        content.put(Tab.SUMMARY, ModelDetails.summary(document));
        content.put(Tab.IO, ModelDetails.signature(document));
        queries.put(Tab.STATE, initial.filter());
        dtype = initial.dtype(); role = initial.role();
        states = document.states(initial.filter(), dtype, role);
        graphs = document.roots();
        selectedState = (int) Math.min(initial.offset(), Math.max(0, states.size() - 1));
        if (initial.state() != null || !initial.filter().isEmpty() || dtype != null || role != null) tab = Tab.STATE;
        if (initial.region() != null || initial.node() >= 0) tab = Tab.GRAPHS;
    }
    ArtifactInspection document() { return document; }
    CliOptions options() { return options; }
    ViewOptions initial() { return initial; }
    boolean takeInitialRequest() { boolean first = !initialOpened; initialOpened = true; return first; }
    Tab tab() { return tab; }
    void tab(Tab value) { tab = value; }
    MermaidScreen diagram;
    NnStructureTree tree() { return tree; }
    List<StateEntry> states() { return states; }
    StateEntry selectedState() { return states.isEmpty() ? null : states.get(selectedState); }
    ArtifactInspection.Region selectedGraph() { return graphs.isEmpty() ? null : graphs.get(selectedGraph); }
    String query() { return tab == Tab.STRUCTURE && tree != null ? tree.query() : queries.getOrDefault(tab, ""); }

    void search(String value) {
        if (tab == Tab.STRUCTURE && tree != null) tree.search(value);
        else {
            if (content.containsKey(tab)) documentView().search(value);
            queries.put(tab, value);
            if (tab == Tab.STATE) refreshStates();
            if (tab == Tab.GRAPHS) {
                String needle = value.toLowerCase(Locale.ROOT);
                graphs = document.roots().stream().filter(region -> region.path().toLowerCase(Locale.ROOT).contains(needle)).toList();
                selectedGraph = 0;
            }
            viewport().handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 0, 1);
        }
    }
    void cycleDtype() {
        dtype = dtype == null ? DataType.values()[0] : dtype.ordinal() + 1 == DataType.values().length ? null : DataType.values()[dtype.ordinal() + 1];
        refreshStates();
    }
    void cycleRole() {
        role = role == null ? StateRole.values()[0] : role.ordinal() + 1 == StateRole.values().length ? null : StateRole.values()[role.ordinal() + 1];
        refreshStates();
    }
    private void refreshStates() {
        states = document.states(queries.getOrDefault(Tab.STATE, ""), dtype, role);
        selectedState = 0;
        positions.remove(Tab.STATE);
    }
    void handle(TuiConsole.Key key, int height) {
        if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.BACK_TAB) {
            tab = Tab.values()[Math.floorMod(tab.ordinal() + (key.kind() == TuiConsole.Kind.TAB ? 1 : -1), Tab.values().length)];
            return;
        }
        if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() >= '1' && key.character() <= '6') {
            tab = Tab.values()[key.character() - '1']; return;
        }
        if (tab == Tab.STRUCTURE && tree != null) { tree.handle(key, height); return; }
        if (content.containsKey(tab)) { documentView().handle(key, content.get(tab), lastWidth, height); return; }
        int count = tab == Tab.STATE ? states.size() : tab == Tab.GRAPHS ? graphs.size() : -1;
        if (count < 0) { viewport().handle(key, plainLines().size(), height); return; }
        int selected = tab == Tab.STATE ? selectedState : selectedGraph;
        int page = Math.max(1, height), maximum = Math.max(0, count - 1);
        switch (key.kind()) {
            case UP -> selected = Math.max(0, selected - 1);
            case DOWN -> selected = Math.min(maximum, selected + 1);
            case PAGE_UP -> selected = Math.max(0, selected - page);
            case PAGE_DOWN -> selected = (int) Math.min(maximum, (long) selected + page);
            case HOME -> { selected = 0; viewport().handle(key, count, height); }
            case END -> selected = maximum;
            case LEFT, RIGHT -> viewport().handle(key, count, height);
            default -> { }
        }
        if (tab == Tab.STATE) selectedState = selected; else selectedGraph = selected;
        viewport().reveal(selected, height);
        viewport().clamp(count, height);
    }

    private int lastWidth = 80;
    private ContentView documentView() { return documents.computeIfAbsent(tab, ignored -> new ContentView()); }
    TuiFrame frame(int columns, int rows, String notice, boolean canOpen) {
        int width = Math.max(0, columns - 1), height = Math.max(0, rows - 4);
        lastWidth = width;
        var lines = new ArrayList<AttributedString>();
        var artifact = StudioArtifact.of(document);
        String title = artifact.label().toUpperCase(java.util.Locale.ROOT) + " · " + name()
                + (document.model().program().statefulTraining().isPresent() ? " | captured training"
                        : document.model().program().training().isPresent() ? " | training-capable" : " | inference-only");
        lines.add(StudioView.styled(title, width, artifact.role()));
        lines.add(tabs(width));
        List<AttributedString> body;
        if (tab == Tab.STRUCTURE && tree != null) body = tree.visibleNodes().isEmpty()
                ? List.of(StudioView.styled("No matching blocks.", width, TuiTheme.Role.MUTED)) : tree.lines(width, height);
        else if (tab == Tab.STATE || tab == Tab.GRAPHS) body = selectionLines(width, height);
        else if (content.containsKey(tab)) body = documentView().lines(content.get(tab), width, height);
        else {
            var content = plainLines();
            viewport().clamp(content.size(), height);
            body = content.subList(viewport().top(), Math.min(content.size(), viewport().top() + height)).stream()
                    .map(line -> StudioView.styled(TuiView.window(line, viewport().left(), width), width, TuiTheme.Role.TEXT)).toList();
        }
        lines.addAll(body);
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        String status = notice.isEmpty() ? status() : notice;
        lines.add(TuiTheme.status(TuiView.clip(status, width), width));
        lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        TuiShortcuts keys = switch (tab) {
            case STRUCTURE -> tree == null || !tree.canOpenDiagram() ? STRUCTURE_KEYS
                    : tree.selectedStructure().children().isEmpty() ? INTERNAL_DIAGRAM_KEYS : CHILD_DIAGRAM_KEYS;
            case STATE -> STATE_KEYS;
            case GRAPHS -> GRAPH_KEYS;
            default -> content.containsKey(tab) ? DOCUMENT_KEYS : TEXT_KEYS;
        };
        boolean navigationLeft = tab == Tab.STRUCTURE && tree != null ? tree.left() == 0
                : content.containsKey(tab) ? documentView().navigationLeft(content.get(tab), width) : viewport().left() == 0;
        return new TuiFrame(lines, canOpen ? keys.withOpen() : keys, "MODEL / " + document.title()).withNavigationLeft(navigationLeft)
                .withHelp(switch (tab) {
                    case DIAGRAM -> "Select a block to inspect its ports, parameters and connections in this panel.";
                    case STRUCTURE -> "Browse the hierarchy. Enter opens block details. Use g to open wiring when offered.";
                    case IO -> "Check the model's input and output types and shapes before preparing data.";
                    case STATE -> "Select a tensor and press Enter to inspect its saved values.";
                    case SUMMARY -> artifact.description();
                    case GRAPHS -> "Select a captured program and press Enter to browse its operations.";
                });
    }
    String name() {
        String name = document.title();
        int slash = Math.max(name.lastIndexOf('/'), name.lastIndexOf('\\'));
        return name.substring(slash + 1);
    }
    AttributedString tabs(int width) {
        var line = new AttributedStringBuilder();
        String[] names = width < 50 ? new String[]{"Struct", "I/O", "State", "Info", "Graphs", "Diagram"}
                : new String[]{"Structure", "I/O", "Parameters", "Summary", "Captured IR", "Diagram"};
        var order = List.of(Tab.DIAGRAM, Tab.STRUCTURE, Tab.IO, Tab.STATE, Tab.SUMMARY, Tab.GRAPHS);
        int selectedStart = 0, selectedEnd = 0;
        for (var value : order) {
            if (value == tab) selectedStart = line.columnLength();
            line.style(value == tab ? TuiTheme.style(TuiTheme.Role.SELECTED) : TuiTheme.style(TuiTheme.Role.MUTED))
                    .append(" " + names[value.ordinal()] + " ");
            if (value == tab) selectedEnd = line.columnLength();
        }
        int start = Math.min(selectedStart, Math.max(0, selectedEnd - width));
        return line.toAttributedString().columnSubSequence(start, start + width);
    }
    private List<String> plainLines() {
        List<String> lines = switch (tab) {
            case IO -> signature;
            case SUMMARY -> summary;
            case DIAGRAM -> List.of("Use arrows to select a layer; g opens its internal diagram.");
            case STRUCTURE -> List.of("NN hierarchy metadata was not stored in this artifact.", "",
                    "Use I/O, State or Graphs to inspect the captured program.",
                    "Opaque blocks and legacy artifacts do not imply a recoverable layer hierarchy.");
            default -> List.of();
        };
        String needle = queries.getOrDefault(tab, "").toLowerCase(Locale.ROOT);
        if (!needle.isEmpty()) lines = lines.stream().filter(line -> line.toLowerCase(Locale.ROOT).contains(needle)).toList();
        return lines.isEmpty() ? List.of("No matching entries.") : lines;
    }
    private List<AttributedString> selectionLines(int width, int height) {
        String title = tab == Tab.STATE ? "Parameters" : "Captured graphs";
        var rows = tab == Tab.STATE ? states.stream().map(entry -> List.of(entry.name(), entry.role().name().toLowerCase(Locale.ROOT),
                ModelDetails.tensor(entry.descriptor()), ModelDetails.bytes(entry.byteSize()))).toList()
                : graphs.stream().map(region -> List.of(region.path(), Integer.toString(region.graph().nodes().size()),
                        Integer.toString(region.graph().inputs().size()), Integer.toString(region.graph().outputs().size()))).toList();
        var columns = tab == Tab.STATE ? List.of("Name", "Role", "Type", "Size") : List.of("Graph", "Operations", "Inputs", "Outputs");
        int selected = tab == Tab.STATE ? selectedState : selectedGraph;
        String key = "section/" + title + "/0/row/" + selected;
        var rendered = new InspectorContent.Builder().section(title, List.of(new InspectorContent.Table(columns, rows))).build()
                .render(Math.max(1, width), new java.util.BitSet(), -1, true, key);
        for (var target : rendered.targets()) if (target.key().equals(key)) viewport().reveal(target.line(), height);
        viewport().clamp(rendered.lines().size(), height);
        return rendered.lines().subList(viewport().top(), Math.min(rendered.lines().size(), viewport().top() + Math.max(0, height))).stream()
                .map(line -> line.columnSubSequence(0, width)).toList();
    }
    StudioWorkspace.DetailContent details() {
        Object selected = switch (tab) {
            case STRUCTURE -> tree == null ? -1 : tree.selectedIdentity();
            case STATE -> selectedState() == null ? "empty" : selectedState().name();
            case GRAPHS -> selectedGraph() == null ? "empty" : selectedGraph().path();
            case IO, SUMMARY -> documentView().selectionKey();
            default -> tab;
        };
        var key = List.of(document, tab, selected);
        if (detail != null && detail.key().equals(key)) return detail;
        InspectorContent structured = switch (tab) {
            case STRUCTURE -> tree == null || tree.visibleNodes().isEmpty() ? null
                    : ModelDetails.block(tree.selectedStructure(), tree.selectedStates(document.model().state().schema()));
            case STATE -> selectedState() == null ? null : ModelDetails.state(selectedState());
            case GRAPHS -> selectedGraph() == null ? null : ModelDetails.region(document, selectedGraph());
            case IO, SUMMARY -> documentView().details(content.get(tab), lastWidth);
            default -> null;
        };
        if (structured != null) {
            detail = new StudioWorkspace.DetailContent(key, tab == Tab.STRUCTURE ? "Block details" : tab == Tab.STATE ? "State details" : "Graph details", structured);
            return detail;
        }
        List<String> lines = switch (tab) {
            case STRUCTURE -> tree == null ? plainLines() : tree.visibleNodes().isEmpty() ? List.of("No matching blocks.")
                    : tree.selectedDetails(tree.selectedStates(document.model().state().schema()));
            case STATE -> selectedState() == null ? List.of("No matching state tensors.")
                    : List.of("Name: " + selectedState().name(), "Role: " + selectedState().role(),
                    "Descriptor: " + selectedState().descriptor(), "Size: " + selectedState().byteSize() + " logical bytes", "",
                    "Enter requests bounded values. Selection alone does not read state.");
            case GRAPHS -> selectedGraph() == null ? List.of("No captured graphs.") : document.regionDetails(selectedGraph());
            case IO -> signature;
            case SUMMARY -> summary;
            case DIAGRAM -> List.of("Use arrows to select a layer; g opens its internal diagram.");
        };
        detail = new StudioWorkspace.DetailContent(key, tab == Tab.STRUCTURE ? "Block details" : tab == Tab.STATE ? "State details" : "Model details", lines);
        return detail;
    }
    private TuiViewport viewport() { return positions.computeIfAbsent(tab, ignored -> new TuiViewport()); }
    private String status() {
        return switch (tab) {
            case STRUCTURE -> tree == null ? "Hierarchy unavailable | Graphs and state remain available"
                    : (tree.visibleNodes().isEmpty() ? "0" : tree.selected() + 1) + "/" + tree.visibleNodes().size()
                    + " blocks | Network / IF / WHILE / SCAN | find: " + tree.query();
            case STATE -> (states.isEmpty() ? "0" : selectedState + 1) + "/" + states.size()
                    + " tensors | dtype=" + (dtype == null ? "any" : dtype)
                    + " role=" + (role == null ? "any" : role) + " | find: " + query();
            default -> "find: " + query() + " | F6 selection details";
        };
    }
}
