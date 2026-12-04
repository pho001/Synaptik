package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Locale;
import java.nio.file.Path;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Detached preview presentation; tabs/search/scroll never reopen a data source. */
final class DataInspector {
    enum Tab { SOURCE, SCHEMA, VALUES, PIPELINE }
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Enter/Space fold", "Tab/S-Tab tabs", "F5 refresh", "/ find", "1-4 tab",
            "Up/Down select", "PgUp/PgDn scroll", "Home/End edges", "Esc/q back");
    private static final TuiShortcuts EDIT_KEYS = TuiShortcuts.of("F2 edit source", "Enter/Space fold", "Tab/S-Tab tabs", "F5 refresh", "/ find", "1-4 tab",
            "Up/Down select", "PgUp/PgDn scroll", "Home/End edges", "Esc/q back");
    private final CliOptions options;
    private final boolean validation;
    private final DataPreview.Preview preview;
    private final EnumMap<Tab, ContentView> documents = new EnumMap<>(Tab.class);
    private final EnumMap<Tab, InspectorContent> contents = new EnumMap<>(Tab.class);
    private int lastWidth = 80;
    private final EnumMap<Tab, String> queries = new EnumMap<>(Tab.class);
    private Tab tab = Tab.SOURCE;

    DataInspector(CliOptions options, boolean validation, DataPreview.Preview preview) {
        this.options = options; this.validation = validation; this.preview = preview;
        for (var value : Tab.values()) {
            tab = value;
            contents.put(value, ReportContent.of(switch (value) {
                case SOURCE -> "Source"; case SCHEMA -> "Input signatures";
                case VALUES -> "Bounded tensor values"; case PIPELINE -> "Pipeline";
            }, content()));
        }
        tab = Tab.SOURCE;
    }
    static DataInspector load(CliOptions options, boolean validation) throws java.io.IOException {
        return load(options, validation, null);
    }
    static DataInspector load(CliOptions options, boolean validation, io.github.pho001.synaptik.artifact.ModelArtifact draft) throws java.io.IOException {
        Path data = validation && !options.command().equals("preview") ? options.validationData() : options.data();
        Path pipeline = validation && !options.command().equals("preview") ? options.validationPipeline() : options.pipeline();
        return new DataInspector(options, validation, DataPreview.load(data, pipeline, options.model(), options.run(), validation,
                options.seed(), options.shuffle(), options.view().limit(), true, draft));
    }
    CliOptions options() { return options; }
    boolean validation() { return validation; }
    DataPreview.Preview preview() { return preview; }
    Tab tab() { return tab; }
    String query() { return queries.getOrDefault(tab, ""); }
    int top() { return documentView().top(); }
    String name() {
        Path source = validation && !options.command().equals("preview")
                ? options.validationData() == null ? options.validationPipeline() : options.validationData()
                : options.data() == null ? options.pipeline() : options.data();
        return source == null ? "Data" : source.getFileName().toString();
    }
    void search(String value) {
        queries.put(tab, value);
        documentView().search(value);
    }
    void handle(TuiConsole.Key key, int height) {
        if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.BACK_TAB)
            tab = Tab.values()[Math.floorMod(tab.ordinal() + (key.kind() == TuiConsole.Kind.TAB ? 1 : -1), Tab.values().length)];
        else if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() >= '1' && key.character() <= '4') tab = Tab.values()[key.character() - '1'];
        else documentView().handle(key, contents.get(tab), lastWidth, height);
    }
    /** Refresh preserves presentation intent while adopting only a successfully loaded new snapshot. */
    void retainView(DataInspector previous) {
        tab = previous.tab;
        for (var value : Tab.values()) {
            tab = value; search(previous.queries.getOrDefault(value, ""));
        }
        tab = previous.tab;
    }
    private List<String> content() {
        return switch (tab) {
            case SOURCE -> preview.source(); case SCHEMA -> preview.schema();
            case VALUES -> preview.values(); case PIPELINE -> preview.pipeline();
        };
    }
    StudioWorkspace.DetailContent details() {
        var lines = new ArrayList<String>();
        lines.add(validation ? "Validation preview" : "Training/source preview");
        lines.add("Source: " + name()); lines.add("");
        lines.add(switch (tab) {
            case SOURCE -> "Metadata and cursor belong to an independently opened preview source.";
            case SCHEMA -> "Every concrete input signature is shown. Labels are named only when declared by the pipeline. No implicit conversion is applied.";
            case VALUES -> "At most " + options.view().limit() + " values per tensor, from the preview's current batch. This is not a live training-batch snapshot.";
            case PIPELINE -> "Existing pipeline reader/tokenizer/transform information and bounded manifest examples. Manifest order does not imply shuffled batch membership.";
        });
        lines.add(""); lines.add("Tab changes views without reading files. F5 explicitly opens a fresh independent preview.");
        lines.add("The active training cursor and sampler are not advanced.");
        var sections = new ArrayList<>(documentView().details(contents.get(tab), lastWidth).sections());
        sections.addAll(ReportContent.of("Preview", lines).sections());
        return new StudioWorkspace.DetailContent(List.of(this, tab, documentView().selectionKey()), "Data details", new InspectorContent(sections));
    }
    TuiFrame frame(int columns, int rows, String notice, boolean canEdit) {
        int width = Math.max(0, columns - 1), height = Math.max(0, rows - 4);
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled("DATA PREVIEW / " + name() + (validation ? " | validation" : " | training/source"), width, TuiTheme.Role.ACCENT));
        var tabs = new AttributedStringBuilder(); int end = 0;
        for (var value : Tab.values()) {
            String label = value.name().charAt(0) + value.name().substring(1).toLowerCase(Locale.ROOT);
            tabs.style(TuiTheme.style(value == tab ? TuiTheme.Role.SELECTED : TuiTheme.Role.MUTED)).append(" " + (value.ordinal() + 1) + " " + label + " ");
            if (value == tab) end = tabs.columnLength();
        }
        int left = Math.max(0, end - width);
        lines.add(tabs.toAttributedString().columnSubSequence(left, left + width));
        lastWidth = width;
        lines.addAll(documentView().lines(contents.get(tab), width, height));
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        lines.add(TuiTheme.status(TuiView.clip(notice.isEmpty() ? "Independent preview | find: " + query() : notice, width), width));
        lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        return new TuiFrame(lines, canEdit ? EDIT_KEYS : KEYS, "DATA / " + name()).withHelp(switch (tab) {
            case SOURCE -> "Check which files supply this data and how batches are assembled.";
            case SCHEMA -> "Compare tensor types and shapes against the model's input and target ports.";
            case VALUES -> "Inspect one batch of input and target values.";
            case PIPELINE -> "Review the transforms applied before the data reaches the model.";
        });
    }
    private ContentView documentView() { return documents.computeIfAbsent(tab, ignored -> new ContentView()); }
}
