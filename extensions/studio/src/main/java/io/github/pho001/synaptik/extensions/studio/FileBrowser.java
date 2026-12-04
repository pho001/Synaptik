package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Detached directory listing and selection state. Only readDirectory performs filesystem I/O. */
final class FileBrowser {
    static final int MAX_ENTRIES = 10_000;
    enum Action { PARENT, TYPE_PATH, NEW_FILE, EXPERIMENT, ENTRY }
    enum DataFiles {
        PREPARED, PIPELINE, TEXT, BATCH_ONLY, PIPELINE_ONLY;

        boolean filtered() { return this == BATCH_ONLY || this == PIPELINE_ONLY; }

        boolean matches(Path path) {
            String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
            boolean batches = name.endsWith(".synbatch") || name.endsWith(".synbatches");
            if (this == BATCH_ONLY) return batches;
            if (this == PIPELINE_ONLY) return name.endsWith(".properties");
            return batches
                    || name.equals("pipeline.properties") || name.endsWith(".pipeline.properties")
                    || this == PIPELINE && name.endsWith(".properties")
                    || this == TEXT && (name.endsWith(".txt") || name.endsWith(".tsv"))
                            && !name.endsWith(".vocabulary.tsv");
        }
    }
    record Entry(Path path, boolean directory, Action action, String kind, long bytes, FileTime modified, boolean data) {
        Entry(Path path, boolean directory, Action action, String kind, long bytes, FileTime modified) {
            this(path, directory, action, kind, bytes, modified, false);
        }
        StudioArtifact artifact() { return action == Action.ENTRY && !directory ? StudioArtifact.named(path) : null; }
        TuiTheme.Role role() {
            var artifact = artifact();
            if (artifact != null) return artifact.role();
            return data ? TuiTheme.Role.TRAINING_DATA : TuiTheme.Role.TEXT;
        }
        String label() {
            return switch (action) {
                case PARENT -> "[dir] .. (Parent directory)";
                case TYPE_PATH -> "Type an exact file or directory path";
                case NEW_FILE -> "Enter destination filename";
                case EXPERIMENT -> "Open this experiment";
                case ENTRY -> (directory ? "[dir] " : "") + path.getFileName();
            };
        }
    }
    record Listing(Path directory, List<Entry> entries, boolean truncated, StudioArtifact filter, boolean artifactsOnly,
                   boolean importOnnx, DataFiles dataFiles) {
        Listing { entries = List.copyOf(entries); }
    }
    private static final String LEGEND_SEPARATOR = "  ·  ";
    private static final String MODEL_LEGEND = "Model " + StudioArtifact.MODEL_FILE.extension();
    private static final String SNAPSHOT_LEGEND = "Snapshot " + StudioArtifact.TRAINING_SNAPSHOT.extension();
    private static final String ONNX_LEGEND = "ONNX " + StudioArtifact.ONNX_MODEL.extension();
    private static final String DATA_LEGEND = "Training data";
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Enter open/select", "Esc/q cancel", "/ filter",
            "Up/Down select", "PgUp/PgDn page", "Home/End edges", "Left/Right pan");
    private static final TuiShortcuts FILTER_KEYS = TuiShortcuts.of("Enter apply filter", "Esc undo filter",
            "Up/Down select", "Ctrl-U clear", "Left/Right move cursor", "Home/End edges", "Backspace/Delete erase");
    private final Listing listing;
    private final TuiViewport viewport = new TuiViewport();
    private List<Entry> visible;
    private String query = "";
    private int selected;
    private LineEditor filter;
    private String previousQuery;
    private Entry previousSelection;

    FileBrowser(Listing listing, Path initial) {
        this.listing = listing;
        visible = listing.entries();
        if (initial != null) {
            for (int i = 0; i < visible.size(); i++) {
                var entry = visible.get(i);
                if (entry.action() == Action.ENTRY && entry.path().getFileName().equals(initial.getFileName())) {
                    selected = i; break;
                }
            }
        }
    }
    Listing listing() { return listing; }
    String query() { return query; }
    Entry selected() { return visible.isEmpty() ? null : visible.get(selected); }
    List<Entry> visible() { return visible; }
    boolean filtering() { return filter != null; }
    void beginFilter() {
        if (filtering()) return;
        previousQuery = query;
        previousSelection = selected();
        filter = new LineEditor(query);
    }
    void handleFilter(TuiConsole.Key key, int height) {
        if (!filtering()) return;
        if (key.kind() == TuiConsole.Kind.ESCAPE || key.kind() == TuiConsole.Kind.ENTER) {
            if (key.kind() == TuiConsole.Kind.ESCAPE) {
                search(previousQuery);
                if (previousSelection != null) selected = Math.max(0, visible.indexOf(previousSelection));
            }
            filter = null;
            previousQuery = null;
            previousSelection = null;
        } else if (switch (key.kind()) { case UP, DOWN, PAGE_UP, PAGE_DOWN -> true; default -> false; }) handle(key, height);
        else {
            filter.handle(key);
            if (!filter.value().equals(query)) search(filter.value());
        }
    }
    void search(String value) {
        Entry keep = selected();
        query = value;
        String needle = value.toLowerCase(Locale.ROOT);
        visible = value.isEmpty() ? listing.entries() : listing.entries().stream()
                .filter(entry -> entry.label().toLowerCase(Locale.ROOT).contains(needle)).toList();
        selected = keep == null ? 0 : Math.max(0, visible.indexOf(keep));
        viewport.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), visible.size(), 1);
    }
    void handle(TuiConsole.Key key, int height) {
        int maximum = Math.max(0, visible.size() - 1);
        int page = Math.max(1, height);
        switch (key.kind()) {
            case UP -> selected = Math.max(0, selected - 1);
            case DOWN -> selected = Math.min(maximum, selected + 1);
            case HOME -> { selected = 0; viewport.handle(key, visible.size(), page); }
            case END -> selected = maximum;
            case PAGE_UP -> selected = Math.max(0, selected - page);
            case PAGE_DOWN -> selected = (int) Math.min(maximum, (long) selected + page);
            case LEFT, RIGHT -> viewport.handle(key, visible.size(), page);
            default -> { }
        }
        viewport.reveal(selected, page);
        viewport.clamp(visible.size(), page);
    }
    int pageHeight(int columns, int rows) {
        return Math.max(1, rows - 2 - firstEntryRow(columns, rows));
    }

    private int firstEntryRow(int columns, int rows) {
        int first = filtering() ? 2 : 1;
        return showLegend(columns, rows) ? first + 1 : first;
    }

    private boolean showLegend(int columns, int rows) {
        return listing.filter() == null && !listing.dataFiles().filtered()
                && rows >= (filtering() ? 6 : 5) && columns - 1 >= legendWidth(false);
    }

    private int legendWidth(boolean expanded) {
        int width = (expanded ? MODEL_LEGEND.length() + SNAPSHOT_LEGEND.length() : "Model".length() + "Snapshot".length())
                + LEGEND_SEPARATOR.length();
        if (listing.importOnnx()) width += LEGEND_SEPARATOR.length() + (expanded ? ONNX_LEGEND.length() : "ONNX".length());
        if (!listing.artifactsOnly()) width += LEGEND_SEPARATOR.length() + (expanded ? DATA_LEGEND : "Data").length();
        return width;
    }

    private AttributedString legend(int width) {
        boolean expanded = width >= legendWidth(true);
        var separator = TuiTheme.style(TuiTheme.Role.MUTED);
        var row = new AttributedStringBuilder()
                .style(TuiTheme.style(TuiTheme.Role.MODEL_FILE))
                .append(expanded ? MODEL_LEGEND : "Model")
                .style(separator).append(LEGEND_SEPARATOR)
                .style(TuiTheme.style(TuiTheme.Role.TRAINING_SNAPSHOT))
                .append(expanded ? SNAPSHOT_LEGEND : "Snapshot");
        if (listing.importOnnx())
            row.style(separator).append(LEGEND_SEPARATOR).style(TuiTheme.style(TuiTheme.Role.MODEL_FILE))
                    .append(expanded ? ONNX_LEGEND : "ONNX");
        if (!listing.artifactsOnly())
            row.style(separator).append(LEGEND_SEPARATOR).style(TuiTheme.style(TuiTheme.Role.TRAINING_DATA))
                    .append(expanded ? DATA_LEGEND : "Data");
        return row.toAttributedString();
    }

    TuiFrame frame(int columns, int rows, boolean save) {
        int height = pageHeight(columns, rows);
        int width = Math.max(0, columns - 1);
        int first = firstEntryRow(columns, rows);
        viewport.reveal(selected, height);
        viewport.clamp(visible.size(), height);
        var body = new ArrayList<String>();
        String type = listing.filter() != null ? " " + listing.filter().label().toUpperCase(Locale.ROOT) : switch (listing.dataFiles()) {
            case BATCH_ONLY -> " BATCH FILE";
            case PIPELINE_ONLY -> " PIPELINE CONFIGURATION";
            default -> "";
        };
        body.add((save ? "SAVE LOCATION" : "OPEN") + type + " / " + listing.directory());
        if (filtering()) body.add("");
        if (showLegend(columns, rows)) body.add("");
        for (int row = viewport.top(); row < visible.size() && row - viewport.top() < height; row++)
            body.add((row == selected ? "> " : "  ") + visible.get(row).label());
        if (visible.isEmpty()) body.add(filtering() ? "No matching entries." : "No matching entries. Use / to change the filter.");
        String notice = (visible.isEmpty() ? "0" : selected + 1) + "/" + visible.size()
                + (query.isEmpty() ? "" : " | filter: " + query)
                + (listing.truncated() ? " | First 10000 entries; type an exact path for others" : "");
        var frame = TuiView.page(body, filtering() ? FILTER_KEYS : KEYS, notice, 0, viewport.left(), columns, rows)
                .withHelp(filtering() ? "The file list filters as you type. Enter keeps the filter and Esc restores the previous list."
                        : listing.filter() == null ? "Select a file or directory. Press / to filter, or use the exact-path entry."
                        : "Select a " + listing.filter().extension() + " file or enter its exact path.");
        var lines = new ArrayList<>(frame.lines());
        if (showLegend(columns, rows)) lines.set(first - 1, legend(width));
        for (int row = first; row < body.size() && row < rows - 2 && row - first < visible.size(); row++) {
            int index = viewport.top() + row - first;
            var role = visible.get(index).role();
            if (role == TuiTheme.Role.TEXT) continue;
            var style = index == selected ? TuiTheme.selected(role) : TuiTheme.style(role);
            lines.set(row, StudioView.styled(TuiView.window(body.get(row), viewport.left(), width), width, style));
        }
        if (filtering() && rows >= 5) {
            int inputWidth = Math.max(1, columns - 9);
            int start = Math.max(0, filter.cursorCells() - inputWidth + 1);
            lines.set(1, StudioView.styled("Filter: " + TuiView.window(filter.value(), start, inputWidth), width, TuiTheme.Role.SELECTED));
        }
        return new TuiFrame(lines, frame.shortcuts(), frame.title()).withHelp(frame.help());
    }
    TuiConsole.Cursor cursor(int columns, int rows) {
        if (!filtering() || rows < 5 || columns < 10) return null;
        int width = columns - 9;
        return new TuiConsole.Cursor(1, 8 + Math.min(width - 1, filter.cursorCells()));
    }
    StudioWorkspace.DetailContent details() {
        Entry entry = selected();
        if (entry == null) return new StudioWorkspace.DetailContent("empty", "File", List.of("No matching entry."));
        var lines = new ArrayList<String>();
        var artifact = entry.artifact();
        lines.add(entry.label());
        lines.add("");
        lines.add("Path: " + entry.path());
        lines.add("Type: " + (artifact != null ? artifact.label() + " (" + artifact.extension() + ")"
                : entry.data() ? "Training data" : entry.kind()));
        if (artifact != null) lines.add(artifact.description());
        if (entry.bytes() >= 0 && !entry.directory()) lines.add("Size: " + entry.bytes() + " bytes");
        if (entry.modified() != null) lines.add("Modified: " + DateTimeFormatter.ISO_OFFSET_DATE_TIME
                .format(entry.modified().toInstant().atZone(ZoneId.systemDefault())));
        if (entry.action() == Action.NEW_FILE) lines.add("Select a destination name. No file is created by browsing.");
        if (entry.action() == Action.TYPE_PATH) lines.add("Enter an absolute path or a path relative to this directory.");
        return new StudioWorkspace.DetailContent(entry, "File details", lines);
    }

    static Listing readDirectory(Path path, boolean save) throws IOException {
        return readDirectory(path, save, false);
    }

    static Listing readDirectory(Path path, boolean save, boolean experiments) throws IOException {
        return readDirectory(path, save, experiments, null);
    }

    static Listing readDirectory(Path path, boolean save, boolean experiments, StudioArtifact filter) throws IOException {
        return readDirectory(path, save, experiments, filter, DataFiles.PREPARED);
    }

    static Listing readDirectory(Path path, boolean save, boolean experiments, StudioArtifact filter, DataFiles dataFiles) throws IOException {
        return readDirectory(path, save, experiments, filter, dataFiles, false);
    }

    static Listing readDirectory(Path path, boolean save, boolean experiments, StudioArtifact filter, DataFiles dataFiles,
                                 boolean importOnnx) throws IOException {
        Path directory = path.toRealPath();
        var files = new ArrayList<Entry>();
        boolean truncated = false;
        try (var stream = Files.newDirectoryStream(directory)) {
            int visited = 0;
            for (Path entry : stream) {
                if (visited++ == MAX_ENTRIES) { truncated = true; break; }
                var file = readEntry(entry, dataFiles);
                var artifact = file.artifact();
                if (file.directory() || (filter != null ? artifact == filter
                        : dataFiles.filtered() ? file.data()
                        : !experiments || artifact != null && (artifact != StudioArtifact.ONNX_MODEL || importOnnx))) files.add(file);
            }
        }
        files.sort(Comparator.comparing(Entry::directory).reversed()
                .thenComparing(entry -> entry.path().getFileName().toString(), String.CASE_INSENSITIVE_ORDER)
                .thenComparing(entry -> entry.path().getFileName().toString()));
        var entries = new ArrayList<Entry>();
        if (directory.getParent() != null) entries.add(new Entry(directory.getParent(), true, Action.PARENT, "Directory", -1, null));
        entries.add(new Entry(directory, true, Action.TYPE_PATH, "Exact path", -1, null));
        if (experiments && Files.isRegularFile(directory.resolve(Experiment.FILE)))
            entries.add(new Entry(directory, true, Action.EXPERIMENT, "Studio experiment / active snapshot", -1, null));
        if (save) entries.add(new Entry(directory, false, Action.NEW_FILE, "New destination", -1, null));
        entries.addAll(files);
        return new Listing(directory, entries, truncated, filter, experiments, importOnnx, dataFiles);
    }
    private static Entry readEntry(Path path, DataFiles dataFiles) {
        try {
            var attributes = Files.readAttributes(path, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
            boolean link = attributes.isSymbolicLink();
            boolean directory = attributes.isDirectory() || link && Files.isDirectory(path);
            String kind = (link ? "Symbolic link to " : "") + (directory ? "directory" : attributes.isRegularFile() ? "file" : link ? "file or unavailable target" : "other");
            return new Entry(path, directory, Action.ENTRY, kind, attributes.size(), attributes.lastModifiedTime(),
                    !directory && (attributes.isRegularFile() || link) && dataFiles.matches(path));
        } catch (IOException | SecurityException failure) {
            return new Entry(path, false, Action.ENTRY, "Metadata unavailable", -1, null);
        }
    }
}
