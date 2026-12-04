package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.state.StateEntry;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.function.Function;

/** Terminal-only navigation. Numerical work is requested through detached asynchronous replies. */
final class TuiScreens {
    private static final TuiShortcuts LOADING = TuiShortcuts.of("Esc cancel");
    private static final TuiShortcuts COMMITTING = TuiShortcuts.of("Ctrl-C stop after cleanup");
    private static final TuiShortcuts PROMPT = TuiShortcuts.of("Enter accept", "Esc cancel",
            "Ctrl-U clear", "Left/Right move cursor", "Home/End edges", "Backspace/Delete erase");
    private static final TuiShortcuts PATH_PROMPT = TuiShortcuts.of("Enter accept", "Esc cancel", "F2 browse",
            "Ctrl-U clear", "Left/Right move cursor", "Home/End edges", "Backspace/Delete erase");
    private static final TuiShortcuts TEXT = TuiShortcuts.of("Esc/q back", "/ find", "Arrows scroll",
            "PgUp/PgDn page", "Home/End edges");
    private static final TuiShortcuts CHOOSE = TuiShortcuts.of("Esc/q back", "Enter select", "/ find",
            "Up/Down select", "Space fold", "PgUp/PgDn scroll", "Home/End edges");
    private static final TuiShortcuts STRUCTURE_DETAILS = TuiShortcuts.of("Esc/q back", "g diagram", "s request state values",
            "Up/Down select", "Enter/Space fold", "PgUp/PgDn scroll", "Home/End edges");
    private static final TuiShortcuts TENSOR = TuiShortcuts.of("Esc/q back", "g index", "o offset", "n count",
            "[ previous range", "] next range", "v refresh", "Up/Down select", "Enter/Space fold", "PgUp/PgDn scroll", "Home/End edges");

    private TuiScreens() {}

    @FunctionalInterface interface StateReader {
        CompletableFuture<StateSlice> read(String name, long offset, int count);
    }
    static final class Interrupted extends RuntimeException {
        private static final long serialVersionUID = 1L;
    }

    static TuiConsole.Key read(TuiConsole console, long timeout) {
        TuiConsole.Key key = console.readKey(timeout);
        if (console.interruptionRequested() || key.kind() == TuiConsole.Kind.INTERRUPT) throw new Interrupted();
        return key;
    }

    static boolean back(TuiConsole.Key key) {
        return key.kind() == TuiConsole.Kind.ESCAPE || key.kind() == TuiConsole.Kind.EOF
                || key.kind() == TuiConsole.Kind.CHARACTER && key.character() == 'q';
    }

    /** Cancellation waits visibly for owner cleanup; no file/native resource is abandoned. */
    static <T> T load(TuiConsole console, String title, Callable<T> action) throws IOException {
        return load(console, title, action, true);
    }

    /** Enter already confirmed this write; ordinary cancellation cannot roll back its commit. */
    static <T> T commit(TuiConsole console, String title, Callable<T> action) throws IOException {
        return load(console, title, action, false);
    }

    private static <T> T load(TuiConsole console, String title, Callable<T> action, boolean cancellable) throws IOException {
        var future = new CompletableFuture<T>();
        Thread worker = Thread.ofPlatform().name("synaptik-inspect-io").start(() -> {
            try { future.complete(action.call()); }
            catch (Throwable failure) { future.completeExceptionally(failure); }
        });
        boolean cancelled = false, interrupted = false;
        try {
            while (!future.isDone()) {
                var size = console.size();
                console.render(TuiView.page(List.of(title, cancelled ? "Finishing the current read and closing resources..." : "Loading on the I/O worker..."),
                        cancellable ? LOADING : COMMITTING, "No native resources are borrowed by the terminal", 0, size.getColumns(), size.getRows()), null);
                TuiConsole.Key key = console.readKey(75);
                if (console.interruptionRequested() || key.kind() == TuiConsole.Kind.INTERRUPT) {
                    interrupted = true;
                    cancelled = true;
                } else if (cancellable && back(key)) cancelled = true;
            }
            if (interrupted) throw new Interrupted();
            if (cancelled) return null;
            try { return future.join(); }
            catch (CompletionException failure) {
                Throwable cause = failure.getCause();
                if (cause instanceof IOException io) throw io;
                if (cause instanceof RuntimeException runtime) throw runtime;
                if (cause instanceof Error error) throw error;
                throw new IOException("Inspection failed", cause);
            }
        } finally {
            boolean restore = false;
            for (;;) {
                try { worker.join(); break; }
                catch (InterruptedException interruption) { restore = true; }
            }
            if (restore) Thread.currentThread().interrupt();
        }
    }

    static String prompt(TuiConsole console, String title, String initial, boolean browse) throws IOException {
        return prompt(console, title, initial, browse ? path -> TuiFiles.choose(console, path, true) : null, value -> value);
    }

    static String promptTextSource(TuiConsole console, String title, String initial) throws IOException {
        return prompt(console, title, initial, path -> TuiFiles.choose(console, path, false, FileBrowser.DataFiles.TEXT), value -> value);
    }

    static <T> T prompt(TuiConsole console, String title, String initial, Function<String, T> parse) throws IOException {
        return prompt(console, title, initial, null, parse::apply);
    }

    @FunctionalInterface interface InputAction<T> { T apply(String input) throws IOException; }

    static <T> T prompt(TuiConsole console, String title, String initial, InputAction<Path> browse,
                        InputAction<T> parse) throws IOException {
        LineEditor input = new LineEditor(initial);
        String error = "";
        for (;;) {
            var size = console.size();
            int width = Math.max(1, size.getColumns() - 5);
            int start = Math.max(0, input.cursorCells() - width + 1);
            var lines = new ArrayList<>(List.of(title, "> " + TuiView.window(input.value(), start, width)));
            if (!error.isEmpty()) lines.addAll(StudioView.wrap(List.of(error), width));
            console.render(TuiView.page(lines,
                    browse == null ? PROMPT : PATH_PROMPT, "", 0,
                    size.getColumns(), size.getRows()), size.getRows() >= 4
                    ? new TuiConsole.Cursor(1, 2 + Math.min(width - 1, input.cursorCells())) : null);
            TuiConsole.Key key = read(console, 100);
            if (key.kind() == TuiConsole.Kind.ESCAPE || key.kind() == TuiConsole.Kind.EOF) return null;
            if (key.kind() == TuiConsole.Kind.ENTER) {
                try { return parse.apply(input.value()); }
                catch (IOException | IllegalArgumentException invalid) { error = TuiView.diagnostic(invalid); }
            } else if (browse != null && key.kind() == TuiConsole.Kind.F2) {
                Path selected = browse.apply(input.value());
                if (selected != null) input.set(selected.toString());
            } else input.handle(key);
        }
    }

    static void text(TuiConsole console, String title, List<String> content) throws IOException {
        structured(console, title, ReportContent.of("Details", content));
    }

    static void structured(TuiConsole console, String title, InspectorContent content) throws IOException {
        structured(console, title, content, null);
    }

    @FunctionalInterface interface DocumentAction { void open(String id) throws IOException; }

    static void structured(TuiConsole console, String title, InspectorContent content, DocumentAction actions) throws IOException {
        var view = new ContentView();
        var keys = TuiShortcuts.of("Up/Down select", actions == null ? "Enter/Space fold section" : "Enter activate/fold",
                "/ find", "PgUp/PgDn scroll", "Home/End edges", "Esc/q back");
        for (;;) {
            var size = console.size();
            console.render(view.frame(title, "", content, keys, view.query().isEmpty() ? "" : "Find: " + view.query(), size.getColumns(), size.getRows()), null);
            var key = read(console, 100);
            if (back(key)) return;
            if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                String value = prompt(console, "Find (empty clears)", view.query(), false);
                if (value != null) view.search(value);
            } else {
                String action = view.handle(key, content, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
                if (action != null && actions != null) actions.open(action);
            }
        }
    }

    static <T> T choose(TuiConsole console, String title, List<T> items, Function<T, String> label) throws IOException {
        return choose(console, title, items, label, item -> TuiTheme.Role.ACCENT);
    }

    static <T> T choose(TuiConsole console, String title, List<T> items, Function<T, String> label,
                        Function<T, TuiTheme.Role> tone) throws IOException {
        return choose(console, title, label, query -> {
            String match = query.toLowerCase(Locale.ROOT);
            return query.isEmpty() ? items : items.stream().filter(item -> label.apply(item).toLowerCase(Locale.ROOT).contains(match)).toList();
        }, tone);
    }

    static <T> T choose(TuiConsole console, String title, Function<T, String> label,
                        Function<String, List<T>> search) throws IOException {
        return choose(console, title, label, search, item -> TuiTheme.Role.ACCENT);
    }

    private static <T> T choose(TuiConsole console, String title, Function<T, String> label,
                                Function<String, List<T>> search, Function<T, TuiTheme.Role> tone) throws IOException {
        String query = "";
        List<T> filtered = search.apply(query);
        var view = new ContentView();
        boolean selectFirst = true;
        for (;;) {
            var size = console.size();
            var actions = new ArrayList<InspectorContent.Item>();
            for (int i = 0; i < filtered.size(); i++) {
                var item = filtered.get(i);
                actions.add(new InspectorContent.Action(Integer.toString(i), label.apply(item), tone.apply(item)));
            }
            if (actions.isEmpty()) actions.add(new InspectorContent.Note("No matching entries."));
            var content = new InspectorContent.Builder().section("Items", actions).build();
            if (selectFirst) { view.selectAction(content, "0", size.getColumns() - 1); selectFirst = false; }
            String selected = view.selectedAction(content, Math.max(0, size.getColumns() - 1));
            String position = selected == null ? "0" : Integer.toString(Integer.parseInt(selected) + 1);
            console.render(view.frame(title, "", content, CHOOSE, position + "/" + filtered.size() + " items" + (query.isEmpty() ? "" : " | " + query), size.getColumns(), size.getRows())
                    .withHelp("Use Up/Down to select an item and Enter to open it. Press / to find an item."), null);
            var key = read(console, 100);
            if (back(key)) return null;
            if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                String next = prompt(console, "Find item (empty clears filter)", query, false);
                if (next != null) {
                    query = next;
                    filtered = search.apply(query);
                    view = new ContentView(); selectFirst = true;
                }
            } else {
                String action = view.handle(key, content, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
                if (action != null) return filtered.get(Integer.parseInt(action));
            }
        }
    }

    static void structureDetails(TuiConsole console, NnStructureTree tree, ArtifactInspection document,
                                         StateReader reader, String source) throws IOException {
        List<StateEntry> entries = tree.selectedStates(document.model().state().schema());
        var details = ModelDetails.block(tree.selectedStructure(), entries);
        var view = new ContentView();
        for (;;) {
            var size = console.size();
            console.render(view.frame(tree.selectedStructure().layer().name(), "", details, STRUCTURE_DETAILS,
                    "NN metadata only; no state values read on navigation", size.getColumns(), size.getRows()), null);
            TuiConsole.Key key = read(console, 100);
            if (back(key)) return;
            if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == 's') {
                StateEntry entry = choose(console, "Referenced canonical state / Enter requests values", entries,
                        value -> value.name() + " | " + value.role() + " | " + value.descriptor());
                if (entry != null) tensor(console, entry, reader, ViewOptions.defaults(), source);
            } else if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == 'g' && tree.canOpenDiagram())
                MermaidScreen.nn(console, document, reader, source, tree.selectedStructure());
            else view.handle(key, details, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
        }
    }

    static void tensor(TuiConsole console, StateEntry entry, StateReader reader, ViewOptions initial, String source) throws IOException {
        long total = entry.descriptor().shape().elementCount();
        long offset = initial.index() == null ? initial.offset() : TensorValues.offset(entry.descriptor(), initial.index());
        int limit = initial.limit();
        boolean refresh = true;
        CompletableFuture<StateSlice> pending = null;
        StateSlice lastRead = null;
        List<String> content = List.of(entry.name(), entry.role() + " " + entry.descriptor(), "Values are read only on request; not activation history.");
        String notice = source;
        var view = new ContentView();
        try {
            for (;;) {
                if (refresh) {
                    if (pending != null) pending.cancel(false);
                    try {
                        if (offset < 0 || offset > total) throw new IllegalArgumentException("Offset outside tensor");
                        pending = reader.read(entry.name(), offset, (int) Math.min(limit, total - offset));
                        notice = "Reading " + Math.min(limit, total - offset) + " lanes from " + source + "...";
                    } catch (RuntimeException error) { pending = null; notice = TuiView.diagnostic(error); }
                    refresh = false;
                }
                if (pending != null && pending.isDone()) {
                    try { lastRead = pending.join(); content = TensorValues.lines(lastRead); notice = source + " | detached read complete"; }
                    catch (CompletionException error) { notice = TuiView.diagnostic(error.getCause()); }
                    pending = null;
                }
                var size = console.size();
                var builder = new InspectorContent.Builder().section("Tensor properties", List.of(
                        new InspectorContent.Field("Name", entry.name()), new InspectorContent.Field("Role", entry.role().name()),
                        new InspectorContent.Field("Type", ModelDetails.tensor(entry.descriptor())),
                        new InspectorContent.Field("Requested range", "[" + offset + ", " + Math.min(total, offset + limit) + ") / " + total)));
                if (lastRead != null) builder.section("Read snapshot", List.of(
                        new InspectorContent.Field("Source", source),
                        new InspectorContent.Field("Version", lastRead.stateVersion().isPresent() ? Long.toString(lastRead.stateVersion().getAsLong()) : "Saved"),
                        new InspectorContent.Field("Read range", "[" + lastRead.offset() + ", " + (lastRead.offset() + lastRead.values().descriptor().shape().elementCount()) + ")")));
                var values = ReportContent.of("Values", lastRead == null ? List.of("Values are read only on request; not activation history.") : content.subList(1, content.size()));
                values.sections().forEach(section -> builder.section(section.title(), section.items()));
                var document = builder.build();
                console.render(view.frame("Tensor / " + entry.name(), "", document, TENSOR,
                        notice + " | offset=" + offset + " count=" + limit + " of " + total, size.getColumns(), size.getRows()), null);
                TuiConsole.Key key = read(console, 75);
                if (back(key)) return;
                if (key.kind() == TuiConsole.Kind.CHARACTER) {
                    try {
                        switch (key.character()) {
                            case 'g' -> { String value = prompt(console, "Coordinates, e.g. [2,3]; [] for scalar", "", false); if (value != null) { offset = TensorValues.offset(entry.descriptor(), value); limit = 1; refresh = true; } }
                            case 'o' -> { String value = prompt(console, "Flat row-major offset", Long.toString(offset), false); if (value != null) { offset = Long.parseLong(value); refresh = true; } }
                            case 'n' -> { String value = prompt(console, "Maximum lanes (1..256)", Integer.toString(limit), false); if (value != null) { int count = Integer.parseInt(value); if (count < 1 || count > 256) throw new IllegalArgumentException("Count must be in [1,256]"); limit = count; refresh = true; } }
                            case '[' -> { offset = Math.max(0, offset - limit); refresh = true; }
                            case ']' -> { offset = Math.min(total, Math.addExact(offset, limit)); refresh = true; }
                            case 'v' -> refresh = true;
                            default -> { }
                        }
                    } catch (IllegalArgumentException | ArithmeticException error) { notice = TuiView.diagnostic(error); }
                    if (key.character() == ' ') view.handle(key, document, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
                } else view.handle(key, document, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
            }
        } finally { if (pending != null) pending.cancel(false); }
    }

    static ArtifactInspection.Region findRegion(ArtifactInspection document, String path) {
        var pending = new ArrayDeque<>(document.roots());
        while (!pending.isEmpty()) {
            var region = pending.removeFirst();
            if (region.path().equals(path)) return region;
            if (path.startsWith(region.path() + "/")) pending.addAll(document.children(region));
        }
        throw new IllegalArgumentException("Unknown IR region: " + path);
    }

    static void region(TuiConsole console, ArtifactInspection document, ArtifactInspection.Region region,
                               StateReader reader, String source) throws IOException {
        for (;;) {
            String action = choose(console, "IR / " + region.path(),
                    List.of("Boundary and value details", "Operations", "Nested regions", "Mermaid diagram"), Function.identity());
            if (action == null) return;
            switch (action) {
                case "Boundary and value details" -> structured(console, region.path(), ModelDetails.region(document, region));
                case "Operations" -> {
                    GraphNode node = choose(console, "Operations / " + region.path(), region.graph().nodes(), TuiScreens::nodeLabel);
                    if (node != null) structured(console, region.path() + " / node " + node.id().value(), ModelDetails.operation(document, region, node.id().value()));
                }
                case "Nested regions" -> {
                    var child = choose(console, "Nested regions / " + region.path(), document.children(region), ArtifactInspection.Region::path);
                    if (child != null) region(console, document, child, reader, source);
                }
                case "Mermaid diagram" -> MermaidScreen.ir(console, document, reader, source, region);
                default -> throw new IllegalStateException("Unknown region action");
            }
        }
    }

    private static String nodeLabel(GraphNode node) {
        String kind = node.operation() instanceof GraphOperation.Primitive primitive
                ? primitive.operation().getClass().getSimpleName() : node.operation().getClass().getSimpleName();
        return "node " + node.id().value() + " " + kind + " | inputs=" + node.inputs() + " outputs=" + node.outputs();
    }

    static void preview(TuiConsole console, CliOptions options, boolean validation) throws IOException {
        var result = load(console, "Independent data preview (not a live training-batch snapshot)", () -> DataInspector.load(options, validation));
        if (result != null) new DataScreen(console, result, null,
                current -> load(console, "Refresh independent preview", () -> DataInspector.load(current.options(), current.validation()))).show();
    }
}
