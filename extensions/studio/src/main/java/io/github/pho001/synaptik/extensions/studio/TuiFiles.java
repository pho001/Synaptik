package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Read-only file selection. Directory enumeration never runs on the terminal thread. */
final class TuiFiles {
    private record Location(Path path, Path directory) {
        boolean folder() { return path.equals(directory); }
    }

    private TuiFiles() {}

    static Path choose(TuiConsole console, String initial, boolean save) throws IOException {
        return choose(console, initial, save, FileBrowser.DataFiles.PREPARED);
    }

    static Path choose(TuiConsole console, String initial, boolean save, FileBrowser.DataFiles dataFiles) throws IOException {
        return choose(console, initial, save, false, null, dataFiles, false);
    }

    static Path chooseField(TuiConsole console, String initial, String field) throws IOException {
        if (field.equals("model")) return chooseArtifact(console, initial, StudioArtifact.MODEL_FILE);
        if (field.equals("run")) return chooseArtifact(console, initial, StudioArtifact.TRAINING_SNAPSHOT);
        return switch (field) {
            case "checkpoint", "best-checkpoint", "save-model", "save-inference" -> chooseDestination(console, initial, StudioArtifact.MODEL_FILE);
            case "output" -> choose(console, initial, true, FileBrowser.DataFiles.BATCH_ONLY);
            case "pipeline", "validation-pipeline" -> choose(console, initial, false, FileBrowser.DataFiles.PIPELINE_ONLY);
            case "data", "validation-data" -> choose(console, initial, false, FileBrowser.DataFiles.BATCH_ONLY);
            default -> choose(console, initial, false);
        };
    }

    static Path chooseArtifact(TuiConsole console, String initial) throws IOException {
        return chooseArtifact(console, initial, null);
    }

    static Path chooseArtifact(TuiConsole console, String initial, StudioArtifact kind) throws IOException {
        return choose(console, initial, false, kind != StudioArtifact.ONNX_MODEL, kind, FileBrowser.DataFiles.PREPARED, false);
    }

    static Path chooseModelSource(TuiConsole console, String initial) throws IOException {
        return choose(console, initial, false, true, null, FileBrowser.DataFiles.PREPARED, true);
    }

    static Path chooseDestination(TuiConsole console, String initial, StudioArtifact kind) throws IOException {
        return choose(console, initial, true, false, kind == StudioArtifact.TRAINING_SNAPSHOT ? StudioArtifact.MODEL_FILE : kind,
                FileBrowser.DataFiles.PREPARED, false);
    }

    /** Null means create only. ONNX uses an explicit replace decision without a native version token. */
    static String confirmDestination(TuiConsole console, Path path, StudioArtifact type) throws IOException {
        if (!Files.exists(path, java.nio.file.LinkOption.NOFOLLOW_LINKS)) return null;
        SnapshotFiles.requireReplaceable(path);
        String version = type == StudioArtifact.ONNX_MODEL ? ""
                : TuiScreens.load(console, "Read destination version", () -> Artifacts.versionToken(path));
        if (version == null || !confirmReplacement(console, path))
            throw new IllegalArgumentException("Choose a new file or confirm replacement.");
        return version;
    }

    static boolean confirmReplacement(TuiConsole console, Path destination) throws IOException {
        SnapshotFiles.requireReplaceable(destination);
        return "Replace existing file".equals(TuiScreens.choose(console, "Replace " + destination.toAbsolutePath().normalize() + "?",
                List.of("Back", "Replace existing file"), action -> action));
    }

    private static Path choose(TuiConsole console, String initial, boolean save, boolean experiments,
                               StudioArtifact kind, FileBrowser.DataFiles dataFiles, boolean importOnnx) throws IOException {
        Path working = Path.of(".").toAbsolutePath().normalize();
        Path requested = initial.isBlank() ? null : Path.of(initial).toAbsolutePath().normalize();
        Path start = TuiScreens.load(console, "Find starting directory", () -> {
            Path parent = requested == null ? null : requested.getParent();
            if (kind != null || importOnnx || dataFiles.filtered()) {
                if (readableDirectory(requested)) return requested;
                if (readableDirectory(parent)) return parent;
            }
            Path last = console.browserDirectory();
            if (readableDirectory(last)) return last;
            if (readableDirectory(requested)) return requested;
            return readableDirectory(parent) ? parent : working;
        });
        if (start == null) return null;
        Path directory = start;
        for (;;) {
            FileBrowser.Listing listing;
            try {
                Path current = directory;
                listing = TuiScreens.load(console, "Read directory " + current,
                        () -> FileBrowser.readDirectory(current, save, experiments, kind, dataFiles, importOnnx));
            } catch (IOException | IllegalArgumentException failure) {
                TuiScreens.text(console, "Cannot read directory", List.of(TuiView.diagnostic(failure)));
                String next = TuiScreens.prompt(console, "Directory or exact file path", directory.toString(), false);
                if (next == null) return null;
                var location = location(console, resolve(directory, next));
                if (location == null) return null;
                if (!location.folder()) return location.path();
                directory = location.path();
                continue;
            }
            if (listing == null) return null;
            console.rememberBrowserDirectory(listing.directory());
            Path selection = requested != null && directory.equals(requested.getParent()) ? requested : null;
            FileBrowser.Entry entry = select(console, new FileBrowser(listing, selection), save);
            if (entry == null) return null;
            switch (entry.action()) {
                case PARENT -> directory = entry.path();
                case EXPERIMENT -> { return importOnnx ? entry.path().resolve(Experiment.FILE) : entry.path(); }
                case ENTRY -> { if (entry.directory()) directory = entry.path(); else return entry.path(); }
                case TYPE_PATH -> {
                    String next = TuiScreens.prompt(console, "Directory or exact file path", directory.toString(), false);
                    if (next == null) continue;
                    var location = location(console, resolve(directory, next));
                    if (location == null) continue;
                    if (location.folder()) directory = location.path();
                    else return location.path();
                }
                case NEW_FILE -> {
                    String name = TuiScreens.prompt(console, "New destination filename (no file is created yet)", "", false);
                    if (name != null) {
                        var location = location(console, resolve(directory, name));
                        if (location != null) return location.path();
                    }
                }
            }
        }
    }

    private static boolean readableDirectory(Path path) {
        return path != null && Files.isDirectory(path) && Files.isReadable(path);
    }

    private static Location location(TuiConsole console, Path path) throws IOException {
        var location = TuiScreens.load(console, "Read location", () -> {
            if (Files.isDirectory(path)) return new Location(path, path);
            Path parent = path.getParent();
            return new Location(path, readableDirectory(parent) ? parent : null);
        });
        if (location != null && !location.folder() && location.directory() != null)
            console.rememberBrowserDirectory(location.directory());
        return location;
    }

    private static Path resolve(Path directory, String value) {
        if (value.isBlank()) throw new IllegalArgumentException("Path must not be empty");
        Path path = Path.of(value);
        return (path.isAbsolute() ? path : directory.resolve(path)).normalize();
    }

    private static FileBrowser.Entry select(TuiConsole console, FileBrowser browser, boolean save) throws IOException {
        var previous = console.setDetails(new StudioWorkspace.Details(browser::details));
        try {
            for (;;) {
                var size = console.size();
                console.render(browser.frame(size.getColumns(), size.getRows(), save), browser.cursor(size.getColumns(), size.getRows()));
                var key = TuiScreens.read(console, 100);
                if (key.kind() == TuiConsole.Kind.EOF) return null;
                if (browser.filtering()) {
                    browser.handleFilter(key, browser.pageHeight(size.getColumns(), size.getRows()));
                    continue;
                }
                if (TuiScreens.back(key)) return null;
                if (key.kind() == TuiConsole.Kind.ENTER && browser.selected() != null) return browser.selected();
                if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                    browser.beginFilter();
                } else browser.handle(key, browser.pageHeight(size.getColumns(), size.getRows()));
            }
        } finally { console.setDetails(previous); }
    }
}
