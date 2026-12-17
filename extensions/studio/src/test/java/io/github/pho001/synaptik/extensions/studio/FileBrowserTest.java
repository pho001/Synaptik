package io.github.pho001.synaptik.extensions.studio;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class FileBrowserTest {
    @TempDir Path directory;

    @Test void onlyTheModelSourcePickerIncludesOnnxInTheCombinedFilter() throws Exception {
        Files.createFile(directory.resolve("external.ONNX"));
        Files.createFile(directory.resolve("saved.synmodel"));
        var nativeOnly = FileBrowser.readDirectory(directory, false, true);
        var sources = FileBrowser.readDirectory(directory, false, true, null, FileBrowser.DataFiles.PREPARED, true);
        assertEquals(List.of("saved.synmodel"), nativeOnly.entries().stream().filter(entry -> !entry.directory())
                .map(FileBrowser.Entry::label).toList());
        assertEquals(List.of("external.ONNX", "saved.synmodel"), sources.entries().stream().filter(entry -> !entry.directory())
                .map(FileBrowser.Entry::label).toList());
        assertTrue(new FileBrowser(sources, null).frame(80, 14, false).lines().get(1).toString().contains("ONNX .onnx"));
    }

    @Test void fileBrowserDistinguishesModelsSnapshotsAndTrainingData() throws Exception {
        var model = directory.resolve("network.synmodel");
        io.github.pho001.synaptik.artifact.Artifacts.save(model, ExperimentFixture.model());
        var snapshot = directory.resolve("epoch-0010.synmodel");
        Path fixtures = Files.createDirectory(directory.resolve("fixtures"));
        Files.copy(ExperimentFixture.checkpoint(fixtures), snapshot);
        var batches = Files.createFile(directory.resolve("training.SYNBATCHES"));
        Files.createFile(directory.resolve("validation.synbatch"));
        Files.createFile(directory.resolve("pipeline.properties"));
        Files.createFile(directory.resolve("words.tsv"));
        Files.createFile(directory.resolve("words.vocabulary.tsv"));
        Files.createFile(directory.resolve("numeric.properties"));
        Files.writeString(directory.resolve("older.run"), "snapshot");
        Files.createDirectory(directory.resolve("subfolder.synbatch"));
        var models = FileBrowser.readDirectory(directory, false, false, StudioArtifact.MODEL_FILE);
        assertEquals(List.of("epoch-0010.synmodel", "network.synmodel"), models.entries().stream().filter(entry -> !entry.directory())
                .map(entry -> entry.path().getFileName().toString()).toList());
        assertTrue(models.entries().stream().anyMatch(entry -> entry.label().equals("[dir] subfolder.synbatch")));
        assertFalse(new FileBrowser(models, model).frame(80, 20, false).lines().stream()
                .anyMatch(line -> line.toString().contains("Model .synmodel")));
        var snapshots = FileBrowser.readDirectory(directory, false, false, StudioArtifact.TRAINING_SNAPSHOT);
        assertEquals(List.of("epoch-0010.synmodel"), snapshots.entries().stream().filter(entry -> !entry.directory())
                .map(entry -> entry.path().getFileName().toString()).toList());
        var combined = FileBrowser.readDirectory(directory, false, true);
        assertEquals(List.of("epoch-0010.synmodel", "network.synmodel"), combined.entries().stream().filter(entry -> !entry.directory())
                .map(entry -> entry.path().getFileName().toString()).toList());
        assertEquals("Model .synmodel", new FileBrowser(combined, model).frame(80, 20, false).lines().get(1).toString());
        var listing = FileBrowser.readDirectory(directory, false);
        assertEquals(List.of("pipeline.properties", "training.SYNBATCHES", "validation.synbatch"),
                listing.entries().stream().filter(FileBrowser.Entry::data).map(FileBrowser.Entry::label).toList());
        var files = List.of(model, snapshot, batches);
        var roles = List.of(TuiTheme.Role.MODEL_FILE, TuiTheme.Role.MODEL_FILE, TuiTheme.Role.TRAINING_DATA);
        for (var selected : files) {
            var browser = new FileBrowser(listing, selected);
            var lines = browser.frame(80, 20, false).lines();
            var legend = lines.get(1);
            assertEquals("Model .synmodel  ·  Training data", legend.toString());
            var names = List.of("Model", "Model", "Training data");
            for (int i = 0; i < files.size(); i++) {
                var file = files.get(i);
                var label = (file.equals(selected) ? "> " : "  ") + file.getFileName();
                var line = lines.stream().filter(row -> row.toString().stripTrailing().equals(label)).findFirst().orElseThrow();
                assertEquals(file.equals(selected) ? TuiTheme.selected(roles.get(i)) : TuiTheme.style(roles.get(i)),
                        line.styleAt(2));
                assertEquals(TuiTheme.style(roles.get(i)), legend.styleAt(legend.toString().indexOf(names.get(i))));
            }
            browser.beginFilter();
            assertEquals("Model .synmodel  ·  Training data", browser.frame(40, 20, false).lines().get(2).toString());
            assertEquals(1, browser.cursor(30, 20).row());
        }
        var pipeline = FileBrowser.readDirectory(directory, false, false, null, FileBrowser.DataFiles.PIPELINE);
        assertTrue(pipeline.entries().stream().filter(FileBrowser.Entry::data).anyMatch(entry -> entry.label().equals("numeric.properties")));
        var text = FileBrowser.readDirectory(directory, false, false, null, FileBrowser.DataFiles.TEXT);
        assertTrue(text.entries().stream().filter(FileBrowser.Entry::data).anyMatch(entry -> entry.label().equals("words.tsv")));
        assertFalse(text.entries().stream().filter(FileBrowser.Entry::data).anyMatch(entry -> entry.label().equals("words.vocabulary.tsv")));
    }

    @Test void listingSortsDirectoriesFirstAndSearchPreservesMatchingSelection() throws Exception {
        Files.writeString(directory.resolve("z.model"), "hello");
        var selected = Files.writeString(directory.resolve("a.MODEL"), "state");
        Files.createDirectory(directory.resolve("B"));
        Files.createDirectory(directory.resolve("a"));
        var browser = new FileBrowser(FileBrowser.readDirectory(directory, false), selected);
        assertEquals(List.of("a", "B", "a.MODEL", "z.model"), browser.visible().stream()
                .filter(entry -> entry.action() == FileBrowser.Action.ENTRY).map(entry -> entry.path().getFileName().toString()).toList());
        assertEquals(selected.getFileName(), browser.selected().path().getFileName());
        browser.search("MODEL");
        assertEquals(2, browser.visible().size());
        assertEquals(selected.getFileName(), browser.selected().path().getFileName());
        browser.search("absent");
        assertNull(browser.selected());
        assertTrue(String.join("\n", browser.frame(100, 20, false).lines()).contains("No matching entries"));
        browser.search("");
        assertFalse(browser.visible().isEmpty());
    }

    @Test void fileMetadataIsDetachedAndBrowsingSaveLocationsCreatesNothing() throws Exception {
        var file = Files.writeString(directory.resolve("weights.model"), "12345");
        var listing = FileBrowser.readDirectory(directory, true);
        var browser = new FileBrowser(listing, file);
        assertTrue(browser.details().lines().contains("Size: 5 bytes"));
        Files.delete(file);
        // Rendering/selection uses the snapshot even after its source disappears.
        assertTrue(browser.details().lines().contains("Size: 5 bytes"));
        assertTrue(String.join("\n", browser.frame(100, 20, true).lines()).contains("weights.model"));
        assertTrue(listing.entries().stream().anyMatch(entry -> entry.action() == FileBrowser.Action.NEW_FILE));
        assertFalse(FileBrowser.readDirectory(directory, false).entries().stream().anyMatch(entry -> entry.action() == FileBrowser.Action.NEW_FILE));
        try (var files = Files.list(directory)) { assertEquals(0, files.count()); }
    }

    @Test void directorySymlinksRemainNavigableAndBrokenLinksRemainVisible() throws Exception {
        var folder = Files.createDirectory(directory.resolve("target"));
        Files.createSymbolicLink(directory.resolve("linked"), folder);
        Files.createSymbolicLink(directory.resolve("broken"), directory.resolve("missing"));
        var listing = FileBrowser.readDirectory(directory, false);
        var link = listing.entries().stream().filter(entry -> entry.path().getFileName().toString().equals("linked")).findFirst().orElseThrow();
        var broken = listing.entries().stream().filter(entry -> entry.path().getFileName().toString().equals("broken")).findFirst().orElseThrow();
        assertTrue(link.directory());
        assertTrue(link.kind().contains("Symbolic link"));
        assertFalse(broken.directory());
        assertTrue(broken.kind().contains("unavailable target"));
        assertEquals(folder.toRealPath(), FileBrowser.readDirectory(link.path(), false).directory());
    }

    @Test void pagingAndUnicodeFilenamesStayWithinTheViewport() throws Exception {
        for (int i = 0; i < 120; i++) Files.createFile(directory.resolve("model-" + i));
        var file = Files.createFile(directory.resolve("界a\u0301\033[2J\u202e.model"));
        var browser = new FileBrowser(FileBrowser.readDirectory(directory, false), file);
        browser.search("界");
        for (int columns : new int[]{1, 3, 10, 30, 80, 160}) {
            for (int rows : new int[]{1, 2, 3, 4, 10, 24}) {
                for (var line : browser.frame(columns, rows, false).lines()) {
                    assertTrue(line.columnLength() <= columns - 1);
                    assertFalse(line.toString().contains("\033"));
                    assertFalse(line.toString().contains("\u202e"));
                }
            }
        }
        browser.search("model-");
        browser.handle(new TuiConsole.Key(TuiConsole.Kind.END, 0), 5);
        assertTrue(String.join("\n", browser.frame(80, 10, false).lines()).contains(browser.selected().path().getFileName().toString()));
        browser.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 5);
        assertEquals(browser.visible().getFirst(), browser.selected());
    }

    @Test void liveFilterUpdatesBeforeEnterAndEscapeRestoresThePreviousFilterAndSelection() throws Exception {
        Files.createFile(directory.resolve("mnist-cnn-ready.synmodel"));
        var selected = Files.createFile(directory.resolve("mnist-other.synmodel"));
        Files.createFile(directory.resolve("notes.txt"));
        var browser = new FileBrowser(FileBrowser.readDirectory(directory, false), selected);
        browser.search("mnist");
        browser.beginFilter();
        type(browser, "-cnn");
        assertTrue(browser.filtering());
        assertEquals(List.of("mnist-cnn-ready.synmodel"), browser.visible().stream().map(entry -> entry.path().getFileName().toString()).toList());
        type(browser, "q"); // q is input while filtering, not a browser cancel key.
        assertTrue(browser.visible().isEmpty());
        browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.BACKSPACE, 0), 10);
        assertEquals(1, browser.visible().size());
        browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.ESCAPE, 0), 10);
        assertFalse(browser.filtering());
        assertEquals("mnist", browser.query());
        assertEquals(selected.toRealPath(), browser.selected().path());
        browser.beginFilter();
        browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 21), 10);
        assertEquals(browser.listing().entries(), browser.visible());
        type(browser, "notes");
        browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.ENTER, 0), 10);
        assertFalse(browser.filtering());
        assertEquals("notes", browser.query());
        assertEquals("notes.txt", browser.selected().path().getFileName().toString());
    }

    @Test void editingFilterKeepsUnicodeCursorAndResultsBoundedAfterPanningAndResize() throws Exception {
        Files.createFile(directory.resolve("界😀-model.synmodel"));
        var browser = new FileBrowser(FileBrowser.readDirectory(directory, false), null);
        browser.handle(new TuiConsole.Key(TuiConsole.Kind.RIGHT, 0), 5);
        browser.beginFilter();
        type(browser, "界😀");
        assertEquals(1, browser.visible().size());
        browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.BACKSPACE, 0), 5);
        assertEquals("界", browser.query());
        for (int columns : new int[]{0, 1, 3, 9, 10, 15, 80}) for (int rows : new int[]{0, 1, 3, 4, 5, 10}) {
            var frame = browser.frame(columns, rows, false);
            assertEquals(rows, frame.lines().size());
            for (var line : frame.lines()) assertTrue(line.columnLength() <= Math.max(0, columns - 1));
            var cursor = browser.cursor(columns, rows);
            if (cursor != null) {
                assertEquals(1, cursor.row());
                assertTrue(cursor.column() >= 0 && cursor.column() < columns - 1);
            }
        }
        assertTrue(String.join("\n", browser.frame(80, 10, false).lines()).contains("Filter: 界"));
    }

    private static void type(FileBrowser browser, String value) {
        value.codePoints().forEach(cp -> browser.handleFilter(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, cp), 10));
    }
}
