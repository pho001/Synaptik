package io.github.pho001.synaptik.extensions.studio;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.jline.utils.ScreenTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Real input decoder and browser loop: filtering must be visible before any Enter key. */
@Timeout(20)
class FileBrowserInteractionTest {
    @TempDir Path directory;

    @Test void typingUpdatesVisibleFilesAndFirstEnterOnlyAcceptsTheFilter() throws Exception {
        var wanted = Files.createFile(directory.resolve("mnist-cnn-ready.synmodel"));
        Files.createFile(directory.resolve("mnist-other.synmodel"));
        Files.createFile(directory.resolve("notes.txt"));
        var virtual = ScreenTerminal.withTerminal("browser-live-filter", "xterm-256color", 150, 30);
        var result = new CompletableFuture<Path>();
        Thread worker = Thread.ofPlatform().name("browser-test-ui").start(() -> {
            try (var console = TuiConsole.acquire(virtual.terminal())) {
                console.setWorkspace(new StudioWorkspace(new TuiNavigation()));
                result.complete(TuiFiles.choose(console, directory.toString(), false));
            } catch (Throwable failure) { result.completeExceptionally(failure); }
        });
        try {
            await(virtual.screen(), "OPEN / ");
            send(virtual, "/");
            await(virtual.screen(), "Filter: ");
            send(virtual, "mnist");
            String matching = await(virtual.screen(), "filter: mnist");
            assertTrue(matching.contains("mnist-cnn-ready.synmodel"));
            assertTrue(matching.contains("mnist-other.synmodel"));
            assertFalse(matching.contains("notes.txt"));
            assertFalse(result.isDone());
            send(virtual, "-cnn");
            String narrowed = await(virtual.screen(), "filter: mnist-cnn");
            assertTrue(narrowed.contains("mnist-cnn-ready.synmodel"));
            assertFalse(narrowed.contains("mnist-other.synmodel"));
            send(virtual, "\r");
            await(virtual.screen(), "[Enter] open/select");
            assertFalse(result.isDone(), "accepting the filter must not also open the selected file");
            send(virtual, "\r");
            assertEquals(wanted.toRealPath(), result.get(5, TimeUnit.SECONDS));
        } finally {
            if (!result.isDone()) send(virtual, "\033\033");
            worker.join(5000);
            if (worker.isAlive()) {
                virtual.terminal().close();
                worker.join(5000);
            }
            assertFalse(worker.isAlive(), "browser must release the terminal on exit");
        }
    }

    @Test void lastVisitedDirectoryWinsOverTheSuggestedFileAndSurvivesRestart() throws Exception {
        var model = Files.createFile(directory.resolve("model.synmodel"));
        var data = Files.createDirectory(directory.resolve("data")).toRealPath();
        var wanted = Files.createFile(data.resolve("words.tsv"));
        Path preferences = directory.resolve("settings/tui.properties");
        var settings = new TuiSettings(preferences, Map.of());
        settings.saveBrowserDirectory(directory.resolve("removed"));
        var virtual = ScreenTerminal.withTerminal("browser-directory", "xterm-256color", 210, 30);
        var result = new CompletableFuture<Path>();
        Thread worker = Thread.ofPlatform().name("browser-test-ui").start(() -> {
            try (var console = TuiConsole.acquire(virtual.terminal(), settings)) {
                console.setWorkspace(new StudioWorkspace(new TuiNavigation()));
                assertNull(TuiFiles.choose(console, model.toString(), false));
                result.complete(TuiFiles.choose(console, model.toString(), true));
            } catch (Throwable failure) { result.completeExceptionally(failure); }
        });
        try {
            await(virtual.screen(), "> model.synmodel");
            send(virtual, "/data\r\r");
            await(virtual.screen(), "OPEN / " + data);
            send(virtual, "q");
            await(virtual.screen(), "SAVE LOCATION / " + data);
            send(virtual, "/words.tsv\r\r");
            assertEquals(wanted, result.get(5, TimeUnit.SECONDS));
        } finally {
            if (!result.isDone()) send(virtual, "\033\033");
            worker.join(5000);
            if (worker.isAlive()) {
                virtual.terminal().close();
                worker.join(5000);
            }
            assertFalse(worker.isAlive(), "browser must release the terminal on exit");
        }
        assertEquals(data, new TuiSettings(preferences, Map.of()).loadBrowserDirectory());
    }

    private static void send(ScreenTerminal.VirtualTerminal virtual, String value) throws Exception {
        virtual.terminal().processInputBytes(value.getBytes(StandardCharsets.UTF_8));
    }
    private static String await(ScreenTerminal screen, String expected) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        String text = "";
        while (System.nanoTime() < deadline) {
            long[] cells = new long[screen.getColumns() * screen.getRows()];
            screen.dump(cells, null);
            var body = new StringBuilder();
            for (long cell : cells) body.appendCodePoint(ScreenTerminal.cellCodePoint(cell));
            text = body.toString();
            if (text.contains(expected)) return text;
            Thread.sleep(10);
        }
        throw new AssertionError("Expected browser frame: " + expected + "\n" + text);
    }
}
