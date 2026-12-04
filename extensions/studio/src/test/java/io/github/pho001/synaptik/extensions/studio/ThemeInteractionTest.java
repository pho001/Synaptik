package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(10)
class ThemeInteractionTest {
    private static final String F7 = "\033[18~";
    @TempDir Path directory;
    private TuiTheme.Preset original;
    @BeforeEach void rememberTheme() { original = TuiTheme.current(); TuiTheme.select(TuiTheme.Preset.MIDNIGHT); }
    @AfterEach void restoreTheme() { TuiTheme.select(original); }

    @Test void applyingFromDetailsPreservesFormDraftFocusHandlersAndUsesNewColorsInExistingShortcuts() throws Exception {
        Path file = directory.resolve("settings/tui.properties");
        try (var io = new TerminalIo(new TuiSettings(file, Map.of()))) {
            var form = new TuiForm("train", CliOptions.parse("train", "--model", "draft.model", "--data", "data", "--epochs", "4"));
            var editor = new ConfigurationEditor(form);
            var details = new StudioWorkspace.Details(editor::details);
            io.workspace.setDetails(details);
            io.workspace.focus(StudioWorkspace.Focus.DETAILS);
            var actions = new AtomicInteger();
            TuiConsole.Actions handler = actions::incrementAndGet;
            io.console.setActions(handler);
            var size = io.console.size();
            var shortcuts = editor.frame(size.getColumns(), size.getRows(), "").shortcuts();
            var previousFooter = shortcuts.footer(160, true);
            io.console.render(editor.frame(size.getColumns(), size.getRows(), ""), editor.cursor(size.getColumns(), size.getRows()));
            io.send(F7 + "3\r");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(TuiTheme.Preset.PAPER, TuiTheme.current());
            assertEquals(TuiTheme.Preset.PAPER, new TuiSettings(file, Map.of()).load().theme());
            assertEquals("draft.model", form.fieldValue("model"));
            assertEquals("model", editor.selectedName());
            assertEquals(StudioWorkspace.Focus.DETAILS, io.workspace.focus());
            assertSame(details, io.workspace.setDetails(details));
            assertSame(handler, io.console.setActions(handler));
            assertEquals(0, actions.get());
            var newFooter = shortcuts.footer(160, true);
            assertNotEquals(previousFooter.styleAt(1), newFooter.styleAt(1), "static shortcut metadata must be recolored too");
            assertEquals(TuiTheme.keyStyle("Enter", "review/open"), newFooter.styleAt(1));
            io.console.render(editor.frame(size.getColumns(), size.getRows(), ""), null);
            assertTrue(io.output().contains("[F7] Paper"));
            io.workspace.focus(StudioWorkspace.Focus.CONTENT);
            io.send("z");
            assertEquals('z', io.console.readKey(500).character(), "appearance must not swallow the next field input");
        }
    }

    @Test void cancellationRestoresTheOriginalPresetAndNeverWritesAndF7IsAvailableFromHelp() throws Exception {
        Path file = directory.resolve("tui.properties");
        try (var io = new TerminalIo(new TuiSettings(file, Map.of()))) {
            io.render();
            io.send(F7 + "3\033z");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.current());
            assertFalse(Files.exists(file));
            assertEquals('z', io.console.readKey(500).character());
            io.send("\033OP" + F7 + "4" + F7);
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertTrue(io.output().contains("KEYBOARD SHORTCUTS"));
            assertTrue(io.output().contains("APPEARANCE / Theme"));
            assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.current());
            assertFalse(Files.exists(file));
        }
    }

    @Test void saveFailureIsVisibleAndCancelKeepsThePreviousSavedChoice() throws Exception {
        Path blocked = Files.createDirectory(directory.resolve("settings"));
        Path existing = Files.writeString(blocked.resolve("keep"), "unchanged");
        try (var io = new TerminalIo(new TuiSettings(blocked, Map.of()))) {
            io.render();
            var result = io.readAsync();
            io.send(F7 + "3\r");
            io.await("Theme was not saved");
            assertEquals(TuiTheme.Preset.PAPER, TuiTheme.current(), "failed saving leaves its preview visible");
            io.terminal.setSize(Size.of(55, 16));
            io.send("\033");
            assertEquals(TuiConsole.Kind.TIMEOUT, result.get(3, TimeUnit.SECONDS).kind());
            assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.current());
            assertEquals("unchanged", Files.readString(existing));
        }
    }

    @Test void interruptAndEofRestoreAppearanceAndPropagateWithoutTriggeringWorkflowActions() throws Exception {
        for (boolean interrupt : List.of(false, true)) {
            try (var io = new TerminalIo(new TuiSettings(directory.resolve("prefs"), Map.of()))) {
                TuiConsole.Actions actions = () -> fail("Appearance must not invoke run actions");
                io.console.setActions(actions);
                io.render();
                io.send(F7 + "2" + (interrupt ? "\003" : "\004"));
                if (interrupt) assertThrows(TuiScreens.Interrupted.class, () -> io.console.readKey(500));
                else {
                    assertEquals(TuiConsole.Kind.EOF, io.console.readKey(500).kind());
                }
                assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.current());
                assertSame(actions, io.console.setActions(null));
            }
        }
    }

    @Test void everyPresetAndFooterFitsTinyViewportsAndMonochromeIsExplicit() {
        var settings = new TuiSettings(directory.resolve("tui.properties"), Map.of("SYNAPTIK_THEME", "midnight"));
        for (var preset : TuiTheme.Preset.values()) {
            TuiTheme.select(preset);
            for (int width : new int[]{0, 1, 2, 10, 35, 55, 80, 160})
                for (int height : new int[]{0, 1, 2, 3, 5, 10, 16, 40}) {
                    var frame = ThemeScreen.frame(preset, settings, true, "bad\033[2J\u202e", width, height);
                    assertEquals(height, frame.lines().size());
                    for (var row : frame.lines()) {
                        assertTrue(row.columnLength() <= Math.max(0, width - 1));
                        assertFalse(row.toString().contains("\033"));
                        assertFalse(row.toString().contains("\u202e"));
                    }
                    assertTrue(frame.shortcuts().footer(Math.max(0, width - 1), false).columnLength() <= Math.max(0, width - 1));
                }
        }
        assertTrue(String.join("\n", ThemeScreen.frame(TuiTheme.current(), settings, true, "", 160, 40).lines()).contains("Colors are disabled"));
    }

    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final ExternalTerminal terminal;
        final TuiConsole console;
        final StudioWorkspace workspace;
        Thread reader;
        TerminalIo(TuiSettings settings) throws IOException {
            terminal = new ExternalTerminal("theme-interaction-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(140, 28));
            console = TuiConsole.acquire(terminal, settings);
            var navigation = new TuiNavigation();
            workspace = new StudioWorkspace(navigation);
            console.setWorkspace(workspace);
        }
        void render() {
            var size = console.size();
            console.render(TuiView.page(List.of("MODEL", "> preserved field"), TuiShortcuts.of("Tab field"), "", 0, size.getColumns(), size.getRows()), null);
        }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        CompletableFuture<TuiConsole.Key> readAsync() {
            var result = new CompletableFuture<TuiConsole.Key>();
            reader = Thread.ofPlatform().start(() -> {
                try { result.complete(console.readKey(500)); }
                catch (Throwable failure) { result.completeExceptionally(failure); }
            });
            return result;
        }
        void await(String text) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (!output().contains(text)) {
                if (System.nanoTime() > deadline) fail("Missing: " + text + "\n" + output());
                Thread.sleep(5);
            }
        }
        @Override public void close() throws IOException {
            if (reader != null && reader.isAlive()) {
                send("\003");
                try { reader.join(1000); }
                catch (InterruptedException failure) { Thread.currentThread().interrupt(); throw new IOException(failure); }
            }
            console.close(); keys.close();
        }
    }
}
