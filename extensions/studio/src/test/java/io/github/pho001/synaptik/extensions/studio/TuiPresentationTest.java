package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(15)
class TuiPresentationTest {
    private static final TuiShortcuts KEYS = TuiShortcuts.of(
            "Esc back", "Enter details", "g dive", "Tab/S-Tab select", "j find", "s state",
            "d direction", "w references", "Arrows pan", "PgUp/PgDn page", "Home/End edges");

    @Test void narrowStripsKeepHelpReachableAndNeverExceedThePhysicalWrapColumn() {
        for (boolean actions : List.of(false, true)) {
            for (int width = 0; width <= 200; width++) {
                var footer = KEYS.footer(width, actions);
                assertTrue(footer.columnLength() <= width, "footer exceeds " + width + " cells");
                if (width >= 4) assertTrue(footer.toString().contains("F1"), "narrow view lost access to help");
            }
        }
        String narrow = KEYS.footer(55, true).toString();
        assertTrue(narrow.contains("[F4] Actions"));
        assertTrue(narrow.contains("Help +"), "hidden actions must be disclosed, not silently clipped");
    }

    @Test void attributedDataStaysSafeAndSelectedRowsRemainDistinctAfterHorizontalPanning() throws Exception {
        var frame = TuiView.page(List.of("MODEL \033[2J\u202e", "> selected 界 data"), KEYS,
                "Ready", 0, 2, 18, 5);
        assertNotEquals(frame.lines().get(0).styleAt(0), frame.lines().get(1).styleAt(0));
        for (var line : frame.lines()) {
            assertTrue(line.columnLength() <= 17);
            assertFalse(line.toString().contains("\033"));
            assertFalse(line.toString().contains("\u202e"));
        }
        try (var io = new TerminalIo(55, 10)) {
            assertFalse(TuiTheme.colorEnabled(io.terminal, Map.of("NO_COLOR", "")));
            assertFalse(TuiTheme.colorEnabled(io.terminal, Map.of("NO_COLOR", "1")));
        }
    }

    @Test void fullHelpRevealsOffStripActionsWithoutEatingNextInputOrControlC() throws Exception {
        try (var io = new TerminalIo(32, 8)) {
            io.console.render(TuiView.page(List.of("MODEL", "> selected block"), KEYS, "", 0, 32, 8), null);
            io.send("\033OP\033[F\033z");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertTrue(io.output().contains("KEYBOARD SHORTCUTS"));
            assertTrue(io.output().contains("[Home/End] edges"), "F1 and End must reveal the last hidden shortcut");
            assertEquals('z', io.console.readKey(500).character(), "closing help must not consume the following input");
            io.send("\033[11~\003");
            assertEquals(TuiConsole.Kind.INTERRUPT, io.console.readKey(500).kind(), "Ctrl-C must reach the owning workflow");
        }
    }

    @Test void actionsAreAvailableFromHelpAndRemainAvailableAfterTheChosenActionReturns() throws Exception {
        try (var io = new TerminalIo(72, 12)) {
            var selected = new AtomicReference<String>();
            io.console.setActions(() -> selected.set(TuiScreens.choose(io.console, "TRAINING ACTIONS",
                    List.of("Pause current run", "Continue paused run"), item -> item)));
            var frame = TuiView.page(List.of("MODEL", "> attention"), KEYS, "", 0, 72, 12);
            io.console.render(frame, null);
            io.send("\033OP\033OS\033[B\r");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals("Continue paused run", selected.get());
            assertTrue(io.output().contains("TRAINING ACTIONS"));
            io.console.render(frame, null);
            io.send("\033[14~\r");
            io.console.readKey(500);
            assertEquals("Pause current run", selected.get(), "returning from a menu must restore the context action handler");
        }
    }

    @Test void coloredFramesPreserveUtf8DiagramBordersAndShortcutSeparators() throws Exception {
        String unicode = "┌──┐ │NN│ └──┘ 界 a\u0301 😀";
        var styled = new org.jline.utils.AttributedString(unicode, TuiTheme.style(TuiTheme.Role.ACCENT));
        var decoded = org.jline.utils.AttributedString.fromAnsi(TuiTheme.ansi(styled));
        assertEquals(unicode, decoded.toString());
        assertEquals(styled.styleAt(0), decoded.styleAt(0), "preserve colors as well as text, even under NO_COLOR in the test environment");
        try (var io = new TerminalIo(72, 12)) {
            io.console.render(TuiView.page(List.of("DIAGRAM", "┌──┐", "│NN│", "└──┘"),
                    KEYS, "", 0, 72, 12), null);
            String output = io.output();
            assertTrue(output.contains("┌──┐"));
            assertTrue(output.contains("│NN│"));
            assertTrue(output.contains("└──┘"));
            assertTrue(output.contains(" │ "));
        }
    }

    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final ExternalTerminal terminal;
        final TuiConsole console;

        TerminalIo(int columns, int rows) throws IOException {
            terminal = new ExternalTerminal("presentation-test", "xterm-256color",
                    new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(new Size(columns, rows));
            console = TuiConsole.acquire(terminal);
        }

        void send(String value) throws IOException {
            keys.write(value.getBytes(StandardCharsets.UTF_8));
            keys.flush();
        }

        String output() { return bytes.toString(StandardCharsets.UTF_8); }

        @Override public void close() throws IOException {
            console.close();
            keys.close();
        }
    }
}
