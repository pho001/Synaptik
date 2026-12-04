package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(10)
class StudioInteractionTest {
    @Test void leftReachesNavigationAtTheTextBoundaryWithoutConsumingEditsAndRightReturnsToContent() throws Exception {
        for (int columns : new int[]{45, 140}) {
            var navigation = new TuiNavigation();
            try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION);
                 var io = new TerminalIo(navigation)) {
                io.terminal.setSize(Size.of(columns, 28)); io.workspace.enableNavigation(() -> "test");
                io.workspace.destination(TuiNavigation.Section.TRAINING);
                var form = new TuiForm("train"); form.value("epochs", "\u0301");
                var editor = new ConfigurationEditor(form); editor.select(ConfigurationEditor.Section.OPTIONS);
                assertEquals("epochs", editor.selectedName());
                assertEquals(0, form.cursorCells("epochs"), "A combining mark occupies no cells but still has an editable cursor");
                var size = io.console.size(); var frame = editor.frame(size.getColumns(), size.getRows(), "");
                io.console.render(frame, editor.cursor(size.getColumns(), size.getRows()));
                io.send("\033[D"); var local = io.console.readKey(500);
                assertEquals(TuiConsole.Kind.LEFT, local.kind()); editor.handle(local, 20);
                assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
                io.console.render(editor.frame(size.getColumns(), size.getRows(), ""), editor.cursor(size.getColumns(), size.getRows()));
                io.send("\033[D"); assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
                assertEquals(StudioWorkspace.Focus.NAVIGATION, io.workspace.focus());
                io.send("x\033[C"); assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
                assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
                assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
                assertEquals("\u0301", form.fieldValue("epochs"));
                assertSame(location.location(), navigation.current());
            }
        }
    }

    @Test void aNestedPromptDoesNotInheritTheParentArrowNavigationAndDetailsStillFoldLocally() throws Exception {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION);
             var io = new TerminalIo(navigation)) {
            io.workspace.enableNavigation(() -> "test");
            var frame = TuiView.page(List.of("Parent"), TuiShortcuts.of("Enter open"), "", 0, 100, 20).withNavigationLeft(true);
            io.console.render(frame, null);
            io.console.render(TuiView.page(List.of("Nested prompt"), TuiShortcuts.of("Left edit"), "", 0, 100, 20), null);
            io.send("\033[D"); assertEquals(TuiConsole.Kind.LEFT, io.console.readKey(500).kind());
            assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
            var content = new InspectorContent.Builder().section("Attributes", List.of(new InspectorContent.Field("Width", "8"))).build();
            io.console.setDetails(new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("test", "Details", content)));
            io.workspace.focus(StudioWorkspace.Focus.DETAILS); io.console.render(frame, null);
            io.send("\033[D"); assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            io.console.render(frame, null);
            assertEquals(StudioWorkspace.Focus.DETAILS, io.workspace.focus());
            assertTrue(io.output().contains("▸ Attributes"));
            io.send("\033[D"); assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
            io.send("\033[D"); assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(StudioWorkspace.Focus.NAVIGATION, io.workspace.focus());
            assertSame(location.location(), navigation.current());
        }
    }

    @Test void focusedDetailsConsumeScrollAndTypingWithoutEditingTheUnderlyingForm() throws Exception {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION);
             var io = new TerminalIo(navigation)) {
            io.render();
            io.send("\033[17~\033[6~abc\033[17~z");
            for (int i = 0; i < 6; i++) assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals('z', io.console.readKey(500).character());
            assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
            assertSame(location.location(), navigation.current());
        }
    }

    @Test void helpAndContextActionsAreVisibleFromDetailsAndRestorePanelFocus() throws Exception {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONTENT);
             var io = new TerminalIo(navigation)) {
            io.render();
            io.workspace.focus(StudioWorkspace.Focus.DETAILS);
            io.send("\033OP\033[F\033z");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(StudioWorkspace.Focus.DETAILS, io.workspace.focus());
            assertTrue(io.output().contains("KEYBOARD SHORTCUTS"));
            assertTrue(io.output().contains("[F6] panels"));
            // Details consumes the next character, not the help dialog.
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            io.console.setActions(() -> {
                assertEquals(StudioWorkspace.Focus.CONTENT, io.workspace.focus());
                TuiScreens.text(io.console, "CONTEXT ACTION", List.of("Visible action content"));
            });
            io.send("\033OSq");
            assertEquals(TuiConsole.Kind.TIMEOUT, io.console.readKey(500).kind());
            assertEquals(StudioWorkspace.Focus.DETAILS, io.workspace.focus());
            assertTrue(io.output().contains("CONTEXT ACTION"));
            assertSame(location.location(), navigation.current());
        }
    }

    @Test void resizeRecomputesTheVirtualViewportAndCtrlCStillReachesTheOwner() throws Exception {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONTENT);
             var io = new TerminalIo(navigation)) {
            int before = io.console.size().getColumns();
            io.terminal.setSize(Size.of(45, 14));
            assertNotEquals(before, io.console.size().getColumns());
            io.render();
            io.workspace.focus(StudioWorkspace.Focus.DETAILS);
            io.send("\003");
            assertEquals(TuiConsole.Kind.INTERRUPT, io.console.readKey(500).kind());
            assertTrue(io.output().contains("STUDIO"));
            assertSame(location.location(), navigation.current());
        }
    }

    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final ExternalTerminal terminal;
        final TuiConsole console;
        final StudioWorkspace workspace;
        TerminalIo(TuiNavigation navigation) throws IOException {
            terminal = new ExternalTerminal("studio-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(140, 28));
            console = TuiConsole.acquire(terminal);
            workspace = new StudioWorkspace(navigation);
            console.setWorkspace(workspace);
        }
        void render() {
            var size = console.size();
            console.render(TuiView.page(List.of("WORKSPACE", "> model: abc"),
                    TuiShortcuts.of("Tab field", "Enter open"), "Ready", 0, size.getColumns(), size.getRows()), null);
        }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        @Override public void close() throws IOException { console.close(); keys.close(); }
    }
}
