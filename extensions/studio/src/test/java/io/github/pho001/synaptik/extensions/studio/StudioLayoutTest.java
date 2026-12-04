package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.jline.terminal.Size;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class StudioLayoutTest {
    @Test void selectedWorkspaceRemainsVisibleInAShortSidebar() {
        var navigation = new TuiNavigation();
        var home = new StudioHome();
        home.handle(key(TuiConsole.Kind.BACK_TAB), 80, 10);
        home.handle(key(TuiConsole.Kind.UP), 80, 10);
        home.handle(key(TuiConsole.Kind.UP), 80, 10);
        assertEquals(TuiNavigation.Section.PREDICT, home.section());
        assertTrue(home.frame(80, 10, "Ready").lines().stream().anyMatch(line -> line.toString().contains("> Predict")));
        try (var location = navigation.enter(TuiNavigation.Task.PREDICT, TuiNavigation.Stage.CONTENT)) {
            var workspace = new StudioWorkspace(navigation);
            var size = workspace.contentSize(Size.of(80, 10));
            var child = TuiView.page(List.of("Prediction"), TuiShortcuts.of("Esc back"), "Ready", 0,
                    size.getColumns(), size.getRows());
            assertTrue(workspace.render(child, null, Size.of(80, 10)).frame().lines().stream()
                    .anyMatch(line -> line.toString().contains("> Predict")));
            assertSame(location.location(), navigation.current());
        }
    }

    @Test void panelBordersPreserveTheContentSelectionAndTextStyles() {
        var layout = StudioLayout.of(150, 34);
        var frame = new StudioHome().frame(150, 34, "Ready");
        assertEquals(TuiTheme.style(TuiTheme.Role.SELECTED).getStyle(),
                frame.lines().get(4).styleAt(layout.content().inner().x()).getStyle());
        assertEquals(TuiTheme.style(TuiTheme.Role.TEXT).getStyle(),
                frame.lines().get(3).styleAt(layout.details().inner().x()).getStyle());
        assertNotEquals(frame.lines().get(3).styleAt(layout.details().x()).getStyle(),
                frame.lines().get(3).styleAt(layout.details().inner().x()).getStyle());
    }

    @Test void homeFramesFitSmallAndLargeTerminalsWithoutGrowingTheWindow() {
        var home = new StudioHome();
        for (int columns : new int[]{0, 1, 2, 10, 35, 69, 70, 71, 80, 115, 116, 117, 160, 240}) {
            for (int rows : new int[]{0, 1, 2, 3, 4, 5, 6, 10, 12, 24, 50}) {
                var frame = home.frame(columns, rows, "Ready\033[2J\u202e");
                assertEquals(rows, frame.lines().size());
                for (var line : frame.lines()) {
                    assertTrue(line.columnLength() <= Math.max(0, columns - 1), "overflow at " + columns + "x" + rows);
                    assertFalse(line.toString().contains("\033"));
                    assertFalse(line.toString().contains("\u202e"));
                }
                assertTrue(frame.shortcuts().footer(Math.max(0, columns - 1), false).columnLength() <= Math.max(0, columns - 1));
            }
        }
    }

    @Test void wrappingAndClippingPreserveUnicodeAndBoundEveryPanel() {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.INSPECT, TuiNavigation.Stage.CONTENT)) {
            var workspace = new StudioWorkspace(navigation);
            for (int columns : new int[]{1, 3, 20, 71, 100, 117, 160}) {
                var physical = Size.of(columns, 24);
                var size = workspace.contentSize(physical);
                var child = TuiView.page(List.of("MODEL", "> 界 a\u0301 😀", "bad\033[2J\u202e"),
                        TuiShortcuts.of("Esc back"), "Status", 0, size.getColumns(), size.getRows());
                var frame = workspace.render(child, null, physical).frame();
                for (var line : frame.lines()) {
                    assertTrue(line.columnLength() <= Math.max(0, columns - 1), "overflow at " + columns);
                    assertFalse(line.toString().contains("\033"));
                    assertFalse(line.toString().contains("\u202e"));
                }
            }
            assertEquals(TuiNavigation.Section.MODEL, location.location().section());
        }
    }

    @Test void taskViewportAndCursorAreMappedInsideTheWorkspaceAtEveryBreakpoint() {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION)) {
            var workspace = new StudioWorkspace(navigation);
            for (int columns : new int[]{40, 80, 120, 180}) {
                var physical = Size.of(columns, 30);
                var layout = StudioLayout.of(columns, 30);
                var size = workspace.contentSize(physical);
                assertEquals(layout.content().inner().width(), size.getColumns() - 1);
                assertEquals(layout.content().inner().height(), size.getRows() - 2);
                var child = TuiView.page(List.of("FORM", "> model: abc"), TuiShortcuts.of("Tab field"),
                        "Ready", 0, size.getColumns(), size.getRows());
                var rendered = workspace.render(child, new TuiConsole.Cursor(1, 9), physical);
                assertEquals(new TuiConsole.Cursor(layout.content().inner().y() + 1,
                        layout.content().inner().x() + 9), rendered.cursor());
                workspace.focus(StudioWorkspace.Focus.DETAILS);
                assertNull(workspace.render(child, new TuiConsole.Cursor(1, 9), physical).cursor());
                workspace.focus(StudioWorkspace.Focus.CONTENT);
            }
            assertEquals(TuiNavigation.Stage.CONFIGURATION, location.location().stage());
        }
    }

    @Test void detailsRemainReachableWhenTheSidePanelDoesNotFit() {
        var navigation = new TuiNavigation();
        try (var location = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONTENT)) {
            var workspace = new StudioWorkspace(navigation);
            var physical = Size.of(60, 15);
            assertFalse(StudioLayout.of(60, 15).details().visible());
            var size = workspace.contentSize(physical);
            var child = TuiView.page(List.of("WORKSPACE CONTENT"), TuiShortcuts.of("Tab field", "Enter submit"),
                    "Ready", 0, size.getColumns(), size.getRows());
            assertTrue(workspace.handle(key(TuiConsole.Kind.F6), physical));
            String text = String.join("\n", workspace.render(child, null, physical).frame().lines());
            assertTrue(text.contains("NEW TRAINING RUN"));
            assertFalse(text.contains("WORKSPACE CONTENT"));
            String help = String.join("\n", workspace.render(child, null, physical).frame().shortcuts().help("Details", 60, false));
            assertTrue(help.contains("[Up/Down] scroll"));
            assertFalse(help.contains("[Enter] submit"), "inactive form shortcuts must not be offered in Details");
            assertTrue(workspace.handle(key(TuiConsole.Kind.ESCAPE), physical));
            assertEquals(StudioWorkspace.Focus.CONTENT, workspace.focus());
            assertTrue(String.join("\n", workspace.render(child, null, physical).frame().lines()).contains("WORKSPACE CONTENT"));
            assertSame(location.location(), navigation.current());
        }
    }

    @Test void detailsAndContentScrollIndependentlyAndKeepTheHeaderFixed() {
        var home = new StudioHome();
        // Select Training through the sidebar, without launching a workflow.
        home.handle(key(TuiConsole.Kind.BACK_TAB), 40, 12);
        home.handle(key(TuiConsole.Kind.DOWN), 40, 12);
        home.handle(key(TuiConsole.Kind.DOWN), 40, 12);
        home.handle(key(TuiConsole.Kind.ENTER), 40, 12);
        home.frame(40, 12, "Ready");
        home.handle(key(TuiConsole.Kind.PAGE_DOWN), 40, 12);
        home.frame(40, 12, "Ready");
        int contentOffset = home.contentOffset();
        assertTrue(contentOffset > 0);
        home.handle(key(TuiConsole.Kind.TAB), 40, 12);
        home.handle(key(TuiConsole.Kind.END), 40, 12);
        var frame = home.frame(40, 12, "Ready");
        assertTrue(home.detailOffset() > 0);
        assertEquals(contentOffset, home.contentOffset());
        assertTrue(frame.lines().getFirst().toString().contains("SYNAPTIK"));
        assertEquals("Ready", frame.lines().get(10).toString().trim());
        home.frame(160, 40, "Ready");
        assertEquals(0, home.detailOffset(), "growing the viewport clamps a stale offset");
    }

    @Test void nestedSelectionDetailsRestoreScrollAndResetWhenTheSelectionChanges() {
        var workspace = new StudioWorkspace(new TuiNavigation());
        var selected = new java.util.concurrent.atomic.AtomicInteger();
        var content = java.util.stream.IntStream.range(0, 100).mapToObj(i -> "Detail row " + i).toList();
        var parent = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent(selected.get(), "Selected block", content));
        workspace.setDetails(parent);
        var physical = Size.of(160, 24);
        var size = workspace.contentSize(physical);
        var child = TuiView.page(List.of("MODEL"), TuiShortcuts.of("Enter open"), "", 0, size.getColumns(), size.getRows())
                .withHelp("Review model shapes.");
        workspace.focus(StudioWorkspace.Focus.DETAILS);
        workspace.render(child, null, physical);
        workspace.handle(key(TuiConsole.Kind.END), physical);
        String before = String.join("\n", workspace.render(child, null, physical).frame().lines());
        assertTrue(before.contains("Detail row 99"));
        assertTrue(before.contains("Context help"));
        assertTrue(before.contains("Review model shapes."));
        var nested = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("file", "File details", List.of("File metadata")));
        assertSame(parent, workspace.setDetails(nested));
        String browsing = String.join("\n", workspace.render(child.withHelp("Select a file."), null, physical).frame().lines());
        assertTrue(browsing.contains("File metadata"));
        assertTrue(browsing.contains("Select a file."));
        assertFalse(browsing.contains("Review model shapes."));
        assertSame(nested, workspace.setDetails(parent));
        assertEquals(before, String.join("\n", workspace.render(child, null, physical).frame().lines()));
        selected.incrementAndGet();
        String changed = String.join("\n", workspace.render(child, null, physical).frame().lines());
        assertTrue(changed.contains("Detail row 0"));
        assertFalse(changed.contains("Detail row 99"));
    }

    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
}
