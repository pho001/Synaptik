package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MermaidCanvasTest {
    private static MermaidDiagram diagram(int count, List<MermaidDiagram.Edge> edges) {
        var nodes = new ArrayList<MermaidDiagram.Node>();
        for (int i = 0; i < count; i++) nodes.add(new MermaidDiagram.Node("Layer " + i,
                i == 2 ? MermaidDiagram.Shape.DECISION : MermaidDiagram.Shape.BOX,
                new MermaidDiagram.Boundary("Metadata " + i, List.of())));
        return new MermaidDiagram("Fixture", "Metadata only", nodes, edges);
    }
    private static MermaidDiagram.Edge edge(int a, int b) { return new MermaidDiagram.Edge(a, b, "long semantic edge label", false); }

    @Test void chainUsesOneArrowCellBetweenBoxesAndReturnsExactGeometry() {
        var diagram = diagram(3, List.of(edge(0, 1), edge(1, 2)));
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            assertLabelsAndBounds(canvas, diagram);
            for (int i = 0; i < 2; i++) {
                var a = canvas.box(i); var b = canvas.box(i + 1);
                if (horizontal) {
                    assertEquals(a.right() + 2, b.x());
                    assertEquals('▶', canvas.lines().get(a.centerY()).charAt(a.right() + 1));
                    assertEquals('├', canvas.lines().get(a.centerY()).charAt(a.right()));
                    assertEquals('┤', canvas.lines().get(b.centerY()).charAt(b.x()));
                } else {
                    assertEquals(a.bottom() + 2, b.y());
                    assertEquals('▼', canvas.lines().get(a.bottom() + 1).charAt(a.centerX()));
                    assertEquals('┬', canvas.lines().get(a.bottom()).charAt(a.centerX()));
                    assertEquals('┴', canvas.lines().get(b.y()).charAt(b.centerX()));
                }
            }
            assertFalse(String.join("\n", canvas.lines()).contains("long semantic"), "edge metadata belongs in inspector");
        }
    }

    @Test void feedbackSelfLoopsFanoutAndReferencesNeverOverwriteBoxes() {
        for (var edges : List.of(
                List.of(edge(0, 1), edge(1, 2), edge(0, 2), edge(2, 0)),
                List.of(edge(0, 0), edge(0, 1), edge(1, 2)),
                List.of(edge(0, 1), edge(0, 2), edge(0, 3), edge(0, 4), edge(1, 4), edge(2, 4), edge(3, 4)),
                List.of(new MermaidDiagram.Edge(0, 1, "declared reference", true), edge(1, 2)))) {
            var diagram = diagram(5, edges);
            for (boolean horizontal : List.of(false, true)) {
                var canvas = MermaidRenderer.render(diagram, horizontal);
                assertLabelsAndBounds(canvas, diagram);
                assertEquals(canvas.lines(), MermaidRenderer.render(diagram, horizontal).lines());
                assertTrue(canvas.lines().stream().noneMatch(line -> line.contains("┄") || line.contains("┆")));
            }
        }
    }

    @Test void selectedBoxHasItsOwnOutlineAndThemeStyleWithoutColoringEntireRow() {
        var diagram = diagram(2, List.of(edge(0, 1)));
        var canvas = MermaidRenderer.render(diagram, true);
        var b = canvas.box(0);
        var previous = TuiTheme.current();
        try {
            for (var preset : TuiTheme.Preset.values()) {
                TuiTheme.select(preset);
                var top = canvas.line(b.y(), 0);
                assertEquals('┏', top.charAt(b.x()));
                assertEquals(TuiTheme.style(TuiTheme.Role.ACCENT), top.styleAt(b.x()));
                var other = canvas.box(1);
                assertNotEquals(top.styleAt(b.x()), top.styleAt(other.x()));
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void groupHighlightsBothBoxesAndOnlyTheirInternalConnection() {
        var canvas = MermaidRenderer.render(diagram(3, List.of(edge(0, 1), edge(1, 2))), false);
        var first = canvas.box(0);
        var second = canvas.box(1);
        var group = Set.of(0, 1);
        var accent = TuiTheme.style(TuiTheme.Role.ACCENT);
        assertEquals('┏', canvas.line(first.y(), 1, group).charAt(first.x()));
        assertEquals('┏', canvas.line(second.y(), 1, group).charAt(second.x()));
        assertEquals(accent, canvas.line(first.bottom() + 1, 1, group).styleAt(first.centerX()));
        assertEquals(TuiTheme.style(TuiTheme.Role.MUTED),
                canvas.line(second.bottom() + 1, 1, group).styleAt(second.centerX()));
        assertEquals(accent, canvas.line(second.bottom() + 1, 1).styleAt(second.centerX()));
    }

    @Test void feedbackHasASidePortAndADirectionalArrowSeparateFromTheForwardFlow() {
        var diagram = diagram(3, List.of(edge(0, 1), edge(1, 2), new MermaidDiagram.Edge(2, 0, "next iteration", false, true)));
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            assertLabelsAndBounds(canvas, diagram);
            var target = canvas.box(0);
            if (horizontal) {
                assertEquals('▲', canvas.lines().get(target.bottom() + 1).charAt(target.centerX()));
                assertTrue(canvas.box(2).x() > target.x());
            } else {
                assertEquals('◀', canvas.lines().get(target.centerY()).charAt(target.right() + 1));
                assertTrue(canvas.box(2).y() > target.y());
            }
            assertTrue(String.join("\n", canvas.lines()).contains("next step"));
        }
    }

    @Test void emptyAndDisconnectedScopesHaveStableSelectableGeometry() {
        var empty = MermaidRenderer.render(diagram(0, List.of()), false);
        assertTrue(empty.lines().isEmpty());
        var disconnected = diagram(12, List.of());
        assertLabelsAndBounds(MermaidRenderer.render(disconnected, false), disconnected);
    }

    @Test void distinctOperandsReachSeparatePortsAndNeverJoinOutsideTheirOperation() {
        var diagram = diagram(3, List.of(edge(0, 2), edge(1, 2)));
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            assertLabelsAndBounds(canvas, diagram);
            assertEquals(2, inputArrows(canvas, canvas.box(2), horizontal));
            assertFalse(String.join("\n", canvas.lines()).contains(String.valueOf(MermaidCanvas.JUNCTION)));
        }
    }

    @Test void separateResultsOfOneOperationDoNotBecomeOneSharedValue() {
        var diagram = diagram(3, List.of(new MermaidDiagram.Edge(0, 1, "result 0", false, false, 0),
                new MermaidDiagram.Edge(0, 2, "result 1", false, false, 1)));
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            assertFalse(String.join("\n", canvas.lines()).contains(String.valueOf(MermaidCanvas.JUNCTION)));
            var source = canvas.box(0);
            if (horizontal) {
                assertEquals(2, java.util.stream.IntStream.range(source.y() + 1, source.bottom())
                        .filter(row -> canvas.lines().get(row).charAt(source.right()) == '├').count());
            } else assertEquals(2, canvas.lines().get(source.bottom()).chars().filter(c -> c == '┬').count());
        }
    }

    @Test void crossingBridgesAndRealBranchesAreDifferentWithoutColorInBothLayouts() {
        var edges = new ArrayList<MermaidDiagram.Edge>();
        for (int from = 0; from < 3; from++) for (int to = 3; to < 6; to++) edges.add(edge(from, to));
        var diagram = diagram(6, edges);
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            var text = String.join("\n", canvas.lines());
            assertTrue(text.contains(String.valueOf(MermaidCanvas.CROSSING)), "K3,3 requires a nonconnecting crossing");
            assertTrue(text.contains(String.valueOf(MermaidCanvas.JUNCTION)), "one value can branch to multiple operands");
            assertFalse(text.contains("╪"));
            assertLabelsAndBounds(canvas, diagram);
            for (int target = 3; target < 6; target++) assertEquals(3, inputArrows(canvas, canvas.box(target), horizontal));
        }
        assertEquals(1, TuiTheme.cells(String.valueOf(MermaidCanvas.CROSSING)));
        assertEquals(1, TuiTheme.cells(String.valueOf(MermaidCanvas.JUNCTION)));
    }

    @Test void selectionHighlightsTheEntireSharedTrunkAndAllOtherKindsOfWireStayNeutral() {
        var diagram = diagram(4, List.of(edge(0, 1), edge(0, 2), new MermaidDiagram.Edge(3, 0, "reference", true),
                new MermaidDiagram.Edge(2, 0, "next iteration", false, true)));
        var previous = TuiTheme.current();
        try {
            for (var preset : TuiTheme.Preset.values()) {
                TuiTheme.select(preset);
                for (boolean horizontal : List.of(false, true)) {
                    var canvas = MermaidRenderer.render(diagram, horizontal);
                    var source = canvas.box(0);
                    int row = horizontal ? source.centerY() : source.bottom() + 1;
                    int col = horizontal ? source.right() + 1 : source.centerX();
                    assertEquals(TuiTheme.style(TuiTheme.Role.ACCENT), canvas.line(row, 2).styleAt(col), "shared source belongs to later routed edges too");
                    assertEquals(TuiTheme.style(TuiTheme.Role.MUTED), canvas.line(row, 3).styleAt(col));
                    for (int y = 0; y < canvas.lines().size(); y++) {
                        var line = canvas.line(y, -1);
                        for (int x = 0; x < line.length(); x++) {
                            int column = x, at = y;
                            boolean box = java.util.stream.IntStream.range(0, 4).mapToObj(canvas::box)
                                    .anyMatch(b -> column >= b.x() && column <= b.right() && at >= b.y() && at <= b.bottom());
                            if (!box) assertEquals(TuiTheme.style(TuiTheme.Role.MUTED), line.styleAt(x));
                        }
                    }
                }
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void longIrChainsStayWithinBudgetAndKeepEveryNodeSelectable() {
        var edges = new ArrayList<MermaidDiagram.Edge>();
        for (int i = 0; i < 255; i++) edges.add(edge(i, i + 1));
        var diagram = diagram(256, edges);
        for (boolean horizontal : List.of(false, true))
            assertLabelsAndBounds(MermaidRenderer.render(diagram, horizontal), diagram);
    }

    private static void assertLabelsAndBounds(MermaidCanvas canvas, MermaidDiagram diagram) {
        for (int n = 0; n < diagram.nodes().size(); n++) {
            var b = canvas.box(n);
            var row = canvas.lines().get(b.y() + 1);
            assertEquals("N" + n + ": " + diagram.nodes().get(n).label(), row.substring(b.x() + 2, b.right() - 1));
            assertTrue(b.x() >= 0 && b.y() >= 0 && b.bottom() < canvas.lines().size());
        }
    }

    private static long inputArrows(MermaidCanvas canvas, MermaidCanvas.Box box, boolean horizontal) {
        if (horizontal) return java.util.stream.IntStream.range(box.y() + 1, box.bottom())
                .filter(row -> canvas.lines().get(row).charAt(box.x() - 1) == '▶').count();
        var row = canvas.lines().get(box.y() - 1);
        return row.substring(box.x(), Math.min(row.length(), box.right() + 1)).chars().filter(c -> c == '▼').count();
    }
}
