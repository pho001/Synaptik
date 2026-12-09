package io.github.pho001.synaptik.extensions.workbench;

import java.awt.Rectangle;
import java.awt.geom.Line2D;
import java.awt.geom.Path2D;
import java.awt.geom.PathIterator;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkflowRoutesTest {
    @Test void fixedRoutesAvoidBlocksAndSeparateCrossedWiresInBothDirections() {
        var first = new Workflow.Wire("a", "c", 0);
        var second = new Workflow.Wire("b", "d", 0);
        for (boolean down : new boolean[]{false, true}) {
            var rectangles = List.of(new Rectangle(30, 110, 110, 40), new Rectangle(30, 210, 110, 40),
                    new Rectangle(340, 110, 110, 40), new Rectangle(340, 60, 110, 40), new Rectangle(210, 120, 50, 20));
            var blocks = rectangles.stream().map(block -> down
                    ? new Rectangle(block.y, block.x, block.height, block.width) : new Rectangle(block)).toList();
            var preview = new LinkedHashMap<Workflow.Wire, Path2D.Double>();
            preview.put(first, path(down, 140, 130, 340, 130));
            preview.put(second, path(down, 140, 230, 240, 230, 240, 80, 340, 80));
            assertTrue(crosses(lines(preview.get(first)), lines(preview.get(second))));
            var improved = WorkflowRoutes.improve(preview, blocks, down);
            assertFalse(crosses(lines(improved.get(first)), lines(improved.get(second))));
            assertEquals(rectangles, blocks.stream().map(block -> down
                    ? new Rectangle(block.y, block.x, block.height, block.width) : block).toList());
            for (var wire : preview.keySet()) {
                var sections = lines(improved.get(wire));
                assertEquals(lines(preview.get(wire)).getFirst().getP1(), sections.getFirst().getP1());
                assertEquals(preview.get(wire).getCurrentPoint(), improved.get(wire).getCurrentPoint());
                for (var block : blocks) {
                    var inside = new Rectangle(block.x + 1, block.y + 1, block.width - 2, block.height - 2);
                    assertFalse(sections.stream().anyMatch(inside::intersectsLine));
                }
            }
        }
    }

    @Test void movingAStraightWiresHandleCanDetourAroundACrossing() {
        for (boolean down : new boolean[]{false, true}) {
            var original = path(down, 140, 130, 340, 130);
            var crossing = lines(path(down, 240, 120, 240, 170));
            assertTrue(crosses(lines(original), crossing));
            var points = WorkflowRoutes.points(original);
            var middle = down ? new Workflow.Bend(130, 240) : new Workflow.Bend(240, 130);
            var moved = down ? new Workflow.Bend(190, 240) : new Workflow.Bend(240, 190);
            points.add(1, middle);
            var bends = WorkflowRoutes.moveBend(points, 1, moved);
            var detour = WorkflowRoutes.through(points.getFirst(), bends, points.getLast(), down);
            var segments = lines(detour);
            assertEquals(lines(original).getFirst().getP1(), segments.getFirst().getP1());
            assertEquals(original.getCurrentPoint(), detour.getCurrentPoint());
            assertTrue(segments.stream().allMatch(line -> line.x1 == line.x2 || line.y1 == line.y2));
            assertFalse(crosses(segments, crossing));
        }
    }

    @Test void movingACornerAlsoMovesItsNeighborInsteadOfDoublingBack() {
        var original = path(false, 100, 70, 200, 70, 200, 130, 350, 130);
        var points = WorkflowRoutes.points(original);
        var moved = new Workflow.Bend(170, 90);
        var bends = WorkflowRoutes.moveBend(points, 2, moved);
        assertEquals(List.of(new Workflow.Bend(170, 70), moved), bends);
        var adjusted = WorkflowRoutes.through(points.getFirst(), bends, points.getLast(), false);
        var segments = lines(adjusted);
        assertEquals(170, segments.getFirst().x2);
        assertTrue(segments.stream().allMatch(line -> line.x1 == line.x2 || line.y1 == line.y2));
    }

    private static Path2D.Double path(boolean down, int... coordinates) {
        var path = new Path2D.Double();
        path.moveTo(coordinates[down ? 1 : 0], coordinates[down ? 0 : 1]);
        for (int i = 2; i < coordinates.length; i += 2)
            path.lineTo(coordinates[i + (down ? 1 : 0)], coordinates[i + (down ? 0 : 1)]);
        return path;
    }

    private static List<Line2D.Double> lines(Path2D.Double path) {
        var result = new ArrayList<Line2D.Double>();
        var coordinate = new double[6];
        double x = 0, y = 0;
        for (var iterator = path.getPathIterator(null); !iterator.isDone(); iterator.next()) {
            if (iterator.currentSegment(coordinate) == PathIterator.SEG_LINETO
                    && (x != coordinate[0] || y != coordinate[1]))
                result.add(new Line2D.Double(x, y, coordinate[0], coordinate[1]));
            x = coordinate[0];
            y = coordinate[1];
        }
        return result;
    }

    private static boolean crosses(List<Line2D.Double> left, List<Line2D.Double> right) {
        return left.stream().anyMatch(a -> right.stream().anyMatch(a::intersectsLine));
    }
}
