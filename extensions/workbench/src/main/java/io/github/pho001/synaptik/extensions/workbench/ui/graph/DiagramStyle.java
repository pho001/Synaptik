package io.github.pho001.synaptik.extensions.workbench.ui.graph;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.BasicStroke;
import java.awt.Graphics2D;
import java.awt.Point;
import java.awt.RenderingHints;
import java.awt.geom.Line2D;
import java.awt.geom.Path2D;
import java.awt.geom.PathIterator;
import java.awt.geom.RoundRectangle2D;
import org.eclipse.elk.graph.ElkEdgeSection;

public final class DiagramStyle {
    public static final java.awt.Font EDGE_FONT = new java.awt.Font(java.awt.Font.SANS_SERIF, java.awt.Font.PLAIN, 11);

    private DiagramStyle() {}

    public static void antialias(Graphics2D graphics) {
        graphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
    }

    public static void block(Graphics2D g, int width, int height, boolean selected, boolean hovered, boolean focused) {
        var theme = WorkbenchTheme.current();
        var outline = new RoundRectangle2D.Double(1, 1, width - 2, height - 2, theme.radius, theme.radius);
        g.setColor(selected || hovered ? theme.selection : theme.surface);
        g.fill(outline);
        g.setColor(selected || focused ? theme.accent : theme.rule);
        g.setStroke(new BasicStroke(focused ? 2f : 1f));
        g.draw(outline);
    }

    public static Path2D.Double edgePath(ElkEdgeSection section) {
        var path = new Path2D.Double();
        path.moveTo(section.getStartX(), section.getStartY());
        for (var bend : section.getBendPoints()) {
            path.lineTo(bend.getX(), bend.getY());
        }
        path.lineTo(section.getEndX(), section.getEndY());
        return path;
    }

    public static double distanceSq(Path2D path, Point pointer) {
        var coordinates = new double[6];
        double x = 0, y = 0;
        double best = Double.POSITIVE_INFINITY;
        for (var iterator = path.getPathIterator(null); !iterator.isDone(); iterator.next()) {
            if (iterator.currentSegment(coordinates) == PathIterator.SEG_LINETO)
                best = Math.min(best, Line2D.ptSegDistSq(x, y, coordinates[0], coordinates[1], pointer.x, pointer.y));
            x = coordinates[0];
            y = coordinates[1];
        }
        return best;
    }

    public static void edge(Graphics2D g, ElkEdgeSection section, boolean arrow) {
        g.draw(edgePath(section));
        if (!arrow) return;
        var bends = section.getBendPoints();
        double x = bends.isEmpty() ? section.getStartX() : bends.getLast().getX();
        double y = bends.isEmpty() ? section.getStartY() : bends.getLast().getY();
        arrow(g, x, y, section.getEndX(), section.getEndY());
    }

    public static void arrow(Graphics2D g, double x, double y, double endX, double endY) {
        double length = Math.hypot(endX - x, endY - y);
        if (length < 1) return;
        double ux = (endX - x) / length;
        double uy = (endY - y) / length;
        double baseX = endX - 7 * ux;
        double baseY = endY - 7 * uy;
        var tip = new Path2D.Double();
        tip.moveTo(endX, endY);
        tip.lineTo(baseX + 3.2 * uy, baseY - 3.2 * ux);
        tip.lineTo(baseX - 3.2 * uy, baseY + 3.2 * ux);
        tip.closePath();
        g.fill(tip);
    }
}
