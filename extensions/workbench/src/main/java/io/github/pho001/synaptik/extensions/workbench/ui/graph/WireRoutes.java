package io.github.pho001.synaptik.extensions.workbench.ui.graph;

import java.awt.Rectangle;
import java.awt.geom.Path2D;
import java.awt.geom.PathIterator;
import java.awt.geom.Point2D;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;

/** Reroutes wires against the blocks' actual, fixed positions. */
public final class WireRoutes {
    public static final int MAX_ROUTE_COORDINATE = 120_000;
    private static final int CLEARANCE = 12;

    public record Bend(int x, int y) {
        public Bend {
            if (x < 0 || y < 0 || x > MAX_ROUTE_COORDINATE || y > MAX_ROUTE_COORDINATE)
                throw new IllegalArgumentException("Connection bend is outside the canvas.");
        }
    }

    private WireRoutes() {}

    public static List<Bend> points(Path2D.Double path) {
        var points = new ArrayList<Bend>();
        var coordinates = new double[6];
        for (var iterator = path.getPathIterator(null); !iterator.isDone(); iterator.next()) {
            iterator.currentSegment(coordinates);
            append(points, new Bend((int) Math.round(coordinates[0]), (int) Math.round(coordinates[1])));
        }
        return points;
    }

    public static List<Bend> moveBend(List<Bend> points, int index, Bend next) {
        var previous = points.get(index);
        var bends = new ArrayList<>(points.subList(1, Math.max(1, index - 1)));
        if (index > 1) append(bends, shiftedNeighbor(points.get(index - 1), previous, next));
        append(bends, next);
        if (index < points.size() - 2) {
            append(bends, shiftedNeighbor(points.get(index + 1), previous, next));
            for (int i = index + 2; i < points.size() - 1; i++) append(bends, points.get(i));
        }
        return bends;
    }

    private static Bend shiftedNeighbor(Bend neighbor, Bend previous, Bend next) {
        return neighbor.x() == previous.x() ? new Bend(next.x(), neighbor.y())
                : new Bend(neighbor.x(), next.y());
    }

    private static void append(List<Bend> points, Bend point) {
        if (points.isEmpty() || !points.getLast().equals(point)) {
            if (points.size() > 1) {
                var previous = points.get(points.size() - 2);
                var last = points.getLast();
                boolean sameX = previous.x() == last.x() && last.x() == point.x();
                boolean sameY = previous.y() == last.y() && last.y() == point.y();
                if ((sameX && between(last.y(), Math.min(previous.y(), point.y()), Math.max(previous.y(), point.y())))
                        || (sameY && between(last.x(), Math.min(previous.x(), point.x()), Math.max(previous.x(), point.x()))))
                    points.removeLast();
            }
            points.add(point);
        }
    }

    public static Path2D.Double through(Bend start, List<Bend> bends, Bend end, boolean vertical) {
        var path = new Path2D.Double();
        path.moveTo(start.x(), start.y());
        var previous = bends.getFirst();
        lead(path, start, previous, vertical, true);
        path.lineTo(previous.x(), previous.y());
        for (int i = 1; i < bends.size(); i++) {
            var bend = bends.get(i);
            if (bend.x() != previous.x() && bend.y() != previous.y()) path.lineTo(bend.x(), previous.y());
            path.lineTo(bend.x(), bend.y());
            previous = bend;
        }
        lead(path, end, previous, vertical, false);
        path.lineTo(end.x(), end.y());
        return path;
    }

    private static void lead(Path2D.Double path, Bend port, Bend bend, boolean vertical, boolean outgoing) {
        int portAlong = vertical ? port.y() : port.x();
        int bendAlong = vertical ? bend.y() : bend.x();
        int portAcross = vertical ? port.x() : port.y();
        int bendAcross = vertical ? bend.x() : bend.y();
        if (portAcross == bendAcross && (outgoing ? bendAlong >= portAlong : bendAlong <= portAlong)) return;
        int lane = Math.clamp(portAlong + (outgoing ? CLEARANCE : -CLEARANCE), 0, WireRoutes.MAX_ROUTE_COORDINATE);
        int first = outgoing ? portAcross : bendAcross;
        int last = outgoing ? bendAcross : portAcross;
        if (vertical) {
            path.lineTo(first, lane);
            path.lineTo(last, lane);
        } else {
            path.lineTo(lane, first);
            path.lineTo(lane, last);
        }
    }

    public static <Edge> Map<Edge, Path2D.Double> improve(Map<Edge, Path2D.Double> previews, List<Rectangle> blocks, boolean vertical) {
        return improve(previews, Map.of(), blocks, vertical);
    }

    public static <Edge> Map<Edge, Path2D.Double> improve(Map<Edge, Path2D.Double> previews, Map<Edge, Path2D.Double> fixed,
                                                  List<Rectangle> blocks, boolean vertical) {
        if (previews.isEmpty()) return previews;
        var routes = new LinkedHashMap<Edge, Route>();
        previews.forEach((wire, path) -> routes.put(wire, new Route(path)));
        var fixedSegments = fixed.values().stream().flatMap(path -> new Route(path).segments().stream()).toList();
        var bounds = new Rectangle(blocks.getFirst());
        for (var block : blocks) bounds.add(block);
        double left = Math.max(0, bounds.getMinX() - CLEARANCE);
        double right = bounds.getMaxX() + CLEARANCE;
        double top = Math.max(0, bounds.getMinY() - CLEARANCE);
        double bottom = bounds.getMaxY() + CLEARANCE;

        for (var entry : routes.entrySet()) {
            var other = new ArrayList<>(fixedSegments);
            routes.forEach((wire, route) -> {
                if (!wire.equals(entry.getKey())) other.addAll(route.segments());
            });
            var current = entry.getValue();
            var best = new Choice(current, cost(current, blocks, other));
            if (best.cost.blocked == 0 && best.cost.conflicts == 0) continue;

            var start = current.segments().getFirst().start();
            var target = current.segments().getLast().end();
            var exit = vertical ? point(start.x, start.y + CLEARANCE) : point(start.x + CLEARANCE, start.y);
            var entryPoint = vertical ? point(target.x, Math.max(0, target.y - CLEARANCE))
                    : point(Math.max(0, target.x - CLEARANCE), target.y);

            for (double x : lanes(blocks, exit.x, entryPoint.x, left, right, false))
                best.consider(blocks, other, start, exit, point(x, exit.y), point(x, entryPoint.y), entryPoint, target);
            for (double y : lanes(blocks, exit.y, entryPoint.y, top, bottom, true))
                best.consider(blocks, other, start, exit, point(exit.x, y), point(entryPoint.x, y), entryPoint, target);

            if (vertical) {
                for (double y : new double[]{top, bottom}) {
                    best.consider(blocks, other, start, exit, point(left, exit.y), point(left, y),
                            point(right, y), point(right, entryPoint.y), entryPoint, target);
                    best.consider(blocks, other, start, exit, point(right, exit.y), point(right, y),
                            point(left, y), point(left, entryPoint.y), entryPoint, target);
                }
            } else {
                for (double x : new double[]{left, right}) {
                    best.consider(blocks, other, start, exit, point(exit.x, top), point(x, top),
                            point(x, bottom), point(entryPoint.x, bottom), entryPoint, target);
                    best.consider(blocks, other, start, exit, point(exit.x, bottom), point(x, bottom),
                            point(x, top), point(entryPoint.x, top), entryPoint, target);
                }
            }
            entry.setValue(best.route);
        }

        var result = new LinkedHashMap<Edge, Path2D.Double>();
        routes.forEach((wire, route) -> result.put(wire, route.path()));
        return result;
    }

    private static LinkedHashSet<Double> lanes(List<Rectangle> blocks, double source, double target,
                                                double min, double max, boolean horizontal) {
        double middle = (source + target) / 2;
        var result = new LinkedHashSet<>(List.of(middle, source, target, min, max));
        // shortcut: test nearby clearance lanes; move to visibility-graph search if dense fixed layouts need it.
        blocks.stream().flatMap(block -> horizontal
                    ? java.util.stream.Stream.of(Math.max(0, block.getMinY() - CLEARANCE), block.getMaxY() + CLEARANCE)
                    : java.util.stream.Stream.of(Math.max(0, block.getMinX() - CLEARANCE), block.getMaxX() + CLEARANCE))
                .distinct().sorted(Comparator.comparingDouble(lane -> Math.abs(lane - middle)))
                .limit(8).forEach(result::add);
        return result;
    }

    private static Point2D.Double point(double x, double y) { return new Point2D.Double(x, y); }

    private record Segment(Point2D.Double start, Point2D.Double end) {
        boolean vertical() { return start.x == end.x; }

        double axis() { return vertical() ? start.x : start.y; }

        double min() { return vertical() ? Math.min(start.y, end.y) : Math.min(start.x, end.x); }

        double max() { return vertical() ? Math.max(start.y, end.y) : Math.max(start.x, end.x); }

        boolean hits(Rectangle block) {
            return vertical() ? between(axis(), block.getMinX(), block.getMaxX())
                    && overlaps(min(), max(), block.getMinY(), block.getMaxY())
                    : between(axis(), block.getMinY(), block.getMaxY())
                    && overlaps(min(), max(), block.getMinX(), block.getMaxX());
        }

        boolean conflicts(Segment other) {
            if (vertical() == other.vertical())
                return axis() == other.axis() && overlaps(min(), max(), other.min(), other.max());
            return between(axis(), other.min(), other.max()) && between(other.axis(), min(), max());
        }
    }

    private static boolean between(double value, double min, double max) { return value > min && value < max; }

    private static boolean overlaps(double a, double b, double c, double d) { return Math.max(a, c) < Math.min(b, d); }

    private record Route(Path2D.Double path, List<Segment> segments) {
        Route(Path2D.Double path) {
            this(path, segments(path));
        }

        private static List<Segment> segments(Path2D.Double path) {
            var segments = new ArrayList<Segment>();
            var coordinates = new double[6];
            Point2D.Double last = null;
            for (var iterator = path.getPathIterator(null); !iterator.isDone(); iterator.next()) {
                int type = iterator.currentSegment(coordinates);
                var next = point(coordinates[0], coordinates[1]);
                if (type == PathIterator.SEG_LINETO && !next.equals(last)) {
                    var segment = new Segment(last, next);
                    if (!segments.isEmpty()) {
                        var previous = segments.getLast();
                        if (segment.vertical() == previous.vertical()
                                && !overlaps(segment.min(), segment.max(), previous.min(), previous.max())) {
                            segments.removeLast();
                            segment = new Segment(previous.start(), next);
                        }
                    }
                    segments.add(segment);
                }
                last = next;
            }
            return segments;
        }
    }

    private record Cost(int blocked, int conflicts, double length) implements Comparable<Cost> {
        @Override public int compareTo(Cost other) {
            int obstacles = Integer.compare(blocked, other.blocked);
            if (obstacles != 0) return obstacles;
            int intersections = Integer.compare(conflicts, other.conflicts);
            return intersections != 0 ? intersections : Double.compare(length, other.length);
        }
    }

    private static Cost cost(Route route, List<Rectangle> blocks, List<Segment> other) {
        int blocked = 0, conflicts = 0;
        double length = route.segments().size() * 12.0;
        for (var segment : route.segments()) {
            for (var block : blocks) if (segment.hits(block)) blocked++;
            for (var line : other) if (segment.conflicts(line)) conflicts++;
            length += segment.max() - segment.min();
        }
        return new Cost(blocked, conflicts, length);
    }

    private static final class Choice {
        private Route route;
        private Cost cost;

        Choice(Route route, Cost cost) {
            this.route = route;
            this.cost = cost;
        }

        void consider(List<Rectangle> blocks, List<Segment> other, Point2D.Double... points) {
            var path = new Path2D.Double();
            path.moveTo(points[0].x, points[0].y);
            for (int i = 1; i < points.length; i++) path.lineTo(points[i].x, points[i].y);
            var candidate = new Route(path);
            var score = cost(candidate, blocks, other);
            if (score.compareTo(cost) < 0) {
                route = candidate;
                cost = score;
            }
        }
    }
}
