package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import java.awt.Point;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import org.eclipse.elk.core.options.Direction;

/** Presentation state stored in model metadata. */
record ModelLayout(Direction direction, Map<String, Point> positions, Map<String, Set<String>> groups) {
    private static final String GROUP = "workbench.group/";
    static final String POSITION = "workbench.position/";
    private static final String DIRECTION = "workbench.direction";

    ModelLayout {
        positions = Map.copyOf(positions);
        // Preserve outer-to-inner order when a child covers every layer of its parent.
        var ordered = new LinkedHashMap<String, Set<String>>();
        groups.entrySet().stream().sorted(Comparator.comparingInt(entry -> -entry.getValue().size()))
                .forEach(entry -> ordered.put(entry.getKey(), Set.copyOf(entry.getValue())));
        groups = Collections.unmodifiableMap(ordered);
    }

    @Override public boolean equals(Object other) {
        return this == other || other instanceof ModelLayout layout && direction == layout.direction
                && positions.equals(layout.positions) && groups.equals(layout.groups)
                && java.util.List.copyOf(groups.keySet()).equals(java.util.List.copyOf(layout.groups.keySet()));
    }

    @Override public int hashCode() {
        return java.util.Objects.hash(direction, positions, java.util.List.copyOf(groups.entrySet()));
    }

    ModelLayout(Direction direction, Map<String, Point> positions) { this(direction, positions, Map.of()); }

    ModelLayout withPositions(Map<String, Point> points) { return new ModelLayout(direction, points, groups); }

    ModelLayout replaceUse(String prior, String replacement) {
        var points = new LinkedHashMap<>(positions);
        var position = points.remove(prior);
        if (position != null) points.put(replacement, position);
        var updated = new LinkedHashMap<>(groups);
        updated.replaceAll((name, members) -> {
            if (!members.contains(prior)) return members;
            var ids = new java.util.HashSet<>(members);
            ids.remove(prior);
            ids.add(replacement);
            return ids;
        });
        return new ModelLayout(direction, points, updated);
    }

    static ModelLayout read(Map<String, String> properties) {
        var points = new LinkedHashMap<String, Point>();
        var groups = new LinkedHashMap<String, Set<String>>();
        properties.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(entry -> {
            String key = entry.getKey(), value = entry.getValue();
            if (key.startsWith(GROUP)) {
                int separator = key.indexOf('/', GROUP.length());
                if (separator < 0) return;
                var name = key.substring(separator + 1);
                if (LayerGroups.validName(name)) {
                    var members = Set.copyOf(java.util.List.of(value.split(" ")));
                    if (members.size() >= 2 && members.stream().allMatch(id -> id.startsWith("use/")))
                        groups.put(name, members);
                }
            } else if (key.startsWith(POSITION)) {
                var point = decode(value);
                if (point != null) points.put(key.substring(POSITION.length()), point);
            }
        });
        return new ModelLayout(direction(properties), points, groups);
    }

    static Direction direction(Map<String, String> properties) {
        return "RIGHT".equals(properties.get(DIRECTION)) ? Direction.RIGHT : Direction.DOWN;
    }

    static Point position(Map<String, String> properties, String id) {
        return decode(properties.get(POSITION + id));
    }

    private static Point decode(String stored) {
        if (stored == null) return null;
        var coordinates = stored.split(" ", 2);
        if (coordinates.length != 2) return null;
        try {
            int x = Integer.parseInt(coordinates[0]), y = Integer.parseInt(coordinates[1]);
            int limit = WireRoutes.MAX_ROUTE_COORDINATE;
            return x >= 0 && x <= limit && y >= 0 && y <= limit ? new Point(x, y) : null;
        } catch (NumberFormatException ignored) { return null; }
    }

    static boolean key(String key) { return key.equals(DIRECTION) || key.startsWith(GROUP) || key.startsWith(POSITION); }

    void write(Map<String, String> properties) {
        properties.keySet().removeIf(ModelLayout::key);
        if (direction != Direction.DOWN) properties.put(DIRECTION, direction.name());
        int order = 0;
        for (var entry : groups.entrySet()) {
            var prefix = String.format(java.util.Locale.ROOT, "%06d/", order++);
            properties.put(GROUP + prefix + entry.getKey(), String.join(" ", entry.getValue().stream().sorted().toList()));
        }
        positions.forEach((id, point) -> properties.put(POSITION + id, point.x + " " + point.y));
    }
}
