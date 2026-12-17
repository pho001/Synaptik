package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import java.awt.Point;
import java.util.LinkedHashMap;
import java.util.Map;
import org.eclipse.elk.core.options.Direction;

/** Presentation state only: legacy trees store it in attributes, authored files in model metadata. */
record ModelLayout(Direction direction, Map<String, Point> positions) {
    static final String POSITION = "workbench.position/";
    private static final String DIRECTION = "workbench.direction";

    ModelLayout { positions = Map.copyOf(positions); }

    static ModelLayout read(Map<String, String> properties) {
        var points = new LinkedHashMap<String, Point>();
        properties.forEach((key, value) -> {
            if (key.startsWith(POSITION)) {
                var point = decode(value);
                if (point != null) points.put(key.substring(POSITION.length()), point);
            }
        });
        return new ModelLayout(direction(properties), points);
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

    static boolean key(String key) { return key.equals(DIRECTION) || key.startsWith(POSITION); }

    void write(Map<String, String> properties) {
        properties.keySet().removeIf(ModelLayout::key);
        if (direction != Direction.DOWN) properties.put(DIRECTION, direction.name());
        positions.forEach((id, point) -> properties.put(POSITION + id, point.x + " " + point.y));
    }
}
