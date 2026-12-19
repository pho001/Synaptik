package io.github.pho001.synaptik.execution.run;

import java.util.AbstractList;
import java.util.List;
import java.util.RandomAccess;

/** An immutable history whose ordering and bound have already been checked. */
final class LossHistory extends AbstractList<LossPoint> implements RandomAccess {
    private static final LossHistory EMPTY = new LossHistory(new LossPoint[0]);
    private final LossPoint[] points;

    private LossHistory(LossPoint[] points) { this.points = points; }

    static LossHistory snapshot(List<LossPoint> history) {
        if (history instanceof LossHistory checked) return checked;
        var points = history.toArray(LossPoint[]::new);
        if (points.length > RunMetrics.MAX_LOSS_HISTORY) throw new IllegalArgumentException("loss history too large");
        if (points.length == 0) return EMPTY;
        var owned = points.clone();
        long previous = -1;
        for (var point : owned) {
            if (point.epoch() <= previous) throw new IllegalArgumentException("loss epochs must increase");
            previous = point.epoch();
        }
        return new LossHistory(owned);
    }

    LossHistory append(LossPoint point) {
        if (!isEmpty() && point.epoch() <= getLast().epoch())
            throw new IllegalArgumentException("loss epochs must increase");
        int drop = size() == RunMetrics.MAX_LOSS_HISTORY ? 1 : 0;
        var next = new LossPoint[size() + 1 - drop];
        System.arraycopy(points, drop, next, 0, size() - drop);
        next[next.length - 1] = point;
        return new LossHistory(next);
    }

    @Override public LossPoint get(int index) { return points[index]; }
    @Override public int size() { return points.length; }
}
