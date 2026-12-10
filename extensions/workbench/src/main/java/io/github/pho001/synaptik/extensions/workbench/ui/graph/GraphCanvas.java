package io.github.pho001.synaptik.extensions.workbench.ui.graph;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.AWTEvent;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Predicate;
import javax.swing.AbstractAction;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JPanel;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;

/** Editing gestures shared by the graph views. Each view supplies its own ports and graph edits. */
@SuppressWarnings("serial")
public class GraphCanvas extends JPanel {
    static final int DRAG_THRESHOLD = 5;
    private static final int SNAP_DISTANCE = 22;

    protected GraphCanvas() { super(null); }

    protected void canvasKey(String name, Runnable action, int modifiers, int... keys) {
        for (int scope : new int[]{WHEN_FOCUSED, WHEN_ANCESTOR_OF_FOCUSED_COMPONENT})
            for (int key : keys) getInputMap(scope).put(KeyStroke.getKeyStroke(key, modifiers), name);
        getActionMap().put(name, new AbstractAction() {
            @Override public void actionPerformed(ActionEvent event) { action.run(); }
        });
    }

    protected void deleteSelection(Runnable action) {
        canvasKey("deleteSelection", action, 0, KeyEvent.VK_DELETE, KeyEvent.VK_BACK_SPACE);
    }

    protected void moveBlock(JComponent block, List<? extends JComponent> handles, Predicate<MouseEvent> press,
                   Consumer<Point> move, Runnable finish) {
        var drag = new MouseAdapter() {
            private Point grip;
            private Point start;
            private boolean moved;

            @Override public void mousePressed(MouseEvent event) {
                grip = null;
                if (!SwingUtilities.isLeftMouseButton(event) || !press.test(event)) return;
                start = dragPoint(event);
                grip = SwingUtilities.convertPoint(event.getComponent(), event.getPoint(), block);
                moved = false;
            }

            @Override public void mouseDragged(MouseEvent event) {
                if (grip == null) return;
                var point = dragPoint(event);
                if (!moved && !dragged(start, point)) return;
                if (!moved && event.getComponent() instanceof JButton button) {
                    button.getModel().setArmed(false);
                    button.getModel().setPressed(false);
                }
                moved = true;
                move.accept(new Point(point.x - grip.x, point.y - grip.y));
            }

            @Override public void mouseReleased(MouseEvent event) {
                if (!SwingUtilities.isLeftMouseButton(event) || grip == null) return;
                grip = null;
                if (moved) finish.run();
            }
        };
        for (var handle : handles) {
            handle.addMouseListener(drag);
            handle.addMouseMotionListener(drag);
        }
    }

    Point at(MouseEvent event) { return SwingUtilities.convertPoint(event.getComponent(), event.getPoint(), this); }

    private Point dragPoint(MouseEvent event) {
        if (!isShowing()) return at(event);
        var point = event.getLocationOnScreen();
        SwingUtilities.convertPointFromScreen(point, this);
        return point;
    }

    public static boolean dragged(Point from, Point to) { return from.distanceSq(to) >= DRAG_THRESHOLD * DRAG_THRESHOLD; }

    public record WireDrag<P>(P origin, Point pressed, Point cursor, P target) {}

    public abstract class WirePort extends JButton {
        private final boolean outlet;

        protected WirePort(boolean outlet) {
            this.outlet = outlet;
            if (outlet) enableEvents(AWTEvent.MOUSE_EVENT_MASK | AWTEvent.MOUSE_MOTION_EVENT_MASK);
        }

        protected abstract void startWire(Point point);
        protected abstract void moveWire(Point point);
        protected abstract void finishWire(Point point, boolean onPort);

        @Override protected void processMouseEvent(MouseEvent event) {
            if (outlet && SwingUtilities.isLeftMouseButton(event)) {
                if (event.getID() == MouseEvent.MOUSE_PRESSED) {
                    requestFocusInWindow();
                    startWire(at(event));
                    return;
                }
                if (event.getID() == MouseEvent.MOUSE_RELEASED) {
                    finishWire(at(event), contains(event.getPoint()));
                    return;
                }
            }
            super.processMouseEvent(event);
        }

        @Override protected void processMouseMotionEvent(MouseEvent event) {
            if (outlet && event.getID() == MouseEvent.MOUSE_DRAGGED) moveWire(at(event));
            super.processMouseMotionEvent(event);
        }
    }

    protected <P extends JComponent> P snapInput(Point pointer, Iterable<P> ports, Predicate<P> input,
                                       Predicate<P> compatible, Function<P, Point> anchor) {
        var visible = isShowing() ? getVisibleRect() : new Rectangle(0, 0, getWidth(), getHeight());
        if (!visible.contains(pointer)) return null;
        P nearest = null;
        double best = SNAP_DISTANCE * SNAP_DISTANCE;
        for (var port : ports) {
            if (!input.test(port)) continue;
            // A direct hit on an incompatible port must not attach to its neighbor.
            if (port.getBounds().contains(pointer)) return compatible.test(port) ? port : null;
            if (!compatible.test(port)) continue;
            var point = anchor.apply(port);
            double distance = point.distanceSq(pointer);
            if (distance < best && visible.contains(point)) {
                best = distance;
                nearest = port;
            }
        }
        return nearest;
    }

    protected static void portLabel(Graphics2D g, Rectangle visible, Point anchor, String text, int center, int gap,
                          boolean vertical, boolean outlet, boolean snapped) {
        if (!visible.contains(anchor)) return;
        var theme = WorkbenchTheme.current();
        var font = DiagramStyle.EDGE_FONT;
        var bold = font.deriveFont(Font.BOLD);
        var metrics = g.getFontMetrics(bold);
        int width = metrics.stringWidth(text) + 10;
        int height = metrics.getHeight() + 2;
        if (width + 4 > visible.width || height + 4 > visible.height) return;
        int x, y;
        if (vertical) {
            x = anchor.x == center ? anchor.x - width / 2 : anchor.x < center ? anchor.x - width + 5 : anchor.x - 5;
            y = outlet ? anchor.y + gap : anchor.y - gap - height;
            if (y < visible.y + 2) y = anchor.y + gap;
        } else {
            x = outlet ? anchor.x + gap : anchor.x - gap - width;
            if (x < visible.x + 2) x = anchor.x + gap;
            y = anchor.y - height / 2;
        }
        x = Math.clamp(x, visible.x + 2, visible.x + visible.width - width - 2);
        y = Math.clamp(y, visible.y + 2, visible.y + visible.height - height - 2);
        g.setColor(snapped ? theme.selection : theme.surface);
        g.fillRoundRect(x, y, width, height, 6, 6);
        g.setColor(snapped ? theme.accent : theme.rule);
        g.drawRoundRect(x, y, width, height, 6, 6);
        g.setColor(theme.text);
        g.setFont(snapped ? bold : font);
        g.drawString(text, x + 5, y + 1 + metrics.getAscent());
    }
}
