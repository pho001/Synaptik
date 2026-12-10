package io.github.pho001.synaptik.extensions.workbench.ui.graph;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.AWTEvent;
import java.awt.AlphaComposite;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Graphics;
import java.awt.Point;
import java.awt.Toolkit;
import java.awt.event.AWTEventListener;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.event.WindowEvent;
import java.util.function.BiFunction;
import java.util.function.Function;
import javax.swing.JComponent;
import javax.swing.JLayeredPane;
import javax.swing.JTree;
import javax.swing.SwingUtilities;

public final class CatalogDrag<T> {
    public record Target(boolean onWire, Runnable highlight, Runnable clear, Runnable commit) {}

    private final JComponent root;
    private final Function<T, String> label;
    private final Function<T, NetworkBlockStyle> style;
    private final BiFunction<T, MouseEvent, Target> locate;
    private final AWTEventListener gesture = this::gesture;
    private T block;
    private Point pressed;
    private Preview preview;
    private Target target;

    public CatalogDrag(JComponent root, JTree tree, Function<Point, T> pick, Function<T, String> label,
                Function<T, NetworkBlockStyle> style, BiFunction<T, MouseEvent, Target> locate) {
        this.root = root;
        this.label = label;
        this.style = style;
        this.locate = locate;
        tree.addMouseListener(new MouseAdapter() {
            @Override public void mousePressed(MouseEvent event) {
                if (!SwingUtilities.isLeftMouseButton(event)) return;
                block = pick.apply(event.getPoint());
                if (block == null) return;
                pressed = point(root, event);
                Toolkit.getDefaultToolkit().addAWTEventListener(gesture, AWTEvent.MOUSE_EVENT_MASK
                        | AWTEvent.MOUSE_MOTION_EVENT_MASK | AWTEvent.KEY_EVENT_MASK | AWTEvent.WINDOW_FOCUS_EVENT_MASK);
            }
        });
    }

    public static Point point(JComponent component, MouseEvent event) {
        return SwingUtilities.convertPoint(event.getComponent(), event.getPoint(), component);
    }

    public static <C extends GraphCanvas> C canvasAt(JComponent root, MouseEvent event, Class<C> type) {
        var point = point(root, event);
        var hit = SwingUtilities.getDeepestComponentAt(root, point.x, point.y);
        while (hit != null && !type.isInstance(hit)) hit = hit.getParent();
        return type.cast(hit);
    }

    private void gesture(AWTEvent event) {
        if (block == null) return;
        if (event instanceof KeyEvent key && key.getID() == KeyEvent.KEY_PRESSED && key.getKeyCode() == KeyEvent.VK_ESCAPE
                || event instanceof WindowEvent window && window.getID() == WindowEvent.WINDOW_LOST_FOCUS
                && window.getWindow() == SwingUtilities.getWindowAncestor(root)) {
            cancel();
        } else if (event instanceof MouseEvent mouse) {
            if (mouse.getID() == MouseEvent.MOUSE_PRESSED) cancel();
            else if (mouse.getID() == MouseEvent.MOUSE_DRAGGED) update(mouse);
            else if (mouse.getID() == MouseEvent.MOUSE_RELEASED && SwingUtilities.isLeftMouseButton(mouse)) {
                var drop = preview == null ? null : targetAt(mouse);
                cancel();
                if (drop != null) drop.commit().run();
            }
        }
    }

    private Target targetAt(MouseEvent event) {
        return SwingUtilities.getWindowAncestor(root) == SwingUtilities.getWindowAncestor(event.getComponent())
                ? locate.apply(block, event) : null;
    }

    private void update(MouseEvent mouse) {
        if (preview == null && !GraphCanvas.dragged(pressed, point(root, mouse))) return;
        if (target != null) target.clear().run();
        target = targetAt(mouse);
        if (target != null) target.highlight().run();
        if (preview == null) preview = new Preview(label.apply(block), style.apply(block));
        var pane = root.getRootPane();
        if (pane == null) return;
        var layer = pane.getLayeredPane();
        if (preview.getParent() == null) layer.add(preview, JLayeredPane.DRAG_LAYER);
        preview.follow(layer, point(layer, mouse), target != null && target.onWire());
    }

    public void cancel() {
        if (block == null) return;
        block = null;
        Toolkit.getDefaultToolkit().removeAWTEventListener(gesture);
        if (target != null) target.clear().run();
        target = null;
        if (preview == null) return;
        var parent = preview.getParent();
        if (parent != null) {
            var bounds = preview.getBounds();
            parent.remove(preview);
            parent.repaint(bounds.x, bounds.y, bounds.width, bounds.height);
        }
        preview = null;
    }

    @SuppressWarnings("serial")
    private static final class Preview extends JComponent {
        private static final Font TITLE = new Font(Font.SANS_SERIF, Font.BOLD, 13);
        private final String label;
        private final NetworkBlockStyle style;
        private boolean onWire;

        Preview(String label, NetworkBlockStyle style) {
            this.label = label;
            this.style = style;
            setName("Catalog drag preview");
            setSize(Math.max(100, getFontMetrics(TITLE).stringWidth(label) + 35), 36);
        }

        void follow(JLayeredPane layer, Point cursor, boolean onWire) {
            int x = cursor.x + 14;
            int y = cursor.y + 16;
            if (x + getWidth() > layer.getWidth()) x = cursor.x - getWidth() - 12;
            if (y + getHeight() > layer.getHeight()) y = cursor.y - getHeight() - 12;
            setLocation(Math.max(0, x), Math.max(0, y));
            setVisible(layer.contains(cursor));
            if (this.onWire != onWire) {
                this.onWire = onWire;
                repaint();
            }
        }

        @Override public boolean contains(int x, int y) { return false; }

        @Override protected void paintComponent(Graphics graphics) {
            var theme = WorkbenchTheme.current();
            var g = (Graphics2D) graphics.create();
            try {
                DiagramStyle.antialias(g);
                g.setComposite(AlphaComposite.SrcOver.derive(.90f));
                DiagramStyle.block(g, getWidth(), getHeight(), onWire, false, false);
                if (style != null) {
                    g.setColor(style.accent(theme));
                    g.fillRoundRect(7, 7, 3, getHeight() - 14, 3, 3);
                }
                g.setColor(theme.text);
                g.setFont(TITLE);
                g.drawString(label, 17, (getHeight() + g.getFontMetrics().getAscent() - g.getFontMetrics().getDescent()) / 2);
            } finally { g.dispose(); }
        }
    }
}
