package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Rectangle;
import java.awt.RenderingHints;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Path2D;
import java.awt.geom.RoundRectangle2D;
import java.util.ArrayDeque;
import java.util.List;
import java.util.concurrent.ExecutionException;
import javax.swing.BorderFactory;
import javax.swing.ButtonGroup;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JToggleButton;
import javax.swing.SwingWorker;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.graph.ElkEdgeSection;

@SuppressWarnings("serial")
final class NetworkDiagram extends JPanel {
    private static final Font NODE_TITLE = new Font(Font.SANS_SERIF, Font.BOLD, 13);

    private final ArrayDeque<ModelStructure> scopes = new ArrayDeque<>();
    private final JLabel scopeTitle = new JLabel();
    private final JToggleButton vertical = new JToggleButton("Vertical");
    private final JScrollPane viewport = new JScrollPane();
    private final JTextArea details = new JTextArea();
    private final JButton back = Workbench.button("Back", this::back);
    private final JButton open = Workbench.button("Open block", this::open);
    private SwingWorker<NetworkLayout.Result, Void> job;
    private ModelStructure selectedBlock;
    private int selected = -1;

    NetworkDiagram(ModelStructure root) {
        super(new BorderLayout(0, 10));
        scopes.push(root);
        setBorder(BorderFactory.createEmptyBorder(14, 14, 6, 14));

        var heading = new JPanel(new BorderLayout(5, 0));
        heading.setOpaque(false);
        WorkbenchTheme.heading(scopeTitle, 17f);
        heading.add(scopeTitle, BorderLayout.CENTER);
        var controls = new JPanel(new FlowLayout(FlowLayout.RIGHT, 5, 0));
        controls.setOpaque(false);
        var horizontal = new JToggleButton("Horizontal", true);
        var directions = new ButtonGroup();
        directions.add(horizontal);
        directions.add(vertical);
        horizontal.addActionListener(event -> relayout());
        vertical.addActionListener(event -> relayout());
        controls.add(back);
        controls.add(horizontal);
        controls.add(vertical);
        heading.add(controls, BorderLayout.EAST);
        add(heading, BorderLayout.NORTH);

        WorkbenchTheme.style(viewport, theme -> {
            viewport.setBorder(BorderFactory.createLineBorder(theme.rule));
            viewport.getViewport().setBackground(theme.chart);
        });
        viewport.getVerticalScrollBar().setUnitIncrement(20);
        viewport.getHorizontalScrollBar().setUnitIncrement(20);
        viewport.setPreferredSize(new Dimension(560, 145));
        viewport.getAccessibleContext().setAccessibleName("Network graph");
        add(viewport, BorderLayout.CENTER);

        var inspector = new JPanel(new BorderLayout(8, 0));
        inspector.setOpaque(false);
        details.setEditable(false);
        details.setLineWrap(true);
        details.setWrapStyleWord(true);
        details.setRows(3);
        WorkbenchTheme.style(details, theme -> {
            details.setForeground(theme.muted);
            details.setBackground(theme.surface);
        });
        details.getAccessibleContext().setAccessibleName("Layer details");
        var detailScroll = new JScrollPane(details);
        detailScroll.setBorder(BorderFactory.createEmptyBorder());
        inspector.add(detailScroll, BorderLayout.CENTER);
        var actions = new JPanel(new FlowLayout(FlowLayout.RIGHT, 0, 0));
        actions.setOpaque(false);
        actions.add(open);
        inspector.add(actions, BorderLayout.EAST);
        add(inspector, BorderLayout.SOUTH);
        inspect(-1, null);
        relayout();
    }

    private void back() {
        if (scopes.size() < 2) return;
        scopes.pop();
        inspect(-1, null);
        relayout();
    }

    java.awt.Component snapshotView() {
        var view = viewport.getViewport().getView();
        return view instanceof Canvas ? view : null;
    }

    private void open() {
        if (selectedBlock == null || selectedBlock == scopes.peek() || selectedBlock.children().isEmpty()) return;
        scopes.push(selectedBlock);
        inspect(-1, null);
        relayout();
    }

    private void relayout() {
        var scope = scopes.peek();
        scopeTitle.setText(scope.layer().name() + " · " + scope.layer().kind());
        back.setEnabled(scopes.size() > 1);
        var direction = vertical.isSelected() ? Direction.DOWN : Direction.RIGHT;
        if (job != null) job.cancel(true);
        viewport.setViewportView(new JLabel("Laying out model…", JLabel.CENTER));
        job = new SwingWorker<>() {
            @Override protected NetworkLayout.Result doInBackground() {
                return NetworkLayout.compute(scope, direction);
            }

            @Override protected void done() {
                if (job != this || isCancelled()) return;
                try {
                    var result = get();
                    var canvas = new Canvas(result);
                    viewport.setViewportView(canvas);
                    int height = Math.clamp(canvas.getPreferredSize().height + 20, 145, 450);
                    viewport.setPreferredSize(new Dimension(560, height));
                    revalidate();
                } catch (ExecutionException error) {
                    var message = new JTextArea("Could not lay out this scope. " + error.getCause().getMessage());
                    message.setLineWrap(true);
                    message.setWrapStyleWord(true);
                    message.setEditable(false);
                    viewport.setViewportView(message);
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                }
            }
        };
        job.execute();
    }

    private void inspect(int index, NetworkLayout.Node node) {
        selected = index;
        selectedBlock = node == null ? null : node.structure();
        open.setEnabled(selectedBlock != null && selectedBlock != scopes.peek() && !selectedBlock.children().isEmpty());
        if (node == null) {
            details.setText("Select a node to inspect its ports and state.");
        } else {
            var text = new StringBuilder(selectedBlock == null ? node.title() : selectedBlock.layer().name());
            if (!node.kind().isEmpty()) text.append(" · ").append(node.kind());
            appendPorts(text, "In", node.inputs());
            appendPorts(text, "Out", node.outputs());
            if (selectedBlock != null && !selectedBlock.layer().stateNames().isEmpty())
                text.append("\nState: ").append(String.join(", ", selectedBlock.layer().stateNames()));
            details.setText(text.toString());
            details.setCaretPosition(0);
        }
        viewport.getViewport().repaint();
    }

    private static void appendPorts(StringBuilder text, String role, List<TensorDescriptor> ports) {
        for (int i = 0; i < ports.size(); i++) {
            var port = ports.get(i);
            text.append('\n').append(role).append(' ').append(i + 1).append("   ")
                    .append(port.dataType()).append(' ').append(port.shape());
        }
    }

    private final class Canvas extends JPanel {
        private final NetworkLayout.Result result;

        Canvas(NetworkLayout.Result result) {
            super(null);
            this.result = result;
            WorkbenchTheme.style(this, theme -> setBackground(theme.chart));
            setPreferredSize(new Dimension((int) Math.ceil(result.graph().getWidth()),
                    (int) Math.ceil(result.graph().getHeight())));
            for (int i = 0; i < result.nodes().size(); i++)
                add(new NodeButton(i, result.nodes().get(i)));
        }

        @Override public void doLayout() {
            for (int i = 0; i < result.nodes().size(); i++) {
                var box = result.nodes().get(i).geometry();
                getComponent(i).setBounds(offsetX() + (int) Math.round(box.getX()), (int) Math.round(box.getY()),
                        (int) Math.ceil(box.getWidth()), (int) Math.ceil(box.getHeight()));
            }
        }

        private int offsetX() {
            return Math.max(0, (getWidth() - getPreferredSize().width) / 2);
        }

        @Override protected void paintComponent(Graphics graphics) {
            super.paintComponent(graphics);
            var theme = WorkbenchTheme.current();
            var g = (Graphics2D) graphics.create();
            try {
                antialias(g);
                if (theme == WorkbenchTheme.TECHNICAL) {
                    var clip = g.getClipBounds(new Rectangle(0, 0, getWidth(), getHeight()));
                    g.setColor(theme.rule);
                    for (int y = clip.y / 18 * 18; y < clip.y + clip.height; y += 18)
                        for (int x = clip.x / 18 * 18; x < clip.x + clip.width; x += 18)
                            g.fillOval(x, y, 2, 2);
                }
                g.setFont(NetworkLayout.EDGE_FONT);
                g.translate(offsetX(), 0);
                for (var edge : result.graph().getContainedEdges()) {
                    boolean annotation = result.annotations().contains(edge);
                    g.setColor(theme.muted);
                    g.setStroke(annotation ? new BasicStroke(1.1f, 0, 0, 1, new float[]{3, 4}, 0)
                            : new BasicStroke(1.35f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    for (var section : edge.getSections()) drawEdge(g, section, !annotation);
                    var junctions = edge.getProperty(CoreOptions.JUNCTION_POINTS);
                    if (junctions != null) for (var point : junctions)
                        g.fill(new Ellipse2D.Double(point.x - 2.5, point.y - 2.5, 5, 5));
                    for (var label : edge.getLabels()) {
                        g.setColor(theme.chart);
                        g.fillRect((int) label.getX() - 2, (int) label.getY(),
                                (int) Math.ceil(label.getWidth()) + 4, (int) label.getHeight());
                        g.setColor(theme.muted);
                        g.drawString(label.getText(), (float) label.getX(), (float) label.getY() + 11);
                    }
                }
                g.setColor(theme.muted);
                for (var node : result.nodes()) {
                    var box = node.geometry();
                    for (var port : box.getPorts())
                        g.fill(new Ellipse2D.Double(box.getX() + port.getX(), box.getY() + port.getY(), 5, 5));
                }
            } finally {
                g.dispose();
            }
        }
    }

    private static void drawEdge(Graphics2D g, ElkEdgeSection section, boolean arrow) {
        var path = new Path2D.Double();
        double x = section.getStartX();
        double y = section.getStartY();
        path.moveTo(x, y);
        for (var bend : section.getBendPoints()) {
            x = bend.getX();
            y = bend.getY();
            path.lineTo(x, y);
        }
        double endX = section.getEndX();
        double endY = section.getEndY();
        path.lineTo(endX, endY);
        g.draw(path);
        double length = Math.hypot(endX - x, endY - y);
        if (!arrow || length < 1) return;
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

    private final class NodeButton extends JButton {
        private final int index;
        private final NetworkLayout.Node node;

        NodeButton(int index, NetworkLayout.Node node) {
            this.index = index;
            this.node = node;
            setContentAreaFilled(false);
            setBorderPainted(false);
            setRolloverEnabled(true);
            getAccessibleContext().setAccessibleName(node.structure() == null
                    ? node.title() : node.structure().layer().name());
            addActionListener(event -> inspect(index, node));
        }

        @Override protected void paintComponent(Graphics graphics) {
            var theme = WorkbenchTheme.current();
            var g = (Graphics2D) graphics.create();
            try {
                antialias(g);
                var box = new RoundRectangle2D.Double(1, 1, getWidth() - 2, getHeight() - 2,
                        theme.radius, theme.radius);
                g.setColor(selected == index || getModel().isRollover() ? theme.selection : theme.surface);
                g.fill(box);
                g.setColor(selected == index || isFocusOwner() ? theme.accent : theme.rule);
                g.setStroke(new BasicStroke(isFocusOwner() ? 2f : 1f));
                g.draw(box);
                g.setColor(theme.text);
                g.setFont(NODE_TITLE);
                boolean subtitle = !node.kind().isEmpty() && !node.kind().equals(node.title());
                int baseline = getHeight() / 2 + (subtitle ? -1 : 5);
                g.drawString(fit(g, node.title(), getWidth() - 24), 12, baseline);
                if (subtitle) {
                    g.setColor(theme.muted);
                    g.setFont(NetworkLayout.EDGE_FONT);
                    g.drawString(fit(g, node.kind(), getWidth() - 24), 12, baseline + 16);
                }
            } finally {
                g.dispose();
            }
        }
    }

    private static String fit(Graphics2D graphics, String text, int width) {
        var metrics = graphics.getFontMetrics();
        if (metrics.stringWidth(text) <= width) return text;
        int end = text.length();
        while (end > 0 && metrics.stringWidth(text.substring(0, end) + "…") > width)
            end = text.offsetByCodePoints(end, -1);
        return text.substring(0, end) + "…";
    }

    private static void antialias(Graphics2D graphics) {
        graphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
    }
}
