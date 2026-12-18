package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.KeyboardFocusManager;
import java.awt.Point;
import java.util.ArrayDeque;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.Predicate;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import javax.swing.BorderFactory;
import javax.swing.ButtonGroup;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JToggleButton;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import org.eclipse.elk.core.options.Direction;

@SuppressWarnings("serial")
public final class NetworkDiagram extends JPanel {
    private final ArrayDeque<ModelStructure> scopes = new ArrayDeque<>();
    private final JLabel scopeTitle = new JLabel();
    private final JScrollPane viewport = new JScrollPane();
    private final JTextArea details = new JTextArea();
    private final JButton back = SwingControls.button("Back", this::back);
    private final JButton open = SwingControls.button("Open block", this::open);
    private final Consumer<ModelStructure> selection;
    private final BiConsumer<ModelStructure, NetworkCanvas> configureCanvas;
    private final boolean inlineGroups;
    private final Supplier<Map<String, Map<String, Point>>> placements;
    private final Set<String> expanded = new HashSet<>();
    private AuthoredRegion.View authoredView;
    private SwingWorker<NetworkLayout.Result, Void> job;
    private ModelStructure selectedBlock;
    private boolean focusCanvas;
    private Direction direction = Direction.RIGHT;
    private boolean layerDetails = true;

    public NetworkDiagram(ModelStructure root) {
        this(root, structure -> {}, (scope, canvas) -> {}, false, Map::of, List.of());
    }

    public static NetworkDiagram authored(Model.Source source) {
        var root = source.structure();
        return new NetworkDiagram(root, structure -> {}, (scope, canvas) -> {}, false, Map::of,
                AuthoredRegion.from(source, root));
    }

    NetworkDiagram(ModelStructure root, Consumer<ModelStructure> selection,
                   BiConsumer<ModelStructure, NetworkCanvas> configureCanvas,
                   Supplier<Map<String, Map<String, Point>>> placements) {
        this(root, selection, configureCanvas, true, placements, List.of());
    }

    private NetworkDiagram(ModelStructure root, Consumer<ModelStructure> selection,
                           BiConsumer<ModelStructure, NetworkCanvas> configureCanvas, boolean inlineGroups,
                           Supplier<Map<String, Map<String, Point>>> placements, List<AuthoredRegion> regions) {
        super(new BorderLayout(0, 10));
        this.selection = selection;
        this.configureCanvas = configureCanvas;
        this.inlineGroups = inlineGroups;
        this.placements = placements;
        scopes.push(root);
        authoredView = regions.isEmpty() ? null : AuthoredRegion.View.from(regions.getFirst(), root);
        if (!inlineGroups) addFigureControls(regions);

        WorkbenchTheme.style(viewport, theme -> {
            viewport.setBorder(BorderFactory.createLineBorder(theme.rule));
            viewport.getViewport().setBackground(theme.chart);
        });
        viewport.getVerticalScrollBar().setUnitIncrement(20);
        viewport.getHorizontalScrollBar().setUnitIncrement(20);
        if (inlineGroups) viewport.getViewport().addChangeListener(event -> {
            if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.positionGroupToggles();
        });
        viewport.setPreferredSize(new Dimension(560, 145));
        viewport.getAccessibleContext().setAccessibleName(inlineGroups ? "Model canvas" : "Network graph");
        add(viewport, BorderLayout.CENTER);

        details.setEditable(false);
        details.setLineWrap(true);
        details.setWrapStyleWord(true);
        details.setRows(3);
        WorkbenchTheme.style(details, theme -> {
            details.setForeground(theme.muted);
            details.setBackground(theme.surface);
        });
        details.getAccessibleContext().setAccessibleName("Layer details");
        if (!inlineGroups) {
            var inspector = new JPanel(new BorderLayout(8, 0));
            inspector.setOpaque(false);
            var detailScroll = new JScrollPane(details);
            detailScroll.setBorder(BorderFactory.createEmptyBorder());
            inspector.add(detailScroll, BorderLayout.CENTER);
            var actions = new JPanel(new FlowLayout(FlowLayout.RIGHT, 0, 0));
            actions.setOpaque(false);
            actions.add(open);
            inspector.add(actions, BorderLayout.EAST);
            add(inspector, BorderLayout.SOUTH);
        }
        inspect(null);
        relayout();
    }

    private void addFigureControls(List<AuthoredRegion> regions) {
        setBorder(BorderFactory.createEmptyBorder(14, 14, 6, 14));

        var heading = new JPanel(new BorderLayout(5, 0));
        heading.setOpaque(false);
        WorkbenchTheme.heading(scopeTitle, 17f);
        heading.add(scopeTitle, BorderLayout.CENTER);
        var controls = new JPanel(new FlowLayout(FlowLayout.RIGHT, 5, 0));
        controls.setOpaque(false);
        var horizontal = new JToggleButton("Horizontal", true);
        var vertical = new JToggleButton("Vertical");
        var directions = new ButtonGroup();
        directions.add(horizontal);
        directions.add(vertical);
        horizontal.addActionListener(event -> arrange(Direction.RIGHT));
        vertical.addActionListener(event -> arrange(Direction.DOWN));
        controls.add(back);
        if (regions.size() > 1) {
            var picker = new JComboBox<>(regions.toArray(AuthoredRegion[]::new));
            picker.getAccessibleContext().setAccessibleName("Graph region");
            picker.addActionListener(event -> {
                var root = scopes.getLast();
                scopes.clear();
                scopes.push(root);
                authoredView = AuthoredRegion.View.from(picker.getItemAt(picker.getSelectedIndex()), root);
                inspect(null);
                relayout();
            });
            controls.add(picker);
        }
        controls.add(horizontal);
        controls.add(vertical);
        var details = new JToggleButton("Layer details", true);
        details.setToolTipText("Show layer parameters and names on blocks");
        details.addItemListener(event -> showLayerDetails(details.isSelected()));
        controls.add(details);
        heading.add(controls, BorderLayout.EAST);
        add(heading, BorderLayout.NORTH);
    }

    void arrange(Direction direction) {
        this.direction = direction;
        relayout(selectedBlock);
    }

    Direction direction() { return direction; }
    JTextArea connectionDetails() { return details; }

    void showLayerDetails(boolean show) {
        layerDetails = show;
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.showLayerDetails(show);
    }

    void cancelLayout() {
        if (job != null) job.cancel(true);
    }

    void scope(ModelStructure root) {
        scope(root, null);
    }

    void scope(ModelStructure root, Predicate<ModelStructure> select) {
        scopes.clear();
        scopes.push(root);
        if (select != null && reveal(select)) return;
        inspect(null);
        relayout();
    }

    void refresh(ModelStructure root) {
        var position = viewport.getViewport().getViewPosition();
        scopes.clear();
        scopes.push(root);
        var path = new ArrayDeque<ModelStructure>();
        var selection = selectedBlock;
        if (selection != null && find(root, node -> sameBlock(node, selection), path))
            relayout(path.getLast(), position);
        else {
            inspect(null);
            relayout(null, position);
        }
    }

    private static boolean sameBlock(ModelStructure node, ModelStructure selection) {
        String initializer = selection.attributes().get("onnxInitializer");
        return initializer == null ? node.layer().name().equals(selection.layer().name())
                : initializer.equals(node.attributes().get("onnxInitializer"));
    }

    void showGroup(ModelStructure root, String name) {
        expanded.add(name);
        focusCanvas = true;
        scope(root, child -> name.equals(child.attributes().get("onnxGroup")));
    }

    boolean reveal(Predicate<ModelStructure> match) {
        var path = new ArrayDeque<ModelStructure>();
        if (!find(scopes.getLast(), match, path)) return false;
        var target = path.removeLast();
        if (inlineGroups) {
            for (var scope : path)
                if (scope.layer().kind().equals("Group")) expanded.add(scope.layer().name());
        } else {
            scopes.clear();
            path.forEach(scopes::push);
        }
        inspect(null);
        relayout(target);
        return true;
    }

    private static boolean find(ModelStructure scope, Predicate<ModelStructure> match, ArrayDeque<ModelStructure> path) {
        path.addLast(scope);
        for (var child : scope.children()) {
            if (!match.test(child)) continue;
            path.addLast(child);
            return true;
        }
        for (var child : scope.children())
            if (!child.children().isEmpty() && find(child, match, path)) return true;
        path.removeLast();
        return false;
    }

    private void back() {
        if (scopes.size() < 2) return;
        scopes.pop();
        if (authoredView != null) authoredView = authoredView.parent;
        inspect(null);
        relayout();
    }

    public java.awt.Component snapshotView() {
        var view = viewport.getViewport().getView();
        return view instanceof NetworkCanvas ? view : null;
    }

    private void open() {
        open(selectedBlock);
    }

    private void open(ModelStructure block) {
        if (!canOpen(block)) return;
        if (authoredView != null) authoredView = authoredView.children.get(block);
        scopes.push(block);
        inspect(null);
        relayout();
    }

    private boolean canOpen(ModelStructure block) {
        return block != null && block != scopes.peek()
                && (authoredView == null ? !block.children().isEmpty() : authoredView.children.containsKey(block));
    }

    private void toggle(ModelStructure block) {
        String name = block.layer().name();
        if (!expanded.remove(name)) expanded.add(name);
        relayout(block);
    }

    private void relayout() {
        relayout(null);
    }

    private void relayout(ModelStructure target) {
        relayout(target, null);
    }

    private void relayout(ModelStructure target, Point position) {
        var scope = scopes.peek();
        var path = scopes.reversed().stream().map(item -> item.layer().name()).collect(Collectors.joining(" › "));
        scopeTitle.setText(path + " · " + scope.layer().kind());
        scopeTitle.putClientProperty("html.disable", true);
        back.setEnabled(scopes.size() > 1);
        var direction = this.direction;
        var view = authoredView;
        var groups = Set.copyOf(expanded);
        var points = placements.get();
        if (job != null) job.cancel(true);
        var owner = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
        focusCanvas |= inlineGroups && owner != null && SwingUtilities.isDescendingFrom(owner, viewport);
        viewport.setViewportView(new JLabel("Laying out model…", JLabel.CENTER));
        job = new SwingWorker<>() {
            @Override protected NetworkLayout.Result doInBackground() {
                return view == null ? NetworkLayout.compute(scope, direction, groups, points)
                        : NetworkLayout.compute(view, direction);
            }

            @Override protected void done() {
                if (job != this || isCancelled()) return;
                try {
                    var result = get();
                    var canvas = inlineGroups
                            ? new NetworkCanvas(result, null, NetworkDiagram.this::inspect, Map.of(), null, null,
                                    new NetworkCanvas.Groups(NetworkDiagram.this::toggle, configureCanvas))
                            : new NetworkCanvas(result, null, NetworkDiagram.this::inspect, Map.of(), null,
                                    node -> open(node.structure()));
                    configureCanvas.accept(scope, canvas);
                    canvas.showLayerDetails(layerDetails);
                    viewport.setViewportView(canvas);
                    if (focusCanvas) {
                        focusCanvas = false;
                        canvas.requestFocusInWindow();
                    }
                    int height = Math.clamp(canvas.getPreferredSize().height + 20, 145, 450);
                    viewport.setPreferredSize(new Dimension(560, height));
                    revalidate();
                    var selected = target == null ? null : canvas.nodeFor(target);
                    if (selected != null) inspect(selected);
                    if (selected != null || position != null) SwingUtilities.invokeLater(() -> {
                        if (viewport.getViewport().getView() != canvas) return;
                        if (position != null) viewport.getViewport().setViewPosition(position);
                        else if (selected != null) canvas.scrollTo(selected);
                    });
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

    void inspect(NetworkLayout.Node node) {
        var canvas = snapshotView() instanceof NetworkCanvas current ? current : null;
        if (canvas != null) canvas.select(node);
        selectedBlock = node == null ? null : node.structure();
        open.setEnabled(canOpen(selectedBlock));
        if (node == null) {
            details.setText("Select a node to inspect its ports and state.");
        } else {
            var text = new StringBuilder(node.name());
            if (!node.kind().isEmpty()) text.append(" · ").append(node.kind());
            var attributes = selectedBlock == null ? Map.<String, String>of() : selectedBlock.attributes();
            appendPorts(text, node, false, attributes, canvas);
            appendPorts(text, node, true, attributes, null);
            if (selectedBlock != null && !selectedBlock.layer().stateNames().isEmpty())
                text.append("\nState: ").append(String.join(", ", selectedBlock.layer().stateNames()));
            details.setText(text.toString());
            details.setCaretPosition(0);
        }
        selection.accept(selectedBlock);
        viewport.getViewport().repaint();
    }

    private static void appendPorts(StringBuilder text, NetworkLayout.Node node, boolean output,
                                    Map<String, String> attributes, NetworkCanvas canvas) {
        var ports = output ? node.outputs() : node.inputs();
        var role = output ? "Out" : "In";
        var nameKey = output ? "outputName/" : "inputName/";
        for (int i = 0; i < ports.size(); i++) {
            var port = ports.get(i);
            text.append('\n').append(role).append(' ').append(i + 1).append("   ");
            String name = node.boundaryName(i);
            if (name == null) name = attributes.get(nameKey + i);
            if (name != null) text.append(name).append("   ");
            text.append(port.dataType()).append(' ').append(port.shape());
            var source = canvas == null ? null : canvas.sourceOf(node, i);
            if (source != null) {
                var boundary = source.node().boundaryName(source.index());
                if (boundary != null) text.append("   ← ").append(boundary);
            }
        }
    }

}
