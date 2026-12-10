package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Point;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;
import java.util.function.Function;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.JTree;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.ToolTipManager;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.tree.DefaultMutableTreeNode;
import javax.swing.tree.DefaultTreeCellRenderer;
import javax.swing.tree.DefaultTreeModel;
import javax.swing.tree.TreeSelectionModel;

@SuppressWarnings("serial")
final class ModelCatalogPanel extends JPanel {
    private final JTextField layerSearch = new JTextField();
    private final JTree palette = new JTree();
    private final Consumer<ModelLayerCatalog> activate;
    private Function<ModelLayerCatalog, String> dragHint = layer -> null;

    ModelCatalogPanel(Consumer<ModelLayerCatalog> activate) {
        super(new BorderLayout(4, 6));
        this.activate = activate;
        setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        setMinimumSize(new Dimension(145, 140));
        var title = new JLabel("Model catalog");
        WorkbenchTheme.heading(title, 15f);
        var header = new JPanel(new BorderLayout(0, 6));
        header.add(title, BorderLayout.NORTH);
        layerSearch.putClientProperty("JTextField.placeholderText", "Find a model block");
        layerSearch.getAccessibleContext().setAccessibleName("Find a model block");
        layerSearch.getDocument().addDocumentListener(new DocumentListener() {
            @Override public void insertUpdate(DocumentEvent event) { refreshCatalog(); }
            @Override public void removeUpdate(DocumentEvent event) { refreshCatalog(); }
            @Override public void changedUpdate(DocumentEvent event) { refreshCatalog(); }
        });
        header.add(layerSearch, BorderLayout.CENTER);
        add(header, BorderLayout.NORTH);

        palette.setRootVisible(false);
        palette.setShowsRootHandles(true);
        palette.setRowHeight(23);
        palette.getSelectionModel().setSelectionMode(TreeSelectionModel.SINGLE_TREE_SELECTION);
        palette.getAccessibleContext().setAccessibleName("Model catalog");
        palette.setCellRenderer(new DefaultTreeCellRenderer() {
            @Override public java.awt.Component getTreeCellRendererComponent(JTree tree, Object value, boolean selected,
                                                                             boolean expanded, boolean leaf, int row, boolean focus) {
                super.getTreeCellRendererComponent(tree, value, selected, expanded, leaf, row, focus);
                setIcon(null);
                setFont(leaf ? tree.getFont() : tree.getFont().deriveFont(Font.BOLD));
                setToolTipText(null);
                if (value instanceof DefaultMutableTreeNode node) {
                    if (node.getUserObject() instanceof ModelLayerCatalog layer) setToolTipText(dragHint.apply(layer));
                    if (!selected && node.getParent() == tree.getModel().getRoot()) {
                        for (var section : ModelLayerCatalog.Section.values())
                            if (section.label.equals(node.getUserObject()))
                                setForeground(ModelLayerCatalog.styleFor(section).accent(WorkbenchTheme.current()));
                    }
                }
                return this;
            }
        });
        palette.addMouseListener(new MouseAdapter() {
            @Override public void mouseClicked(MouseEvent event) {
                if (event.getClickCount() == 2 && SwingUtilities.isLeftMouseButton(event)
                        && palette.getPathForLocation(event.getX(), event.getY()) != null) activateSelected();
            }
        });
        palette.getInputMap().put(KeyStroke.getKeyStroke(KeyEvent.VK_ENTER, 0), "activateBlock");
        palette.getActionMap().put("activateBlock", new AbstractAction() {
            @Override public void actionPerformed(ActionEvent event) { activateSelected(); }
        });
        refreshCatalog();
        add(new JScrollPane(palette), BorderLayout.CENTER);
    }

    private void activateSelected() {
        var block = selected();
        if (block != null) activate.accept(block);
    }

    JTree tree() { return palette; }

    void describeDrag(Function<ModelLayerCatalog, String> hint) {
        dragHint = hint;
        ToolTipManager.sharedInstance().registerComponent(palette);
    }

    ModelLayerCatalog blockAt(Point point) {
        int row = palette.getClosestRowForLocation(point.x, point.y);
        var bounds = palette.getRowBounds(row);
        if (bounds == null || point.y < bounds.y || point.y >= bounds.y + bounds.height) return null;
        return palette.getPathForRow(row).getLastPathComponent() instanceof DefaultMutableTreeNode node
                && node.getUserObject() instanceof ModelLayerCatalog layer ? layer : null;
    }

    private void refreshCatalog() {
        var root = new DefaultMutableTreeNode();
        var sections = new EnumMap<ModelLayerCatalog.Section, DefaultMutableTreeNode>(ModelLayerCatalog.Section.class);
        var groups = new LinkedHashMap<String, DefaultMutableTreeNode>();
        var query = layerSearch.getText().strip().toLowerCase(Locale.ROOT);
        var terms = List.of(query.split("\\s+"));
        for (var layer : ModelLayerCatalog.values()) {
            var keywords = layer.keywords();
            if (terms.stream().anyMatch(term -> !keywords.contains(term))) continue;
            var section = sections.computeIfAbsent(layer.section(), key -> new DefaultMutableTreeNode(key.label));
            var group = layer.category.equals(layer.section().label) ? section : groups.computeIfAbsent(layer.category, category -> {
                var branch = new DefaultMutableTreeNode(category);
                section.add(branch);
                return branch;
            });
            group.add(new DefaultMutableTreeNode(layer));
        }
        sections.values().forEach(root::add);
        if (sections.isEmpty()) root.add(new DefaultMutableTreeNode("No matching blocks"));
        palette.setModel(new DefaultTreeModel(root));
        if (query.isEmpty()) {
            palette.expandRow(0);
            palette.expandRow(1);
        } else for (int i = 0; i < palette.getRowCount(); i++) palette.expandRow(i);
    }

    ModelLayerCatalog selected() {
        return palette.getLastSelectedPathComponent() instanceof DefaultMutableTreeNode node
                && node.getUserObject() instanceof ModelLayerCatalog layer ? layer : null;
    }

}
