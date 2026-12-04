package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Declared containment, never inferred tensor dataflow. Indexed iteratively, including opaque leaves. */
final class NnStructureTree {
    private static final class Node {
        final ModelStructure structure;
        final int parent;
        final int depth;
        final TuiTheme.Role scope;
        int end;
        String label;
        boolean labelExpanded;

        Node(ModelStructure structure, int parent, int depth, TuiTheme.Role inherited) {
            this.structure = structure;
            this.parent = parent;
            this.depth = depth;
            scope = switch (structure.layer().kind()) {
                case "If", "Conditional" -> TuiTheme.Role.CONDITIONAL;
                case "While" -> TuiTheme.Role.LOOP;
                case "Scan", "RNNScan", "GRUScan", "LSTMScan" -> TuiTheme.Role.SCAN;
                default -> inherited;
            };
        }
    }
    private static final class Walk {
        final int index;
        int child;
        Walk(int index) { this.index = index; }
    }

    private final List<Node> nodes = new ArrayList<>();
    private final BitSet expanded = new BitSet();
    private final TuiViewport viewport = new TuiViewport();
    private List<Integer> visible;
    private BitSet matches;
    private String query = "";
    private int selected;

    NnStructureTree(ModelStructure root) {
        nodes.add(new Node(root, -1, 0, TuiTheme.Role.NETWORK));
        var pending = new ArrayDeque<Walk>();
        pending.push(new Walk(0));
        while (!pending.isEmpty()) {
            Walk walk = pending.peek();
            Node node = nodes.get(walk.index);
            if (walk.child == node.structure.children().size()) {
                node.end = nodes.size();
                pending.pop();
            } else {
                ModelStructure child = node.structure.children().get(walk.child++);
                int index = nodes.size();
                nodes.add(new Node(child, walk.index, node.depth + 1, node.scope));
                pending.push(new Walk(index));
            }
        }
        expanded.set(0);
        rebuild(0);
    }

    List<Integer> visibleNodes() { return visible; }
    int selected() { return selected; }
    int top() { return viewport.top(); }
    int left() { return viewport.left(); }
    String query() { return query; }
    ModelStructure selectedStructure() { return nodes.get(visible.get(selected)).structure; }
    int selectedIdentity() { return visible.isEmpty() ? -1 : visible.get(selected); }
    boolean canOpenDiagram() {
        if (visible.isEmpty()) return false;
        var block = selectedStructure();
        return !block.children().isEmpty() || LayerDiagrams.supports(block);
    }

    /** Visible rows only; depth and total network length do not increase per-frame allocations. */
    List<AttributedString> lines(int columns, int height) {
        height = Math.max(0, height);
        viewport.reveal(selected, Math.max(1, height));
        viewport.clamp(visible.size(), Math.max(1, height));
        var result = new ArrayList<AttributedString>(height);
        for (int row = viewport.top(); row < visible.size() && result.size() < height; row++) {
            var node = nodes.get(visible.get(row));
            boolean chosen = row == selected;
            var surface = chosen ? TuiTheme.style(TuiTheme.Role.SELECTED) : TuiTheme.scopeSurface(node.scope);
            var rail = chosen ? TuiTheme.style(TuiTheme.Role.SELECTED) : TuiTheme.style(node.scope);
            var line = new AttributedStringBuilder().style(surface).append(chosen ? "> " : "  ");
            int width = Math.max(0, columns - 2);
            int indent = (int) Math.min(width, Math.max(0, (long) node.depth * 2 - viewport.left()));
            for (int i = 0; i < indent; i++) line.style(rail).append((viewport.left() + i) % 2 == 0 ? '│' : ' ');
            String text = rowWindow(row, viewport.left(), width).substring(indent);
            line.style(surface).append(text);
            int padding = Math.max(0, columns - line.columnLength());
            line.style(surface).append(" ".repeat(padding));
            result.add(line.toAttributedString().columnSubSequence(0, Math.max(0, columns)));
        }
        return List.copyOf(result);
    }

    void search(String value) {
        if (query.equals(value)) return;
        query = value;
        matches = value.isEmpty() ? null : new BitSet(nodes.size());
        if (matches != null) {
            String needle = value.toLowerCase(Locale.ROOT);
            for (int i = nodes.size() - 1; i >= 0; i--) {
                Node node = nodes.get(i);
                var layer = node.structure.layer();
                boolean found = layer.name().toLowerCase(Locale.ROOT).contains(needle)
                        || layer.kind().toLowerCase(Locale.ROOT).contains(needle)
                        || layer.inputs().toString().toLowerCase(Locale.ROOT).contains(needle)
                        || layer.outputs().toString().toLowerCase(Locale.ROOT).contains(needle)
                        || layer.stateNames().stream().anyMatch(name -> name.toLowerCase(Locale.ROOT).contains(needle))
                        || node.structure.attributes().entrySet().stream().anyMatch(entry ->
                                entry.getKey().toLowerCase(Locale.ROOT).contains(needle)
                                        || entry.getValue().toLowerCase(Locale.ROOT).contains(needle));
                if (found) matches.set(i);
                if (matches.get(i) && node.parent >= 0) {
                    matches.set(node.parent);
                    expanded.set(node.parent);
                }
            }
        }
        rebuild(0);
    }

    void handle(TuiConsole.Key key, int height) {
        if (visible.isEmpty()) {
            viewport.handle(key, 0, height);
            return;
        }
        int index = visible.get(selected);
        int page = Math.max(1, height);
        switch (key.kind()) {
            case UP -> selected = Math.max(0, selected - 1);
            case DOWN -> selected = Math.min(visible.size() - 1, selected + 1);
            case PAGE_UP -> selected = Math.max(0, selected - page);
            case PAGE_DOWN -> selected = (int) Math.min(visible.size() - 1L, (long) selected + page);
            case HOME -> { selected = 0; viewport.handle(key, visible.size(), height); }
            case END -> selected = visible.size() - 1;
            case LEFT, RIGHT -> viewport.handle(key, visible.size(), height);
            case CHARACTER -> {
                switch (key.character()) {
                    case ' ' -> { if (expanded.get(index)) collapse(index); else expand(index); }
                    case '+' -> expand(index);
                    case '-' -> collapse(index);
                    default -> { }
                }
            }
            default -> { }
        }
        viewport.reveal(selected, height);
    }

    private void expand(int index) {
        if (!nodes.get(index).structure.children().isEmpty() && !expanded.get(index)) {
            expanded.set(index);
            rebuild(index);
        }
    }

    private void collapse(int index) {
        if (!expanded.get(index) || nodes.get(index).structure.children().isEmpty()) {
            index = nodes.get(index).parent;
            if (index < 0) return;
        }
        expanded.clear(index);
        rebuild(index);
    }

    void select(ModelStructure block) {
        for (int i = 0; i < nodes.size(); i++) if (nodes.get(i).structure == block) {
            int parent = nodes.get(i).parent;
            while (parent >= 0) { expanded.set(parent); parent = nodes.get(parent).parent; }
            matches = null; rebuild(i); return;
        }
    }

    private void rebuild(int keep) {
        var rows = new ArrayList<Integer>();
        for (int i = 0; i < nodes.size();) {
            if (matches != null && !matches.get(i)) { i = nodes.get(i).end; continue; }
            rows.add(i);
            i = expanded.get(i) ? i + 1 : nodes.get(i).end;
        }
        visible = List.copyOf(rows);
        int found = Collections.binarySearch(visible, keep);
        selected = found >= 0 ? found : 0;
    }

    /** Virtual indentation keeps even a deeply nested visible row bounded by terminal width. */
    String rowWindow(int row, int left, int columns) {
        if (columns <= 0) return "";
        int index = visible.get(row);
        Node node = nodes.get(index);
        long indentation = (long) node.depth * 2;
        int blank = (int) Math.min(columns, Math.max(0, indentation - left));
        if (blank == columns) return " ".repeat(blank);
        boolean open = expanded.get(index);
        if (node.label == null || node.labelExpanded != open) {
            var layer = node.structure.layer();
            String marker = node.structure.children().isEmpty() ? "· " : open ? "▾ " : "▸ ";
            node.label = marker + layer.kind() + " " + layer.name() + " | " + ports(layer.inputs()) + " -> " + ports(layer.outputs());
            node.labelExpanded = open;
        }
        return " ".repeat(blank) + TuiView.window(node.label, (int) Math.max(0, left - indentation), columns - blank);
    }

    private static String ports(List<TensorDescriptor> descriptors) {
        return descriptors.isEmpty() ? "(none)" : String.join(", ", descriptors.stream()
                .map(value -> value.dataType() + " " + value.shape()).toList());
    }

    List<StateEntry> selectedStates(StateSchema schema) {
        if (visible.isEmpty()) return List.of();
        int index = visible.get(selected);
        var names = new LinkedHashSet<String>();
        for (int i = index; i < nodes.get(index).end; i++) names.addAll(nodes.get(i).structure.layer().stateNames());
        return names.stream().map(schema::entry).toList();
    }

    List<String> selectedDetails(List<StateEntry> states) {
        var structure = selectedStructure();
        var layer = structure.layer();
        var lines = new ArrayList<String>();
        lines.add("Name: " + layer.name());
        lines.add("Kind: " + layer.kind());
        if (LayerDiagrams.supports(structure)) lines.add("Internal operations: g to open logical layer equations");
        lines.add("Declared children: " + structure.children().size() + " (containment, not tensor dataflow)");
        for (int i = 0; i < layer.inputs().size(); i++) lines.add("input[" + i + "]: " + layer.inputs().get(i));
        for (int i = 0; i < layer.outputs().size(); i++) lines.add("output[" + i + "]: " + layer.outputs().get(i));
        if (structure.attributes().isEmpty()) lines.add("Declared configuration: none stored");
        else structure.attributes().entrySet().stream().sorted(java.util.Map.Entry.comparingByKey())
                .forEach(entry -> lines.add("config " + entry.getKey() + ": " + entry.getValue()));
        lines.add("Direct canonical state links: " + layer.stateNames().size());
        lines.add("Unique referenced state in this subtree: " + states.size() + " (shared links counted once)");
        for (StateRole role : StateRole.values()) {
            int count = 0;
            long elements = 0;
            long bytes = 0;
            for (StateEntry entry : states) {
                if (entry.role() != role) continue;
                count++;
                elements = Math.addExact(elements, entry.descriptor().shape().elementCount());
                bytes = Math.addExact(bytes, entry.byteSize());
            }
            if (count != 0) lines.add(role + ": " + count + " unique tensors, " + elements + " elements, " + bytes + " logical bytes");
        }
        for (String name : layer.stateNames()) lines.add("state -> " + name);
        for (StateEntry entry : states) lines.add("canonical " + entry.name() + " | " + entry.role() + " | "
                + entry.descriptor() + " | " + entry.byteSize() + " logical bytes");
        lines.add("Only declared metadata is shown; opaque blocks have no reconstructed internals or activation values.");
        return List.copyOf(lines);
    }
}
