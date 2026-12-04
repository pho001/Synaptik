package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Shared structured presentation; contains detached values and no I/O or execution callbacks. */
record InspectorContent(List<Section> sections) {
    sealed interface Item {}
    record Field(String name, String value) implements Item {}
    record Input(String name, String value, int cursor) implements Item {}
    record Tensor(String name, String type, String detail, TuiTheme.Role role) implements Item {
        Tensor(String name, String type, String detail) { this(name, type, detail, TuiTheme.Role.ACCENT); }
    }
    record Note(String text, TuiTheme.Role role) implements Item {
        Note(String text) { this(text, TuiTheme.Role.MUTED); }
    }
    record Table(List<String> columns, List<List<String>> rows) implements Item {
        Table { columns = List.copyOf(columns); rows = rows.stream().map(List::copyOf).toList(); }
    }
    record Block(List<String> lines, boolean chart) implements Item {
        Block { lines = List.copyOf(lines); }
        Block(List<String> lines) { this(lines, false); }
    }
    record Action(String id, String label, TuiTheme.Role role) implements Item {
        Action(String id, String label) { this(id, label, TuiTheme.Role.ACCENT); }
    }
    record Target(String key, int line, int section, boolean heading, String action) {}
    record Section(String title, List<Item> items) {
        Section { items = List.copyOf(items); }
    }
    record Rendered(List<AttributedString> lines, List<Integer> headings, List<Target> targets, TuiConsole.Cursor cursor) {}

    InspectorContent { sections = List.copyOf(sections); }

    static final class Builder {
        private final List<Section> sections = new ArrayList<>();
        Builder section(String title, List<? extends Item> items) {
            if (!items.isEmpty()) sections.add(new Section(title, new ArrayList<>(items)));
            return this;
        }
        InspectorContent build() { return new InspectorContent(sections); }
    }

    List<String> lines() {
        var lines = new ArrayList<String>();
        for (var section : sections) {
            lines.add(section.title());
            for (var item : section.items()) switch (item) {
                case Field field -> lines.add(field.name() + ": " + field.value());
                case Input input -> lines.add(input.name() + ": " + input.value());
                case Tensor tensor -> {
                    lines.add(tensor.name() + ": " + tensor.type());
                    if (!tensor.detail().isEmpty()) lines.add(tensor.detail());
                }
                case Note note -> lines.add(note.text());
                case Table table -> {
                    lines.add(String.join(" | ", table.columns()));
                    table.rows().forEach(row -> lines.add(String.join(" | ", row)));
                }
                case Block block -> lines.addAll(block.lines());
                case Action action -> lines.add("[ " + action.label() + " ]");
            }
        }
        return List.copyOf(lines);
    }

    Rendered render(int width, BitSet collapsed, int selected, boolean focused) {
        return render(width, collapsed, selected, focused, null);
    }

    Rendered render(int width, BitSet collapsed, int selected, boolean focused, String selectedTarget) {
        width = Math.max(1, width);
        var lines = new ArrayList<AttributedString>();
        var headings = new ArrayList<Integer>();
        var targets = new ArrayList<Target>();
        TuiConsole.Cursor cursor = null;
        int indent = width >= 4 ? 2 : 0;
        int available = Math.max(1, width - 2 * indent);
        for (int index = 0; index < sections.size(); index++) {
            var section = sections.get(index);
            if (index > 0) lines.add(StudioView.styled("", width, TuiTheme.Role.SURFACE));
            headings.add(lines.size());
            String sectionKey = "section/" + section.title();
            targets.add(new Target(sectionKey, lines.size(), index, true, null));
            String title = (collapsed.get(index) ? "▸ " : "▾ ") + section.title();
            lines.add(StudioView.styled(title, width, focused && (selectedTarget == null ? index == selected : sectionKey.equals(selectedTarget))
                    ? TuiTheme.Role.SELECTED : TuiTheme.Role.HEADER));
            if (collapsed.get(index)) continue;
            int labels = section.items().stream().map(item -> item instanceof Field field ? field.name() : item instanceof Input input ? input.name() : "")
                    .mapToInt(name -> TuiTheme.cells(TuiView.clip(name, Integer.MAX_VALUE))).max().orElse(0);
            labels = Math.min(labels, Math.min(width > 60 ? 28 : 18, available / 2));
            int itemIndex = 0;
            for (var item : section.items()) {
                String itemKey = sectionKey + "/" + itemIndex++;
                int firstLine = lines.size();
                switch (item) {
                case Field field -> field(lines, field.name(), field.value(), labels, available, indent, -1);
                case Input input -> {
                    var position = field(lines, input.name(), input.value(), labels, available, indent, input.cursor());
                    if (position != null) cursor = position;
                }
                case Tensor tensor -> {
                    append(lines, tensor.name(), available, indent, tensor.role());
                    if (!tensor.type().isEmpty()) append(lines, tensor.type(), available, indent, TuiTheme.Role.TEXT);
                    if (!tensor.detail().isEmpty()) append(lines, tensor.detail(), available, indent, TuiTheme.Role.MUTED);
                }
                case Note note -> append(lines, note.text(), available, indent, note.role());
                case Block block -> {
                    for (int row = 0; row < block.lines().size(); row++) {
                        var role = block.chart() ? LossChart.role(block.lines(), row) : null;
                        lines.add(StudioView.styled(TuiView.window(block.lines().get(row), 0, available), width,
                                role == null ? TuiTheme.Role.TEXT : role));
                    }
                }
                case Table table -> table(lines, targets, table, itemKey, index, available, indent, selectedTarget);
                case Action action -> {
                    var label = StudioView.wrap(List.of(action.label()), Math.max(1, available - 4));
                    for (int row = 0; row < label.size(); row++)
                        append(lines, (row == 0 ? "[ " : "  ") + label.get(row) + (row + 1 == label.size() ? " ]" : ""),
                                available, indent, action.role());
                }
                }
                if (!(item instanceof Table) && !(item instanceof Note) && !(item instanceof Block)) {
                    targets.add(new Target(itemKey, firstLine, index, false, item instanceof Action action ? action.id() : null));
                    if (itemKey.equals(selectedTarget)) {
                        var style = item instanceof Action action && action.role() != TuiTheme.Role.ACCENT
                                ? TuiTheme.selected(action.role()) : TuiTheme.style(TuiTheme.Role.SELECTED);
                        for (int row = firstLine; row < lines.size(); row++)
                            lines.set(row, StudioView.styled(selectedLine(lines.get(row).toString(), row == firstLine, indent), width, style));
                    }
                }
            }
        }
        return new Rendered(List.copyOf(lines), List.copyOf(headings), List.copyOf(targets), cursor);
    }

    private static TuiConsole.Cursor field(List<AttributedString> lines, String label, String value,
                                          int labels, int width, int indent, int cursor) {
        String name = TuiView.clip(label, Integer.MAX_VALUE);
        int row = lines.size();
        if (TuiTheme.cells(name) <= labels && width - labels - 2 >= 8) {
            int space = width - labels - 2;
            int left = cursor < 0 ? 0 : Math.max(0, cursor - space + 1);
            var values = cursor < 0 ? StudioView.wrap(List.of(value), space) : List.of(TuiView.window(value, left, space));
            for (int i = 0; i < values.size(); i++) {
                String text = i == 0 ? name : "";
                lines.add(new AttributedStringBuilder().style(TuiTheme.style(TuiTheme.Role.MUTED))
                        .append(" ".repeat(indent)).append(text).append(" ".repeat(labels - TuiTheme.cells(text) + 2))
                        .style(TuiTheme.style(TuiTheme.Role.TEXT)).append(values.get(i)).toAttributedString());
            }
            return cursor < 0 ? null : new TuiConsole.Cursor(row, indent + labels + 2 + Math.min(space - 1, cursor - left));
        }
        append(lines, name, width, indent, TuiTheme.Role.MUTED);
        row = lines.size();
        if (cursor < 0) append(lines, value, width, indent, TuiTheme.Role.TEXT);
        else {
            int left = Math.max(0, cursor - width + 1);
            lines.add(new AttributedString(" ".repeat(indent) + TuiView.window(value, left, width), TuiTheme.style(TuiTheme.Role.TEXT)));
            return new TuiConsole.Cursor(row, indent + Math.min(width - 1, cursor - left));
        }
        return null;
    }

    private static void table(List<AttributedString> lines, List<Target> targets, Table table,
                              String key, int section, int width, int indent, String selected) {
        int count = table.columns().size();
        if (count == 0) return;
        int[] sizes = new int[count];
        for (int col = 0; col < count; col++) {
            sizes[col] = TuiTheme.cells(TuiView.clip(table.columns().get(col), Integer.MAX_VALUE));
            for (var row : table.rows()) if (col < row.size())
                sizes[col] = Math.max(sizes[col], Math.min(48, TuiTheme.cells(TuiView.clip(row.get(col), Integer.MAX_VALUE))));
        }
        int total = java.util.Arrays.stream(sizes).sum() + (count - 1) * 2;
        boolean stacked = total > width || table.rows().stream().flatMap(List::stream).anyMatch(value -> TuiTheme.cells(TuiView.clip(value, Integer.MAX_VALUE)) > 48);
        if (!stacked) lines.add(StudioView.styled(" ".repeat(indent) + tableRow(table.columns(), sizes), width + 2 * indent, TuiTheme.Role.MUTED));
        for (int row = 0; row < table.rows().size(); row++) {
            var values = table.rows().get(row);
            String rowKey = key + "/row/" + row;
            int firstLine = lines.size();
            targets.add(new Target(rowKey, firstLine, section, false, null));
            if (stacked) {
                for (int col = 0; col < count; col++) {
                    String value = col < values.size() ? values.get(col) : "";
                    append(lines, table.columns().get(col) + ": " + value, width, indent,
                            col == 0 ? TuiTheme.Role.ACCENT : TuiTheme.Role.TEXT);
                }
                if (row + 1 < table.rows().size()) lines.add(StudioView.styled("", width, TuiTheme.Role.SURFACE));
            } else lines.add(StudioView.styled(" ".repeat(indent) + tableRow(values, sizes), width + 2 * indent, TuiTheme.Role.TEXT));
            if (rowKey.equals(selected)) for (int line = firstLine; line < lines.size(); line++)
                lines.set(line, StudioView.styled(selectedLine(lines.get(line).toString(), line == firstLine, indent), width + 2 * indent, TuiTheme.Role.SELECTED));
        }
        if (table.rows().isEmpty()) append(lines, "None", width, indent, TuiTheme.Role.MUTED);
    }

    private static String selectedLine(String text, boolean first, int indent) {
        return first && indent >= 2 && text.length() >= 2 ? "> " + text.substring(2) : text;
    }

    private static String tableRow(List<String> values, int[] sizes) {
        var line = new StringBuilder();
        for (int col = 0; col < sizes.length; col++) {
            String value = col < values.size() ? TuiView.clip(values.get(col), sizes[col]) : "";
            line.append(value);
            if (col + 1 < sizes.length) line.append(" ".repeat(sizes[col] - TuiTheme.cells(value) + 2));
        }
        return line.toString();
    }

    private static void append(List<AttributedString> lines, String value, int width, int indent, TuiTheme.Role role) {
        for (String line : StudioView.wrap(List.of(value), width))
            lines.add(new AttributedString(" ".repeat(indent) + line, TuiTheme.style(role)));
    }
}
