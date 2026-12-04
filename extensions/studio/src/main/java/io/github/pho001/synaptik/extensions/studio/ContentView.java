package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import org.jline.utils.AttributedString;

/** Persistent document selection, folding and scrolling, independent of live values. */
final class ContentView {
    private final Set<String> collapsed = new HashSet<>();
    private final Set<String> searchCollapsed = new HashSet<>();
    private final TuiViewport viewport = new TuiViewport();
    private String selected;
    private String query = "";
    private boolean manualScroll;
    private int lastWidth = -1, lastLine = -1;

    String query() { return query; }
    String selectionKey() { return selected == null ? "" : selected; }
    int top() { return viewport.top(); }
    boolean navigationLeft(InspectorContent content, int width) {
        for (var target : render(content, width).targets()) if (target.key().equals(selected))
            return !target.heading() || folds().contains(filtered(content).sections().get(target.section()).title());
        return true;
    }
    void search(String value) { query = value; selected = null; searchCollapsed.clear(); manualScroll = false; viewport.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 0, 1); }
    private Set<String> folds() { return query.isEmpty() ? collapsed : searchCollapsed; }
    String selectedAction(InspectorContent content, int width) {
        for (var target : render(content, width).targets()) if (target.key().equals(selected)) return target.action();
        return null;
    }
    InspectorContent details(InspectorContent content, int width) {
        var rendered = render(content, width);
        var filtered = filtered(content);
        for (var target : rendered.targets()) if (target.key().equals(selected)) {
            var section = filtered.sections().get(target.section());
            if (target.heading()) return new InspectorContent.Builder().section("Section", List.of(
                    new InspectorContent.Field("Name", section.title()),
                    new InspectorContent.Note("Enter or Space expands or collapses this section."))).build();
            String suffix = target.key().substring(("section/" + section.title() + "/").length());
            int slash = suffix.indexOf('/');
            int item = Integer.parseInt(slash < 0 ? suffix : suffix.substring(0, slash));
            var value = section.items().get(item);
            if (value instanceof InspectorContent.Table table && slash >= 0) {
                int row = Integer.parseInt(suffix.substring(suffix.lastIndexOf('/') + 1));
                var fields = new ArrayList<InspectorContent.Item>();
                for (int i = 0; i < table.columns().size(); i++) fields.add(new InspectorContent.Field(table.columns().get(i),
                        i < table.rows().get(row).size() ? table.rows().get(row).get(i) : ""));
                return new InspectorContent.Builder().section(section.title(), fields).build();
            }
            if (value instanceof InspectorContent.Action action) return new InspectorContent.Builder().section("Action", List.of(
                    new InspectorContent.Field("Name", action.label()), new InspectorContent.Note("Enter activates the selected action."))).build();
            return new InspectorContent.Builder().section(section.title(), List.of(value)).build();
        }
        return new InspectorContent.Builder().section("Selection", List.of(new InspectorContent.Note("No matching entries."))).build();
    }
    void selectAction(InspectorContent content, String action, int width) {
        for (var target : render(content, width).targets()) if (action.equals(target.action())) { selected = target.key(); return; }
    }

    private InspectorContent filtered(InspectorContent content) {
        if (query.isEmpty()) return content;
        String needle = query.toLowerCase(Locale.ROOT);
        var sections = new ArrayList<InspectorContent.Section>();
        for (var section : content.sections()) {
            if (section.title().toLowerCase(Locale.ROOT).contains(needle)) { sections.add(section); continue; }
            var items = new ArrayList<InspectorContent.Item>();
            for (var item : section.items()) {
                if (item instanceof InspectorContent.Table table) {
                    var rows = table.rows().stream().filter(row -> String.join(" ", row).toLowerCase(Locale.ROOT).contains(needle)).toList();
                    if (!rows.isEmpty()) items.add(new InspectorContent.Table(table.columns(), rows));
                } else if (new InspectorContent(List.of(new InspectorContent.Section("", List.of(item))))
                        .lines().stream().anyMatch(line -> line.toLowerCase(Locale.ROOT).contains(needle))) items.add(item);
            }
            if (!items.isEmpty()) sections.add(new InspectorContent.Section(section.title(), items));
        }
        return new InspectorContent(sections);
    }

    private InspectorContent.Rendered render(InspectorContent content, int width) {
        content = filtered(content);
        var folds = new BitSet();
        for (int i = 0; i < content.sections().size(); i++)
            if (folds().contains(content.sections().get(i).title())) folds.set(i);
        var rendered = content.render(Math.max(1, width), folds, -1, true, selected == null ? "" : selected);
        if (rendered.targets().stream().noneMatch(target -> target.key().equals(selected))) {
            selected = rendered.targets().isEmpty() ? null : rendered.targets().getFirst().key();
            rendered = content.render(Math.max(1, width), folds, -1, true, selected == null ? "" : selected);
        }
        return rendered;
    }

    List<AttributedString> lines(InspectorContent content, int width, int height) {
        if (height <= 0) return List.of();
        var rendered = render(content, width);
        if (rendered.lines().isEmpty()) return List.of(StudioView.styled("No matching entries.", Math.max(0, width), TuiTheme.Role.MUTED));
        for (var target : rendered.targets()) if (target.key().equals(selected)) {
            if (!manualScroll && (lastWidth != width || lastLine != target.line())) viewport.reveal(target.line(), height);
            lastLine = target.line(); break;
        }
        lastWidth = width;
        viewport.clamp(rendered.lines().size(), height);
        return rendered.lines().subList(viewport.top(), Math.min(rendered.lines().size(), viewport.top() + height)).stream()
                .map(line -> line.columnSubSequence(0, Math.max(0, width))).toList();
    }

    String handle(TuiConsole.Key key, InspectorContent content, int width, int height) {
        var rendered = render(content, width);
        var targets = rendered.targets();
        if (targets.isEmpty()) return null;
        int index = 0;
        for (int i = 0; i < targets.size(); i++) if (targets.get(i).key().equals(selected)) index = i;
        var target = targets.get(index);
        switch (key.kind()) {
            case UP, DOWN, HOME, END -> {
                manualScroll = false;
                index = key.kind() == TuiConsole.Kind.HOME ? 0 : key.kind() == TuiConsole.Kind.END ? targets.size() - 1
                        : Math.clamp(index + (key.kind() == TuiConsole.Kind.UP ? -1 : 1), 0, targets.size() - 1);
                selected = targets.get(index).key();
                viewport.reveal(targets.get(index).line(), height);
            }
            case ENTER, CHARACTER, LEFT, RIGHT -> {
                if (manualScroll && (target.line() < viewport.top() || target.line() >= viewport.top() + Math.max(1, height))) return null;
                boolean toggle = key.kind() == TuiConsole.Kind.ENTER || key.kind() == TuiConsole.Kind.CHARACTER && key.character() == ' ';
                if (key.kind() == TuiConsole.Kind.ENTER && target.action() != null) return target.action();
                if (target.heading() && (toggle || key.kind() == TuiConsole.Kind.LEFT || key.kind() == TuiConsole.Kind.RIGHT)) {
                    String title = filtered(content).sections().get(target.section()).title();
                    if (key.kind() == TuiConsole.Kind.RIGHT || toggle && folds().contains(title)) folds().remove(title);
                    else folds().add(title);
                    var changed = render(content, width);
                    for (var next : changed.targets()) if (next.key().equals(selected)) viewport.reveal(next.line(), height);
                }
            }
            case PAGE_UP, PAGE_DOWN -> {
                manualScroll = true;
                viewport.handle(key, rendered.lines().size(), height);
            }
            default -> { }
        }
        return null;
    }

    TuiFrame frame(String title, String subtitle, InspectorContent content, TuiShortcuts keys,
                   String notice, int columns, int rows) {
        int width = Math.max(0, columns - 1);
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled(title, width, TuiTheme.Role.ACCENT));
        if (!subtitle.isEmpty()) lines.add(StudioView.styled(subtitle, width, TuiTheme.Role.MUTED));
        int header = lines.size();
        lines.addAll(lines(content, width, Math.max(0, rows - header - 2)));
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.SURFACE));
        lines.add(TuiTheme.status(TuiView.clip(notice, width), width));
        lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        return new TuiFrame(lines, keys, title);
    }
}
