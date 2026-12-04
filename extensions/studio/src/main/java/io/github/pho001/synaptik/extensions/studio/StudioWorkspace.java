package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.BitSet;
import java.util.function.Consumer;
import java.util.function.Supplier;
import org.jline.terminal.Size;
import org.jline.utils.AttributedString;

/** Adapts existing task frames into Studio without changing their scrolling or input contracts. */
final class StudioWorkspace {
    private static final TuiShortcuts DETAIL_KEYS = TuiShortcuts.of("Left content", "Up/Down scroll", "PgUp/PgDn page",
            "Home/End edges", "Esc/q workspace").withPanels();
    private static final TuiShortcuts SECTION_KEYS = TuiShortcuts.of("Tab/S-Tab section", "Enter/Space fold",
            "Left collapse/content", "Right expand", "Up/Down scroll", "PgUp/PgDn page", "Home/End edges", "Esc/q workspace").withPanels();
    private static final TuiShortcuts ACTION_KEYS = TuiShortcuts.of("Up/Down select", "Enter edit or fold",
            "Left diagram", "PgUp/PgDn page", "F6/S-F6 panels").withPanels();
    enum Focus { NAVIGATION, CONTENT, DETAILS }
    record Rendered(TuiFrame frame, TuiConsole.Cursor cursor) {}
    record DetailContent(Object key, String title, List<String> lines, InspectorContent inspector) {
        DetailContent { lines = List.copyOf(lines); }
        DetailContent(Object key, String title, List<String> lines) { this(key, title, lines, null); }
        DetailContent(Object key, String title, InspectorContent inspector) { this(key, title, inspector.lines(), inspector); }
    }
    /** A scoped provider owns its own scroll position, including across nested dialogs. */
    static final class Details {
        private final Supplier<DetailContent> source;
        private final Consumer<String> action;
        private final TuiViewport viewport = new TuiViewport();
        private final BitSet collapsed = new BitSet();
        private ContentView controls;
        private int section;
        private Object key;
        Details(Supplier<DetailContent> source) { this(source, null); }
        Details(Supplier<DetailContent> source, Consumer<String> action) {
            this.source = source;
            this.action = action;
        }
        private DetailContent current() {
            var value = source.get();
            if (!java.util.Objects.equals(key, value.key())) {
                viewport.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 0, 1);
                collapsed.clear();
                section = 0;
                if (action != null) controls = new ContentView();
                key = value.key();
            }
            return value;
        }
    }
    private final TuiNavigation navigation;
    private final EnumMap<TuiNavigation.Task, TuiViewport> positions = new EnumMap<>(TuiNavigation.Task.class);
    private final TuiViewport homeDetails = new TuiViewport();
    private Focus focus = Focus.CONTENT;
    private Details customDetails;
    private TuiFrame currentContent;
    private boolean destinations;
    private TuiNavigation.Section navSelection;
    private Supplier<String> activity = () -> "";
    void enableNavigation(Supplier<String> activity) { destinations = true; this.activity = activity; }
    void destination(TuiNavigation.Section section) { navSelection = section; focus = Focus.CONTENT; }


    StudioWorkspace(TuiNavigation navigation) { this.navigation = navigation; }
    Focus focus() { return focus; }
    void focus(Focus value) { focus = value; }
    Details setDetails(Details next) {
        Details previous = customDetails;
        customDetails = next;
        return previous;
    }
    TuiShortcuts shortcuts(TuiShortcuts content) {
        return shortcuts(content, false);
    }
    TuiShortcuts shortcuts(TuiShortcuts content, boolean navigationLeft) {
        if (focus == Focus.NAVIGATION) return TuiShortcuts.of("Up/Down section", "Enter open section", "Right content", "F6/S-F6 panels", "Esc content");
        if (focus != Focus.DETAILS) return (destinations && navigationLeft ? content.withNavigationLeft() : content).withPanels();
        if (customDetails != null && customDetails.action != null) return ACTION_KEYS;
        return detailContent().inspector() == null ? DETAIL_KEYS : SECTION_KEYS;
    }

    Size contentSize(Size terminal) {
        var inner = StudioLayout.of(terminal.getColumns(), terminal.getRows()).content().inner();
        // Existing frames reserve one wrap column and two status/footer rows.
        return Size.of(inner.width() + 1, inner.height() + 2);
    }

    boolean handle(TuiConsole.Key key, Size terminal) {
        return handle(key, terminal, false);
    }
    boolean handle(TuiConsole.Key key, Size terminal, boolean navigationLeft) {
        if (destinations && focus == Focus.CONTENT && navigationLeft && key.kind() == TuiConsole.Kind.LEFT) {
            navSelection = navigation.current().section(); focus = Focus.NAVIGATION; return true;
        }
        if (key.kind() == TuiConsole.Kind.F6 || key.kind() == TuiConsole.Kind.BACK_F6) {
            if (destinations) {
                focus = Focus.values()[Math.floorMod(focus.ordinal() + (key.kind() == TuiConsole.Kind.F6 ? 1 : -1), 3)];
                if (navSelection == null) navSelection = navigation.current().section();
            } else focus = focus == Focus.CONTENT ? Focus.DETAILS : Focus.CONTENT;
            return true;
        }
        if (focus == Focus.NAVIGATION) {
            if (key.kind() == TuiConsole.Kind.EOF || key.kind() == TuiConsole.Kind.INTERRUPT) return false;
            int selected = StudioCatalog.SECTIONS.indexOf(navSelection);
            switch (key.kind()) {
                case UP -> navSelection = StudioCatalog.SECTIONS.get(Math.floorMod(selected - 1, StudioCatalog.SECTIONS.size()));
                case DOWN -> navSelection = StudioCatalog.SECTIONS.get((selected + 1) % StudioCatalog.SECTIONS.size());
                case HOME -> navSelection = StudioCatalog.SECTIONS.getFirst();
                case END -> navSelection = StudioCatalog.SECTIONS.getLast();
                case ENTER -> { focus = Focus.CONTENT; throw new TuiNavigation.Jump(navSelection); }
                case ESCAPE, RIGHT -> focus = Focus.CONTENT;
                default -> { }
            }
            return true;
        }
        if (focus != Focus.DETAILS) return false;
        if (TuiScreens.back(key) && key.kind() != TuiConsole.Kind.EOF) focus = Focus.CONTENT;
        else if (key.kind() == TuiConsole.Kind.INTERRUPT || key.kind() == TuiConsole.Kind.EOF) return false;
        else {
            var layout = StudioLayout.of(terminal.getColumns(), terminal.getRows());
            var rect = (layout.details().visible() ? layout.details() : layout.content()).inner();
            int page = Math.max(1, rect.height() - contextHelp(currentContent, rect).size());
            var detail = detailContent();
            if (customDetails != null && customDetails.controls != null && detail.inspector() != null) {
                var controls = customDetails.controls;
                if (key.kind() == TuiConsole.Kind.LEFT && controls.navigationLeft(detail.inspector(), rect.width())) {
                    focus = Focus.CONTENT;
                } else {
                    String action = controls.handle(key, detail.inspector(), rect.width(), page);
                    if (action != null) {
                        focus = Focus.CONTENT;
                        customDetails.action.accept(action);
                    }
                }
                return true;
            }
            if (key.kind() == TuiConsole.Kind.LEFT && (detail.inspector() == null || customDetails == null
                    || detail.inspector().sections().isEmpty() || customDetails.collapsed.get(customDetails.section))) {
                focus = Focus.CONTENT; return true;
            }
            if (detail.inspector() != null && customDetails != null) {
                var state = customDetails;
                int count = detail.inspector().sections().size();
                boolean sectionKey = count > 0;
                switch (key.kind()) {
                    case TAB, BACK_TAB -> {
                        if (count > 0) state.section = Math.floorMod(state.section + (key.kind() == TuiConsole.Kind.TAB ? 1 : -1), count);
                    }
                    case ENTER -> state.collapsed.flip(state.section);
                    case CHARACTER -> { if (key.character() == ' ') state.collapsed.flip(state.section); else sectionKey = false; }
                    case LEFT -> state.collapsed.set(state.section);
                    case RIGHT -> state.collapsed.clear(state.section);
                    default -> sectionKey = false;
                }
                var rendered = detail.inspector().render(rect.width(), state.collapsed, state.section, true);
                if (sectionKey) {
                    state.viewport.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), rendered.lines().size(), page);
                    state.viewport.reveal(rendered.headings().get(state.section) + page - 1, page);
                } else if (switch (key.kind()) { case UP, DOWN, PAGE_UP, PAGE_DOWN, HOME, END -> true; default -> false; }) {
                    state.viewport.handle(key, rendered.lines().size(), page);
                    for (int i = 0; i < rendered.headings().size(); i++)
                        if (rendered.headings().get(i) <= state.viewport.top()) state.section = i;
                }
                state.viewport.clamp(rendered.lines().size(), page);
            } else detailViewport().handle(key, StudioView.wrap(detail.lines(), rect.width()).size(), page);
        }
        return true;
    }

    Rendered render(TuiFrame child, TuiConsole.Cursor cursor, Size terminal) {
        currentContent = child;
        var layout = StudioLayout.of(terminal.getColumns(), terminal.getRows());
        var inner = layout.content().inner();
        var task = navigation.current().task();
        var section = navigation.current().section();
        var nav = new StudioView.Pane("Workspaces", StudioCatalog.navigation(focus == Focus.NAVIGATION ? navSelection : section,
                layout.navigation().inner().width()), StudioCatalog.navigationOffset(focus == Focus.NAVIGATION ? navSelection : section,
                layout.navigation().inner().height()), focus == Focus.NAVIGATION);
        int contentCount = Math.max(0, child.lines().size() - 2);
        var content = new StudioView.Pane(StudioCatalog.label(section), child.lines().subList(0, contentCount),
                0, focus == Focus.CONTENT);
        var detailRect = layout.details().visible() ? layout.details().inner() : inner;
        var detail = detailContent();
        var displayed = new ArrayList<>(contextHelp(child, detailRect));
        int page = Math.max(1, detailRect.height() - displayed.size());
        var detailLines = detail.inspector() != null && customDetails != null
                ? detail.inspector().render(detailRect.width(), customDetails.collapsed, customDetails.section, focus == Focus.DETAILS).lines()
                : StudioView.text(StudioView.wrap(detail.lines(), detailRect.width()));
        var details = detailViewport();
        details.clamp(detailLines.size(), page);
        String detailTitle = detail.title();
        if (focus == Focus.DETAILS && customDetails != null && customDetails.controls != null && detail.inspector() != null) {
            displayed.addAll(customDetails.controls.lines(detail.inspector(), detailRect.width(), page));
        } else {
            detailTitle += " " + (details.top() + 1) + "/" + Math.max(1, detailLines.size());
            int start = Math.min(details.top(), detailLines.size());
            displayed.addAll(detailLines.subList(start, Math.min(start + page, detailLines.size())));
        }
        var inspector = new StudioView.Pane(detailTitle, displayed, 0, focus == Focus.DETAILS);
        if (!layout.details().visible() && focus == Focus.DETAILS) content = inspector;
        if (!layout.navigation().visible() && focus == Focus.NAVIGATION)
            content = new StudioView.Pane("Navigation", StudioCatalog.navigation(navSelection, inner.width()),
                    StudioCatalog.navigationOffset(navSelection, inner.height()), true);
        String notice = child.lines().size() >= 2 ? child.lines().get(child.lines().size() - 2).toString() : "";
        String activity = navigation.current().stage() == TuiNavigation.Stage.CONTENT
                && (task == TuiNavigation.Task.TRAIN || task == TuiNavigation.Task.RESUME) ? "Training run"
                        : task == null ? "Studio" : StudioCatalog.title(task);
        String currentActivity = this.activity.get();
        String context = StudioCatalog.label(section) + " / " + (currentActivity.isBlank() ? activity : currentActivity)
                + "  |  " + (focus == Focus.NAVIGATION ? "Navigation" : focus == Focus.CONTENT ? "Content" : "Details") + "  |  F6 panels";
        var frame = StudioView.frame(layout, context, nav, content, inspector, notice, shortcuts(child.shortcuts(), child.navigationLeft()));
        TuiConsole.Cursor mapped = cursor != null && focus == Focus.CONTENT
                && cursor.row() >= 0 && cursor.row() < inner.height()
                && cursor.column() >= 0 && cursor.column() < inner.width()
                ? new TuiConsole.Cursor(inner.y() + cursor.row(), inner.x() + cursor.column()) : null;
        return new Rendered(frame, mapped);
    }

    private static List<AttributedString> contextHelp(TuiFrame frame, StudioLayout.Rect rect) {
        if (frame == null || rect.height() < 3) return List.of();
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled("Context help", rect.width(), TuiTheme.Role.HEADER));
        String text = frame.help().isBlank() ? frame.shortcuts().contextHint() : frame.help();
        if (text.isBlank()) text = "F1 opens shortcuts for this view.";
        int rows = Math.min(4, Math.max(1, rect.height() / 3 - 1));
        for (String line : StudioView.wrap(List.of(text), rect.width()).stream().limit(rows).toList())
            lines.add(StudioView.styled(line, rect.width(), TuiTheme.Role.TEXT));
        return lines;
    }

    private DetailContent detailContent() {
        if (customDetails != null) return customDetails.current();
        var task = navigation.current().task();
        return new DetailContent(task, "Details", task == null ? List.of("Choose a workspace to begin.") : StudioCatalog.details(task));
    }

    private TuiViewport detailViewport() {
        if (customDetails != null) return customDetails.viewport;
        var task = navigation.current().task();
        return task == null ? homeDetails : positions.computeIfAbsent(task, ignored -> new TuiViewport());
    }
}
