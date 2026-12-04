package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import org.jline.utils.AttributedString;

/** Home navigation and independent panel positions; launching a workflow is an explicit result. */
final class StudioHome {
    record Selection(TuiNavigation.Task task, boolean report) {}
    enum Focus { NAVIGATION, CONTENT, DETAILS }
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Enter open", "Tab/S-Tab panels",
            "Up/Down select/scroll", "PgUp/PgDn page", "1-6 workflow", "Esc/q quit", "F6 panels");
    private static final TuiShortcuts NAVIGATION_KEYS = TuiShortcuts.of("Enter select", "Tab/S-Tab panels",
            "Up/Down workspace", "1-6 workflow", "Esc/q quit", "F6 panels");
    private static final TuiShortcuts DETAIL_KEYS = TuiShortcuts.of("Up/Down scroll", "Tab/S-Tab panels",
            "PgUp/PgDn page", "Home/End edges", "Esc/q quit", "F6 panels");
    private final EnumMap<TuiNavigation.Section, Integer> selections = new EnumMap<>(TuiNavigation.Section.class);
    private final TuiViewport content = new TuiViewport();
    private final TuiViewport details = new TuiViewport();
    private TuiNavigation.Section section = TuiNavigation.Section.MODEL;
    private Focus focus = Focus.CONTENT;
    private boolean revealSelection = true;
    private int previousColumns = -1, previousRows = -1;
    private String modelName;
    private List<String> modelDetails;
    private String dataName;
    private List<String> dataDetails;
    private RunWorkspace lastRun, lastPrediction;

    Focus focus() { return focus; }
    TuiNavigation.Section section() { return section; }
    int detailOffset() { return details.top(); }
    int contentOffset() { return content.top(); }
    void loadedModel(String name, List<String> details) {
        modelName = name; modelDetails = List.copyOf(details);
        section = TuiNavigation.Section.MODEL;
        focus = Focus.CONTENT;
        resetScroll();
    }
    void loadedData(String name, List<String> details) {
        dataName = name; dataDetails = List.copyOf(details);
        section = TuiNavigation.Section.DATA; focus = Focus.CONTENT; resetScroll();
    }
    void reports(RunWorkspace run, RunWorkspace prediction) { lastRun = run; lastPrediction = prediction; }
    void completed(RunWorkspace report) {
        if (report == null) return;
        if (report.prediction()) lastPrediction = report; else lastRun = report;
        section = report.prediction() ? TuiNavigation.Section.PREDICT : TuiNavigation.Section.TRAINING;
        selections.put(section, 0); focus = Focus.CONTENT; resetScroll();
    }
    private int selection() { return selections.getOrDefault(section, 0); }
    private List<Selection> entries() {
        var entries = new ArrayList<Selection>();
        if (section == TuiNavigation.Section.TRAINING && lastRun != null) entries.add(new Selection(TuiNavigation.Task.RESUME, true));
        if (section == TuiNavigation.Section.PREDICT && lastPrediction != null) entries.add(new Selection(TuiNavigation.Task.PREDICT, true));
        if (section == TuiNavigation.Section.HOME) entries.add(new Selection(TuiNavigation.Task.INSPECT, false));
        for (var task : StudioCatalog.tasks(section)) entries.add(new Selection(task, false));
        return entries;
    }
    private Selection selectedEntry() { return entries().get(Math.min(selection(), entries().size() - 1)); }
    private TuiNavigation.Task selectedTask() { return selectedEntry().task(); }

    Selection handle(TuiConsole.Key key, int columns, int rows) {
        var layout = StudioLayout.of(columns, rows);
        if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() >= '1' && key.character() <= '6') {
            var task = TuiNavigation.Task.menu().get(key.character() - '1');
            section = task.section();
            selections.put(section, entries().indexOf(new Selection(task, false)));
            focus = Focus.CONTENT;
            resetScroll();
            return new Selection(task, false);
        }
        if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.F6
                || key.kind() == TuiConsole.Kind.BACK_TAB) {
            int direction = key.kind() == TuiConsole.Kind.BACK_TAB ? -1 : 1;
            focus = Focus.values()[Math.floorMod(focus.ordinal() + direction, Focus.values().length)];
            return null;
        }
        if (focus == Focus.NAVIGATION) {
            int index = StudioCatalog.SECTIONS.indexOf(section);
            if (key.kind() == TuiConsole.Kind.UP || key.kind() == TuiConsole.Kind.LEFT)
                section = StudioCatalog.SECTIONS.get(Math.floorMod(index - 1, StudioCatalog.SECTIONS.size()));
            else if (key.kind() == TuiConsole.Kind.DOWN || key.kind() == TuiConsole.Kind.RIGHT)
                section = StudioCatalog.SECTIONS.get((index + 1) % StudioCatalog.SECTIONS.size());
            else if (key.kind() == TuiConsole.Kind.ENTER) focus = Focus.CONTENT;
            if (section != StudioCatalog.SECTIONS.get(index)) resetScroll();
        } else if (focus == Focus.DETAILS) {
            var rect = (layout.details().visible() ? layout.details() : layout.content()).inner();
            details.handle(key, StudioView.wrap(detailLines(), rect.width()).size(), rect.height());
        } else {
            var tasks = entries();
            int old = selection();
            if (key.kind() == TuiConsole.Kind.ENTER) return selectedEntry();
            if (key.kind() == TuiConsole.Kind.UP) selections.put(section, Math.max(0, old - 1));
            else if (key.kind() == TuiConsole.Kind.DOWN) selections.put(section, Math.min(tasks.size() - 1, old + 1));
            else {
                content.handle(key, contentLines(layout.content().inner().width()).size(), layout.content().inner().height());
                revealSelection = false;
            }
            if (selection() != old) resetScroll();
        }
        return null;
    }

    TuiFrame frame(int columns, int rows, String notice) {
        var layout = StudioLayout.of(columns, rows);
        var inner = layout.content().inner();
        if (columns != previousColumns || rows != previousRows) {
            revealSelection = true;
            previousColumns = columns;
            previousRows = rows;
        }
        var lines = contentLines(inner.width());
        content.clamp(lines.size(), inner.height());
        if (focus == Focus.CONTENT && revealSelection) {
            content.reveal(selectedLine(inner.width()), inner.height());
            content.clamp(lines.size(), inner.height());
            revealSelection = false;
        }
        var detailRect = (layout.details().visible() ? layout.details() : layout.content()).inner();
        var detailLines = StudioView.wrap(detailLines(), detailRect.width());
        details.clamp(detailLines.size(), detailRect.height());
        var nav = new StudioView.Pane("Workspaces", StudioCatalog.navigation(section,
                layout.navigation().inner().width()), StudioCatalog.navigationOffset(section,
                layout.navigation().inner().height()), focus == Focus.NAVIGATION);
        var main = new StudioView.Pane(StudioCatalog.label(section), lines, content.top(), focus == Focus.CONTENT);
        var inspector = new StudioView.Pane("Details " + (details.top() + 1) + "/" + Math.max(1, detailLines.size()),
                StudioView.text(detailLines), details.top(), focus == Focus.DETAILS);
        if (!layout.details().visible() && focus == Focus.DETAILS) main = inspector;
        String context = StudioCatalog.label(section) + " / " + switch (focus) {
            case NAVIGATION -> "Workspaces  |  Up/Down choose, Enter select";
            case CONTENT -> "Workspace";
            case DETAILS -> "Details";
        };
        TuiShortcuts keys = switch (focus) {
            case CONTENT -> KEYS;
            case NAVIGATION -> NAVIGATION_KEYS;
            case DETAILS -> DETAIL_KEYS;
        };
        return StudioView.frame(layout, context, nav, main, inspector, notice, keys.withOpen());
    }

    private List<AttributedString> contentLines(int width) {
        var lines = new ArrayList<AttributedString>();
        var tasks = entries();
        lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        for (int i = 0; i < tasks.size(); i++) {
            var entry = tasks.get(i);
            var task = entry.task();
            lines.add(StudioView.styled((i == selection() ? "> " : "  ")
                    + (entry.report() ? "View last " + (task == TuiNavigation.Task.PREDICT ? "prediction" : "training run")
                            : task == TuiNavigation.Task.INSPECT && modelName != null ? "View loaded model"
                            : task == TuiNavigation.Task.PREVIEW && dataName != null ? "View loaded data" : StudioCatalog.title(task)), width,
                    i == selection() ? TuiTheme.Role.SELECTED : TuiTheme.Role.TEXT));
            for (String line : StudioView.wrap(List.of(summary(entry)), Math.max(1, width - 2)))
                lines.add(StudioView.styled("  " + line, width, TuiTheme.Role.MUTED));
            lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        }
        return List.copyOf(lines);
    }
    private int selectedLine(int width) {
        int row = 1;
        var tasks = entries();
        for (int i = 0; i < selection(); i++)
            row += 2 + StudioView.wrap(List.of(summary(tasks.get(i))), Math.max(1, width - 2)).size();
        return row;
    }
    private void resetScroll() {
        revealSelection = true;
        content.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 0, 1);
        details.handle(new TuiConsole.Key(TuiConsole.Kind.HOME, 0), 0, 1);
    }
    private String summary(Selection entry) {
        var task = entry.task();
        if (entry.report()) return (task == TuiNavigation.Task.PREDICT ? lastPrediction : lastRun).lifecycle();
        return task == TuiNavigation.Task.INSPECT && modelName != null ? modelName + " | F2 opens another artifact."
                : task == TuiNavigation.Task.PREVIEW && dataName != null ? dataName + " | F2 inside Data edits source setup." : StudioCatalog.summary(task);
    }
    private List<String> detailLines() {
        if (selectedEntry().report()) return (selectedTask() == TuiNavigation.Task.PREDICT ? lastPrediction : lastRun).homeDetails();
        return selectedTask() == TuiNavigation.Task.INSPECT && modelDetails != null ? modelDetails
                : selectedTask() == TuiNavigation.Task.PREVIEW && dataDetails != null ? dataDetails : StudioCatalog.details(selectedTask());
    }
}
