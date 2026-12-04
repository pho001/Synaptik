package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;
import org.jline.utils.AttributedStyle;

/** Context keys are declared once; the narrow strip and full help share the same actions. */
final class TuiShortcuts {
    private static final String SEPARATOR = " │ ";
    private static final Action HELP = new Action("F1", "Help");
    private static final Action ACTIONS = new Action("F4", "Actions");
    private static final Action THEME = new Action("F7", "Theme");
    private static final TuiShortcuts EMPTY = new TuiShortcuts(List.of());
    private final List<Action> actions;
    private final int[] prefixWidths;
    private final Action[] overflowHelp;
    private TuiShortcuts panels;
    private TuiShortcuts open;
    private TuiShortcuts navigationLeft;

    private TuiShortcuts(List<Action> actions) {
        this.actions = List.copyOf(actions);
        prefixWidths = new int[actions.size() + 1];
        for (int i = 0; i < actions.size(); i++)
            prefixWidths[i + 1] = prefixWidths[i] + (i == 0 ? 0 : SEPARATOR.length()) + actions.get(i).width;
        overflowHelp = new Action[actions.size() + 3];
        overflowHelp[0] = HELP;
        for (int i = 1; i < overflowHelp.length; i++) overflowHelp[i] = new Action("F1", "Help +" + i);
    }

    static TuiShortcuts of(String... entries) {
        if (entries.length == 0) return EMPTY;
        var actions = new ArrayList<Action>(entries.length);
        for (String entry : entries) {
            Objects.requireNonNull(entry, "shortcut");
            int separator = entry.indexOf(' ');
            if (separator <= 0 || separator == entry.length() - 1)
                throw new IllegalArgumentException("Shortcut needs a key and label: " + entry);
            actions.add(new Action(entry.substring(0, separator), entry.substring(separator + 1)));
        }
        return new TuiShortcuts(actions);
    }

    /** Shared chrome shortcut; field-level Tab bindings remain owned by the current screen. */
    TuiShortcuts withPanels() {
        if (panels == null) {
            var combined = new ArrayList<>(actions);
            combined.add(new Action("F6", "panels"));
            panels = new TuiShortcuts(combined);
        }
        return panels;
    }

    TuiShortcuts withOpen() {
        if (open == null) {
            var combined = new ArrayList<>(actions);
            combined.addFirst(new Action("F2", "open file"));
            open = new TuiShortcuts(combined);
        }
        return open;
    }

    TuiShortcuts withNavigationLeft() {
        if (navigationLeft == null) {
            var combined = new ArrayList<>(actions);
            combined.addFirst(new Action("Left", "navigation"));
            navigationLeft = new TuiShortcuts(combined);
        }
        return navigationLeft;
    }

    AttributedString footer(int columns, boolean workflowActions) {
        if (columns <= 0) return TuiTheme.EMPTY;
        int shown = actions.size();
        boolean pinActions = workflowActions;
        boolean pinTheme = false;
        Action help;
        int rightWidth;
        for (;;) {
            int hidden = actions.size() - shown + (workflowActions && !pinActions ? 1 : 0) + (pinTheme ? 0 : 1);
            help = overflowHelp[hidden];
            rightWidth = help.width + (pinActions ? ACTIONS.width + SEPARATOR.length() : 0)
                    + (pinTheme ? THEME.width + SEPARATOR.length() : 0);
            int needed = prefixWidths[shown] + (shown == 0 ? 0 : SEPARATOR.length()) + rightWidth;
            if (needed <= columns) break;
            if (shown > 0) shown--;
            else if (pinTheme) pinTheme = false;
            else if (pinActions) pinActions = false;
            else return smallHelp(columns);
        }
        var result = new AttributedStringBuilder(columns).style(TuiTheme.style(TuiTheme.Role.SURFACE));
        for (int i = 0; i < shown; i++) {
            if (i > 0) result.style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(SEPARATOR);
            result.style(AttributedStyle.DEFAULT).append(actions.get(i).display());
        }
        int gap = columns - prefixWidths[shown] - rightWidth;
        if (shown > 0) {
            result.style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(SEPARATOR);
            gap -= SEPARATOR.length();
        }
        result.style(TuiTheme.style(TuiTheme.Role.SURFACE));
        for (int i = 0; i < gap; i++) result.append(' ');
        if (pinActions) result.style(AttributedStyle.DEFAULT).append(ACTIONS.display()).style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(SEPARATOR);
        if (pinTheme) result.style(AttributedStyle.DEFAULT).append(THEME.display()).style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(SEPARATOR);
        result.style(AttributedStyle.DEFAULT).append(help.display());
        return result.toAttributedString();
    }

    List<String> help(String title, int columns, boolean workflowActions) {
        int width = Math.max(1, columns - 1);
        var body = new ArrayList<String>();
        body.add("KEYBOARD SHORTCUTS");
        wrap(body, title, width);
        body.add("");
        wrap(body, "F1 or Esc returns to the current view. Running work is not paused by help.", width);
        body.add("");
        wrap(body, "[F1] Help / back", width);
        if (workflowActions) wrap(body, "[F4] Actions for this model or training run", width);
        wrap(body, "[F7] Theme / preview and save appearance", width);
        for (Action action : actions) wrap(body, action.plain, width);
        return body;
    }

    String contextHint() {
        return actions.stream().filter(action -> !action.key.startsWith("Esc")).limit(2).map(action -> action.plain)
                .collect(java.util.stream.Collectors.joining(" · "));
    }

    private static AttributedString smallHelp(int columns) {
        if (columns >= HELP.width) return HELP.display();
        if (columns >= 4) return new AttributedString("[F1]", TuiTheme.style(TuiTheme.Role.WARNING).bold());
        return new AttributedString(columns >= 2 ? "F1" : "?", TuiTheme.style(TuiTheme.Role.WARNING).bold());
    }

    private static void wrap(List<String> lines, String source, int width) {
        String text = TuiView.clip(source, Integer.MAX_VALUE);
        if (TuiTheme.cells(text) <= width) {
            lines.add(text);
            return;
        }
        StringBuilder row = new StringBuilder();
        int used = 0;
        for (String word : text.split(" +")) {
            int cells = TuiTheme.cells(word);
            if (used > 0 && used + 1 + cells > width) {
                lines.add(row.toString());
                row.setLength(0);
                used = 0;
            }
            if (cells > width) {
                for (int start = 0; start < cells; start += width)
                    lines.add(TuiView.window(word, start, width));
            } else {
                if (used > 0) { row.append(' '); used++; }
                row.append(word);
                used += cells;
            }
        }
        if (!row.isEmpty()) lines.add(row.toString());
    }

    private static final class Action {
        final String plain;
        final String key, label;
        private TuiTheme.Preset preset;
        private AttributedString display;
        final int width;

        Action(String key, String label) {
            key = TuiView.clip(key, Integer.MAX_VALUE);
            label = TuiView.clip(label, Integer.MAX_VALUE);
            plain = "[" + key + "] " + label;
            this.key = key; this.label = label;
            width = TuiTheme.cells(plain);
        }
        AttributedString display() {
            if (preset != TuiTheme.current()) {
                display = new AttributedStringBuilder()
                        .style(TuiTheme.keyStyle(key, label.toLowerCase(Locale.ROOT)))
                        .append('[').append(key).append(']')
                        .style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(' ').append(label).toAttributedString();
                preset = TuiTheme.current();
            }
            return display;
        }
    }
}
