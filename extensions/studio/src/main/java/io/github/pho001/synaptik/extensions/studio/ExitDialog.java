package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;

/** Modal home-screen exit prompt. Opening or repeating the quit key never confirms it. */
final class ExitDialog {
    enum Decision { PENDING, CANCEL, QUIT }
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Enter select", "Tab/Arrows choose",
            "Esc/n cancel", "y quit");
    private boolean quitSelected;

    Decision handle(TuiConsole.Key key) {
        return switch (key.kind()) {
            case EOF -> Decision.QUIT;
            case ESCAPE -> Decision.CANCEL;
            case ENTER -> quitSelected ? Decision.QUIT : Decision.CANCEL;
            case TAB, BACK_TAB -> { quitSelected = !quitSelected; yield Decision.PENDING; }
            case LEFT, UP -> { quitSelected = false; yield Decision.PENDING; }
            case RIGHT, DOWN -> { quitSelected = true; yield Decision.PENDING; }
            case CHARACTER -> switch (Character.toLowerCase(key.character())) {
                case 'y' -> Decision.QUIT;
                case 'n', 'q' -> Decision.CANCEL;
                default -> Decision.PENDING;
            };
            default -> Decision.PENDING;
        };
    }

    TuiFrame frame(TuiFrame background, int columns, int rows) {
        int width = Math.max(0, columns - 1);
        int height = Math.max(0, rows - 1);
        var lines = new ArrayList<AttributedString>(Math.max(0, rows));
        for (int row = 0; row < height; row++) {
            String text = row < background.lines().size() ? background.lines().get(row).toString() : "";
            lines.add(StudioView.styled(text, width, TuiTheme.Role.MUTED));
        }
        if (width > 0 && height > 0) {
            List<AttributedString> dialog = dialog(width, height);
            int dialogWidth = dialog.getFirst().columnLength();
            int x = Math.max(0, (width - dialogWidth) / 2);
            int y = Math.max(0, (height - dialog.size()) / 2);
            for (int row = 0; row < dialog.size(); row++) {
                var original = lines.get(y + row);
                lines.set(y + row, new AttributedStringBuilder()
                        .append(original.columnSubSequence(0, x)).append(dialog.get(row))
                        .append(original.columnSubSequence(x + dialogWidth, width)).toAttributedString());
            }
        }
        if (rows > 0) lines.add(TuiTheme.EMPTY);
        return new TuiFrame(lines, KEYS, "Quit application?");
    }

    private List<AttributedString> dialog(int availableWidth, int availableHeight) {
        int width = Math.min(52, availableWidth);
        if (width < 28 || availableHeight < 7) {
            // Keep the question and keyboard answers visible when the terminal is very small.
            var compact = new ArrayList<AttributedString>();
            compact.add(StudioView.styled("Quit? y=yes / n=no", width, TuiTheme.Role.HEADER));
            if (availableHeight > 1) compact.add(buttons(width));
            if (availableHeight > 2) compact.add(StudioView.styled("Esc cancels", width, TuiTheme.Role.SURFACE));
            return compact;
        }
        int inner = width - 2;
        var border = TuiTheme.style(TuiTheme.Role.ACCENT);
        var body = List.of(
                StudioView.styled(" Quit application?", inner, TuiTheme.Role.ACCENT),
                StudioView.styled("", inner, TuiTheme.Role.SURFACE),
                StudioView.styled(" Leave Neurotik and return to the terminal?", inner, TuiTheme.Role.TEXT),
                StudioView.styled("", inner, TuiTheme.Role.SURFACE),
                buttons(inner));
        var result = new ArrayList<AttributedString>();
        result.add(new AttributedString("┌" + "─".repeat(inner) + "┐", border));
        for (var line : body) result.add(new AttributedStringBuilder().style(border).append('│')
                .append(line).style(border).append('│').toAttributedString());
        result.add(new AttributedString("└" + "─".repeat(inner) + "┘", border));
        return result;
    }

    private AttributedString buttons(int width) {
        String cancel = quitSelected ? "  Cancel  " : "[ Cancel ]";
        String quit = quitSelected ? "[ Quit ]" : "  Quit  ";
        int padding = Math.max(0, (width - cancel.length() - quit.length() - 3) / 2);
        var result = new AttributedStringBuilder()
                .style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(" ".repeat(padding))
                .style(TuiTheme.style(quitSelected ? TuiTheme.Role.TEXT : TuiTheme.Role.SELECTED)).append(cancel)
                .style(TuiTheme.style(TuiTheme.Role.SURFACE)).append("   ")
                .style(TuiTheme.style(quitSelected ? TuiTheme.Role.SELECTED : TuiTheme.Role.TEXT)).append(quit);
        result.style(TuiTheme.style(TuiTheme.Role.SURFACE)).append(" ".repeat(Math.max(0, width - result.columnLength())));
        return result.toAttributedString().columnSubSequence(0, width);
    }
}
