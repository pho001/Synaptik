package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;
import org.jline.utils.AttributedStyle;

/** Pure composition of bounded panels, fixed header/status and a context footer. */
final class StudioView {
    record Pane(String title, List<AttributedString> lines, int offset, boolean focused) {
        Pane { lines = List.copyOf(lines); }
    }
    private StudioView() {}

    static TuiFrame frame(StudioLayout layout, String context, Pane navigation, Pane content,
                          Pane details, String notice, TuiShortcuts shortcuts) {
        var lines = new ArrayList<AttributedString>(layout.rows());
        for (int y = 0; y < layout.rows(); y++) {
            if (y == layout.rows() - 1) lines.add(TuiTheme.EMPTY);
            else if (y == layout.rows() - 2) {
                String status = layout.content().inner().height() < 1 || layout.content().inner().width() < 16
                        ? "Resize terminal for more space" : notice;
                lines.add(TuiTheme.status(TuiView.clip(status, layout.width()), layout.width()));
            }
            else if (y == 0) {
                String brand = " SYNAPTIK  /  STUDIO";
                String theme = "[F7] " + TuiTheme.name() + " ";
                if (TuiTheme.cells(brand) + TuiTheme.cells(theme) + 1 > layout.width()) brand = " SYNAPTIK";
                int gap = Math.max(1, layout.width() - TuiTheme.cells(brand) - TuiTheme.cells(theme));
                lines.add(styled(brand + " ".repeat(gap) + theme, layout.width(), TuiTheme.Role.HEADER));
            } else if (y == 1) lines.add(styled(" " + context, layout.width(), TuiTheme.Role.MUTED));
            else {
                var row = new AttributedStringBuilder();
                if (layout.navigation().visible()) {
                    row.append(panelLine(navigation, layout.navigation(), y));
                    row.append(styled(" ", 1, TuiTheme.Role.BACKGROUND));
                }
                row.append(panelLine(content, layout.content(), y));
                if (layout.details().visible()) {
                    row.append(styled(" ", 1, TuiTheme.Role.BACKGROUND));
                    row.append(panelLine(details, layout.details(), y));
                }
                lines.add(row.toAttributedString());
            }
        }
        return new TuiFrame(lines, shortcuts, "STUDIO / " + TuiView.clip(context, 256));
    }

    static AttributedString styled(String text, int width, TuiTheme.Role role) {
        return styled(text, width, TuiTheme.style(role));
    }

    static AttributedString styled(String text, int width, AttributedStyle style) {
        String safe = TuiView.clip(text, width);
        return new AttributedString(safe + " ".repeat(Math.max(0, width - TuiTheme.cells(safe))), style);
    }

    static List<AttributedString> text(List<String> lines) {
        return lines.stream().map(line -> new AttributedString(TuiView.clip(line, Integer.MAX_VALUE),
                TuiTheme.style(TuiTheme.Role.TEXT))).toList();
    }

    /** Wrap by display cells, preserving Unicode boundaries and explicit blank lines. */
    static List<String> wrap(List<String> paragraphs, int width) {
        width = Math.max(1, width);
        var lines = new ArrayList<String>();
        for (String paragraph : paragraphs) {
            String safe = TuiView.clip(paragraph, Integer.MAX_VALUE);
            if (safe.isEmpty()) { lines.add(""); continue; }
            var row = new StringBuilder();
            for (String word : safe.split(" +")) {
                int wordWidth = TuiTheme.cells(word);
                if (!row.isEmpty() && TuiTheme.cells(row.toString()) + wordWidth + 1 > width) {
                    lines.add(row.toString()); row.setLength(0);
                }
                if (wordWidth > width) {
                    // A two-cell glyph cannot fit in a one-cell viewport. Keep progress in cells.
                    for (int start = 0; start < wordWidth; start += width)
                        lines.add(TuiView.window(word, start, width));
                } else {
                    if (!row.isEmpty()) row.append(' ');
                    row.append(word);
                }
            }
            if (!row.isEmpty()) lines.add(row.toString());
        }
        return List.copyOf(lines);
    }

    private static AttributedString panelLine(Pane pane, StudioLayout.Rect rect, int y) {
        if (rect.width() <= 0) return TuiTheme.EMPTY;
        int local = y - rect.y();
        var border = TuiTheme.style(pane.focused() ? TuiTheme.Role.ACCENT : TuiTheme.Role.BORDER);
        if (rect.width() == 1) return new AttributedString("│", border);
        int inner = rect.width() - 2;
        if (local == 0 || local == rect.height() - 1) {
            String label = local == 0 ? " " + (pane.focused() ? "* " : "") + pane.title() + " " : "";
            String clipped = TuiView.clip(label, inner);
            return new AttributedString((local == 0 ? "┌" : "└") + clipped
                    + "─".repeat(Math.max(0, inner - TuiTheme.cells(clipped))) + (local == 0 ? "┐" : "┘"), border);
        }
        int index = Math.max(0, pane.offset()) + local - 1;
        AttributedString text = index < pane.lines().size() ? pane.lines().get(index).columnSubSequence(0, inner) : TuiTheme.EMPTY;
        return new AttributedStringBuilder().style(border).append('│').style(AttributedStyle.DEFAULT).append(text)
                .append(styled("", Math.max(0, inner - text.columnLength()), TuiTheme.Role.SURFACE))
                .style(border).append('│').toAttributedString();
    }
}
