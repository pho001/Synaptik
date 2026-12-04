package io.github.pho001.synaptik.extensions.studio;

import org.jline.utils.WCWidth;

/** A bounded editable line with a UTF-16 cursor kept on code-point boundaries. */
final class LineEditor {
    private final StringBuilder text = new StringBuilder();
    private int cursor;

    LineEditor(String initial) { set(initial); }
    String value() { return text.toString(); }
    boolean atStart() { return cursor == 0; }
    void set(String value) {
        if (value.length() > 4096) throw new IllegalArgumentException("Input is limited to 4096 characters");
        text.setLength(0);
        text.append(value);
        cursor = text.length();
    }

    void handle(TuiConsole.Key key) {
        switch (key.kind()) {
            case LEFT -> { if (cursor > 0) cursor = text.offsetByCodePoints(cursor, -1); }
            case RIGHT -> { if (cursor < text.length()) cursor = text.offsetByCodePoints(cursor, 1); }
            case HOME -> cursor = 0;
            case END -> cursor = text.length();
            case BACKSPACE -> {
                if (cursor > 0) { int start = text.offsetByCodePoints(cursor, -1); text.delete(start, cursor); cursor = start; }
            }
            case DELETE -> { if (cursor < text.length()) text.delete(cursor, text.offsetByCodePoints(cursor, 1)); }
            case CHARACTER -> {
                int cp = key.character();
                if (cp == 21) { text.setLength(0); cursor = 0; }
                else if (text.length() + Character.charCount(cp) <= 4096 && !Character.isISOControl(cp)
                        && Character.getType(cp) != Character.FORMAT) {
                    char[] chars = Character.toChars(cp);
                    text.insert(cursor, chars);
                    cursor += chars.length;
                }
            }
            default -> { }
        }
    }

    int cursorCells() {
        int cells = 0;
        for (int at = 0; at < cursor;) {
            int cp = text.codePointAt(at);
            cells += Math.max(0, WCWidth.wcwidth(cp));
            at += Character.charCount(cp);
        }
        return cells;
    }
}
