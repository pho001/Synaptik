package io.github.pho001.synaptik.extensions.studio;

/** View offsets are bounded by content, not an arbitrary maximum number of rows. */
final class TuiViewport {
    private int top;
    private int left;

    int top() { return top; }
    int left() { return left; }

    void clamp(int count, int height) {
        top = Math.min(top, Math.max(0, count - Math.max(1, height)));
    }

    void reveal(int selected, int height) {
        height = Math.max(1, height);
        if (selected < top) top = Math.max(0, selected);
        else if ((long) selected >= (long) top + height) top = selected - height + 1;
    }

    void handle(TuiConsole.Key key, int count, int height) {
        int page = Math.max(1, height);
        int maximum = Math.max(0, count - page);
        switch (key.kind()) {
            case UP -> top = Math.max(0, top - 1);
            case DOWN -> top = (int) Math.min(maximum, (long) top + 1);
            case PAGE_UP -> top = Math.max(0, top - page);
            case PAGE_DOWN -> top = (int) Math.min(maximum, (long) top + page);
            case HOME -> { top = 0; left = 0; }
            case END -> top = maximum;
            case LEFT -> left = Math.max(0, left - 8);
            case RIGHT -> left = (int) Math.min(Integer.MAX_VALUE - 1L, (long) left + 8);
            default -> { }
        }
        top = Math.min(top, maximum);
    }
}
