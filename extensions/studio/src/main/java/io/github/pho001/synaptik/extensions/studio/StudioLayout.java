package io.github.pho001.synaptik.extensions.studio;

/** Physical cell geometry. All rectangles exclude the terminal's final wrap column. */
record StudioLayout(int width, int rows, Rect navigation, Rect content, Rect details) {
    record Rect(int x, int y, int width, int height) {
        Rect inner() { return new Rect(x + Math.min(1, width), y + Math.min(1, height),
                Math.max(0, width - 2), Math.max(0, height - 2)); }
        boolean visible() { return width > 0 && height > 0; }
    }
    private static final Rect EMPTY = new Rect(0, 2, 0, 0);

    static StudioLayout of(int columns, int rows) {
        int width = Math.max(0, columns - 1);
        rows = Math.max(0, rows);
        int height = Math.max(0, rows - 4);
        boolean sidebar = width >= 70 && rows >= 10;
        boolean inspector = width >= 116 && rows >= 12;
        int navWidth = sidebar ? 18 : 0;
        int detailWidth = inspector ? Math.clamp(width / 3, 36, 48) : 0;
        int contentX = sidebar ? navWidth + 1 : 0;
        int contentWidth = width - contentX - (inspector ? detailWidth + 1 : 0);
        return new StudioLayout(width, rows,
                sidebar ? new Rect(0, 2, navWidth, height) : EMPTY,
                new Rect(contentX, 2, contentWidth, height),
                inspector ? new Rect(width - detailWidth, 2, detailWidth, height) : EMPTY);
    }
}
