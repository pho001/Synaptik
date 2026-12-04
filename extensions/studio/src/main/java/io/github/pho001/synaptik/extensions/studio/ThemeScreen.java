package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import org.jline.utils.AttributedString;

/** Full-screen appearance dialog; only Enter writes preferences, and Esc restores the original preset. */
final class ThemeScreen {
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Enter save theme", "Esc cancel", "Up/Down preview",
            "1-4 preview theme", "Home/End first/last", "F7 cancel");
    private final TuiConsole console;
    private final TuiSettings settings;
    private final boolean monochrome;

    ThemeScreen(TuiConsole console, TuiSettings settings, boolean monochrome) {
        this.console = console; this.settings = settings; this.monochrome = monochrome;
    }
    TuiConsole.Key show(String initialNotice) throws IOException {
        var original = TuiTheme.current();
        var presets = TuiTheme.Preset.values();
        int selected = original.ordinal();
        String notice = initialNotice;
        boolean accepted = false;
        try {
            for (;;) {
                var size = console.size();
                console.render(frame(presets[selected], settings, monochrome, notice, size.getColumns(), size.getRows()), null);
                var key = TuiScreens.read(console, 100);
                if (TuiScreens.back(key) || key.kind() == TuiConsole.Kind.F7)
                    return key.kind() == TuiConsole.Kind.EOF ? key : new TuiConsole.Key(TuiConsole.Kind.TIMEOUT, 0);
                if (key.kind() == TuiConsole.Kind.ENTER) {
                    var chosen = presets[selected];
                    try {
                        TuiScreens.commit(console, "Save theme", () -> { settings.save(chosen); return true; });
                        accepted = true;
                        return new TuiConsole.Key(TuiConsole.Kind.TIMEOUT, 0);
                    } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                    catch (IOException | RuntimeException failure) { notice = "Error: Theme was not saved. " + TuiView.diagnostic(failure); }
                } else {
                    selected = switch (key.kind()) {
                        case UP, LEFT, BACK_TAB -> Math.floorMod(selected - 1, presets.length);
                        case DOWN, RIGHT, TAB -> (selected + 1) % presets.length;
                        case HOME -> 0; case END -> presets.length - 1;
                        case CHARACTER -> key.character() >= '1' && key.character() < '1' + presets.length ? key.character() - '1' : selected;
                        default -> selected;
                    };
                    TuiTheme.select(presets[selected]);
                }
            }
        } finally { if (!accepted) TuiTheme.select(original); }
    }

    static TuiFrame frame(TuiTheme.Preset selected, TuiSettings settings, boolean monochrome,
                          String notice, int columns, int rows) {
        int width = Math.max(0, columns - 1), height = Math.max(0, rows - 4);
        var lines = new ArrayList<AttributedString>();
        lines.add(StudioView.styled("APPEARANCE / Theme", width, TuiTheme.Role.ACCENT));
        lines.add(StudioView.styled("Arrows preview | Enter saves | Esc cancels", width, TuiTheme.Role.MUTED));
        var body = new ArrayList<AttributedString>();
        for (var preset : TuiTheme.Preset.values()) body.add(StudioView.styled((preset == selected ? "> " : "  ")
                + (preset.ordinal() + 1) + " " + preset.label() + " / " + preset.description(), width,
                preset == selected ? TuiTheme.Role.SELECTED : TuiTheme.Role.TEXT));
        body.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        body.add(StudioView.styled("Preview: workspace text and selected rows", width, TuiTheme.Role.TEXT));
        body.add(StudioView.styled("Success / saved checkpoint", width, TuiTheme.Role.SUCCESS));
        body.add(StudioView.styled("Warning / waiting for confirmation", width, TuiTheme.Role.WARNING));
        body.add(StudioView.styled("Error / failed operation", width, TuiTheme.Role.ERROR));
        body.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        for (String line : StudioView.wrap(List.of(settings.file() == null ? "Theme applies to this session."
                : "Saved for future launches: " + settings.file()), width)) body.add(StudioView.styled(line, width, TuiTheme.Role.MUTED));
        if (settings.overridden()) for (String line : StudioView.wrap(List.of("SYNAPTIK_THEME overrides the saved choice at startup. You can still change this session here."), width))
            body.add(StudioView.styled(line, width, TuiTheme.Role.WARNING));
        if (monochrome) for (String line : StudioView.wrap(List.of("Colors are disabled by NO_COLOR or terminal capabilities. Your selection can still be saved."), width))
            body.add(StudioView.styled(line, width, TuiTheme.Role.WARNING));
        int top = Math.max(0, selected.ordinal() + 1 - Math.max(1, height));
        for (int i = top; i < body.size() && i - top < height; i++) lines.add(body.get(i));
        while (lines.size() < rows - 2) lines.add(StudioView.styled("", width, TuiTheme.Role.TEXT));
        lines.add(TuiTheme.status(TuiView.clip(notice.isEmpty() ? monochrome ? "Colors disabled | Enter still saves " + selected.label()
                : "Preview: " + selected.label() + " | your current screen and running work are preserved" : notice, width), width));
        lines.add(TuiTheme.EMPTY);
        while (lines.size() > Math.max(0, rows)) lines.removeLast();
        return new TuiFrame(lines, KEYS, "APPEARANCE / Theme");
    }
}
