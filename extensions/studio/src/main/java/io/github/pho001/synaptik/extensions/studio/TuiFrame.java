package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import java.util.Objects;
import org.jline.utils.AttributedString;

/** Sanitized attributed content and complete context shortcuts; the last row belongs to the console. */
record TuiFrame(List<AttributedString> lines, TuiShortcuts shortcuts, String title, boolean navigationLeft, String help) {
    TuiFrame(List<AttributedString> lines, TuiShortcuts shortcuts, String title) { this(lines, shortcuts, title, false, ""); }
    TuiFrame withNavigationLeft(boolean enabled) { return new TuiFrame(lines, shortcuts, title, enabled, help); }
    TuiFrame withHelp(String text) { return new TuiFrame(lines, shortcuts, title, navigationLeft, text); }
    TuiFrame {
        lines = List.copyOf(lines);
        Objects.requireNonNull(shortcuts, "shortcuts");
        Objects.requireNonNull(title, "title");
        Objects.requireNonNull(help, "help");
    }
}
