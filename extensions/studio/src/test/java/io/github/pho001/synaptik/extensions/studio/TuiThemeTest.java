package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import org.jline.terminal.impl.ExternalTerminal;
import org.jline.utils.AttributedCharSequence;
import org.jline.utils.AttributedString;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TuiThemeTest {
    @Test void shortcutBackgroundDoesNotOverwriteContextKeyStyles() {
        var footer = TuiShortcuts.of("Enter open", "q quit").footer(100, true);
        assertEquals(TuiTheme.keyStyle("Enter", "open").getStyle(), footer.styleAt(1).getStyle());
        assertNotEquals(footer.styleAt(1).getStyle(), footer.styleAt(8).getStyle());
    }

    @Test void configurationChoosesNamedPresetsAndFallsBackToMidnight() {
        assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.configured(Map.of()));
        assertEquals(TuiTheme.Preset.PAPER, TuiTheme.configured(Map.of("SYNAPTIK_THEME", " Paper ")));
        assertEquals(TuiTheme.Preset.GRAPHITE, TuiTheme.configured(Map.of("SYNAPTIK_THEME", "graphite")));
        assertEquals(TuiTheme.Preset.CONTRAST, TuiTheme.configured(Map.of("SYNAPTIK_THEME", "contrast")));
        assertEquals(TuiTheme.Preset.MIDNIGHT, TuiTheme.configured(Map.of("SYNAPTIK_THEME", "unknown")));
        for (var preset : TuiTheme.Preset.values())
            assertNotEquals(preset.style(TuiTheme.Role.SURFACE), preset.style(TuiTheme.Role.SELECTED));
    }

    @Test void diagramHeadersRetainCategoryColorsEvenInBasicTerminals() {
        var previous = TuiTheme.current();
        try {
            for (var preset : TuiTheme.Preset.values()) {
                TuiTheme.select(preset);
                for (var kind : MermaidCard.Kind.values()) for (int colors : new int[]{8, 16, 256, AttributedCharSequence.TRUE_COLORS}) {
                    var header = new AttributedString(" N2: Conv2d ", TuiTheme.graphHeader(kind));
                    var encoded = AttributedString.fromAnsi(TuiTheme.ansi(header, colors));
                    var body = AttributedString.fromAnsi(TuiTheme.ansi(new AttributedString(" body ", TuiTheme.style(TuiTheme.Role.TEXT)), colors));
                    assertEquals(header.toString(), encoded.toString());
                    assertNotEquals(body.styleAt(0), encoded.styleAt(0));
                    assertEquals(header.toString(), TuiTheme.ansi(header, 0));
                }
            }
            TuiTheme.select(TuiTheme.Preset.MIDNIGHT);
            var blueHeader = AttributedString.fromAnsi(TuiTheme.ansi(new AttributedString("header", TuiTheme.graphHeader(MermaidCard.Kind.LAYER)), 8));
            assertEquals(org.jline.utils.AttributedStyle.DEFAULT.foreground(org.jline.utils.AttributedStyle.CYAN)
                    .background(org.jline.utils.AttributedStyle.BLACK).bold(), blueHeader.styleAt(0));
        } finally { TuiTheme.select(previous); }
    }

    @Test void fileTypeColorsStayDistinctWhenSelectedAndAtEverySupportedColorDepth() {
        var previous = TuiTheme.current();
        var roles = java.util.List.of(TuiTheme.Role.MODEL_FILE, TuiTheme.Role.TRAINING_SNAPSHOT, TuiTheme.Role.TRAINING_DATA);
        try {
            for (var preset : TuiTheme.Preset.values()) {
                TuiTheme.select(preset);
                for (int colors : new int[]{8, 16, 256, AttributedCharSequence.TRUE_COLORS})
                    for (boolean selected : new boolean[]{false, true}) {
                        var styles = roles.stream().map(role -> new AttributedString("file",
                                        selected ? TuiTheme.selected(role) : TuiTheme.style(role)))
                                .map(line -> AttributedString.fromAnsi(TuiTheme.ansi(line, colors)).styleAt(0))
                                .distinct().count();
                        assertEquals(3, styles, () -> preset + " " + colors + " colors, selected=" + selected);
                    }
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void encodingPreservesUnicodeAcrossColorDepthsAndNoColorRemovesStyles() throws Exception {
        String text = "┌──┐ 界 a\u0301 😀";
        var line = new AttributedString(text, TuiTheme.style(TuiTheme.Role.SELECTED));
        for (int colors : new int[]{0, 8, 16, 256, AttributedCharSequence.TRUE_COLORS})
            assertEquals(text, AttributedString.fromAnsi(TuiTheme.ansi(line, colors)).toString());
        assertEquals(text, TuiTheme.ansi(line, 0));
        var background = new AttributedString(" ", TuiTheme.style(TuiTheme.Role.SURFACE));
        var border = new AttributedString(" ", TuiTheme.style(TuiTheme.Role.BORDER));
        assertNotEquals(AttributedString.fromAnsi(TuiTheme.ansi(background, 8)).styleAt(0),
                AttributedString.fromAnsi(TuiTheme.ansi(line, 8)).styleAt(0));
        // Border cannot quantize into black-on-black on an eight-color terminal.
        assertEquals(AttributedString.fromAnsi(TuiTheme.ansi(background, 8)).styleAt(0),
                AttributedString.fromAnsi(TuiTheme.ansi(border, 8)).styleAt(0));
        try (var terminal = new ExternalTerminal("theme-test", "xterm-256color",
                new ByteArrayInputStream(new byte[0]), new ByteArrayOutputStream(), StandardCharsets.UTF_8)) {
            assertEquals(0, TuiTheme.colorDepth(terminal, Map.of("NO_COLOR", "", "COLORTERM", "truecolor")));
            assertEquals(256, TuiTheme.colorDepth(terminal, Map.of()));
            assertEquals(AttributedCharSequence.TRUE_COLORS,
                    TuiTheme.colorDepth(terminal, Map.of("COLORTERM", "truecolor")));
        }
    }
}
