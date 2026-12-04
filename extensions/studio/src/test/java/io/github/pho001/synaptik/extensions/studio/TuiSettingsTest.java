package io.github.pho001.synaptik.extensions.studio;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class TuiSettingsTest {
    @TempDir Path directory;

    @Test void firstLaunchIsReadOnlyAndConfirmedChoiceSurvivesRestartWithoutLosingOtherSettings() throws Exception {
        Path file = directory.resolve("config/tui.properties");
        var settings = new TuiSettings(file, Map.of());
        assertEquals(TuiTheme.Preset.MIDNIGHT, settings.load().theme());
        assertFalse(Files.exists(file.getParent()));
        settings.save(TuiTheme.Preset.PAPER);
        assertEquals(TuiTheme.Preset.PAPER, new TuiSettings(file, Map.of()).load().theme());
        Files.writeString(file, "future.option=kept\ntheme=paper\n");
        settings.save(TuiTheme.Preset.CONTRAST);
        assertTrue(Files.readString(file).contains("future.option=kept"));
        assertEquals(TuiTheme.Preset.CONTRAST, settings.load().theme());
        try (var siblings = Files.list(file.getParent())) { assertEquals(1, siblings.count()); }
    }

    @Test void environmentOverridesStartupWithoutPreventingSavingAnotherChoice() throws Exception {
        Path file = directory.resolve("tui.properties");
        var settings = new TuiSettings(file, Map.of("SYNAPTIK_THEME", "Graphite"));
        settings.save(TuiTheme.Preset.PAPER);
        assertTrue(settings.overridden());
        assertEquals(TuiTheme.Preset.GRAPHITE, settings.load().theme());
        assertEquals(TuiTheme.Preset.PAPER, new TuiSettings(file, Map.of()).load().theme());
        assertEquals(TuiTheme.Preset.MIDNIGHT, new TuiSettings(file, Map.of("SYNAPTIK_THEME", "unknown")).load().theme());
    }

    @Test void invalidOrOversizedPreferencesFallBackWithFeedbackAndFailedWritesPreserveTheirInput() throws Exception {
        Path file = Files.writeString(directory.resolve("tui.properties"), "theme=unknown\n");
        var settings = new TuiSettings(file, Map.of());
        assertEquals(TuiTheme.Preset.MIDNIGHT, settings.load().theme());
        assertFalse(settings.load().notice().isEmpty());
        settings.save(TuiTheme.Preset.GRAPHITE);
        assertEquals("", settings.load().notice());
        Files.writeString(file, "\\uNOTHEX");
        byte[] malformed = Files.readAllBytes(file);
        assertFalse(settings.load().notice().isEmpty());
        assertThrows(IllegalArgumentException.class, () -> settings.save(TuiTheme.Preset.PAPER));
        assertArrayEquals(malformed, Files.readAllBytes(file));
        Files.writeString(file, "x".repeat(65_537));
        assertFalse(settings.load().notice().isEmpty());
        assertThrows(java.io.IOException.class, () -> settings.save(TuiTheme.Preset.PAPER));
        assertEquals(65_537, Files.size(file));
    }
}
