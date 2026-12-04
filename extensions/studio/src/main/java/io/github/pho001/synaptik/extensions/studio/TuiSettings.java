package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;

/** Small user-owned Studio preferences. */
final class TuiSettings {
    record Loaded(TuiTheme.Preset theme, String notice) {}
    private final Path file;
    private final Map<String, String> environment;

    TuiSettings(Path file, Map<String, String> environment) {
        this.file = file == null ? null : file.toAbsolutePath().normalize();
        this.environment = Map.copyOf(environment);
    }
    static TuiSettings user() {
        var env = System.getenv();
        String configured = env.getOrDefault("XDG_CONFIG_HOME", "");
        Path root = configured.isBlank() || !Path.of(configured).isAbsolute()
                ? Path.of(System.getProperty("user.home"), ".config") : Path.of(configured);
        return new TuiSettings(root.resolve("synaptik/tui.properties"), env);
    }
    static TuiSettings transientSettings() { return new TuiSettings(null, Map.of()); }
    Path file() { return file; }
    boolean overridden() { return environment.containsKey("SYNAPTIK_THEME"); }

    Loaded load() {
        var selected = TuiTheme.Preset.MIDNIGHT;
        String notice = "";
        try {
            String value = properties(file).getProperty("theme", "midnight");
            selected = TuiTheme.Preset.valueOf(value.trim().toUpperCase(Locale.ROOT));
        } catch (IOException | IllegalArgumentException failure) {
            notice = "Could not load saved theme: " + TuiView.diagnostic(failure);
        }
        if (overridden()) selected = TuiTheme.configured(environment);
        return new Loaded(selected, notice);
    }

    void save(TuiTheme.Preset theme) throws IOException {
        if (file == null) return;
        var values = properties(file);
        values.setProperty("theme", theme.name().toLowerCase(Locale.ROOT));
        write(file, values, "Synaptik Studio appearance");
    }

    Path loadBrowserDirectory() {
        try {
            String value = properties(browserFile()).getProperty("directory");
            Path path = value == null ? null : Path.of(value);
            if (path != null && path.isAbsolute()) return path;
        } catch (IOException | IllegalArgumentException ignored) { /* A new browser can use its suggested location. */ }
        return null;
    }

    void saveBrowserDirectory(Path directory) throws IOException {
        if (file == null) return;
        var values = new Properties();
        values.setProperty("directory", directory.toString());
        write(browserFile(), values, "Synaptik Studio file browser");
    }

    private Path browserFile() { return file == null ? null : file.resolveSibling("browser.properties"); }

    private static void write(Path file, Properties values, String description) throws IOException {
        Files.createDirectories(file.getParent());
        Path temporary = Files.createTempFile(file.getParent(), ".tui-", ".properties");
        try {
            try (var writer = Files.newBufferedWriter(temporary, StandardCharsets.UTF_8)) {
                values.store(writer, description);
            }
            Files.move(temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally { Files.deleteIfExists(temporary); }
    }
    private static Properties properties(Path file) throws IOException {
        var result = new Properties();
        if (file == null) return result;
        try {
            if (Files.size(file) > 65_536) throw new IOException("Settings file exceeds 64 KiB: " + file);
            try (var reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) { result.load(reader); }
        } catch (NoSuchFileException missing) { /* First launch has no preferences yet. */ }
        return result;
    }
}
