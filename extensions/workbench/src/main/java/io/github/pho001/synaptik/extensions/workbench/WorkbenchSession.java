package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.io.AtomicFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;

/** Paths of the saved documents that were open when Workbench closed. */
record WorkbenchSession(List<Tab> tabs, Path selected) {
    record Tab(Path path, boolean repair) {}

    WorkbenchSession { tabs = List.copyOf(tabs); }

    static Path userFile() {
        var root = absolutePath(System.getenv("XDG_CONFIG_HOME"));
        if (root == null) root = Path.of(System.getProperty("user.home"), ".config");
        return root.resolve("synaptik/workbench-session.properties");
    }

    static WorkbenchSession read(Path file) throws IOException {
        var properties = new Properties();
        try (var reader = Files.newBufferedReader(file)) {
            properties.load(reader);
        } catch (NoSuchFileException missing) {
            return new WorkbenchSession(List.of(), null);
        } catch (IllegalArgumentException malformed) {
            throw new IOException("Invalid Workbench session", malformed);
        }
        var paths = new ArrayList<Tab>();
        for (int index = 0; ; index++) {
            var value = properties.getProperty("tab." + index);
            if (value == null) break;
            var path = absolutePath(value);
            if (path != null) paths.add(new Tab(path, Boolean.parseBoolean(properties.getProperty("tab." + index + ".repair"))));
        }
        return new WorkbenchSession(paths, absolutePath(properties.getProperty("selected")));
    }

    void write(Path file) throws IOException {
        var properties = new Properties();
        for (int index = 0; index < tabs.size(); index++) {
            var tab = tabs.get(index);
            properties.setProperty("tab." + index, tab.path().toString());
            if (tab.repair()) properties.setProperty("tab." + index + ".repair", "true");
        }
        if (selected != null) properties.setProperty("selected", selected.toString());
        Files.createDirectories(file.toAbsolutePath().getParent());
        AtomicFiles.replace(file, temporary -> {
            try (var writer = Files.newBufferedWriter(temporary)) {
                properties.store(writer, "Synaptik Workbench session");
            }
        });
    }

    private static Path absolutePath(String value) {
        if (value == null || value.isBlank()) return null;
        try {
            var path = Path.of(value);
            return path.isAbsolute() ? path.normalize() : null;
        } catch (InvalidPathException invalid) { return null; }
    }
}
