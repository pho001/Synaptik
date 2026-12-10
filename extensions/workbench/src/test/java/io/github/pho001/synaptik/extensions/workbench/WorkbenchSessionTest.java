package io.github.pho001.synaptik.extensions.workbench;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Properties;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;

class WorkbenchSessionTest {
    @Test void savesTabOrderAndSelectionAndReplacesThePreviousSession(@TempDir Path temp) throws Exception {
        var file = temp.resolve("synaptik/workbench-session.properties");
        var empty = new WorkbenchSession(List.of(), null);
        assertEquals(empty, WorkbenchSession.read(file));

        var notebook = temp.resolve("Ukázka se sítí.ipynb");
        var flow = temp.resolve("Signal.workflow.json");
        var model = temp.resolve("Network.synmodel");
        var session = new WorkbenchSession(List.of(flow, notebook, model), notebook);
        session.write(file);
        assertEquals(session, WorkbenchSession.read(file));

        empty.write(file);
        assertEquals(empty, WorkbenchSession.read(file));
    }

    @Test void skipsRelativeAndInvalidPathsWhileKeepingFollowingTabs(@TempDir Path temp) throws Exception {
        var file = temp.resolve("session.properties");
        var notebook = temp.resolve("Notebook.ipynb");
        var properties = new Properties();
        properties.setProperty("tab.0", "relative.ipynb");
        properties.setProperty("tab.1", "invalid\0name");
        properties.setProperty("tab.2", notebook.toString());
        properties.setProperty("selected", notebook.toString());
        try (var writer = Files.newBufferedWriter(file)) { properties.store(writer, null); }

        assertEquals(new WorkbenchSession(List.of(notebook), notebook), WorkbenchSession.read(file));
    }
}
