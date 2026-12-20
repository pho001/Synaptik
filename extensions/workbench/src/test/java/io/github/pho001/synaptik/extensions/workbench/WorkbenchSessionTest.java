package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Properties;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkbenchSessionTest {
    @Test void savesTabOrderAndSelectionAndReplacesThePreviousSession(@TempDir Path temp) throws Exception {
        var file = temp.resolve("synaptik/workbench-session.properties");
        var empty = new WorkbenchSession(List.of(), null);
        assertEquals(empty, WorkbenchSession.read(file));

        var notebook = temp.resolve("Ukázka se sítí.ipynb");
        var flow = temp.resolve("Signal.workflow.json");
        var model = temp.resolve("Network.synmodel");
        var session = new WorkbenchSession(List.of(flow, notebook, model).stream()
                .map(path -> new WorkbenchSession.Tab(path, false)).toList(), notebook);
        session.write(file);
        assertEquals(session, WorkbenchSession.read(file));

        empty.write(file);
        assertEquals(empty, WorkbenchSession.read(file));
    }

    @Test void restoreAndReuseRespectTheBatchChoice(@TempDir Path temp) throws Exception {
        var path = temp.resolve("batch.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/batch-shape.onnx")) { Files.copy(stream, path); }
        var file = temp.resolve("session.properties");
        for (boolean repair : List.of(false, true)) {
            new WorkbenchSession(List.of(new WorkbenchSession.Tab(path, repair)), path).write(file);
            var tab = WorkbenchSession.read(file).tabs().getFirst();
            var restored = ModelEditor.readSource(tab.path(), tab.repair());
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(tab.path(), restored, () -> {}, java.util.Map.of());
                try {
                    assertEquals(repair, editor.repairsOnnxBatch());
                    assertEquals(!repair, editor.editable());
                    assertTrue(WorkbenchWindow.sameImport(editor, path, repair));
                    assertFalse(WorkbenchWindow.sameImport(editor, path, !repair));
                } finally { editor.close(); }
            });
        }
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

        assertEquals(new WorkbenchSession(List.of(new WorkbenchSession.Tab(notebook, false)), notebook), WorkbenchSession.read(file));
    }
}
