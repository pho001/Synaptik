package io.github.pho001.synaptik.extensions.workbench.notebook;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NotebookFileTest {
    @TempDir Path directory;

    @Test void savesSourceTextAndPngWithTheSameCellId() throws IOException {
        var path = directory.resolve("example.ipynb");
        var document = NotebookFile.create("var shape = \"1×2\";\nshape\n");
        var cell = document.cells().getFirst();
        NotebookFile.addText(NotebookFile.outputs(cell), "value", true);
        NotebookFile.addImage(NotebookFile.outputs(cell), new BufferedImage(12, 8, BufferedImage.TYPE_INT_RGB));
        document.write(path);

        var saved = NotebookFile.read(path).cells().getFirst();
        assertEquals(NotebookFile.source(cell), NotebookFile.source(saved));
        assertEquals(NotebookFile.value(cell, "id"), NotebookFile.value(saved, "id"));
        assertTrue(saved.get("execution_count").isJsonNull());
        assertEquals("value\n", NotebookFile.outputText(NotebookFile.outputs(saved).get(0).getAsJsonObject()));
        var image = NotebookFile.outputs(saved).get(1).getAsJsonObject();
        assertEquals(12, NotebookFile.preview(image, 96).getWidth());
        assertThrows(IOException.class, () -> NotebookFile.preview(image, 95));
    }

    @Test void acceptsMultilineSourceAndPreservesMarkdownAndForeignMimeData() throws IOException {
        var path = directory.resolve("from-jupyter.ipynb");
        Files.writeString(path, """
                {"nbformat":4,"nbformat_minor":4,"metadata":{"language_info":{"name":"java"}},
                 "cells":[{"cell_type":"markdown","metadata":{"custom":"kept"},"source":["# One\\n","Two"]},
                          {"cell_type":"code","metadata":{},"execution_count":2,"source":["1 + 1"],
                           "outputs":[{"output_type":"display_data","metadata":{},"data":{"text/html":"<b>2</b>"}}]}]}
                """);
        var opened = NotebookFile.read(path);
        assertFalse(NotebookFile.isCode(opened.cells().getFirst()));
        assertEquals("# One\nTwo", NotebookFile.source(opened.cells().getFirst()));
        opened.write(path);
        var saved = NotebookFile.read(path);
        assertEquals("kept", saved.cells().getFirst().getAsJsonObject("metadata").get("custom").getAsString());
        assertEquals("<b>2</b>", NotebookFile.outputs(saved.cells().getLast()).get(0).getAsJsonObject()
                .getAsJsonObject("data").get("text/html").getAsString());
    }

    @Test void rejectsANonJavaNotebookBeforeOpeningIt() throws IOException {
        var path = directory.resolve("python.ipynb");
        Files.writeString(path, """
                {"nbformat":4,"nbformat_minor":5,"metadata":{"language_info":{"name":"python"}},"cells":[]}
                """);
        assertThrows(IOException.class, () -> NotebookFile.read(path));
    }

    @Test void savesTheRemainingCellsInOrderAfterDeletion() throws IOException {
        var path = directory.resolve("deleted-cell.ipynb");
        var document = NotebookFile.create("1", "2", "3");
        String firstId = NotebookFile.value(document.cells().getFirst(), "id");
        String lastId = NotebookFile.value(document.cells().getLast(), "id");

        document.removeCell(1);
        document.write(path);
        var saved = NotebookFile.read(path).cells();

        assertEquals(List.of("1", "3"), saved.stream().map(NotebookFile::source).toList());
        assertEquals(List.of(firstId, lastId), saved.stream().map(cell -> NotebookFile.value(cell, "id")).toList());
    }
}
