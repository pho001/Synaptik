package io.github.pho001.synaptik.extensions.workbench.io;

import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AtomicFilesTest {
    @Test void failedWriteKeepsOriginalAndRemovesTemporaryFile(@TempDir Path directory) throws IOException {
        var file = Files.writeString(directory.resolve("document"), "original");
        assertThrows(IOException.class, () -> AtomicFiles.replace(file, temporary -> {
            Files.writeString(temporary, "partial");
            throw new IOException("interrupted");
        }));
        assertEquals("original", Files.readString(file));
        try (var files = Files.list(directory)) {
            assertEquals(List.of(file), files.toList());
        }
    }

    @Test void publishingWithoutReplacementPreservesAnExistingFile(@TempDir Path directory) throws IOException {
        var file = directory.resolve("export.wav");
        AtomicFiles.publish(file, false, temporary -> Files.writeString(temporary, "first"));
        assertThrows(FileAlreadyExistsException.class,
                () -> AtomicFiles.publish(file, false, temporary -> Files.writeString(temporary, "second")));
        assertEquals("first", Files.readString(file));
    }
}
