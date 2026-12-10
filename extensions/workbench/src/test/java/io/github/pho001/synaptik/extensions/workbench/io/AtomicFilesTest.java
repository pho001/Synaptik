package io.github.pho001.synaptik.extensions.workbench.io;

import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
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

    @Test void concurrentExportsHaveOneWinner(@TempDir Path directory) throws Exception {
        var path = directory.resolve("recording.wav");
        int count = 8;
        var ready = new CountDownLatch(count);
        var writers = new ArrayList<Future<Boolean>>();
        try (var pool = Executors.newFixedThreadPool(count)) {
            for (int i = 0; i < count; i++) {
                String content = "recording " + i;
                writers.add(pool.submit(() -> {
                    try {
                        AtomicFiles.publish(path, false, temp -> {
                            Files.writeString(temp, content);
                            ready.countDown();
                            try {
                                if (!ready.await(10, TimeUnit.SECONDS)) throw new IOException("writers did not start");
                            } catch (InterruptedException interrupted) {
                                Thread.currentThread().interrupt();
                                throw new IOException(interrupted);
                            }
                        });
                        return true;
                    } catch (FileAlreadyExistsException collision) {
                        return false;
                    }
                }));
            }
            var winners = new ArrayList<String>();
            for (int i = 0; i < count; i++) if (writers.get(i).get()) winners.add("recording " + i);
            assertEquals(List.of(Files.readString(path)), winners);
        }
    }

    @Test void volumeWithoutHardLinksLeavesNoPartialAudio(@TempDir Path directory) throws IOException {
        try (var fs = FileSystems.newFileSystem(directory.resolve("volume.zip"), Map.of("create", "true"))) {
            var path = fs.getPath("/audio.wav");
            assertThrows(IOException.class,
                    () -> AtomicFiles.publish(path, false, temp -> Files.writeString(temp, "recording")));
            try (var files = Files.list(path.getParent())) {
                assertEquals(List.of(), files.toList());
            }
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
