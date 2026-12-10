package io.github.pho001.synaptik.iree.internal;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NativeResourcesTest {
    @Test void compilerFilesOutliveSeparateClientWorkspaces() {
        Path firstWorkspace;
        try (var second = new NativeResources("local-task")) {
            try (var first = new NativeResources("local-task")) {
                firstWorkspace = first.directory;
                assertNotEquals(first.directory, second.directory);
                assertNotEquals(first.runtime, second.runtime);
                assertEquals(first.compiler, second.compiler);
                assertEquals(first.linker, second.linker);
            }
            assertFalse(Files.exists(firstWorkspace));
            assertTrue(Files.isRegularFile(second.runtime));
            assertTrue(Files.isExecutable(second.compiler));
        }
    }
}
