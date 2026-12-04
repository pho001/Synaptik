package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class StoredDocumentKindTest {
    @TempDir Path directory;

    @Test void identifiesRealDocumentsWithoutRelyingOnTheirNames() throws Exception {
        Path run = directory.resolve("misleading.model");
        try (var input = getClass().getResourceAsStream("/legacy/run-v3.synrun")) {
            assertNotNull(input);
            Files.copy(input, run);
        }
        Path model = directory.resolve("misleading.run");
        Artifacts.save(model, RunCheckpoints.load(run).model());
        assertEquals(StoredDocumentKind.RUN_CHECKPOINT, StoredDocumentKind.detect(run));
        assertEquals(StoredDocumentKind.MODEL, StoredDocumentKind.detect(model));
        assertEquals(StoredDocumentKind.UNKNOWN,
                StoredDocumentKind.detect(Files.writeString(directory.resolve("unknown"), "not a model")));
        assertEquals(StoredDocumentKind.UNKNOWN,
                StoredDocumentKind.detect(Files.write(directory.resolve("short"), new byte[] {1, 2})));
    }

    @Test void classificationDoesNotReplaceAuthoritativeValidation() throws Exception {
        Path run = directory.resolve("checkpoint");
        try (var input = getClass().getResourceAsStream("/legacy/run-v3.synrun")) {
            assertNotNull(input);
            Files.copy(input, run);
        }
        byte[] corrupted = Files.readAllBytes(run);
        corrupted[corrupted.length - 1] ^= 1;
        Files.write(run, corrupted);
        assertEquals(StoredDocumentKind.RUN_CHECKPOINT, StoredDocumentKind.detect(run));
        assertThrows(IOException.class, () -> RunCheckpoints.load(run));
        assertThrows(IOException.class, () -> StoredDocumentKind.detect(directory.resolve("missing")));
    }
}
