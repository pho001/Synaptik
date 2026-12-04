package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class SavedCheckpointTest {
    @TempDir Path directory;

    @Test void copyingKeepsTheSavedRunStateAndNeverModifiesTheSource() throws Exception {
        Path source = source(), destination = directory.resolve("snapshot-copy.synrun");
        byte[] before = Files.readAllBytes(source);
        var expected = RunCheckpoints.load(source);
        var options = CliOptions.parse("resume", "--run", source.toString());
        assertEquals(destination, SavedCheckpoint.copy(options, source, destination));
        var actual = RunCheckpoints.load(destination);
        assertEquals(expected.options(), actual.options());
        assertEquals(expected.progress(), actual.progress());
        assertEquals(expected.metrics(), actual.metrics());
        assertEquals(expected.configuration(), actual.configuration());
        Path roundtrip = directory.resolve("expected.synrun");
        RunCheckpoints.save(roundtrip, expected);
        assertArrayEquals(Files.readAllBytes(roundtrip), Files.readAllBytes(destination));
        assertArrayEquals(before, Files.readAllBytes(source));
    }

    @Test void inputsAndCheckpointAliasesCannotBeOverwrittenAndInvalidSourcesLeaveTheDestinationIntact() throws Exception {
        Path source = source(), data = directory.resolve("training.synbatch"), alias = directory.resolve("alias.synrun");
        Files.writeString(data, "training data"); Files.createLink(alias, source);
        byte[] before = Files.readAllBytes(source);
        var options = CliOptions.parse("resume", "--run", source.toString(), "--data", data.toString());
        for (Path protectedPath : List.of(source, alias, data))
            assertThrows(IllegalArgumentException.class, () -> SavedCheckpoint.copy(options, source, protectedPath));
        assertArrayEquals(before, Files.readAllBytes(source)); assertEquals("training data", Files.readString(data));
        Path invalid = directory.resolve("invalid.synrun"), destination = directory.resolve("existing.synrun");
        Files.writeString(invalid, "invalid"); Files.writeString(destination, "keep this");
        assertThrows(java.io.IOException.class, () -> SavedCheckpoint.copy(options, invalid, destination));
        assertEquals("keep this", Files.readString(destination));
    }

    private Path source() throws Exception {
        Path source = directory.resolve("source.synrun");
        var legacy = Path.of(getClass().getResource("/legacy/run-v4.synrun").toURI());
        RunCheckpoints.save(source, RunCheckpoints.load(legacy));
        return source;
    }
}
