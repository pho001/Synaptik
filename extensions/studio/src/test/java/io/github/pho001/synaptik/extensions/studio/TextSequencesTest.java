package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CancellationException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class TextSequencesTest {
    @TempDir Path directory;

    @Test void endOfWordAddsATargetAndKeepsTheExistingCharacterIds() throws IOException {
        Path input = Files.writeString(directory.resolve("words.txt"), "ok\nok\n");
        var request = new TextSequences.Request(input, 1, false, 3, 3, directory.resolve("sequences"),
                null, 0, false, true);
        var plan = TextSequences.plan(request, () -> false, ignored -> {});
        assertEquals(6, plan.examples());
        assertEquals(List.of("... → o", "..o → k", ".ok → <EOS>"), plan.preview().subList(0, 3));
        var result = TextSequences.create(plan, () -> false, ignored -> {});
        assertEquals(List.of((int) 'k', (int) 'o', TextSequences.END_OF_WORD), TextSequences.readVocabulary(result.vocabulary()));
        try (var batches = BatchFiles.open(result.batches())) {
            assertArrayEquals(new int[]{0, 0, 0, 0, 0, 3, 0, 3, 2}, batches.peek().inputs().getFirst().toIntArray());
            assertArrayEquals(new int[]{3, 2, 4}, batches.peek().inputs().getLast().toIntArray());
        }
    }

    @Test void windowsSlideAcrossLongWordsAndDropOnlyTheIncompleteBatch() throws IOException {
        var input = Files.writeString(directory.resolve("words.txt"), "\uFEFFab💡c\na\n");
        var request = new TextSequences.Request(input, 1, false, 2, 4, directory.resolve("batches"));
        var plan = TextSequences.plan(request, () -> false, ignored -> {});
        assertEquals(5, plan.examples());
        assertEquals(1, plan.dropped());
        assertEquals(6, plan.vocabularySize());
        var result = TextSequences.create(plan, () -> false, ignored -> {});
        try (var source = BatchFiles.open(result.batches())) {
            assertArrayEquals(new int[] {0, 0, 0, 2, 2, 3, 3, 5}, source.peek().inputs().getFirst().toIntArray());
            assertArrayEquals(new int[] {2, 3, 5, 4}, source.peek().inputs().getLast().toIntArray());
        }
        assertTrue(Files.readString(result.vocabulary()).contains("5\t💡\tU+1F4A1"));
        assertThrows(IOException.class, () -> TextSequences.create(plan, () -> false, ignored -> {}));
    }

    @Test void cancellationAndChangesAfterReviewLeaveNoOutput() throws IOException {
        var input = Files.writeString(directory.resolve("words.txt"), "okno\nk\n");
        var output = directory.resolve("batches");
        var plan = TextSequences.plan(new TextSequences.Request(input, 1, false, 8, 4, output), () -> false, ignored -> {});
        var cancelled = new java.util.concurrent.atomic.AtomicBoolean();
        assertThrows(CancellationException.class, () -> TextSequences.create(plan, cancelled::get, ignored -> cancelled.set(true)));
        assertFalse(Files.exists(output));
        Files.writeString(input, "okno\nn\n");
        var changed = assertThrows(IOException.class, () -> TextSequences.create(plan, () -> false, ignored -> {}));
        assertTrue(changed.getMessage().contains("source changed"));
        assertFalse(Files.exists(output));
        try (var files = Files.list(directory)) {
            assertEquals(1, files.count());
        }
    }

    @Test void validationSplitsWholeWordsAndUsesTrainingCharacterIds() throws IOException {
        var input = Files.writeString(directory.resolve("words.txt"), "aaaa\nzzzz\naaaa\nzzzz\n");
        var request = new TextSequences.Request(input, 1, false, 2, 4, directory.resolve("split"), null, 50, false);
        var plan = TextSequences.planSplit(request, () -> false, ignored -> {});
        assertEquals(2, plan.training().words());
        assertEquals(2, plan.validation().words());
        var result = TextSequences.create(plan, () -> false, ignored -> {}, false);
        assertEquals(-1, Files.mismatch(result.vocabulary(), TextSequences.vocabularyFor(result.validation())));
        try (var training = BatchFiles.open(result.batches()); var validation = BatchFiles.open(result.validation())) {
            assertArrayEquals(new int[]{2, 2, 2, 2}, training.peek().inputs().getLast().toIntArray());
            assertArrayEquals(new int[]{1, 1, 1, 1}, validation.peek().inputs().getLast().toIntArray());
        }
    }
}
