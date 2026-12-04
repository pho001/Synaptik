package io.github.pho001.synaptik.data.embedding;

import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class GloveReaderTest {
    @TempDir Path directory;

    @Test
    void preservesRequestedIdOrderExactSpellingAndExplicitMissingRows() throws Exception {
        Path path = write("ordered.txt", "<unk> 9 8\nhi 3 4\nHi 1 -0.0\n😀 5 6\na\u00a0b 7 8\n");
        var tokenizer = WhitespaceTokenizer.of(List.of("Hi", "hi", "absent", "😀", "a\u00a0b"));
        var requested = new ArrayList<>(tokenizer.ordinaryTokens());
        requested.add("<unk>");
        requested.add("Hi");
        var vectors = GloveReader.read(path, requested);
        requested.clear();
        assertEquals(2, vectors.dimension());
        assertEquals(7, vectors.size());
        assertArrayEquals(new long[]{2, 3, 4, 5, 6}, tokenizer.encode("Hi hi absent 😀 a\u00a0b"));
        assertArrayEquals(new float[]{1, -0.0f}, row(vectors, 0));
        assertArrayEquals(new float[]{3, 4}, row(vectors, 1));
        assertFalse(vectors.contains(2));
        assertArrayEquals(new float[]{5, 6}, row(vectors, 3));
        assertArrayEquals(new float[]{7, 8}, row(vectors, 4));
        assertArrayEquals(new float[]{9, 8}, row(vectors, 5));
        assertArrayEquals(row(vectors, 0), row(vectors, 6));
        float[] destination = {99, 99, 99, 99};
        vectors.copyRowTo(1, destination, 1);
        assertArrayEquals(new float[]{99, 3, 4, 99}, destination);
        destination[1] = -1;
        assertArrayEquals(new float[]{3, 4}, row(vectors, 1));
        assertThrows(IllegalStateException.class, () -> vectors.copyRowTo(2, destination, 0));
        assertArrayEquals(new float[]{99, -1, 4, 99}, destination);
    }

    @Test
    void validatesWidthsAndDuplicateSelectedRowsEvenAfterAllRequestsWereFound() throws Exception {
        assertFailure("wide.txt", "wanted 1 2\nunused 1 2 3\n", List.of("wanted"), 2, "components");
        assertFailure("short.txt", "unused 1 2\nwanted 3\n", List.of("wanted"), 2, "components");
        assertFailure("duplicate.txt", "wanted 1\nunused 0\nwanted 2\n", List.of("wanted"), 3,
                "Duplicate selected token 'wanted'");
        assertFailure("blank.txt", "wanted 1\n \t\n", List.of("wanted"), 2, "positive");
        assertFailure("token-only.txt", "wanted", List.of("wanted"), 1, "positive");
        assertFailure("empty.txt", "", List.of(), 1, "Empty");
    }

    @Test
    void rejectsMalformedAndNonfiniteSelectedFloatsWithoutReplacingMissingRows() throws Exception {
        for (String value : List.of("garbage", "1e", "NaN", "Infinity", "-Infinity", "1e100")) {
            Path path = write("invalid-float.txt", "unused 0 0\nwanted 1 " + value + "\n");
            IOException error = assertThrows(IOException.class,
                    () -> GloveReader.read(path, List.of("wanted")));
            assertDiagnostic(error, path, 2);
            assertTrue(error.getMessage().contains("wanted"));
            assertTrue(error.getMessage().contains("component 2"));
        }
        var vectors = GloveReader.read(write("finite.txt", "zero 0 -0.0\ntiny 1.4e-45 3.4028235e38"),
                List.of("missing", "zero", "tiny"));
        assertFalse(vectors.contains(0));
        assertTrue(vectors.contains(1));
        assertArrayEquals(new float[]{0, -0.0f}, row(vectors, 1));
        assertArrayEquals(new float[]{Float.MIN_VALUE, Float.MAX_VALUE}, row(vectors, 2));
    }

    @Test
    void strictUtf8ReportsActualLineIncludingTruncatedUnusedInputAndCrLf() throws Exception {
        for (byte[] invalid : List.of(new byte[]{(byte) 0xc3, 0x28},
                new byte[]{(byte) 0xf0, (byte) 0x9f, (byte) 0x98},
                new byte[]{(byte) 0xed, (byte) 0xa0, (byte) 0x80})) {
            Path path = write("utf8.txt", "wanted 1\r\nunused ");
            Files.write(path, invalid, java.nio.file.StandardOpenOption.APPEND);
            IOException error = assertThrows(IOException.class,
                    () -> GloveReader.read(path, List.of("wanted")));
            assertDiagnostic(error, path, 2);
            assertTrue(error.getMessage().contains("UTF-8"));
        }
        var vectors = GloveReader.read(write("endings.txt", "first 1\rsecond 2\r\n😀 3\nlast 4"),
                List.of("last", "😀", "second", "first"));
        for (int i = 0; i < 4; i++) assertArrayEquals(new float[]{4 - i}, row(vectors, i));
        String token = "x".repeat(8191) + "😀";
        assertArrayEquals(new float[]{7}, row(GloveReader.read(write("boundary.txt", token + " 7"),
                List.of(token)), 0));
    }

    @Test
    void boundsUnusedLinesButAcceptsExactLimitWithoutDroppingTrailingData() throws Exception {
        String exact = "wanted 1" + " ".repeat(GloveReader.MAX_LINE_BYTES - "wanted 1".length());
        var vectors = GloveReader.read(write("exact.txt", exact + "\r\nother 2\n"), List.of("wanted"));
        assertArrayEquals(new float[]{1}, row(vectors, 0));
        assertFailure("long.txt", "wanted 1\n" + "x".repeat(GloveReader.MAX_LINE_BYTES + 1),
                List.of("wanted"), 2, "byte limit");
    }

    @Test
    void streamsPastWholeTextReaderLimitAndKeepsOnlyRequestedRows() throws Exception {
        Path path = directory.resolve("stream.txt");
        String unused = "x".repeat(4096) + " 1 2\n";
        try (var writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write("early 3 4\n");
            for (int i = 0; i < 4096; i++) writer.write(unused);
            writer.write("late 5 6");
        }
        assertTrue(Files.size(path) > 16L * 1024 * 1024);
        var vectors = GloveReader.read(path, List.of("late", "absent", "early"));
        assertEquals(3, vectors.size());
        assertArrayEquals(new float[]{5, 6}, row(vectors, 0));
        assertFalse(vectors.contains(1));
        assertArrayEquals(new float[]{3, 4}, row(vectors, 2));
        var none = GloveReader.read(path, List.of());
        assertEquals(0, none.size());
        assertEquals(2, none.dimension());
    }

    @Test
    void checksMatrixCapacityBeforeMultiplyingRowOffsets() throws Exception {
        Path path = write("capacity.txt", "wanted " + "0 ".repeat(131_072));
        IOException error = assertThrows(IOException.class,
                () -> GloveReader.read(path, Collections.nCopies(16_384, "wanted")));
        assertDiagnostic(error, path, 1);
        assertTrue(error.getMessage().contains("capacity"));
    }

    @Test
    void checksPublicRowAccessAndRequestConfiguration() throws Exception {
        Path path = write("bounds.txt", "wanted 1 2");
        var vectors = GloveReader.read(path, List.of("wanted"));
        assertThrows(IndexOutOfBoundsException.class, () -> vectors.contains(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> vectors.contains(1));
        assertThrows(IndexOutOfBoundsException.class, () -> vectors.copyRowTo(1, new float[2], 0));
        assertThrows(IndexOutOfBoundsException.class, () -> vectors.copyRowTo(0, new float[2], -1));
        assertThrows(IndexOutOfBoundsException.class, () -> vectors.copyRowTo(0, new float[2], 1));
        assertThrows(IndexOutOfBoundsException.class,
                () -> vectors.copyRowTo(0, new float[2], Integer.MAX_VALUE));
        assertThrows(NullPointerException.class, () -> vectors.copyRowTo(0, null, 0));
        assertThrows(NullPointerException.class, () -> GloveReader.read(null, List.of()));
        assertThrows(NullPointerException.class, () -> GloveReader.read(path, null));
        assertThrows(NullPointerException.class,
                () -> GloveReader.read(path, java.util.Arrays.asList("wanted", null)));
        assertThrows(IllegalArgumentException.class, () -> GloveReader.read(path, List.of("")));
        assertThrows(IllegalArgumentException.class, () -> GloveReader.read(path, List.of("two words")));
        assertThrows(IllegalArgumentException.class,
                () -> GloveReader.read(path, Collections.nCopies(Integer.MAX_VALUE, "wanted")));
    }

    private void assertFailure(String name, String content, List<String> requested, long line, String detail)
            throws Exception {
        Path path = write(name, content);
        IOException error = assertThrows(IOException.class, () -> GloveReader.read(path, requested));
        assertDiagnostic(error, path, line);
        assertTrue(error.getMessage().contains(detail), error.getMessage());
    }

    private static void assertDiagnostic(IOException error, Path path, long line) {
        assertTrue(error.getMessage().contains(path.toString()), error.getMessage());
        assertTrue(error.getMessage().contains("line " + line + ":"), error.getMessage());
    }

    private static float[] row(EmbeddingVectors vectors, int row) {
        assertTrue(vectors.contains(row));
        float[] result = new float[vectors.dimension()];
        vectors.copyRowTo(row, result, 0);
        return result;
    }

    private Path write(String name, String content) throws IOException {
        return Files.writeString(directory.resolve(name), content, StandardCharsets.UTF_8);
    }
}
