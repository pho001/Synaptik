package io.github.pho001.synaptik.data.text;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class TextReadersTest {
    @TempDir Path directory;

    @Test
    void utf8PreservesUnicodeBomWhitespaceAndLineEndings() throws Exception {
        String text = "\ufeff  Héllo 世界 😀\r\n\r\n\tfinal\rnext\n";
        Path path = write("unicode.txt", text.getBytes(StandardCharsets.UTF_8));
        assertEquals(text, TextReaders.read(path));
        assertEquals(List.of("\ufeff  Héllo 世界 😀", "", "\tfinal", "next"), TextReaders.lines(path));
        Files.delete(path);
        assertFalse(Files.exists(path));
    }

    @Test
    void explicitCharsetsDecodeRawCharactersWithoutNormalization() throws Exception {
        String latin = "café\r\njalapeño";
        Path path = write("latin.bin", latin.getBytes(StandardCharsets.ISO_8859_1));
        var limits = new TextReadLimits(Files.size(path), latin.length());
        assertEquals(latin, TextReaders.read(path, StandardCharsets.ISO_8859_1, limits));
        assertEquals(List.of("café", "jalapeño"),
                TextReaders.lines(path, StandardCharsets.ISO_8859_1, limits));
        assertThrows(IOException.class, () -> TextReaders.read(path));

        String utf16 = "\ufeff水\r\n😀";
        Path wide = write("wide.bin", utf16.getBytes(StandardCharsets.UTF_16LE));
        assertEquals(utf16, TextReaders.read(wide, StandardCharsets.UTF_16LE,
                new TextReadLimits(Files.size(wide), utf16.length())));
    }

    @Test
    void lineSplittingMatchesEmptyAndTrailingTerminatorSemantics() throws Exception {
        for (String text : List.of("", "\n", "\r", "\r\n", "a", "a\n", "a\r\n\r\n", "a\rb\nc\r\nd")) {
            Path path = write("lines.txt", text.getBytes(StandardCharsets.UTF_8));
            assertEquals(text, TextReaders.read(path));
            assertEquals(text.lines().toList(), TextReaders.lines(path));
        }
    }

    @Test
    void exactByteAndUtf16CharacterLimitsIncludeSurrogatesAndTerminators() throws Exception {
        String text = "é😀\r\n";
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        Path path = write("bounded.txt", bytes);
        assertEquals(text, TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, text.length())));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length - 1, text.length())));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, text.length() - 1)));
        assertThrows(IOException.class, () -> TextReaders.lines(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, text.length() - 1)));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(0, text.length())));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, 0)));
    }

    @Test
    void boundedChunksHandleSupplementaryCharactersAndLargeContent() throws Exception {
        String text = "x".repeat(8191) + "😀" + "é\r\n".repeat(7000);
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        Path path = write("chunks.txt", bytes);
        assertEquals(text, TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, text.length())));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(bytes.length, 8192)));
        assertThrows(IOException.class, () -> TextReaders.read(path, StandardCharsets.UTF_8,
                new TextReadLimits(8192, text.length())));
    }

    @Test
    void emptyInputHonorsZeroBudgets() throws Exception {
        Path path = write("empty.txt", new byte[0]);
        var zero = new TextReadLimits(0, 0);
        assertEquals("", TextReaders.read(path, StandardCharsets.UTF_8, zero));
        assertEquals(List.of(), TextReaders.lines(path, StandardCharsets.UTF_8, zero));
    }

    @Test
    void malformedAndUnmappableInputNeverBecomesReplacementCharacters() throws Exception {
        byte[][] malformed = {
                {(byte) 0xc3, 0x28},
                {(byte) 0xe2, (byte) 0x82},
                {(byte) 0xc0, (byte) 0xaf},
                {(byte) 0xed, (byte) 0xa0, (byte) 0x80}
        };
        for (byte[] bytes : malformed) {
            Path path = write("invalid.txt", bytes);
            assertThrows(IOException.class, () -> TextReaders.read(path));
            assertThrows(IOException.class, () -> TextReaders.lines(path));
            // In particular, failure must not leave the input owned by a reader.
            Files.delete(path);
        }
        Path ascii = write("ascii.txt", new byte[]{'a', (byte) 0xff});
        assertThrows(IOException.class, () -> TextReaders.read(ascii, StandardCharsets.US_ASCII,
                TextReadLimits.defaults()));
        Path unmapped = write("unmapped.txt", new byte[]{(byte) 0x81});
        assertThrows(java.nio.charset.UnmappableCharacterException.class,
                () -> TextReaders.read(unmapped, Charset.forName("windows-1252"), TextReadLimits.defaults()));
        Path utf16 = write("utf16.txt", new byte[]{0x61});
        assertThrows(IOException.class, () -> TextReaders.read(utf16, StandardCharsets.UTF_16BE,
                TextReadLimits.defaults()));
    }

    @Test
    void rejectsInvalidConfigurationAndReportsIoFailures() {
        assertThrows(IllegalArgumentException.class, () -> new TextReadLimits(-1, 0));
        assertThrows(IllegalArgumentException.class, () -> new TextReadLimits(0, -1));
        Path missing = directory.resolve("missing.txt");
        assertThrows(IOException.class, () -> TextReaders.read(missing));
        assertThrows(NullPointerException.class, () -> TextReaders.read((Path) null));
        assertThrows(NullPointerException.class, () -> TextReaders.read(missing, (Charset) null,
                TextReadLimits.defaults()));
        assertThrows(NullPointerException.class, () -> TextReaders.read(missing, StandardCharsets.UTF_8, null));
    }

    @Test
    void borrowedStreamsPreserveOwnershipAndStrictLimitsOnSuccessAndFailure() throws Exception {
        var input = new BorrowedInput("\ufeffsnow 雪\r\nlast\n".getBytes(StandardCharsets.UTF_8));
        assertEquals("\ufeffsnow 雪\r\nlast\n", TextReaders.read(input));
        assertFalse(input.closed);
        assertEquals(0, input.available());

        var lines = new BorrowedInput("a\r\nb\n".getBytes(StandardCharsets.UTF_8));
        assertEquals(List.of("a", "b"), TextReaders.lines(lines));
        assertFalse(lines.closed);
        var latin = new BorrowedInput(new byte[]{(byte) 0xe9, '\n'});
        assertEquals(List.of("é"), TextReaders.lines(latin, StandardCharsets.ISO_8859_1,
                new TextReadLimits(2, 2)));
        assertFalse(latin.closed);

        var byteOverflow = new BorrowedInput(new byte[]{'a', 'b', 'c', 'd'});
        assertThrows(IOException.class, () -> TextReaders.read(byteOverflow, StandardCharsets.UTF_8,
                new TextReadLimits(2, 4)));
        assertEquals(1, byteOverflow.available()); // At most the ceiling plus one probe is consumed.
        assertFalse(byteOverflow.closed);
        var charOverflow = new BorrowedInput("雪雪".getBytes(StandardCharsets.UTF_8));
        assertThrows(IOException.class, () -> TextReaders.read(charOverflow, StandardCharsets.UTF_8,
                new TextReadLimits(6, 1)));
        assertFalse(charOverflow.closed);
        var malformed = new BorrowedInput(new byte[]{(byte) 0xc3});
        assertThrows(IOException.class, () -> TextReaders.read(malformed));
        assertFalse(malformed.closed);
        var empty = new BorrowedInput(new byte[0]);
        assertEquals("", TextReaders.read(empty, StandardCharsets.UTF_8, new TextReadLimits(0, 0)));
        assertFalse(empty.closed);
    }

    private static final class BorrowedInput extends ByteArrayInputStream {
        private boolean closed;

        BorrowedInput(byte[] bytes) { super(bytes); }

        @Override public void close() throws IOException {
            closed = true;
            super.close();
        }
    }

    private Path write(String name, byte[] bytes) throws IOException {
        return Files.write(directory.resolve(name), bytes);
    }
}
