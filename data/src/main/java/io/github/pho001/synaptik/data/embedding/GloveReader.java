package io.github.pho001.synaptik.data.embedding;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Streaming strict UTF-8 GloVe reader without normalization or tensor dependencies.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 */
public final class GloveReader {
    /** Maximum encoded bytes per source line, excluding CR/LF terminators; excess is an IO failure. */
    public static final int MAX_LINE_BYTES = 1024 * 1024;
    private static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;

    private GloveReader() {}

    /**
     * Selects exact vocabulary rows while scanning and validating the complete source.
     * Every source row must have the same positive width. Only selected fields are parsed as
     * finite floats; duplicate selected source tokens reject, and missing rows remain absent.
     * @param path strict UTF-8 embedding file opened/closed by this call; CR/LF/CRLF supported
     * @param requestedTokens ordered nonempty nonwhitespace tokens, copied into result row order;
     *                        duplicate requests are allowed and absent rows remain explicitly absent
     * @return immutable selected rows with positive common dimension and presence metadata
     * @throws IOException if source is empty, malformed, overlong, inconsistent-width, contains a
     *                     duplicate selected token or an invalid/nonfinite selected float
     * @throws IllegalArgumentException if requested vocabulary entries or storage size are invalid
     */
    public static EmbeddingVectors read(Path path, List<String> requestedTokens) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(requestedTokens, "requestedTokens");
        int size = requestedTokens.size();
        if (size > MAX_ARRAY_LENGTH) {
            throw new IllegalArgumentException("Requested row count exceeds array capacity: " + size);
        }
        Map<String, Integer> requested = new HashMap<>();
        int[] previousRequest = new int[size];
        int row = 0;
        for (String token : requestedTokens) {
            Objects.requireNonNull(token, "requestedTokens row " + row);
            if (token.isEmpty() || token.codePoints().anyMatch(Character::isWhitespace)) {
                throw new IllegalArgumentException("Requested token at row " + row
                        + " must be nonempty without whitespace");
            }
            Integer previous = requested.put(token, row);
            previousRequest[row++] = previous == null ? -1 : previous;
        }
        boolean[] present = new boolean[size];
        float[] values = null;
        int dimension = 0;
        try (var input = new BufferedInputStream(Files.newInputStream(path))) {
            var lines = new BoundedLines(input, path);
            String line;
            long lineNumber = 1;
            while ((line = lines.readLine(lineNumber)) != null) {
                int tokenStart = skipWhitespace(line, 0);
                int tokenEnd = fieldEnd(line, tokenStart);
                int componentsStart = skipWhitespace(line, tokenEnd);
                int width = 0;
                for (int offset = componentsStart; offset < line.length();) {
                    width++;
                    offset = skipWhitespace(line, fieldEnd(line, offset));
                }
                if (width == 0) {
                    throw failure(path, lineNumber, "Expected a token and a positive number of components");
                }
                if (dimension == 0) {
                    dimension = width;
                    long cells = (long) size * dimension;
                    if (cells > MAX_ARRAY_LENGTH) {
                        throw failure(path, lineNumber, "Requested embedding matrix exceeds array capacity: "
                                + size + " rows x " + dimension + " components");
                    }
                    values = new float[(int) cells];
                } else if (width != dimension) {
                    throw failure(path, lineNumber, "Expected " + dimension + " components but found " + width);
                }
                String token = line.substring(tokenStart, tokenEnd);
                Integer selected = requested.get(token);
                if (selected != null) {
                    if (present[selected]) {
                        throw failure(path, lineNumber, "Duplicate selected token '" + token + "'");
                    }
                    int offset = componentsStart;
                    int base = selected * dimension;
                    for (int component = 0; component < dimension; component++) {
                        int end = fieldEnd(line, offset);
                        float value;
                        try {
                            value = Float.parseFloat(line.substring(offset, end));
                        } catch (NumberFormatException e) {
                            throw failure(path, lineNumber, "Invalid float for token '" + token
                                    + "', component " + (component + 1), e);
                        }
                        if (!Float.isFinite(value)) {
                            throw failure(path, lineNumber, "Nonfinite float for token '" + token
                                    + "', component " + (component + 1));
                        }
                        values[base + component] = value;
                        offset = skipWhitespace(line, end);
                    }
                    present[selected] = true;
                    for (int duplicate = previousRequest[selected]; duplicate >= 0;
                            duplicate = previousRequest[duplicate]) {
                        System.arraycopy(values, base, values, duplicate * dimension, dimension);
                        present[duplicate] = true;
                    }
                }
                lineNumber++;
            }
        }
        if (dimension == 0) {
            throw failure(path, 1, "Empty embedding source");
        }
        return new EmbeddingVectors(dimension, values, present);
    }

    private static int skipWhitespace(String line, int offset) {
        while (offset < line.length()) {
            int codePoint = line.codePointAt(offset);
            if (!Character.isWhitespace(codePoint)) break;
            offset += Character.charCount(codePoint);
        }
        return offset;
    }

    private static int fieldEnd(String line, int offset) {
        while (offset < line.length()) {
            int codePoint = line.codePointAt(offset);
            if (Character.isWhitespace(codePoint)) break;
            offset += Character.charCount(codePoint);
        }
        return offset;
    }

    private static IOException failure(Path path, long line, String message) {
        return new IOException(path + ": line " + line + ": " + message);
    }

    private static IOException failure(Path path, long line, String message, Throwable cause) {
        return new IOException(path + ": line " + line + ": " + message, cause);
    }

    // Decode one bounded byte line at a time so malformed UTF-8 diagnostics identify its exact line,
    // rather than whichever earlier line an InputStreamReader happened to read ahead from.
    private static final class BoundedLines {
        private final InputStream input;
        private final Path path;
        private final CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        private byte[] bytes = new byte[8192];
        private boolean skipLf;

        private BoundedLines(InputStream input, Path path) {
            this.input = input;
            this.path = path;
        }

        private String readLine(long lineNumber) throws IOException {
            int length = 0;
            try {
                int value = input.read();
                if (skipLf && value == '\n') value = input.read();
                skipLf = false;
                if (value == -1) return null;
                while (value != -1 && value != '\n' && value != '\r') {
                    if (length == MAX_LINE_BYTES) {
                        throw new IOException("Source line exceeds byte limit: " + MAX_LINE_BYTES);
                    }
                    if (length == bytes.length) {
                        bytes = Arrays.copyOf(bytes, Math.min(MAX_LINE_BYTES, bytes.length * 2));
                    }
                    bytes[length++] = (byte) value;
                    value = input.read();
                }
                skipLf = value == '\r';
            } catch (IOException e) {
                throw failure(path, lineNumber, "Cannot read embedding line: " + e.getMessage(), e);
            }
            try {
                return decoder.decode(ByteBuffer.wrap(bytes, 0, length)).toString();
            } catch (CharacterCodingException e) {
                throw failure(path, lineNumber, "Malformed UTF-8", e);
            }
        }
    }
}
