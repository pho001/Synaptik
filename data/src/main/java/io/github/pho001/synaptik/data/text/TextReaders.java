package io.github.pho001.synaptik.data.text;

import io.github.pho001.synaptik.data.internal.BoundedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.Charset;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * Bounded strict decoding without an additional trimming, BOM-removal or tokenization pass.
 * Default UTF-8 preserves a BOM as U+FEFF; an explicit charset uses its decoder's own semantics.
 * For example, UTF_16 consumes an initial BOM as byte-order metadata, not a decoded character.
 * Path overloads open/close; stream overloads borrow even on failure. Limits count complete
 * encoded content and decoded UTF-16 units before any line splitting.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="readerOverloads"}
 */
public final class TextReaders {
    private TextReaders() {}

    /**
     * Reads strict UTF-8 using {@link TextReadLimits#defaults()}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param path source file opened and closed by this call
     * @return exact decoded content, including BOM and line terminators
     * @throws IOException if encoding, limits or source I/O fail
     */
    public static String read(Path path) throws IOException {
        return read(path, StandardCharsets.UTF_8, TextReadLimits.defaults());
    }

    /**
     * Preserves content exactly; malformed or unmappable input fails rather than being replaced.
     * Charset-defined BOM handling is preserved; UTF_16 consumes an initial byte-order mark.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param path source file opened and closed by this call
     * @param charset explicit source encoding with strict error reporting
     * @param limits maximum complete encoded bytes and decoded UTF-16 code units
     * @return exact decoded string without normalization
     * @throws IOException if decoding, limits or source access fail
     */
    public static String read(Path path, Charset charset, TextReadLimits limits) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(charset, "charset");
        Objects.requireNonNull(limits, "limits");
        try (var input = Files.newInputStream(path)) {
            return read(input, charset, limits);
        }
    }

    /**
     * Reads strict UTF-8 with default limits without closing the borrowed stream.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param input caller-owned encoded source, consumed to EOF on success
     * @return exact decoded string
     * @throws IOException if decoding, limits or I/O fail
     */
    public static String read(InputStream input) throws IOException {
        return read(input, StandardCharsets.UTF_8, TextReadLimits.defaults());
    }

    /**
     * Strict bounded decoding; source ownership remains with the caller, including on failure.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param input caller-owned source, consumed to EOF on success
     * @param charset explicit source encoding with malformed/unmappable errors reported
     * @param limits maximum encoded bytes (including BOM bytes) and decoder-emitted UTF-16 units
     * @return complete string, without trimming or normalization
     * @throws IOException if input is invalid, oversized or unreadable
     */
    public static String read(InputStream input, Charset charset, TextReadLimits limits) throws IOException {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(charset, "charset");
        Objects.requireNonNull(limits, "limits");
        var decoder = charset.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        // InputStreamReader owns no resource except the borrowed stream: do not close it.
        var reader = new InputStreamReader(new BoundedInputStream(input, limits.maxBytes()), decoder);
        int chunkSize = (int) Math.min(8192L, (long) limits.maxChars() + 1);
        char[] chunk = new char[chunkSize];
        var text = new StringBuilder(Math.min(8192, limits.maxChars()));
        int count;
        while ((count = reader.read(chunk)) != -1) {
            if (count > limits.maxChars() - text.length()) {
                throw new IOException("Decoded text exceeds character limit: " + limits.maxChars());
            }
            text.append(chunk, 0, count);
        }
        return text.toString();
    }

    /**
     * Reads strict UTF-8 lines, recognizing CR/LF/CRLF without a synthetic trailing empty line.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textLineOverloads"}
     * @param path source file opened and closed using default limits
     * @return immutable decoded lines without terminators
     * @throws IOException if decoding, limits or I/O fail
     */
    public static List<String> lines(Path path) throws IOException {
        return lines(path, StandardCharsets.UTF_8, TextReadLimits.defaults());
    }

    /**
     * Applies limits to complete decoded content before splitting lines.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textLineOverloads"}
     * @param path source file opened and closed by this call
     * @param charset explicit strict source encoding
     * @param limits complete byte/UTF-16 budgets, including removed line terminators
     * @return immutable lines without CR/LF/CRLF terminators
     * @throws IOException if decoding, limits or I/O fail
     */
    public static List<String> lines(Path path, Charset charset, TextReadLimits limits) throws IOException {
        return read(path, charset, limits).lines().toList();
    }

    /**
     * Reads strict UTF-8 lines with default limits without closing the borrowed stream.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textLineOverloads"}
     * @param input caller-owned source
     * @return immutable lines; no artificial empty last line
     * @throws IOException if decoding, limits or I/O fail
     */
    public static List<String> lines(InputStream input) throws IOException {
        return lines(input, StandardCharsets.UTF_8, TextReadLimits.defaults());
    }

    /**
     * Applies limits before line splitting and never closes the borrowed source.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textLineOverloads"}
     * @param input caller-owned source, consumed completely on success
     * @param charset explicit strict source encoding
     * @param limits complete byte/UTF-16 budgets including line terminators
     * @return immutable lines with CR/LF/CRLF removed
     * @throws IOException if decoding, limits or I/O fail
     */
    public static List<String> lines(InputStream input, Charset charset, TextReadLimits limits)
            throws IOException {
        return read(input, charset, limits).lines().toList();
    }
}
