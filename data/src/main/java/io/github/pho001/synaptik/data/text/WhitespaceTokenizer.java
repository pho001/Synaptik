package io.github.pho001.synaptik.data.text;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Frozen exact vocabulary: PAD=0, UNK=1, supplied ordinary tokens start at 2.
 * Splits only at {@link Character#isWhitespace(int)} code points, without case conversion,
 * normalization or surrogate repair. Nonbreaking spaces are consequently ordinary characters.
 * There is no fitting, decoding, persistence or resource ownership.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public final class WhitespaceTokenizer {
    private final Map<String, Long> ids;
    private final List<String> ordinaryTokens;

    private WhitespaceTokenizer(Map<String, Long> ids, List<String> ordinaryTokens) {
        this.ids = Map.copyOf(ids);
        this.ordinaryTokens = List.copyOf(ordinaryTokens);
    }

    /**
     * Freezes the exact vocabulary, reserving numeric PAD=0 and UNK=1.
     * @param ordinaryTokens distinct nonempty nonwhitespace strings in ID order starting at 2; copied
     * @return immutable tokenizer without fitting, normalization or persistence behavior
     * @throws IllegalArgumentException if tokens repeat, contain whitespace, are empty or exceed ID capacity
     */
    public static WhitespaceTokenizer of(List<String> ordinaryTokens) {
        Objects.requireNonNull(ordinaryTokens, "ordinaryTokens");
        if (ordinaryTokens.size() > Integer.MAX_VALUE - 2) {
            throw new IllegalArgumentException("Vocabulary including PAD and UNK exceeds int range");
        }
        Map<String, Long> ids = new HashMap<>();
        int row = 0;
        for (String token : ordinaryTokens) {
            Objects.requireNonNull(token, "ordinaryTokens row " + row);
            if (token.isEmpty() || token.codePoints().anyMatch(Character::isWhitespace)) {
                throw new IllegalArgumentException("Token at row " + row + " must be nonempty without whitespace");
            }
            if (ids.putIfAbsent(token, (long) row + 2) != null) {
                throw new IllegalArgumentException("Duplicate token at row " + row);
            }
            row++;
        }
        return new WhitespaceTokenizer(ids, ordinaryTokens);
    }

    /** {@return total ID count including PAD and UNK} */
    public int vocabularySize() { return ids.size() + 2; }
    /** {@return reserved padding ID, always zero} */
    public long paddingId() { return 0; }
    /** {@return reserved unknown-token ID, always one} */
    public long unknownId() { return 1; }

    /** {@return immutable ordinary vocabulary in ID order, excluding reserved PAD/UNK IDs} */
    public List<String> ordinaryTokens() { return ordinaryTokens; }

    /**
     * Counts token runs using the same whitespace boundary as {@link #encode(String)}.
     * @param text nonnull text to inspect
     * @return number of tokens without allocating IDs or looking up the vocabulary
     */
    public static int tokenCount(String text) {
        Objects.requireNonNull(text, "text");
        int count = 0;
        boolean inRun = false;
        for (int offset = 0; offset < text.length();) {
            int codePoint = text.codePointAt(offset);
            boolean ordinary = !Character.isWhitespace(codePoint);
            if (ordinary && !inRun) count++;
            inRun = ordinary;
            offset += Character.charCount(codePoint);
        }
        return count;
    }

    /**
     * Splits only at Character.isWhitespace code points and maps exact runs to IDs.
     * @param text nonnull input; case, punctuation, nonbreaking spaces and Unicode spelling are retained
     * @return fresh caller-owned IDs; empty/all-whitespace content gives an empty array
     */
    public long[] encode(String text) {
        long[] encoded = new long[tokenCount(text)];
        int start = -1;
        int index = 0;
        for (int offset = 0; offset < text.length();) {
            int codePoint = text.codePointAt(offset);
            if (Character.isWhitespace(codePoint)) {
                if (start >= 0) {
                    encoded[index++] = ids.getOrDefault(text.substring(start, offset), unknownId());
                    start = -1;
                }
            } else if (start < 0) {
                start = offset;
            }
            offset += Character.charCount(codePoint);
        }
        if (start >= 0) encoded[index] = ids.getOrDefault(text.substring(start), unknownId());
        return encoded;
    }
}
