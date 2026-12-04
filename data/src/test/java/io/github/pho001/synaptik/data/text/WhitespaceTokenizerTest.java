package io.github.pho001.synaptik.data.text;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class WhitespaceTokenizerTest {
    @Test
    void preservesExactOrderedVocabularyAndCodePointWhitespace() {
        var tokenizer = WhitespaceTokenizer.of(List.of("Hi", "hi", "😀", "e\u0301", "é", "a\u00a0b", "\ud800", "<PAD>", "\u2007", "\u202f"));
        assertArrayEquals(new long[]{2,3,4,5,6,7,8,9,10,11,1},
                tokenizer.encode("\tHi\nhi\u2003😀\u001ce\u0301\ré a\u00a0b \ud800 <PAD> \u2007 \u202f missing"));
        assertEquals(12, tokenizer.vocabularySize());
        assertEquals(0, tokenizer.paddingId());
        assertEquals(1, tokenizer.unknownId());
        assertArrayEquals(new long[]{1}, tokenizer.encode("HI"));
        assertArrayEquals(new long[0], tokenizer.encode("\u2003\t\r\n"));
        assertArrayEquals(new long[0], tokenizer.encode(""));
    }

    @Test
    void frozenVocabularyAndFreshEncodingsDoNotRetainCallerData() {
        var vocabulary = new ArrayList<>(List.of("one", "two"));
        var tokenizer = WhitespaceTokenizer.of(vocabulary);
        vocabulary.set(0, "other");
        vocabulary.clear();
        assertEquals(List.of("one", "two"), tokenizer.ordinaryTokens());
        assertThrows(UnsupportedOperationException.class, () -> tokenizer.ordinaryTokens().set(0, "other"));
        assertThrows(UnsupportedOperationException.class, () -> tokenizer.ordinaryTokens().add("three"));
        long[] encoded = tokenizer.encode("one two absent");
        Arrays.fill(encoded, 999);
        assertArrayEquals(new long[]{2,3,1}, tokenizer.encode("one two absent"));
        var empty = WhitespaceTokenizer.of(List.of());
        assertEquals(2, empty.vocabularySize());
        assertEquals(List.of(), empty.ordinaryTokens());
        assertArrayEquals(new long[]{1,1}, empty.encode("one two"));
    }

    @Test
    void rejectsInvalidVocabularyAndNullTextWithoutNormalization() {
        assertThrows(NullPointerException.class, () -> WhitespaceTokenizer.of(null));
        assertThrows(NullPointerException.class, () -> WhitespaceTokenizer.of(Arrays.asList("ok", null)));
        for (var tokens : List.of(List.of(""), List.of("a b"), List.of("\u2003"), List.of("same", "same"))) {
            assertThrows(IllegalArgumentException.class, () -> WhitespaceTokenizer.of(tokens));
        }
        assertThrows(IllegalArgumentException.class, () -> WhitespaceTokenizer.of(
                java.util.Collections.nCopies(Integer.MAX_VALUE, "x")));
        assertThrows(NullPointerException.class, () -> WhitespaceTokenizer.of(List.of()).encode(null));
    }
}
