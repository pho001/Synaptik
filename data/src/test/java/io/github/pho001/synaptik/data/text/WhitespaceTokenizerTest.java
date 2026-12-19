package io.github.pho001.synaptik.data.text;

import io.github.pho001.synaptik.data.sequence.LongSequenceBatcher;
import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.SequenceAxisOrder;
import io.github.pho001.synaptik.data.sequence.TruncationSide;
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
    void collatesKnownUnknownAndBlankRowsInEveryLayout() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "😀", "b"));
        var encoded = List.of("a\u2003😀 b", "unknown", "\t", "").stream().map(tokenizer::encode).toList();
        for (var side : PaddingSide.values()) {
            for (var order : SequenceAxisOrder.values()) {
                var batch = LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId())
                        .paddingSide(side).axisOrder(order).build().batch(encoded);
                boolean left = side == PaddingSide.LEFT;
                boolean batchMajor = order == SequenceAxisOrder.BATCH_MAJOR;
                long[] expected = batchMajor
                        ? left ? new long[]{2,3,4,0,0,1,0,0,0,0,0,0} : new long[]{2,3,4,1,0,0,0,0,0,0,0,0}
                        : left ? new long[]{2,0,0,0,3,0,0,0,4,1,0,0} : new long[]{2,1,0,0,3,0,0,0,4,0,0,0};
                boolean[] mask = new boolean[expected.length];
                for (int step = 0; step < 3; step++) mask[batchMajor ? step : step * 4] = true;
                mask[batchMajor ? (left ? 5 : 3) : (left ? 9 : 1)] = true;
                assertArrayEquals(expected, batch.tokens());
                assertArrayEquals(mask, batch.validMask());
                assertArrayEquals(new long[]{3,1,0,0}, batch.lengths());
                assertEquals(4, batch.validCount());
            }
        }
    }

    @Test
    void collatesFixedWidthTextWithEitherTruncationSide() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "b", "c", "d"));
        var encoded = List.of("a b c d", "unknown", "").stream().map(tokenizer::encode).toList();
        for (var side : PaddingSide.values()) {
            for (var order : SequenceAxisOrder.values()) {
                for (var truncation : TruncationSide.values()) {
                    var batch = LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId())
                            .paddingSide(side).axisOrder(order).length(2).truncate(truncation).build().batch(encoded);
                    boolean batchMajor = order == SequenceAxisOrder.BATCH_MAJOR;
                    int secondToken = batchMajor ? 1 : 3;
                    int unknownToken = (batchMajor ? 2 : 1)
                            + (side == PaddingSide.LEFT ? (batchMajor ? 1 : 3) : 0);
                    long[] expected = new long[6];
                    expected[0] = truncation == TruncationSide.LEFT ? 4 : 2;
                    expected[secondToken] = truncation == TruncationSide.LEFT ? 5 : 3;
                    expected[unknownToken] = 1;
                    boolean[] mask = new boolean[6];
                    mask[0] = mask[secondToken] = mask[unknownToken] = true;
                    assertArrayEquals(expected, batch.tokens());
                    assertArrayEquals(mask, batch.validMask());
                    assertArrayEquals(new long[]{2,1,0}, batch.lengths());
                    assertEquals(3, batch.validCount());
                }
            }
        }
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
