package io.github.pho001.synaptik.data.text;

import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.SequenceAxisOrder;
import io.github.pho001.synaptik.data.sequence.TruncationSide;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TextSequenceBatcherTest {
    @Test
    void textContentAndUnknownsMatchEverySelectedLayout() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "😀", "b"));
        var texts = List.of("a\u2003😀 b", "unknown", "\t");
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                var batch = TextSequenceBatcher.builder(tokenizer).paddingSide(side).axisOrder(order).build().batch(texts);
                long[] expected;
                if (order == SequenceAxisOrder.BATCH_MAJOR) {
                    expected = side == PaddingSide.LEFT
                            ? new long[]{2,3,4,0,0,1,0,0,0} : new long[]{2,3,4,1,0,0,0,0,0};
                } else {
                    expected = side == PaddingSide.LEFT
                            ? new long[]{2,0,0,3,0,0,4,1,0} : new long[]{2,1,0,3,0,0,4,0,0};
                }
                assertArrayEquals(expected, batch.tokens());
                boolean[] expectedMask = new boolean[expected.length];
                for (int index = 0; index < expected.length; index++) expectedMask[index] = expected[index] != 0;
                assertArrayEquals(expectedMask, batch.validMask());
                assertArrayEquals(new long[]{3,1,0}, batch.lengths());
                assertEquals(4, batch.validCount());
                assertEquals(side, batch.paddingSide());
                assertEquals(order, batch.axisOrder());
            }
        }
    }

    @Test
    void explicitConfigurationIsFrozenAndEmptyTextRemainsEmpty() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "b"));
        assertThrows(NullPointerException.class, () -> TextSequenceBatcher.builder(null));
        var builder = TextSequenceBatcher.builder(tokenizer);
        assertThrows(IllegalStateException.class, builder::build);
        builder.paddingSide(PaddingSide.RIGHT);
        assertThrows(IllegalStateException.class, builder::build);
        var first = builder.axisOrder(SequenceAxisOrder.BATCH_MAJOR).build();
        builder.paddingSide(PaddingSide.LEFT).axisOrder(SequenceAxisOrder.TIME_MAJOR);
        var batch = first.batch(List.of("a b", "b"));
        assertArrayEquals(new long[]{2,3,3,0}, batch.tokens());
        Arrays.fill(batch.tokens(), -1);
        assertArrayEquals(new long[]{2,3,3,0}, batch.tokens());
        var empty = first.batch(List.of());
        assertEquals(0, empty.batchSize());
        assertEquals(0, empty.maxLength());
        var emptyRows = first.batch(List.of("", "\t\u2003"));
        assertEquals(2, emptyRows.batchSize());
        assertEquals(0, emptyRows.maxLength());
        assertArrayEquals(new long[]{0,0}, emptyRows.lengths());
        assertArrayEquals(new long[0], emptyRows.tokens());
        assertArrayEquals(new boolean[0], emptyRows.validMask());
        assertEquals(0, emptyRows.validCount());
        assertThrows(NullPointerException.class, () -> first.batch(null));
        assertThrows(NullPointerException.class, () -> first.batch(Arrays.asList("a", null)));
        assertThrows(NullPointerException.class, () -> builder.paddingSide(null));
        assertThrows(NullPointerException.class, () -> builder.axisOrder(null));
    }

    @Test
    void fixedTextWidthAndTruncationDelegateForEveryLayout() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "b", "c", "d"));
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                for (TruncationSide truncation : TruncationSide.values()) {
                    var configured = TextSequenceBatcher.builder(tokenizer).paddingSide(side).axisOrder(order)
                            .length(2).truncate(truncation).build();
                    var batch = configured.batch(List.of("a b c d", "unknown", ""));
                    long[] kept = truncation == TruncationSide.LEFT ? new long[]{4,5} : new long[]{2,3};
                    long[] expected = new long[6];
                    boolean[] mask = new boolean[6];
                    for (int step = 0; step < 2; step++) {
                        int index = order == SequenceAxisOrder.BATCH_MAJOR ? step : step * 3;
                        expected[index] = kept[step];
                        mask[index] = true;
                    }
                    int shortStep = side == PaddingSide.LEFT ? 1 : 0;
                    int shortIndex = order == SequenceAxisOrder.BATCH_MAJOR ? 2 + shortStep : shortStep * 3 + 1;
                    expected[shortIndex] = tokenizer.unknownId();
                    mask[shortIndex] = true;
                    assertArrayEquals(expected, batch.tokens());
                    assertArrayEquals(mask, batch.validMask());
                    assertArrayEquals(new long[]{2,1,0}, batch.lengths());
                    assertEquals(3, batch.validCount());
                    assertEquals(2, configured.batch(List.of()).maxLength());
                    var blank = configured.batch(List.of("", " "));
                    assertArrayEquals(new long[4], blank.tokens());
                    assertArrayEquals(new boolean[4], blank.validMask());
                }
            }
        }
    }

    @Test
    void fixedTextBuildersAreFrozenAndValidateWidthAndTruncation() {
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "b", "c"));
        var builder = TextSequenceBatcher.builder(tokenizer).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR);
        assertThrows(IllegalArgumentException.class, () -> builder.length(-1));
        assertThrows(NullPointerException.class, () -> builder.truncate(null));
        builder.truncate(TruncationSide.LEFT);
        assertThrows(IllegalStateException.class, builder::build);
        var first = builder.length(2).build();
        builder.length(0).truncate(TruncationSide.RIGHT);
        var zero = builder.build().batch(List.of("a b c", ""));
        assertArrayEquals(new long[]{3,4}, first.batch(List.of("a b c")).tokens());
        assertEquals(2, zero.batchSize());
        assertEquals(0, zero.maxLength());
        assertArrayEquals(new long[]{0,0}, zero.lengths());
        assertArrayEquals(new long[0], zero.tokens());
        assertArrayEquals(new boolean[0], zero.validMask());
        assertEquals(0, zero.validCount());
        var rejecting = TextSequenceBatcher.builder(tokenizer).paddingSide(PaddingSide.LEFT)
                .axisOrder(SequenceAxisOrder.TIME_MAJOR).length(1).build();
        assertThrows(IllegalArgumentException.class, () -> rejecting.batch(List.of("a b")));
    }
}
