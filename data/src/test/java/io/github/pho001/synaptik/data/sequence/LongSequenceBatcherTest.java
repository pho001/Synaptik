package io.github.pho001.synaptik.data.sequence;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LongSequenceBatcherTest {
    private LongSequenceBatcher batcher(PaddingSide side, SequenceAxisOrder order, long padding) {
        return LongSequenceBatcher.builder().paddingValue(padding).paddingSide(side).axisOrder(order).build();
    }

    @Test
    void allLayoutsHaveExactTokensAndPositionBasedMasks() {
        var rows = List.of(new long[]{0, 7, 8}, new long[]{9}, new long[0]);
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                var batch = batcher(side, order, 0).batch(rows);
                long[] expected;
                boolean[] mask;
                if (order == SequenceAxisOrder.BATCH_MAJOR) {
                    expected = side == PaddingSide.LEFT
                            ? new long[]{0, 7, 8, 0, 0, 9, 0, 0, 0}
                            : new long[]{0, 7, 8, 9, 0, 0, 0, 0, 0};
                    mask = side == PaddingSide.LEFT
                            ? new boolean[]{true,true,true,false,false,true,false,false,false}
                            : new boolean[]{true,true,true,true,false,false,false,false,false};
                } else {
                    expected = side == PaddingSide.LEFT
                            ? new long[]{0, 0, 0, 7, 0, 0, 8, 9, 0}
                            : new long[]{0, 9, 0, 7, 0, 0, 8, 0, 0};
                    mask = side == PaddingSide.LEFT
                            ? new boolean[]{true,false,false,true,false,false,true,true,false}
                            : new boolean[]{true,true,false,true,false,false,true,false,false};
                }
                assertArrayEquals(expected, batch.tokens());
                assertArrayEquals(mask, batch.validMask());
                assertArrayEquals(new long[]{3,1,0}, batch.lengths());
                assertEquals(4, batch.validCount());
                assertEquals(3, batch.batchSize());
                assertEquals(3, batch.maxLength());
                assertEquals(side, batch.paddingSide());
                assertEquals(order, batch.axisOrder());
            }
        }
    }

    @Test
    void extremeIdsAndEveryArrayBoundaryRemainExactAndIndependent() {
        long exact = 9_007_199_254_740_993L;
        long[] input = {Long.MIN_VALUE, exact, Long.MAX_VALUE};
        var rows = new java.util.ArrayList<>(List.of(input, new long[]{Long.MAX_VALUE}));
        var batch = batcher(PaddingSide.RIGHT, SequenceAxisOrder.TIME_MAJOR, Long.MIN_VALUE).batch(rows);
        long[] expected = {Long.MIN_VALUE,Long.MAX_VALUE,exact,Long.MIN_VALUE,Long.MAX_VALUE,Long.MIN_VALUE};
        input[0] = 123;
        rows.clear();
        Arrays.fill(batch.tokens(), 99);
        Arrays.fill(batch.lengths(), 99);
        Arrays.fill(batch.validMask(), false);
        assertArrayEquals(expected, batch.tokens());
        assertArrayEquals(new long[]{3,1}, batch.lengths());
        assertArrayEquals(new boolean[]{true,true,true,false,true,false}, batch.validMask());
        assertEquals(4, batch.validCount());
    }

    @Test
    void emptyGeometryPreservesBatchSizeForEveryConfiguration() {
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                var configured = batcher(side, order, 12);
                var empty = configured.batch(List.of());
                assertEquals(0, empty.batchSize());
                assertEquals(0, empty.maxLength());
                assertArrayEquals(new long[0], empty.tokens());
                assertArrayEquals(new long[0], empty.lengths());
                assertArrayEquals(new boolean[0], empty.validMask());
                assertEquals(0, empty.validCount());
                var rows = configured.batch(List.of(new long[0], new long[0]));
                assertEquals(2, rows.batchSize());
                assertEquals(0, rows.maxLength());
                assertArrayEquals(new long[]{0,0}, rows.lengths());
                assertArrayEquals(new long[0], rows.tokens());
                assertArrayEquals(new boolean[0], rows.validMask());
                assertEquals(0, rows.validCount());
            }
        }
    }

    @Test
    void configurationIsExplicitAndFrozenAndInvalidGeometryRejectsBeforeAllocation() {
        var builder = LongSequenceBatcher.builder();
        assertThrows(IllegalStateException.class, builder::build);
        builder.paddingValue(5).paddingSide(PaddingSide.RIGHT);
        assertThrows(IllegalStateException.class, builder::build);
        var first = builder.axisOrder(SequenceAxisOrder.BATCH_MAJOR).build();
        builder.paddingValue(8).paddingSide(PaddingSide.LEFT).axisOrder(SequenceAxisOrder.TIME_MAJOR);
        assertArrayEquals(new long[]{1,2,3,5}, first.batch(List.of(new long[]{1,2},new long[]{3})).tokens());
        assertThrows(NullPointerException.class, () -> builder.paddingSide(null));
        assertThrows(NullPointerException.class, () -> builder.axisOrder(null));
        assertThrows(NullPointerException.class, () -> first.batch(null));
        assertThrows(NullPointerException.class, () -> first.batch(Arrays.asList(new long[0], null)));
        var oversized = java.util.Collections.nCopies(Integer.MAX_VALUE, new long[]{1,2});
        assertThrows(IllegalArgumentException.class, () -> first.batch(oversized));
    }

    @Test
    void fixedTruncationPreservesExactIdsAndEffectivePositionsInEveryLayout() {
        long exact = 9_007_199_254_740_993L;
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                for (TruncationSide truncation : TruncationSide.values()) {
                    long[] input = {0, Long.MIN_VALUE, exact, Long.MAX_VALUE, 42};
                    var configured = LongSequenceBatcher.builder().paddingValue(0).paddingSide(side)
                            .axisOrder(order).length(3).truncate(truncation).build();
                    var batch = configured.batch(List.of(input, new long[]{0}, new long[0]));
                    long[] kept = truncation == TruncationSide.LEFT
                            ? new long[]{exact, Long.MAX_VALUE, 42} : new long[]{0, Long.MIN_VALUE, exact};
                    long[] expected = new long[9];
                    boolean[] mask = new boolean[9];
                    for (int step = 0; step < 3; step++) {
                        int index = order == SequenceAxisOrder.BATCH_MAJOR ? step : step * 3;
                        expected[index] = kept[step];
                        mask[index] = true;
                    }
                    int shortStep = side == PaddingSide.LEFT ? 2 : 0;
                    mask[order == SequenceAxisOrder.BATCH_MAJOR ? 3 + shortStep : shortStep * 3 + 1] = true;
                    input[0] = 7;
                    Arrays.fill(batch.tokens(), -1);
                    Arrays.fill(batch.lengths(), -1);
                    Arrays.fill(batch.validMask(), false);
                    assertArrayEquals(expected, batch.tokens());
                    assertArrayEquals(mask, batch.validMask());
                    assertArrayEquals(new long[]{3,1,0}, batch.lengths());
                    assertEquals(4, batch.validCount());
                    assertEquals(3, batch.maxLength());
                }
            }
        }
    }

    @Test
    void leftPaddingDoesNotMaskARetainedZeroToken() {
        var batch = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.LEFT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR).length(3).build()
                .batch(List.of(new long[]{0, 7}));
        assertArrayEquals(new long[]{0, 0, 7}, batch.tokens());
        assertArrayEquals(new long[]{2}, batch.lengths());
        assertArrayEquals(new boolean[]{false, true, true}, batch.validMask());
    }

    @Test
    void fixedPaddingAndEmptyGeometryWorkForEveryLayoutAndWidth() {
        for (PaddingSide side : PaddingSide.values()) {
            for (SequenceAxisOrder order : SequenceAxisOrder.values()) {
                for (int width : new int[]{0, 3}) {
                    var configured = LongSequenceBatcher.builder().paddingValue(17).paddingSide(side)
                            .axisOrder(order).length(width).build();
                    var empty = configured.batch(List.of());
                    assertEquals(0, empty.batchSize());
                    assertEquals(width, empty.maxLength());
                    assertArrayEquals(new long[0], empty.tokens());
                    assertArrayEquals(new long[0], empty.lengths());
                    assertArrayEquals(new boolean[0], empty.validMask());
                    assertEquals(0, empty.validCount());
                    var rows = configured.batch(List.of(new long[0], new long[0]));
                    long[] expected = new long[2 * width];
                    Arrays.fill(expected, 17);
                    assertEquals(2, rows.batchSize());
                    assertEquals(width, rows.maxLength());
                    assertArrayEquals(expected, rows.tokens());
                    assertArrayEquals(new long[]{0,0}, rows.lengths());
                    assertArrayEquals(new boolean[2 * width], rows.validMask());
                    assertEquals(0, rows.validCount());
                }
                var configured = LongSequenceBatcher.builder().paddingValue(17).paddingSide(side)
                        .axisOrder(order).length(3).build();
                var padded = configured.batch(List.of(new long[]{4}, new long[]{5,6}));
                long[][] rows = side == PaddingSide.LEFT
                        ? new long[][]{{17,17,4},{17,5,6}} : new long[][]{{4,17,17},{5,6,17}};
                boolean[][] validity = side == PaddingSide.LEFT
                        ? new boolean[][]{{false,false,true},{false,true,true}}
                        : new boolean[][]{{true,false,false},{true,true,false}};
                long[] expected = new long[6];
                boolean[] mask = new boolean[6];
                for (int row = 0; row < 2; row++) {
                    for (int step = 0; step < 3; step++) {
                        int index = order == SequenceAxisOrder.BATCH_MAJOR ? row * 3 + step : step * 2 + row;
                        expected[index] = rows[row][step];
                        mask[index] = validity[row][step];
                    }
                }
                assertArrayEquals(expected, padded.tokens());
                assertArrayEquals(mask, padded.validMask());
                assertArrayEquals(new long[]{1,2}, padded.lengths());
                assertEquals(3, padded.validCount());
                for (TruncationSide truncation : TruncationSide.values()) {
                    var zero = LongSequenceBatcher.builder().paddingValue(17).paddingSide(side)
                            .axisOrder(order).length(0).truncate(truncation).build()
                            .batch(List.of(new long[]{1,2}, new long[0]));
                    assertEquals(2, zero.batchSize());
                    assertEquals(0, zero.maxLength());
                    assertArrayEquals(new long[0], zero.tokens());
                    assertArrayEquals(new long[]{0,0}, zero.lengths());
                    assertArrayEquals(new boolean[0], zero.validMask());
                    assertEquals(0, zero.validCount());
                }
            }
        }
    }

    @Test
    void fixedWidthRejectsOverlongRowsAndBuilderChangesDoNotAffectBuiltConfigurations() {
        var builder = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR);
        assertThrows(IllegalArgumentException.class, () -> builder.length(-1));
        assertThrows(NullPointerException.class, () -> builder.truncate(null));
        builder.truncate(TruncationSide.LEFT);
        assertThrows(IllegalStateException.class, builder::build);
        var first = builder.length(2).build();
        var second = builder.length(1).truncate(TruncationSide.RIGHT).build();
        assertArrayEquals(new long[]{2,3}, first.batch(List.of(new long[]{1,2,3})).tokens());
        assertArrayEquals(new long[]{1}, second.batch(List.of(new long[]{1,2,3})).tokens());
        var rejecting = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.LEFT)
                .axisOrder(SequenceAxisOrder.TIME_MAJOR).length(2).build();
        assertThrows(IllegalArgumentException.class, () -> rejecting.batch(List.of(new long[]{1,2,3})));
        assertArrayEquals(new long[]{1,2}, rejecting.batch(List.of(new long[]{1,2})).tokens());
        var zero = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR).length(0).build();
        assertThrows(IllegalArgumentException.class, () -> zero.batch(List.of(new long[]{1})));
        var wide = LongSequenceBatcher.builder().paddingValue(0).paddingSide(PaddingSide.RIGHT)
                .axisOrder(SequenceAxisOrder.BATCH_MAJOR).length(Integer.MAX_VALUE).build();
        assertThrows(IllegalArgumentException.class, () -> wide.batch(List.of(new long[0], new long[0])));
        assertEquals(Integer.MAX_VALUE, wide.batch(List.of()).maxLength());
    }
}
