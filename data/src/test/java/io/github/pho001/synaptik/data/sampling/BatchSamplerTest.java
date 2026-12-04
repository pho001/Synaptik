package io.github.pho001.synaptik.data.sampling;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class BatchSamplerTest {
    @Test void ordersFullBatchesWithStableLookupAndExplicitEof() {
        var sampler = new BatchSampler(12, 3, LastBatch.REQUIRE_FULL, 17, false);
        assertEquals(12, sampler.sampleCount());
        assertEquals(3, sampler.batchSize());
        assertEquals(LastBatch.REQUIRE_FULL, sampler.lastBatch());
        assertEquals(4, sampler.batchesPerEpoch());
        assertEquals(12, sampler.examplesPerEpoch());
        assertThrows(IllegalStateException.class, sampler::nextEpoch);
        assertEquals(0, sampler.sampleIndex(0));
        assertEquals(0, sampler.sampleIndex(0));
        assertEquals(0, sampler.snapshot().position());
        assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(3));
        assertEquals(IntStream.range(0, 12).boxed().toList(), drain(sampler));
        assertEquals(4, sampler.snapshot().position());
        assertThrows(IllegalStateException.class, () -> sampler.sampleIndex(0));
        assertThrows(IllegalStateException.class, sampler::advance);
        sampler.nextEpoch();
        assertEquals(1, sampler.snapshot().epoch());
        assertEquals(IntStream.range(0, 12).boxed().toList(), drain(sampler));
    }

    @Test void looksAheadWithoutMovingTheCursorOrIncludingDroppedSamples() {
        for (boolean shuffled : new boolean[]{false, true}) {
            var sampler = new BatchSampler(11, 3, LastBatch.DROP, 817, shuffled);
            var before = sampler.snapshot();
            var expected = new BatchSampler(11, 3, LastBatch.DROP, 817, shuffled);
            for (long position = 0; position < sampler.batchesPerEpoch(); position++) {
                for (int offset = 0; offset < sampler.batchSize(); offset++) {
                    assertEquals(expected.sampleIndex(offset), sampler.sampleIndex(position, offset));
                }
                assertEquals(before, sampler.snapshot());
                expected.advance();
            }
            assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(-1L, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(3L, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(Long.MAX_VALUE, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(0L, -1));
            assertThrows(IndexOutOfBoundsException.class, () -> sampler.sampleIndex(0L, 3));
            assertEquals(before, sampler.snapshot());
            sampler.advance();
            assertEquals(sampler.sampleIndex(1L, 2), sampler.sampleIndex(2));
            sampler.advance();
            sampler.advance();
            // The existing current-batch overload must retain its EOF error, even for bad offsets.
            assertThrows(IllegalStateException.class, () -> sampler.sampleIndex(-1));
            assertThrows(IllegalStateException.class, () -> sampler.sampleIndex(0));
            assertEquals(expected.sampleIndex(0L, 0), sampler.sampleIndex(0L, 0));
        }
    }

    @Test void shufflesSamplesRatherThanBatchesAndCoversEachSampleOncePerEpoch() {
        var small = new BatchSampler(4, 2, LastBatch.REQUIRE_FULL, 0, true);
        assertArrayEquals(new int[]{2, 1}, current(small));
        var first = new BatchSampler(96, 4, LastBatch.REQUIRE_FULL, 419, true);
        var same = new BatchSampler(96, 4, LastBatch.REQUIRE_FULL, 419, true);
        var differentSeed = new BatchSampler(96, 4, LastBatch.REQUIRE_FULL, -7, true);
        List<Integer> previous = null;
        for (int epoch = 0; epoch < 4; epoch++) {
            List<Integer> order = drain(first);
            assertEquals(order, drain(same));
            assertNotEquals(order, drain(differentSeed));
            assertNotEquals(IntStream.range(0, 96).boxed().toList(), order);
            assertEquals(96, order.size());
            assertEquals(new HashSet<>(IntStream.range(0, 96).boxed().toList()), new HashSet<>(order));
            if (previous != null) assertNotEquals(previous, order);
            previous = order;
            first.nextEpoch();
            same.nextEpoch();
            differentSeed.nextEpoch();
        }
    }

    @Test void restoresMidEpochAndEofWithSavedSeedAndOrderingOverridingDefaults() {
        for (boolean shuffled : new boolean[]{false, true}) {
            var source = new BatchSampler(18, 3, LastBatch.REQUIRE_FULL, -123, shuffled);
            var reopened = new BatchSampler(18, 3, LastBatch.REQUIRE_FULL, 999, !shuffled);
            for (int epoch = 0; epoch < 3; epoch++) {
                source.advance();
                source.advance();
                reopened.restore(source.snapshot());
                assertEquals(source.snapshot(), reopened.snapshot());
                while (source.snapshot().position() < source.batchesPerEpoch()) {
                    assertArrayEquals(current(source), current(reopened));
                    source.advance();
                    reopened.advance();
                }
                var eof = source.snapshot();
                // Move the opener away from EOF so restoring EOF must actually replace its cursor.
                reopened.nextEpoch();
                reopened.restore(eof);
                assertEquals(eof, reopened.snapshot());
                assertThrows(IllegalStateException.class, () -> reopened.sampleIndex(0));
                assertThrows(IllegalStateException.class, reopened::advance);
                source.nextEpoch();
                reopened.nextEpoch();
                assertEquals(source.snapshot(), reopened.snapshot());
                assertArrayEquals(current(source), current(reopened));
            }
        }
    }

    @Test void dropsOnlyExplicitTailAndReportsEmittedCounts() {
        var ordered = new BatchSampler(8, 3, LastBatch.DROP, 0, false);
        assertEquals(2, ordered.batchesPerEpoch());
        assertEquals(6, ordered.examplesPerEpoch());
        assertEquals(List.of(0, 1, 2, 3, 4, 5), drain(ordered));
        ordered.nextEpoch();
        assertEquals(List.of(0, 1, 2, 3, 4, 5), drain(ordered));
        var shuffled = new BatchSampler(4, 3, LastBatch.DROP, 0, true);
        assertEquals(1, shuffled.batchesPerEpoch());
        assertEquals(3, shuffled.examplesPerEpoch());
        assertEquals(List.of(2, 1, 0), drain(shuffled));
        shuffled.nextEpoch();
        assertEquals(List.of(1, 3, 0), drain(shuffled));
    }

    @Test void rejectsInvalidPlansInsteadOfImplicitlyDroppingOrProducingNoBatches() {
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(0, 1, LastBatch.DROP, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(-1, 1, LastBatch.DROP, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(1, 0, LastBatch.DROP, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(1, -1, LastBatch.DROP, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(2, 3, LastBatch.DROP, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(8, 3, LastBatch.REQUIRE_FULL, 0, false));
        assertThrows(NullPointerException.class, () -> new BatchSampler(8, 2, null, 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchSampler(Integer.MAX_VALUE, 1, LastBatch.REQUIRE_FULL, 0, true));
    }

    @Test void rejectsEveryInvalidStateAtomicallyIncludingItsSeedAndOrdering() {
        var sampler = new BatchSampler(12, 3, LastBatch.REQUIRE_FULL, -41, true);
        sampler.advance();
        var before = sampler.snapshot();
        int[] expected = current(sampler);
        for (var invalid : List.of(
                new BatchSampler.State(99, false, -1, 0),
                new BatchSampler.State(99, false, 0, -1),
                new BatchSampler.State(99, false, 1, 5),
                new BatchSampler.State(99, false, Long.MAX_VALUE, Long.MAX_VALUE))) {
            assertThrows(IllegalArgumentException.class, () -> sampler.restore(invalid));
            assertEquals(before, sampler.snapshot());
            assertArrayEquals(expected, current(sampler));
        }
        assertThrows(NullPointerException.class, () -> sampler.restore(null));
        assertEquals(before, sampler.snapshot());
        assertArrayEquals(expected, current(sampler));
    }

    @Test void rejectsUnrepresentableRestoredPermutationWithoutChangingOrderedCursor() {
        var sampler = new BatchSampler(Integer.MAX_VALUE, 1, LastBatch.REQUIRE_FULL, 1, false);
        sampler.advance();
        var before = sampler.snapshot();
        assertThrows(IllegalArgumentException.class,
                () -> sampler.restore(new BatchSampler.State(2, true, 3, 4)));
        assertEquals(before, sampler.snapshot());
        assertEquals(1, sampler.sampleIndex(0));
        sampler.restore(new BatchSampler.State(7, false, 0, Integer.MAX_VALUE - 1L));
        assertEquals(Integer.MAX_VALUE - 1, sampler.sampleIndex(0));
        sampler.advance();
        assertEquals(Integer.MAX_VALUE, sampler.snapshot().position());
        assertEquals(Integer.MAX_VALUE, sampler.batchesPerEpoch());
        assertEquals(Integer.MAX_VALUE, sampler.examplesPerEpoch());
        sampler.nextEpoch();
        assertEquals(0, sampler.sampleIndex(0));
        var oneHugeBatch = new BatchSampler(Integer.MAX_VALUE, Integer.MAX_VALUE, LastBatch.REQUIRE_FULL, 0, false);
        assertEquals(1, oneHugeBatch.batchesPerEpoch());
        assertEquals(Integer.MAX_VALUE, oneHugeBatch.examplesPerEpoch());
        assertEquals(Integer.MAX_VALUE - 1, oneHugeBatch.sampleIndex(Integer.MAX_VALUE - 1));
    }

    @Test void acceptsMaximumEpochButRejectsRolloverAtomicallyAtEof() {
        for (boolean shuffled : new boolean[]{false, true}) {
            var sampler = new BatchSampler(12, 3, LastBatch.REQUIRE_FULL, 0, !shuffled);
            var eof = new BatchSampler.State(Long.MIN_VALUE, shuffled, Long.MAX_VALUE, 4);
            sampler.restore(eof);
            assertEquals(eof, sampler.snapshot());
            assertThrows(ArithmeticException.class, sampler::nextEpoch);
            assertEquals(eof, sampler.snapshot());
            assertThrows(IllegalStateException.class, () -> sampler.sampleIndex(0));
            assertThrows(IllegalStateException.class, sampler::advance);
            assertEquals(eof, sampler.snapshot());
        }
    }

    private static int[] current(BatchSampler sampler) {
        int[] indices = new int[sampler.batchSize()];
        for (int offset = 0; offset < indices.length; offset++) indices[offset] = sampler.sampleIndex(offset);
        return indices;
    }

    private static List<Integer> drain(BatchSampler sampler) {
        var indices = new ArrayList<Integer>();
        while (sampler.snapshot().position() < sampler.batchesPerEpoch()) {
            for (int offset = 0; offset < sampler.batchSize(); offset++) indices.add(sampler.sampleIndex(offset));
            sampler.advance();
        }
        return indices;
    }
}
