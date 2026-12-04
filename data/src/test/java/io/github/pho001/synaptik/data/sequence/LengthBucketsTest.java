package io.github.pho001.synaptik.data.sequence;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LengthBucketsTest {
    @Test
    void smallestFitIsStableCompleteAndOmitsOnlyEmptyBuckets() {
        int[] lengths = {5, 0, 2, 8, 2, 3, 0, 5, 8};
        var buckets = LengthBuckets.partition(lengths, 0, 2, 3, 4, 8, 10);
        assertEquals(4, buckets.size());
        assertEquals(List.of(0, 2, 3, 8), buckets.stream().map(LengthBucket::length).toList());
        assertArrayEquals(new int[]{1,6}, buckets.get(0).indices());
        assertArrayEquals(new int[]{2,4}, buckets.get(1).indices());
        assertArrayEquals(new int[]{5}, buckets.get(2).indices());
        assertArrayEquals(new int[]{0,3,7,8}, buckets.get(3).indices());
        boolean[] seen = new boolean[lengths.length];
        int total = 0;
        for (LengthBucket bucket : buckets) {
            assertTrue(bucket.size() > 0);
            assertEquals(bucket.size(), bucket.indices().length);
            int previous = -1;
            for (int index : bucket.indices()) {
                assertFalse(seen[index]);
                assertTrue(index > previous);
                assertTrue(lengths[index] <= bucket.length());
                previous = index;
                seen[index] = true;
                total++;
            }
        }
        assertEquals(lengths.length, total);
        for (boolean included : seen) assertTrue(included);
    }

    @Test
    void plansAndResultDoNotRetainMutableInputsOrExposeIndices() {
        int[] lengths = {3, 1, 4, 2};
        int[] boundaries = {2, 4};
        var buckets = LengthBuckets.partition(lengths, boundaries);
        Arrays.fill(lengths, 0);
        Arrays.fill(boundaries, 0);
        Arrays.fill(buckets.get(0).indices(), -1);
        Arrays.fill(buckets.get(1).indices(), -1);
        assertEquals(2, buckets.get(0).length());
        assertEquals(4, buckets.get(1).length());
        assertArrayEquals(new int[]{1,3}, buckets.get(0).indices());
        assertArrayEquals(new int[]{0,2}, buckets.get(1).indices());
        assertThrows(UnsupportedOperationException.class, () -> buckets.remove(0));
        assertThrows(UnsupportedOperationException.class, () -> buckets.set(0, buckets.get(1)));
    }

    @Test
    void emptyInputZeroAndMaximumIntegerMetadataAreValidWithoutOverflow() {
        assertTrue(LengthBuckets.partition(new int[0], 0, 10).isEmpty());
        var zero = LengthBuckets.partition(new int[]{0,0}, 0);
        assertEquals(1, zero.size());
        assertEquals(0, zero.get(0).length());
        assertArrayEquals(new int[]{0,1}, zero.get(0).indices());
        var maximum = LengthBuckets.partition(new int[]{Integer.MAX_VALUE, 0, Integer.MAX_VALUE - 1},
                0, Integer.MAX_VALUE - 1, Integer.MAX_VALUE);
        assertEquals(3, maximum.size());
        assertArrayEquals(new int[]{1}, maximum.get(0).indices());
        assertArrayEquals(new int[]{2}, maximum.get(1).indices());
        assertArrayEquals(new int[]{0}, maximum.get(2).indices());
    }

    @Test
    void invalidMetadataNeverDropsOrTruncatesSamples() {
        assertThrows(NullPointerException.class, () -> LengthBuckets.partition(null, 1));
        assertThrows(NullPointerException.class, () -> LengthBuckets.partition(new int[0], (int[]) null));
        assertThrows(IllegalArgumentException.class, () -> LengthBuckets.partition(new int[0]));
        for (int[] boundaries : List.of(new int[]{-1}, new int[]{0,0}, new int[]{2,1},
                new int[]{Integer.MAX_VALUE, Integer.MIN_VALUE})) {
            assertThrows(IllegalArgumentException.class, () -> LengthBuckets.partition(new int[0], boundaries));
        }
        assertThrows(IllegalArgumentException.class, () -> LengthBuckets.partition(new int[]{-1}, 10));
        assertThrows(IllegalArgumentException.class, () -> LengthBuckets.partition(new int[]{1,11,2}, 2, 10));
        assertThrows(IllegalArgumentException.class, () -> LengthBuckets.partition(new int[]{Integer.MAX_VALUE},
                Integer.MAX_VALUE - 1));
    }
}
