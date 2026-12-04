package io.github.pho001.synaptik.data.sampling;

import java.util.Arrays;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ShufflesTest {
    @Test void preservesFrozenV1OrderAndReturnsIndependentPermutations() {
        int[] first = Shuffles.permutation(4, 0, 0);
        assertArrayEquals(new int[]{2, 1, 0, 3}, first);
        assertArrayEquals(new int[]{1, 3, 0, 2}, Shuffles.permutation(4, 0, 1));
        first[0] = -1;
        assertArrayEquals(new int[]{2, 1, 0, 3}, Shuffles.permutation(4, 0, 0));
        assertNotSame(Shuffles.permutation(0, 0, 0), Shuffles.permutation(0, 0, 0));
        assertArrayEquals(new int[]{0}, Shuffles.permutation(1, Long.MIN_VALUE, Long.MAX_VALUE));
    }

    @Test void producesCompleteRepeatableOrdersDistinguishedBySeedAndEpoch() {
        int[] first = Shuffles.permutation(97, Long.MIN_VALUE, Long.MAX_VALUE);
        assertArrayEquals(first, Shuffles.permutation(97, Long.MIN_VALUE, Long.MAX_VALUE));
        assertFalse(Arrays.equals(first, Shuffles.permutation(97, Long.MIN_VALUE + 1, Long.MAX_VALUE)));
        assertFalse(Arrays.equals(first, Shuffles.permutation(97, Long.MIN_VALUE, Long.MAX_VALUE - 1)));
        boolean[] seen = new boolean[97];
        for (int index : first) {
            assertTrue(index >= 0 && index < seen.length);
            assertFalse(seen[index]);
            seen[index] = true;
        }
        for (boolean present : seen) assertTrue(present);
    }

    @Test void rejectsInvalidEpochsAndNonrepresentableArrayCountsBeforeAllocation() {
        assertThrows(IllegalArgumentException.class, () -> Shuffles.permutation(-1, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> Shuffles.permutation(Integer.MAX_VALUE - 7, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> Shuffles.permutation(Integer.MAX_VALUE, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> Shuffles.permutation(0, 0, -1));
        assertThrows(IllegalArgumentException.class, () -> Shuffles.permutation(4, 0, Long.MIN_VALUE));
        assertArrayEquals(new int[0], Shuffles.permutation(0, Long.MAX_VALUE, Long.MAX_VALUE));
    }
}
