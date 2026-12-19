package io.github.pho001.synaptik.data.sampling;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SplitOrderTest {
    @Test void selectsTheSameSeededIndicesAsTheFileSplitterAndLeavesThemInSourceOrder() {
        assertArrayEquals(new int[]{1, 2, 8, 9}, SplitOrder.RANDOM.select(10, 4, 41).stream().toArray());
        assertArrayEquals(new int[]{6, 7, 8, 9}, SplitOrder.ORDERED.select(10, 4, 41).stream().toArray());
    }

    @Test void acceptsBoundaryCountsAndRejectsImpossibleSelections() {
        for (var order : SplitOrder.values()) {
            assertTrue(order.select(0, 0, 0).isEmpty());
            int total = 1 << 20;
            var empty = order.select(total, 0, 0);
            assertTrue(empty.isEmpty());
            assertTrue(empty.size() < total);
            assertArrayEquals(new int[]{0, 1, 2}, order.select(3, 3, 0).stream().toArray());
            assertThrows(IllegalArgumentException.class, () -> order.select(2, 3, 0));
            assertThrows(IllegalArgumentException.class, () -> order.select(2, -1, 0));
        }
    }
}
