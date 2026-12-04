package io.github.pho001.synaptik.training;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LossScalingTest {
    @Test
    void dynamicDefaultsAreExplicitValueConfiguration() {
        LossScaling policy = LossScaling.dynamic();
        assertEquals(new LossScaling(65536f, 2000, 2f, 0.5f, 1f, 16777216f), policy);
        assertEquals(65536f, policy.initialScale());
        assertEquals(2000, policy.growthInterval());
        assertEquals(2f, policy.growthFactor());
        assertEquals(0.5f, policy.backoffFactor());
        assertEquals(1f, policy.minScale());
        assertEquals(16777216f, policy.maxScale());
    }

    @Test
    void scaleBoundsMustBeFinitePositiveAndOrdered() {
        for (float invalid : List.of(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                0f, -0f, -1f)) {
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(invalid, 1, 2, 0.5f, 1, 16));
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, 0.5f, invalid, 16));
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, 0.5f, 1, invalid));
        }
        assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, 0.5f, 9, 16));
        assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, 0.5f, 1, 7));
        assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, 0.5f, 16, 1));
        assertEquals(8f, new LossScaling(8, 1, 2, 0.5f, 8, 8).initialScale());
        assertEquals(Float.MIN_VALUE,
                new LossScaling(Float.MIN_VALUE, 1, 2, 0.5f, Float.MIN_VALUE, Float.MAX_VALUE).initialScale());
    }

    @Test
    void growthAndBackoffMustHaveTheirStrictFiniteRanges() {
        for (int interval : List.of(0, -1, Integer.MIN_VALUE)) {
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, interval, 2, 0.5f, 1, 16));
        }
        for (float factor : List.of(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                -1f, 0f, 1f, Math.nextDown(1f))) {
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, factor, 0.5f, 1, 16));
        }
        for (float factor : List.of(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                -1f, -0f, 0f, 1f, Math.nextUp(1f))) {
            assertThrows(IllegalArgumentException.class, () -> new LossScaling(8, 1, 2, factor, 1, 16));
        }
        LossScaling extreme = new LossScaling(8, Integer.MAX_VALUE, Math.nextUp(1f), Float.MIN_VALUE, 1, 16);
        assertEquals(Integer.MAX_VALUE, extreme.growthInterval());
        assertEquals(Math.nextUp(1f), extreme.growthFactor());
        assertEquals(Float.MIN_VALUE, extreme.backoffFactor());
    }
}
