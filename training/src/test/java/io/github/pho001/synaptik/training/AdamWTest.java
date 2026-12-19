package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class AdamWTest {
    @Test
    void rejectsNonpositiveOrNonfiniteLearningRateAndEpsilon() {
        for (double value : new double[]{0, -0.0, -1, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new AdamW(value, 0.9, 0.99, 0.01, 0));
            assertThrows(IllegalArgumentException.class, () -> new AdamW(1, 0.9, 0.99, value, 0));
        }
    }

    @Test
    void rejectsInvalidBetasAndWeightDecay() {
        for (double value : new double[]{-Double.MIN_VALUE, 1, 2, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new AdamW(1, value, 0.99, 0.01, 0));
            assertThrows(IllegalArgumentException.class, () -> new AdamW(1, 0.9, value, 0.01, 0));
        }
        for (double value : new double[]{-Double.MIN_VALUE, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new AdamW(1, 0.9, 0.99, 0.01, value));
        }
    }

    @Test
    void acceptsFiniteDoubleExtremesWithoutPrematureNarrowingAndPreservesSignedZero() {
        assertDoesNotThrow(() -> new AdamW(Double.MIN_VALUE, Math.nextDown(1.0), Math.nextDown(1.0),
                Double.MIN_VALUE, Double.MAX_VALUE));
        AdamW optimizer = new AdamW(Double.MAX_VALUE, -0.0, -0.0, Double.MAX_VALUE, -0.0);
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(optimizer.beta1()));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(optimizer.beta2()));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(optimizer.weightDecay()));
        Optimizer common = optimizer;
        assertEquals(Double.MAX_VALUE, common.learningRate());
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(common.weightDecay()));
    }
}
