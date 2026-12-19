package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.training.optimizer.Sgd;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SgdTest {
    @Test
    void rejectsInvalidLearningRates() {
        for (double value : new double[]{0, -0.0, -1, Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Sgd(value));
        }
    }

    @Test
    void rejectsInvalidMomentumAndWeightDecay() {
        for (double value : new double[]{-Double.MIN_VALUE, 1, 2, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Sgd(1, value, 0));
        }
        for (double value : new double[]{-Double.MIN_VALUE, Double.NaN,
                Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Sgd(1, 0, value));
        }
    }

    @Test
    void acceptsFiniteDoubleExtremesWithoutPrematureFloatNarrowing() {
        assertDoesNotThrow(() -> new Sgd(Double.MIN_VALUE, Math.nextDown(1.0), Double.MAX_VALUE));
        assertDoesNotThrow(() -> new Sgd(Double.MAX_VALUE, -0.0, -0.0));
    }
}
