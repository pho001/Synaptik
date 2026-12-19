package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.training.optimizer.Adam;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class AdamTest {
    @Test void rejectsEveryInvalidCoefficientDomain() {
        for (double value : new double[]{0, -1, Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Adam(value, .9, .99, 1e-8, 0));
            assertThrows(IllegalArgumentException.class, () -> new Adam(.1, .9, .99, value, 0));
        }
        for (double value : new double[]{-Double.MIN_VALUE, 1, Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Adam(.1, value, .99, 1e-8, 0));
            assertThrows(IllegalArgumentException.class, () -> new Adam(.1, .9, value, 1e-8, 0));
        }
        for (double value : new double[]{-Double.MIN_VALUE, Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new Adam(.1, .9, .99, 1e-8, value));
        }
    }

    @Test void keepsDoubleConfigurationUntilAssignedTypeValidation() {
        assertDoesNotThrow(() -> new Adam(Double.MIN_VALUE, Math.nextDown(1.0), 0, Double.MIN_VALUE, Double.MAX_VALUE));
        assertEquals(.125, new Adam(.125, .9, .99, 1e-8, .1).learningRate());
        assertEquals(.1, new Adam(.125, .9, .99, 1e-8, .1).weightDecay());
    }
}
