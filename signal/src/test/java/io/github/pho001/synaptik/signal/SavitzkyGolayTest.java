package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class SavitzkyGolayTest {
    @Test void constantFitHandlesOneSampleAndDerivativesAboveItsDegree() {
        var coefficients = List.of(SavitzkyGolay.coefficients(1, 0, 0, 1, 0),
                SavitzkyGolay.coefficients(4, 0, 0, 1, 1.5),
                SavitzkyGolay.coefficients(4, 0, 1, 1, 1.5));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(coefficients, Map.of());
            assertArrayEquals(new double[]{1}, result.get(0).toDoubleArray());
            assertArrayEquals(new double[]{.25, .25, .25, .25}, result.get(1).toDoubleArray());
            assertArrayEquals(new double[4], result.get(2).toDoubleArray());
        }
    }

    @Test void highOrderFilterReproducesPolynomialAndDerivativeThroughBothEnds() {
        var samples = new double[21];
        var derivative = new double[samples.length];
        double spacing = .25;
        for (int i = 0; i < samples.length; i++) {
            double x = (i - 10) / 10.0;
            samples[i] = Math.pow(x, 11) + 2 * x - 1;
            derivative[i] = (11 * Math.pow(x, 10) + 2) / (10 * spacing);
        }
        var input = Zpk.tensor(samples);
        var outputs = List.of(SavitzkyGolay.filter(input, 13, 11, 0, spacing),
                SavitzkyGolay.filter(input, 13, 11, 1, spacing));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(outputs, Map.of());
                assertArrayEquals(samples, result.get(0).toDoubleArray(), 1e-10, provider);
                assertArrayEquals(derivative, result.get(1).toDoubleArray(), 1e-9, provider);
            }
        }
    }

    @Test void fractionalPositionWeightsDifferentiateEveryFittedMonomial() {
        double position = 1.25;
        double spacing = .5;
        var weights = SavitzkyGolay.coefficients(14, 11, 2, spacing, position);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var values = Execution.on(runtime).compute(weights, Map.of()).toDoubleArray();
            for (int power = 0; power <= 11; power++) {
                double estimate = 0;
                for (int i = 0; i < values.length; i++) {
                    estimate += values[i] * Math.pow((i - 6.5) / 6.5, power);
                }
                double expected = power < 2 ? 0 : power * (power - 1) * Math.pow((position - 6.5) / 6.5, power - 2)
                        / Math.pow(6.5 * spacing, 2);
                assertEquals(expected, estimate, 1e-9, "power " + power);
            }
        }
    }

    @Test void nearlyInterpolatingFitRemovesOnlyTheHighestFiniteDifference() {
        int window = 61;
        int center = window / 2;
        // The 60th difference annihilates every polynomial of degree at most 59.
        var difference = new double[window];
        difference[0] = 1;
        double squaredNorm = 1;
        for (int i = 1; i < window; i++) {
            difference[i] = -difference[i - 1] * (window - i) / i;
            squaredNorm += difference[i] * difference[i];
        }
        var expected = new double[window];
        expected[center] = 1;
        for (int i = 0; i < window; i++) expected[i] -= difference[center] * difference[i] / squaredNorm;
        var weights = SavitzkyGolay.coefficients(window, 59, 0, 1, center);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            assertArrayEquals(expected, Execution.on(runtime).compute(weights, Map.of()).toDoubleArray(), 1e-12);
        }
    }
}
