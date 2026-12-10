package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class ShortTimeWindowsTest {
    @Test void smallConstantTargetHasAFiniteDualAndReciprocalScale() {
        var dual = ShortTimeWindows.closestDualWindow(Zpk.tensor(new double[]{1, 1}), 1,
                Zpk.tensor(new double[]{1e-9, 1e-9}), true);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(dual.window(), dual.scale()), Map.of());
                assertArrayEquals(new double[]{.5, .5}, result.get(0).toDoubleArray(), 1e-14, provider);
                assertEquals(5e8, result.get(1).toDoubleArray()[0], 1e-6, provider);
            }
        }
    }

    @Test void rescalingTargetPreservesTheClosestDualAcrossOverlapClasses() {
        var window = Zpk.tensor(new double[]{1, 2, 1, -1});
        var desired = Zpk.tensor(new double[]{1, -1, 3, 2});
        double[] factors = {1e-200, -1e-9, 1, 1e200};
        double alpha = 3.0 / 28;
        double[] expected = {.5 - alpha, .4 + .6 * alpha, .5 + alpha, -.2 + 1.2 * alpha};
        var tensors = new ArrayList<Tensor>();
        for (double factor : factors) {
            var dual = ShortTimeWindows.closestDualWindow(window, 2, desired.mul(factor), true);
            tensors.add(dual.window());
            tensors.add(dual.scale());
        }
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(tensors, Map.of());
                for (int i = 0; i < factors.length; i++) {
                    assertArrayEquals(expected, result.get(2 * i).toDoubleArray(), 1e-13, provider);
                    assertEquals(alpha, factors[i] * result.get(2 * i + 1).toDoubleArray()[0], 1e-13, provider);
                }
            }
        }
    }

    @Test void degenerateScaledTargetsRemainUndefinedWhileUnscaledTargetsCanBeProjected() {
        var window = Zpk.tensor(new double[]{1, 1});
        var orthogonal = Zpk.tensor(new double[]{1, -1});
        var zero = Zpk.tensor(new double[]{0, 0});
        var scaledZero = ShortTimeWindows.closestDualWindow(window, 1, zero, true);
        var scaledOrthogonal = ShortTimeWindows.closestDualWindow(window, 1, orthogonal, true);
        var unscaled = ShortTimeWindows.closestDualWindow(window, 1, orthogonal, false);
        var tensors = List.of(scaledZero.window(), scaledZero.scale(), scaledOrthogonal.window(),
                scaledOrthogonal.scale(), unscaled.window(), unscaled.scale());
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(tensors, Map.of());
                for (int i = 0; i < 4; i += 2) {
                    assertArrayEquals(new double[]{Double.NaN, Double.NaN}, result.get(i).toDoubleArray());
                    assertArrayEquals(new double[]{Double.NaN}, result.get(i + 1).toDoubleArray());
                }
                assertArrayEquals(new double[]{1.5, -.5}, result.get(4).toDoubleArray(), 1e-14);
                assertArrayEquals(new double[]{1}, result.get(5).toDoubleArray());
            }
        }
    }
}
