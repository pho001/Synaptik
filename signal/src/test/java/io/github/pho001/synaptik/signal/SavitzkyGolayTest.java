package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

class SavitzkyGolayTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT16", "BFLOAT16"})
    void autocastPreservesInputPrecisionAtBothEdgesAndInTheInterior(DataType target) {
        var shape = Shape.of(8);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var filtered = Autocast.to(target).call(() -> List.of(
                SavitzkyGolay.filter(input.cast(DataType.FLOAT32), 5, 2, 0, 1),
                SavitzkyGolay.filter(input, 5, 2, 0, 1)));
        // A quadratic fit reproduces this ramp. Both low-precision formats round every sample to one.
        double[] samples = new double[8];
        float[] singles = new float[8];
        for (int i = 0; i < samples.length; i++) {
            samples[i] = 1.0 + i / 32768.0 + 1e-10;
            singles[i] = (float) samples[i];
        }
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var results = Execution.on(runtime).compute(filtered, Map.of(input, HostValue.doubles(shape, samples)));
                assertEquals(DataType.FLOAT32, results.get(0).descriptor().dataType(), provider);
                assertArrayEquals(singles, results.get(0).toFloatArray(), 3e-7f, provider);
                assertEquals(DataType.FLOAT64, results.get(1).descriptor().dataType(), provider);
                assertArrayEquals(samples, results.get(1).toDoubleArray(), 1e-14, provider);
            }
        }
    }

    @Test void interpolatedFilterUsesOneConvolutionAndMatchesMovingWindowMeans() {
        int n = 4096, window = 31, half = window / 2;
        var shape = Shape.of(n);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var filtered = SavitzkyGolay.filter(input, window, 0, 0, 1);
        var graph = GraphCapture.capture(List.of(filtered));
        float[] samples = new float[n], expected = new float[n];
        for (int i = 0; i < n; i++) samples[i] = (i * 13 % 47) - 23;
        for (int i = 0; i < n; i++) {
            int first = Math.clamp(i - half, 0, n - window);
            float sum = 0;
            for (int j = first; j < first + window; j++) sum += samples[j];
            expected[i] = sum / window;
        }
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var hlo = StableHloLowering.lower(graph, ShapeBindings.empty(), runtime.device().target(),
                        TraceContext.disabled()).text();
                assertEquals(1L, hlo.lines().filter(line -> line.contains("\"stablehlo.convolution\"")).count(), provider);
                assertFalse(hlo.contains("tensor<4096x31x"), provider);
                var result = Execution.on(runtime).compute(filtered, Map.of(input, HostValue.floats(shape, samples)));
                assertArrayEquals(expected, result.toFloatArray(), 2e-6f, provider);
            }
        }
    }

    @Test void evenWindowDifferentiatesAtHalfSamplesInsideAndAtWholeSamplesOnBothEdges() {
        int length = 8;
        var shape = Shape.of(2, length, 2);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var interior = SavitzkyGolay.filter(input, 1, 4, 2, 1, .5, null, 0);
        var edgesOnly = SavitzkyGolay.filter(input, 1, length, 2, 1, .5, null, 0);
        var singleton = SavitzkyGolay.filter(input, 1, 1, 0, 0, .5, null, 0);
        var singletonDerivative = SavitzkyGolay.filter(input, 1, 1, 0, 1, .5, null, 0);
        double[] samples = new double[2 * length * 2];
        double[] shifted = new double[samples.length], onGrid = new double[samples.length];
        for (int batch = 0; batch < 2; batch++) {
            for (int t = 0; t < length; t++) {
                for (int channel = 0; channel < 2; channel++) {
                    int index = (batch * length + t) * 2 + channel;
                    double scale = (batch + 1) * (channel == 0 ? 1 : -1);
                    samples[index] = scale * t * t;
                    onGrid[index] = 4 * scale * t;
                    shifted[index] = 4 * scale * (t >= 2 && t < length - 2 ? t + .5 : t);
                }
            }
        }
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var outputs = Execution.on(runtime).compute(List.of(interior, edgesOnly, singleton, singletonDerivative),
                        Map.of(input, HostValue.doubles(shape, samples)));
                for (var output : outputs) assertEquals(shape, output.descriptor().shape(), provider);
                assertArrayEquals(shifted, outputs.get(0).toDoubleArray(), 1e-11, provider);
                assertArrayEquals(onGrid, outputs.get(1).toDoubleArray(), 1e-11, provider);
                assertArrayEquals(samples, outputs.get(2).toDoubleArray(), 0, provider);
                assertArrayEquals(new double[samples.length], outputs.get(3).toDoubleArray(), 0, provider);
            }
        }
    }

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
