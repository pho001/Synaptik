package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FiltersTest {
    @Test void zeroTwoSampleWindowsCannotProduceUnitGain() {
        for (var window : List.of(WindowFunction.HANN, WindowFunction.BLACKMAN, Windows.BARTLETT, Windows.BARTLETT_HANN,
                Windows.BOHMAN, Windows.LANCZOS, Windows.tukey(.25), Windows.generalHamming(.5))) {
            var failure = assertThrows(IllegalArgumentException.class, () -> Filters.firLowPass(2, 100, 1000, window));
            assertTrue(failure.getMessage().contains("gain"));
            assertThrows(IllegalArgumentException.class, () -> Filters.firBandPass(2, 100, 200, 1000, window));
        }
        var shortHamming = Filters.firLowPass(2, 100, 1000, WindowFunction.HAMMING);
        var hann = Filters.firLowPass(3, 100, 1000, WindowFunction.HANN);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(shortHamming, hann), Map.of());
                assertArrayEquals(new double[]{.5, .5}, result.get(0).toDoubleArray(), 1e-14);
                assertArrayEquals(new double[]{0, 1, 0}, result.get(1).toDoubleArray(), 1e-14);
            }
        }
    }

    @Test void boundWindowRequiresFiniteNonzeroReferenceGain() {
        var weights = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var filter = Filters.firLowPass(2, 125, 1000, WindowFunction.fixed(weights));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (double[] invalid : List.of(new double[]{0, 0}, new double[]{1, -1}, new double[]{1, Double.POSITIVE_INFINITY})) {
                    var output = execution.compute(filter, Map.of(weights, HostValue.doubles(Shape.of(2), invalid)));
                    assertArrayEquals(new double[]{Double.NaN, Double.NaN}, output.toDoubleArray(), provider);
                }
                var valid = execution.compute(filter, Map.of(weights, HostValue.doubles(Shape.of(2), -1e-100, -1e-100)));
                assertArrayEquals(new double[]{.5, .5}, valid.toDoubleArray(), 1e-14, provider);
            }
        }
    }

    @Test void localWienerResolvesSmallVariationsOnALargeOffset() {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT64, shape);
        double offset = 1e9;
        double[] samples = {offset, -offset, offset + 3, -offset - 3, offset, -offset};
        var identity = SignalProcessing.localWiener(input, 0, 3, 1);
        var denoised = SignalProcessing.localWiener(input, 1, 3, 1);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var values = Execution.on(runtime).compute(List.of(identity, denoised.select(0, 1)),
                        Map.of(input, HostValue.doubles(shape, samples)));
                assertArrayEquals(samples, values.getFirst().toDoubleArray(), 1e-6, provider);
                // At the center the variance is 2, so noise power 1 halves the deviation from the mean.
                assertArrayEquals(new double[]{offset + 2, -offset - 2}, values.getLast().toDoubleArray(), 1e-6, provider);
            }
        }
    }

    @Test void circularLowPassPreservesConstantsAndAttenuatesAlternatingSamples() {
        var hann = FirDesign.circularLowPass(3, 3, .4, 2, WindowFunction.HANN);
        var hamming = FirDesign.circularLowPass(3, 3, .4, 2, WindowFunction.HAMMING);
        var row = FirDesign.circularLowPass(1, 8, .4, 2, WindowFunction.HANN);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var outputs = Execution.on(runtime).compute(List.of(hann, hamming, row), Map.of());
            for (var output : outputs) {
                var taps = output.toDoubleArray();
                double dc = 0, nyquist = 0;
                for (int i = 0; i < taps.length; i++) {
                    dc += taps[i];
                    nyquist += i % 2 == 0 ? taps[i] : -taps[i];
                    assertEquals(taps[i], taps[taps.length - 1 - i], 1e-12);
                }
                assertEquals(1, dc, 1e-12);
                assertTrue(Math.abs(nyquist) < .5);
                assertTrue(taps[taps.length / 2] > taps[0]);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> FirDesign.circularLowPass(3, 3, 1, 2, WindowFunction.HANN));
    }

    @Test void firDesignsPassAndRejectTheSpecifiedBands() {
        var high = Filters.firHighPass(33, 100, 1024);
        var band = Filters.firBandPass(33, 150, 250, 1024);
        var stop = Filters.firBandStop(33, 150, 250, 1024);
        var responses = List.of(high, band, stop).stream().map(taps -> Filters.firMagnitudeResponse(taps, 1024)).toList();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(responses, Map.of());
            var highGain = result.get(0).toDoubleArray();
            var bandGain = result.get(1).toDoubleArray();
            var stopGain = result.get(2).toDoubleArray();
            assertEquals(1, highGain[512], 1e-12);
            assertTrue(highGain[40] < 0.01 && highGain[200] > 0.99);
            assertEquals(1, bandGain[200], 1e-12);
            assertTrue(bandGain[40] < 0.01 && bandGain[320] < 0.01);
            assertEquals(1, stopGain[0], 1e-12);
            assertTrue(stopGain[40] > 0.99 && stopGain[200] < 0.02 && stopGain[320] > 0.99);
        }
        assertThrows(IllegalArgumentException.class, () -> Filters.firHighPass(32, 100, 1024));
        assertThrows(IllegalArgumentException.class, () -> Filters.firBandPass(33, 250, 150, 1024));
        assertThrows(IllegalArgumentException.class, () -> Filters.firBandPass(33, 0, 150, 1024));
        assertThrows(IllegalArgumentException.class, () -> Filters.firBandStop(33, 150, 512, 1024));
    }

    @Test void asymmetricFirTapsAreAppliedInCausalOrder() {
        var shape = Shape.of(2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var coefficients = Tensor.input(DataType.FLOAT32, shape);
        var filtered = Filters.applyFir(input, coefficients);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(filtered, Map.of(
                    input, HostValue.floats(shape, 2, 3), coefficients, HostValue.floats(shape, 1, 4)));
            assertArrayEquals(new float[]{2, 11}, actual.toFloatArray(), 1e-6f);
        }
    }

    @Test void wienerNormalizesDifferentLengthReferencesAndRestoresOddLength() {
        var signalShape = Shape.of(5);
        var noiseShape = Shape.of(2);
        var input = Tensor.input(DataType.FLOAT32, signalShape);
        var noise = Tensor.input(DataType.FLOAT32, noiseShape);
        var result = Filters.wienerDenoise(input, noise);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var outputs = List.of(result.signal(), result.gain());
                var constant = HostValue.floats(signalShape, 2, 2, 2, 2, 2);
                var denoised = execution.compute(outputs, Map.of(input, constant, noise, HostValue.floats(noiseShape, 1, -1)));
                assertArrayEquals(new float[]{1.9f, 1.9f, 1.9f, 1.9f, 1.9f}, denoised.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{0.95f, 0, 0}, denoised.get(1).toFloatArray(), 1e-5f, provider);

                float[] samples = {2, -1, 0.5f, 0, 1.25f};
                var unchanged = execution.compute(outputs, Map.of(input, HostValue.floats(signalShape, samples),
                        noise, HostValue.floats(noiseShape, 0, 0)));
                assertArrayEquals(samples, unchanged.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{1, 1, 1}, unchanged.get(1).toFloatArray(), 1e-5f, provider);
            }
        }
    }
}
