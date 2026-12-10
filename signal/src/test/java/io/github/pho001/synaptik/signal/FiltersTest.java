package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FiltersTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void applyFirPreservesInputSamplesUnderAutocast(DataType type) {
        var shape = Shape.of(3);
        var tapShape = Shape.of(2);
        var input = Tensor.input(type, shape);
        var taps = Tensor.input(type, tapShape);
        // A narrower convolution rounds the input samples to one and erases their differences.
        double step = type == DataType.FLOAT32 ? 0x1p-13 : 0x1p-36;
        var data = Map.of(input, HostValue.fromNestedArray(type, new double[]{1, 1 + step, 1 - step}),
                taps, HostValue.fromNestedArray(type, new double[]{1, -1}));
        var expected = HostValue.fromNestedArray(type, new double[]{1, step, -2 * step});
        var outputs = List.of(DataType.FLOAT16, DataType.BFLOAT16).stream()
                .map(target -> Autocast.to(target).call(() -> Filters.applyFir(input, taps))).toList();
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var result : Execution.on(runtime).compute(outputs, data)) {
                    assertEquals(type, result.descriptor().dataType(), provider);
                    assertArrayEquals(expected.toByteArray(), result.toByteArray(), provider);
                }
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void firDesignsReturnTheRequestedTypeWithUnitGain(DataType type) {
        var window = WindowFunction.HAMMING;
        var legacy = List.of(Filters.firLowPass(9, 2, 8), Filters.firHighPass(9, 2, 8),
                Filters.firBandPass(9, 1, 3, 8), Filters.firBandStop(9, 1, 3, 8));
        var typed = List.of(Filters.firLowPass(9, 2, 8, window, type), Filters.firHighPass(9, 2, 8, window, type),
                Filters.firBandPass(9, 1, 3, 8, window, type), Filters.firBandStop(9, 1, 3, 8, window, type));
        double[] referenceFrequencies = {0, .5, .25, 0};
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var reference = execution.compute(legacy, Map.of());
                var outputs = execution.compute(typed, Map.of());
                for (int i = 0; i < outputs.size(); i++) {
                    var output = outputs.get(i);
                    assertEquals(type, output.descriptor().dataType(), provider);
                    assertEquals(DataType.FLOAT64, reference.get(i).descriptor().dataType(), provider);
                    var taps = reference.get(i).toDoubleArray();
                    var rounded = HostValue.fromNestedArray(type, taps);
                    assertArrayEquals(rounded.toByteArray(), output.toByteArray(), provider);
                    double gain = 0;
                    for (int j = 0; j < taps.length; j++) {
                        double tap = type == DataType.FLOAT32 ? (float) taps[j] : taps[j];
                        gain += tap * Math.cos(2 * Math.PI * referenceFrequencies[i] * (j - 4));
                    }
                    assertEquals(1, gain, type == DataType.FLOAT32 ? 1e-7 : 1e-14, provider);
                }
            }
        }
    }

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
        var window = WindowFunction.fixed(weights);
        var filter = Filters.firLowPass(2, 125, 1000, window);
        var single = Filters.firLowPass(2, 125, 1000, window, DataType.FLOAT32);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (double[] invalid : List.of(new double[]{0, 0}, new double[]{1, -1}, new double[]{1, Double.POSITIVE_INFINITY})) {
                    var output = execution.compute(filter, Map.of(weights, HostValue.doubles(Shape.of(2), invalid)));
                    assertArrayEquals(new double[]{Double.NaN, Double.NaN}, output.toDoubleArray(), provider);
                }
                // Rounding the window to FLOAT32 before gain normalization would produce zero gain.
                var valid = execution.compute(List.of(filter, single), Map.of(weights, HostValue.doubles(Shape.of(2), -1e-100, -1e-100)));
                assertArrayEquals(new double[]{.5, .5}, valid.get(0).toDoubleArray(), 1e-14, provider);
                assertArrayEquals(new float[]{.5f, .5f}, valid.get(1).toFloatArray(), 0, provider);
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
        assertThrows(IllegalArgumentException.class, () -> Filters.firLowPass(9, 2, 8, WindowFunction.HAMMING, DataType.FLOAT16));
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
