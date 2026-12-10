package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class WindowFunctionTest {
    @Test void generatedAndFixedWindowsReturnTheRequestedType() {
        var shape = Shape.of(4);
        var weights = Tensor.input(DataType.FLOAT32, shape);
        var fixed = WindowFunction.fixed(weights);
        for (boolean periodic : List.of(false, true))
            assertSame(weights, fixed.samples(4, periodic, DataType.FLOAT32));
        var outputs = List.of(WindowFunction.HANN.samples(4, true, DataType.FLOAT32),
                WindowFunction.HANN.samples(4, true, DataType.FLOAT64), Windows.BARTLETT.samples(3, false, DataType.FLOAT32),
                fixed.samples(4, true, DataType.FLOAT32), fixed.samples(4, false));
        var data = HostValue.floats(shape, .125f, -.5f, .75f, 1.25f);
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(outputs, Map.of(weights, data));
                assertEquals(List.of(DataType.FLOAT32, DataType.FLOAT64, DataType.FLOAT32, DataType.FLOAT32, DataType.FLOAT64),
                        result.stream().map(value -> value.descriptor().dataType()).toList(), provider);
                assertArrayEquals(new float[]{0, .5f, 1, .5f}, result.get(0).toFloatArray(), 1e-7f, provider);
                assertArrayEquals(new double[]{0, .5, 1, .5}, result.get(1).toDoubleArray(), 1e-14, provider);
                assertArrayEquals(new float[]{0, 1, 0}, result.get(2).toFloatArray(), 0, provider);
                assertArrayEquals(data.toFloatArray(), result.get(3).toFloatArray(), 0, provider);
                assertArrayEquals(new double[]{.125, -.5, .75, 1.25}, result.get(4).toDoubleArray(), 0, provider);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> fixed.samples(3, true, DataType.FLOAT32));
        assertThrows(IllegalArgumentException.class, () -> fixed.samples(4, true, DataType.INT32));
    }

    @ParameterizedTest
    @CsvSource({"4, 1", "7, 1", "8, 0.01"})
    void periodicDpssNormalizesTheRetainedSamplesAndReportsTheirInBandEnergy(int length, double timeBandwidth) {
        int count = 3;
        var periodic = Windows.dpss(length, timeBandwidth, count, true);
        var prototype = Windows.dpss(length + 1, timeBandwidth, count, false);
        double halfBandwidth = timeBandwidth / (length + 1);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var output = Execution.on(runtime).compute(List.of(periodic.tapers(), periodic.concentrationRatios(),
                        prototype.tapers()), Map.of());
                var tapers = output.get(0).toDoubleArray();
                var ratios = output.get(1).toDoubleArray();
                var symmetric = output.get(2).toDoubleArray();
                for (int k = 0; k < count; k++) {
                    var taper = Arrays.copyOfRange(tapers, k * length, (k + 1) * length);
                    double norm = 0, prefixNorm = 0;
                    for (int i = 0; i < length; i++) {
                        norm = Math.hypot(norm, taper[i]);
                        prefixNorm = Math.hypot(prefixNorm, symmetric[k * (length + 1) + i]);
                    }
                    assertEquals(1, norm, 1e-13, provider);
                    for (int i = 0; i < length; i++)
                        assertEquals(symmetric[k * (length + 1) + i] / prefixNorm, taper[i], 1e-13, provider);
                    assertEquals(inBandEnergy(taper, halfBandwidth), ratios[k], 1e-11, provider);
                }
            }
        }
    }

    // Integrate the squared Fourier amplitude over both halves of the band using Simpson's rule.
    private static double inBandEnergy(double[] taper, double halfBandwidth) {
        int intervals = 1024;
        double step = halfBandwidth / intervals;
        double sum = 0;
        for (int f = 0; f <= intervals; f++) {
            double real = 0, imaginary = 0;
            for (int i = 0; i < taper.length; i++) {
                double phase = 2 * Math.PI * f * step * i;
                real += taper[i] * Math.cos(phase);
                imaginary += taper[i] * Math.sin(phase);
            }
            int weight = f == 0 || f == intervals ? 1 : (f % 2 == 0 ? 2 : 4);
            sum += weight * (real * real + imaginary * imaginary);
        }
        return 2 * step * sum / 3;
    }

    @Test void singletonDpssHasFlatUnitPowerAcrossTheFrequencyBand() {
        var symmetric = Windows.dpss(1, .25, 1, false);
        var periodic = Windows.dpss(1, .25, 1, true);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var output = Execution.on(runtime).compute(List.of(symmetric.tapers(), symmetric.concentrationRatios(),
                    periodic.tapers(), periodic.concentrationRatios()), Map.of());
            assertArrayEquals(new double[]{1}, output.get(0).toDoubleArray());
            assertArrayEquals(new double[]{.5}, output.get(1).toDoubleArray());
            assertArrayEquals(new double[]{1}, output.get(2).toDoubleArray());
            assertArrayEquals(new double[]{.25}, output.get(3).toDoubleArray());
        }
    }

    @Test void kaiserAndFlatTopMatchReferenceWeights() {
        var kaiser = WindowFunction.kaiser(8.6);
        var flatTop = WindowFunction.FLAT_TOP;
        var values = List.of(kaiser.samples(5, false), kaiser.samples(4, true),
                WindowFunction.kaiser(50).samples(5, false), flatTop.samples(5, false),
                WindowFunction.kaiser(0).samples(3, false), flatTop.samples(1, true));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(values, Map.of());
                // Kaiser reference values from NumPy i0 at the symmetric coordinates −1, −0.5, 0, 0.5, 1.
                double edge = 0.0013325139979024198;
                double shoulder = 0.34039362244018856;
                assertArrayEquals(new double[]{edge, shoulder, 1, shoulder, edge}, actual.get(0).toDoubleArray(), 1e-13);
                assertArrayEquals(new double[]{edge, shoulder, 1, shoulder}, actual.get(1).toDoubleArray(), 1e-13);
                assertEquals(0.0013249058037932944, actual.get(2).toDoubleArray()[1], 1e-13);
                assertArrayEquals(new double[]{-0.000421051, -0.05473684, 1.000000003, -0.05473684, -0.000421051},
                        actual.get(3).toDoubleArray(), 1e-13);
                assertArrayEquals(new double[]{1, 1, 1}, actual.get(4).toDoubleArray());
                assertArrayEquals(new double[]{1}, actual.get(5).toDoubleArray());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> WindowFunction.kaiser(-1));
        assertThrows(IllegalArgumentException.class, () -> WindowFunction.kaiser(Double.NaN));
    }
}
