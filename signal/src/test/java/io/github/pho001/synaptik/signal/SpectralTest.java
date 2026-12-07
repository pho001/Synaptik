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

import static io.github.pho001.synaptik.signal.Spectral.Average.MEAN;
import static io.github.pho001.synaptik.signal.Spectral.Average.MEDIAN;
import static io.github.pho001.synaptik.signal.Spectral.Detrend.LINEAR;
import static io.github.pho001.synaptik.signal.Spectral.Scaling.DENSITY;
import static io.github.pho001.synaptik.signal.Spectral.Scaling.SPECTRUM;
import static io.github.pho001.synaptik.signal.Spectral.Sides.ONE_SIDED;
import static io.github.pho001.synaptik.signal.Spectral.Sides.TWO_SIDED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SpectralTest {
    @Test void matchesIndependentFftEstimatesForOverlappingDetrendedSegments() {
        var shape = Shape.of(8);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var y = Tensor.input(DataType.FLOAT32, shape);
        var segments = new Spectral.Segments(4, 2, 5, WindowFunction.HANN, true);
        var periodogram = Spectral.periodogram(x, 8);
        var welch = Spectral.welch(Tensor.stack(0, x, y), 8, segments);
        var cross = Spectral.crossSpectralDensity(x, y, 8, segments);
        var coherence = Spectral.coherence(x, y, 8, segments);
        var inputs = Map.of(x, HostValue.floats(shape, 2, 1, 3, 7, 5, 0, 4, 8),
                y, HostValue.floats(shape, 0, 5, 4, 1, 2, 3, 5, 6));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var output = Execution.on(runtime).compute(List.of(periodogram.values(), welch.frequencyHz(),
                        welch.values(), cross.values(), coherence.values()), inputs);
                assertArrayEquals(new float[]{0, .10983496f, 6.125f, .64016504f, .0625f},
                        output.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new double[]{0, 1.6, 3.2}, output.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new float[]{.04166667f, 1.95420567f, .87305127f, .20138889f, .61424201f, .22603577f},
                        output.get(2).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{-.02083333f, 0, -.24118574f, .58933804f, -.12860593f, .09497629f},
                        output.get(3).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{.05172414f, .33780824f, .12952202f}, output.get(4).toFloatArray(), 1e-5f, provider);
            }
        }
    }

    @Test void rejectsInvalidSegmentsAndLeavesZeroPowerCoherenceUndefined() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var segments = new Spectral.Segments(4, 2, WindowFunction.HANN);
        assertThrows(IllegalArgumentException.class, () -> new Spectral.Segments(4, 5, WindowFunction.HANN));
        assertThrows(IllegalArgumentException.class,
                () -> Spectral.welch(input, 8, new Spectral.Segments(5, 2, WindowFunction.HANN)));
        assertThrows(IllegalArgumentException.class, () -> Spectral.welch(input, 0, segments));
        var coherence = Spectral.coherence(input, input, 8, segments);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(coherence.values(),
                    Map.of(input, HostValue.floats(Shape.of(4), 0, 0, 0, 0))).toFloatArray();
            for (float value : actual) assertTrue(Float.isNaN(value));
        }
    }

    @Test void matchesScipyMedianForEvenSegmentCountAndBothFrequencySides() {
        var shape = Shape.of(8);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var y = Tensor.input(DataType.FLOAT64, shape);
        var segments = new Spectral.Segments(2, 2, 4, WindowFunction.RECTANGULAR, false);
        var one = Spectral.welch(x, 8, segments, ONE_SIDED, MEDIAN);
        var two = Spectral.welch(x, 8, segments, TWO_SIDED, MEDIAN);
        var csdOne = Spectral.crossSpectralDensity(x, y, 8, segments, ONE_SIDED, MEDIAN);
        var csdTwo = Spectral.crossSpectralDensity(x, y, 8, segments, TWO_SIDED, MEDIAN);
        var inputs = Map.of(x, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4, 8),
                y, HostValue.doubles(shape, 0, 5, 4, 1, 2, 3, 5, 6));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(one.frequencyHz(), two.frequencyHz(),
                        one.values(), two.values(), csdOne.values(), csdTwo.values()), inputs);
                assertArrayEquals(new double[]{0, 2, 4}, out.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, 2, -4, -2}, out.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{4.6875, 6.225, 1.2}, out.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{4.6875, 3.1125, 1.2, 3.1125}, out.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{2.8125, 0, 2.175, .45, -.375, 0}, out.get(4).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{2.8125, 0, 1.0875, .225, -.375, 0, 1.0875, -.225},
                        out.get(5).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void matchesScipyForBatchedComplexWelchAndComplexOrMixedCsd() {
        var shape = Shape.of(8, 2);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var y = Tensor.input(DataType.FLOAT64, shape);
        var segments = new Spectral.Segments(3, 2, 5, WindowFunction.HANN, true);
        var batch = Tensor.stack(0, x, y);
        var mean = Spectral.welchComplex(batch, 10, segments);
        var median = Spectral.welchComplex(batch, 10, segments, MEDIAN);
        var csdMean = Spectral.crossSpectralDensityComplex(x, y, 10, segments);
        var csdMedian = Spectral.crossSpectralDensityComplex(x, y, 10, segments, MEDIAN);
        var mixed = Spectral.crossSpectralDensityComplex(x, y.sliceAxis(-1, 0, 1), 10, segments, MEDIAN);
        var inputs = Map.of(x, HostValue.doubles(shape, 2, 3, 1, 5, 3, 2, 7, -1, 5, 2, 0, 6, 4, -3, 8, 1),
                y, HostValue.doubles(shape, 0, -3, 5, -2, 4, 2, 1, 1, 2, 0, 3, 4, 5, 3, 6, -2));
        assertEquals(Shape.of(2, 5), median.values().descriptor().shape());
        assertEquals(Shape.of(5, 2), mixed.values().descriptor().shape());
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(mean.frequencyHz(), mean.values(),
                        median.values(), csdMean.values(), csdMedian.values(), mixed.values()), inputs);
                assertArrayEquals(new double[]{0, 2, 4, -4, -2}, out.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.153703703704, 1.168145978156, 2.090972023310, 1.646867610467, .449569943622,
                        .4, .569076714008, .504495155963, .295504844037, .230923285992}, out.get(1).toDoubleArray(), 2e-12, provider);
                assertArrayEquals(new double[]{.246666666667, .694089485261, .875232539200, .729664647917, .311889022827,
                        .433333333333, .341983282307, .224231400667, .503342427399, .064030486987}, out.get(2).toDoubleArray(), 2e-12, provider);
                assertArrayEquals(new double[]{-.085185185185, -.148148148148, -.379006002418, -.120124306468,
                        -.230947688397, .178834292878, .154378199217, .335577026823, .244464380487, .133490764544},
                        out.get(3).toDoubleArray(), 2e-12, provider);
                assertArrayEquals(new double[]{-.14, -.22, -.423532204361, -.217976302791, -.425789820100, .242111648896,
                        -.143652899000, .289134469079, .097368953717, .102419201664}, out.get(4).toDoubleArray(), 2e-12, provider);
                assertArrayEquals(new double[]{-.16, -.06, -.286487461730, .069731192596, -.198173550500, -.062739674250,
                        .044283145934, -.195872089867, .205815713899, -.165681580877}, out.get(5).toDoubleArray(), 2e-12, provider);
            }
        }
    }

    @Test void handlesOneFrameAndPropagatesNaNsThroughMedian() {
        var shape = Shape.of(3);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var single = new Spectral.Segments(3, 3, 4, WindowFunction.RECTANGULAR, false);
        var oneFrame = Spectral.welch(x, 8, single, ONE_SIDED, MEDIAN);
        var threeFrames = Spectral.welch(x, 8, new Spectral.Segments(1, 1, 1, WindowFunction.RECTANGULAR, false), ONE_SIDED, MEDIAN);
        assertThrows(IllegalArgumentException.class, () -> Spectral.welchComplex(x, 8, single));
        assertThrows(IllegalArgumentException.class, () -> Spectral.welchComplex(x.reshape(1, 3), 8, single));
        assertThrows(IllegalArgumentException.class,
                () -> Spectral.crossSpectralDensityComplex(x.expandDims(-1), x.reshape(3, 1, 1), 8, single, MEDIAN));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new double[]{1.5, 2.0 / 3, 1.0 / 6}, execution.compute(oneFrame.values(),
                    Map.of(x, HostValue.doubles(shape, 1, 2, 3))).toDoubleArray(), 1e-12);
            assertTrue(Double.isNaN(execution.compute(threeFrames.values(), Map.of(x, HostValue.doubles(shape, 1, 2, Double.NaN)))
                    .toDoubleArray()[0]));
        }
    }

    @Test void matchesScipyForLinearDetrendingAndBothScalingsOfRealInputs() {
        var shape = Shape.of(10);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var y = Tensor.input(DataType.FLOAT32, shape);
        var segments = new Spectral.Segments(4, 2, 6, WindowFunction.HAMMING, LINEAR);
        var density = Spectral.welch(x, 8, segments, ONE_SIDED, MEAN, DENSITY);
        var spectrum = Spectral.welch(x, 8, segments, ONE_SIDED, MEAN, SPECTRUM);
        var crossDensity = Spectral.crossSpectralDensity(x, y, 8, segments, ONE_SIDED, MEAN, DENSITY);
        var crossSpectrum = Spectral.crossSpectralDensity(x, y, 8, segments, ONE_SIDED, MEAN, SPECTRUM);
        var inputs = Map.of(x, HostValue.floats(shape, 2, 4, 10, 7, 14, 9, 15, 20, 16, 24),
                y, HostValue.floats(shape, 0, 5, 4, 1, 6, 3, 7, 5, 7, 9));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(spectrum.frequencyHz(), density.values(), spectrum.values(),
                        crossDensity.values(), crossSpectrum.values()), inputs);
                assertArrayEquals(new double[]{0, 4.0 / 3, 8.0 / 3, 4}, out.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new float[]{.216645068f, 1.204097257f, 2.981178284f, 1.937368520f},
                        out.get(1).toFloatArray(), 3e-6f, provider);
                assertArrayEquals(new float[]{.590498971f, 3.281949588f, 8.125653292f, 5.280591564f},
                        out.get(2).toFloatArray(), 3e-6f, provider);
                assertArrayEquals(new float[]{.089520005f, 0, .462967570f, .380309423f, 1.024437123f, .767495673f,
                        .620976346f, 0}, out.get(3).toFloatArray(), 3e-6f, provider);
                assertArrayEquals(new float[]{.244000343f, 0, 1.261888289f, 1.036590978f, 2.792258659f, 2.091925793f,
                        1.692565158f, 0}, out.get(4).toFloatArray(), 3e-6f, provider);
            }
        }
    }

    @Test void matchesScipyForComplexLinearDetrendingWithMedianAndSpectrumScaling() {
        var shape = Shape.of(8, 2);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var y = Tensor.input(DataType.FLOAT64, shape);
        var segments = new Spectral.Segments(4, 2, 5, WindowFunction.HANN, LINEAR);
        var welch = Spectral.welchComplex(Tensor.stack(0, x, y), 10, segments, MEDIAN, SPECTRUM);
        var cross = Spectral.crossSpectralDensityComplex(x, y, 10, segments, MEDIAN, SPECTRUM);
        var inputs = Map.of(x, HostValue.doubles(shape, 2, 3, 4, 5.8, 10, 3.6, 7, 1.4, 14, 5.2, 9, 10, 15, 1.8, 20, 6.6),
                y, HostValue.doubles(shape, 0, -3, 5, -3.2, 4, -.4, 1, -2.6, 6, -4.8, 3, -2, 7, -4.2, 5, -10.4));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(welch.frequencyHz(), welch.values(), cross.values()), inputs);
                assertArrayEquals(new double[]{0, 2, 4, -4, -2}, out.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1.443, 8.459810693496, 13.960364462678, 5.836958550034, .547366293791,
                        1.215, 4.382527705742, 4.286286996968, 4.017799318899, .908771627823},
                        out.get(1).toDoubleArray(), 3e-12, provider);
                assertArrayEquals(new double[]{1.059, -.36, 1.890819215345, -2.448494706162, 1.518261422042, 3.065792167258,
                        1.666860310688, 1.710896494673, .538783672247, -.229150545269}, out.get(2).toDoubleArray(), 3e-12, provider);
            }
        }
    }

    @Test void removesEachAffineSegmentIncludingSingletons() {
        var x = Tensor.input(DataType.FLOAT64, Shape.of(6));
        var rect = WindowFunction.RECTANGULAR;
        var affine = Spectral.welch(x, 8, new Spectral.Segments(3, 3, 4, rect, LINEAR), TWO_SIDED, MEAN, SPECTRUM);
        var singleton = Spectral.welch(x, 8, new Spectral.Segments(1, 1, 1, rect, LINEAR));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var out = Execution.on(runtime).compute(List.of(affine.values(), singleton.values()),
                    Map.of(x, HostValue.doubles(Shape.of(6), 9, 7, 5, 1, 4, 7)));
            assertArrayEquals(new double[4], out.get(0).toDoubleArray(), 1e-14);
            assertArrayEquals(new double[1], out.get(1).toDoubleArray(), 1e-14);
        }
    }
}
