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
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
import static io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT64;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CoefficientPrecisionTest {
    private record Design(String name, Tensor defaultOutput, Function<DataType, Tensor> typedOutput,
                          double... expected) {}

    private static List<Design> designs() {
        double gain = 1 + 0x1p-30;
        var poles = List.of(new Zpk.Root(-.75, 0), new Zpk.Root(-.5, 0), new Zpk.Root(-.3, 0));
        var analog = new Zpk.Continuous(List.of(), poles, gain);
        var digital = new Zpk.Discrete(List.of(), poles, gain, .125);
        // At these digital cutoffs the bilinear Butterworth coefficients simplify to radicals.
        double root2 = Math.sqrt(2);
        double low = (1 - 1 / root2) / 3;
        double high = (1 + 1 / root2) / 3;
        double band = 1 - 1 / root2;
        return List.of(
                new Design("quadratic smoothing", SavitzkyGolay.coefficients(5, 2, 0, 1, 2),
                        t -> SavitzkyGolay.coefficients(5, 2, 0, 1, 2, t),
                        -3.0 / 35, 12.0 / 35, 17.0 / 35, 12.0 / 35, -3.0 / 35),
                new Design("derivative above polynomial order", SavitzkyGolay.coefficients(3, 1, 2, 1, .5),
                        t -> SavitzkyGolay.coefficients(3, 1, 2, 1, .5, t), 0, 0, 0),
                new Design("low-pass", Iir.butterworthLowPass(2, 1, 8), t -> Iir.butterworthLowPass(2, 1, 8, t),
                        low, 2 * low, low, 1, -2 * root2 / 3, 1. / 3),
                new Design("high-pass", Iir.butterworthHighPass(2, 1, 8), t -> Iir.butterworthHighPass(2, 1, 8, t),
                        high, -2 * high, high, 1, -2 * root2 / 3, 1. / 3),
                new Design("band-pass", Iir.butterworthBandPass(1, 1, 2, 8), t -> Iir.butterworthBandPass(1, 1, 2, 8, t),
                        band, 0, -band, 1, root2 - 2, root2 - 1),
                new Design("band-stop", Iir.butterworthBandStop(1, 1, 2, 8), t -> Iir.butterworthBandStop(1, 1, 2, 8, t),
                        1 / root2, root2 - 2, 1 / root2, 1, root2 - 2, root2 - 1),
                new Design("analog SOS", analog.toSos(), analog::toSos,
                        0, 0, gain, 0, 1, .75, 0, 0, 1, 1, .8, .15),
                new Design("digital SOS", digital.toSos(), digital::toSos,
                        0, 0, gain, 1, .8, .15, 0, 1, 0, 1, .75, 0));
    }

    @ParameterizedTest
    @ValueSource(strings = {"iree", "xla"})
    void coefficientsMatchReferenceInDefaultAndRequestedTypes(String provider) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (var design : designs()) {
                var results = execution.compute(List.of(design.defaultOutput(), design.typedOutput().apply(FLOAT64),
                        design.typedOutput().apply(FLOAT32)), Map.of());
                for (var wide : results.subList(0, 2)) {
                    assertEquals(FLOAT64, wide.descriptor().dataType(), design.name());
                    assertArrayEquals(design.expected(), wide.toDoubleArray(), 1e-14, design.name());
                }
                var single = results.get(2);
                assertEquals(FLOAT32, single.descriptor().dataType(), design.name());
                assertEquals(results.getFirst().descriptor().shape(), single.descriptor().shape(), design.name());
                var rounded = HostValue.fromNestedArray(FLOAT32, design.expected()).toFloatArray();
                assertArrayEquals(rounded, single.toFloatArray(), 0, design.name());
            }
        }
    }

    @Test void designsRequireFloat32OrFloat64() {
        for (var design : designs()) {
            for (var type : DataType.values()) {
                if (type != FLOAT32 && type != FLOAT64)
                    assertThrows(IllegalArgumentException.class, () -> design.typedOutput().apply(type), design.name());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"iree", "xla"})
    void iirDecimationUsesSectionsInTheSampleType(String provider) {
        var shape = Shape.of(8);
        var input = Tensor.input(FLOAT32, shape);
        var decimated = Resampling.decimate(input, 0, 2, 1, Resampling.DecimationFilter.IIR, false);
        // First-order Chebyshev I impulse response for 0.05 dB ripple and a 0.4 Nyquist cutoff.
        double epsilon = Math.sqrt(Math.expm1(.05 * Math.log(10) / 10));
        double warped = Math.tan(.2 * Math.PI);
        double gain = warped / (warped + epsilon);
        double pole = 1 - 2 * gain;
        double sample = gain * (1 + pole) * pole;
        var expected = new float[]{(float) gain, (float) sample, (float) (sample * pole * pole),
                (float) (sample * Math.pow(pole, 4))};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var actual = Execution.on(runtime).compute(decimated, Map.of(input, HostValue.floats(shape, 1, 0, 0, 0, 0, 0, 0, 0)));
            assertEquals(FLOAT32, actual.descriptor().dataType());
            assertArrayEquals(expected, actual.toFloatArray(), 1e-6f);
        }
    }
}
