package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Fourier.Normalization;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class HermitianFourierTest {
    @Test void singleAxisMatchesScipyAndInvertsWithEachNormalization() {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT64, shape);
        double[] samples = {3, 0, 1, 2, -2, .5};
        double[] oddSpectrum = {1, 11.24611328372277, 1.54598252662505, -1.25418645912442, 2.46209064877660};
        var bindings = Map.of(input, HostValue.doubles(shape, samples));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var sizes = execution.compute(List.of(Fourier.hfft(input), Fourier.hfft(input, 0, 6),
                    Fourier.hfft(input, 0, 3)), bindings);
            assertArrayEquals(new double[]{3, 9, -1, 1}, sizes.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1, 10.33012701892220, 6.59807621135332, -3,
                    1.40192378864668, 1.66987298107781}, sizes.get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{5, 5.46410161513775, -1.46410161513775}, sizes.get(2).toDoubleArray(), 1e-12);
            for (var norm : Normalization.values()) {
                var forward = Fourier.hfft(input, -2, 5, norm);
                var inverse = Fourier.ihfft(forward, 0, 5, norm);
                var result = execution.compute(List.of(forward, inverse), bindings);
                double divisor = switch (norm) {
                    case BACKWARD -> 1;
                    case FORWARD -> 5;
                    case ORTHO -> Math.sqrt(5);
                };
                assertEquals(Shape.of(5, 1), result.get(0).descriptor().shape());
                var spectrum = result.get(0).toDoubleArray();
                for (int i = 0; i < oddSpectrum.length; i++)
                    assertEquals(oddSpectrum[i] / divisor, spectrum[i], 1e-12);
                assertArrayEquals(samples, result.get(1).toDoubleArray(), 1e-12);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Fourier.hfft(input, -1));
        assertThrows(IllegalArgumentException.class, () -> Fourier.hfft(input, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> Fourier.ihfft(input));
        assertThrows(IllegalArgumentException.class, () -> Fourier.hfft(input.select(-1, 0).expandDims(-1)));
    }

    @Test void multidimensionalInversePacksLastSelectedAxisAndRetainsBatches() {
        var shape = Shape.of(3, 4, 1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var batch = Tensor.stack(0, input, input.neg());
        int[] axes = {2, -3};
        long[] lengths = {4, 3};
        var inverse = Fourier.ihfftn(batch, axes, lengths, Normalization.ORTHO);
        var restored = Fourier.hfftn(inverse, axes, lengths, Normalization.ORTHO);
        float[] samples = {1, 2, 4, 0, 0, -1, 3, 2, 5, 1, 7, 0};
        // scipy.fft.ihfftn(x, s=(4, 3), axes=(1, 0), norm="ortho"), then pack real/imaginary.
        float[] expected = {6.92820323f, 0, -2.30940108f, 0, 4.61880215f, 0, -2.30940108f, 0,
                -.43301270f, -2.25f, .85566243f, .61602540f, -1.01036297f, -2.25f, -1.14433757f, -1.11602540f};
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(inverse.select(0, 0), inverse.select(0, 1),
                        restored.select(0, 0), restored.select(0, 1)), Map.of(input, HostValue.floats(shape, samples)));
                assertEquals(Shape.of(2, 2, 4, 2), inverse.descriptor().shape());
                assertEquals(Shape.of(2, 3, 4, 1), restored.descriptor().shape());
                assertArrayEquals(expected, result.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(samples, result.get(2).toFloatArray(), 1e-5f, provider);
                var negative = result.get(1).toFloatArray();
                for (int i = 0; i < expected.length; i++) assertEquals(-expected[i], negative[i], 1e-5f, provider);
                negative = result.get(3).toFloatArray();
                for (int i = 0; i < samples.length; i++) assertEquals(-samples[i], negative[i], 1e-5f, provider);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Fourier.ihfftn(batch, 1, -3));
    }

    @Test void hfftChecksComponentWidthWhenSpecializing() {
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(
                new DynamicDimension("bins"), new DynamicDimension("components")));
        var transformed = Fourier.hfft(input, 0, 5);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(transformed).inputs(input).compilePolymorphic()) {
            var actual = function.run(List.of(HostValue.floats(Shape.of(3, 2), 3, 0, 1, 2, -2, .5f)));
            assertArrayEquals(new float[]{1, 11.24611328f, 1.54598253f, -1.25418646f, 2.46209065f},
                    actual.get(0).toFloatArray(), 1e-5f);
            assertThrows(IllegalArgumentException.class,
                    () -> function.run(List.of(HostValue.floats(Shape.of(3, 1), 3, 1, -2))));
            assertThrows(IllegalArgumentException.class,
                    () -> function.run(List.of(HostValue.floats(Shape.of(3, 3), 3, 0, 0, 1, 2, 0, -2, .5f, 0))));
        }
    }
}
