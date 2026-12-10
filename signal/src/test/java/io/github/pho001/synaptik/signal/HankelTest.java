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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class HankelTest {
    @ParameterizedTest
    @ValueSource(strings = {"iree", "xla"})
    void oddTransformAndInverseMatchScipyWithNegativeOrderAndBias(String provider) {
        var shape = Shape.of(7);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var forward = Hankel.fht(input, .19, -1.2, -.25, .35);
        var inverse = Hankel.ifht(input, .19, -1.2, -.25, .35);
        var offset = Hankel.lowRingingOffset(.1, 2, .5, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var actual = Execution.on(runtime).compute(List.of(forward, inverse, offset),
                    Map.of(input, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4)));
            for (var value : actual) assertEquals(DataType.FLOAT64, value.descriptor().dataType(), provider);
            assertArrayEquals(new double[]{-12.8978631900196, -25.8403517509905, -12.8327936778404,
                    -8.71590037719543, -12.6865076807282, -9.26640223848743, -5.41565954768934},
                    actual.get(0).toDoubleArray(), 1e-11);
            assertArrayEquals(new double[]{-.524863420846858, -2.90631511086500, -.828611357324193,
                    .0945471261110187, -.648824567758351, -.353788578068569, -.149783834038633},
                    actual.get(1).toDoubleArray(), 1e-12);
            assertEquals(.5454581477676637, actual.get(2).toDoubleArray()[0], 1e-12);
        }
    }

    @Test void evenGridsPreserveBatchesAndInvertTheRealNyquistCoefficient() {
        var shape = Shape.of(2, 8);
        var input = Tensor.input(DataType.FLOAT32, shape);
        float[] samples = {2, 1, 3, 7, 5, 0, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0};
        var forward = Hankel.fht(input, .14, .7, .13, -.3);
        var restored = Hankel.ifht(forward, .14, .7, .13, -.3);
        var offset = Hankel.lowRingingOffset(.14, .7, .13, -.3);
        var shifted = Hankel.ifht(Hankel.fht(input, .14, .7, offset, -.3), .14, .7, offset, -.3);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(List.of(forward, restored, shifted),
                        Map.of(input, HostValue.floats(shape, samples)));
                assertEquals(shape, actual.get(0).descriptor().shape());
                assertArrayEquals(new float[]{2.65942991f, 3.54202912f, 5.99687258f, 3.36882874f,
                        1.69207972f, 5.47253220f, 6.59314091f, 5.25495752f, 0, 0, 0, 0, 0, 0, 0, 0},
                        actual.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(samples, actual.get(1).toFloatArray(), 1e-4f, provider);
                assertArrayEquals(samples, actual.get(2).toFloatArray(), 1e-5f, provider);
            }
        }
    }

    @Test void pairedGammaPolesUseTheirDcLimit() {
        var shape = Shape.of(4);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var forward = Hankel.fht(input, .2, -4, .1, 1);
        var restored = Hankel.ifht(forward, .2, -4, .1, 1);
        double[] samples = {1, 2, 3, 4};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(forward, restored),
                    Map.of(input, HostValue.doubles(shape, samples)));
            assertArrayEquals(new double[]{-3.99373670038093, -6.84280844551439, -5.47939343106614,
                    -13.5047994597093}, actual.get(0).toDoubleArray(), 1e-11);
            assertArrayEquals(samples, actual.get(1).toDoubleArray(), 1e-12);
        }
        assertThrows(IllegalArgumentException.class, () -> Hankel.ifht(input, .2, 0, .1, 1));
        assertThrows(IllegalArgumentException.class, () -> Hankel.fht(input, 0, 0));
    }
}
