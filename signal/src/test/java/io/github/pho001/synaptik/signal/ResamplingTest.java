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
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ResamplingTest {
    @Test void polyphaseKeepsAlignmentAndUpFirDownIncludesTheTail() {
        var shape = Shape.of(9);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var taps = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var up = Resampling.polyphase(input, 6, 4);
        var down = Resampling.polyphase(Tensor.stack(0, input, input), 2, 3);
        var raw = Resampling.upFirDown(input, taps, 2, 3);
        assertSame(input, Resampling.polyphase(input, 3, 3));
        assertThrows(IllegalArgumentException.class, () -> Resampling.polyphase(input, 0, 3));
        assertThrows(IllegalArgumentException.class, () -> Resampling.upFirDown(input, Tensor.input(DataType.FLOAT32, Shape.of(4)), 2, 3));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(up, down, raw), Map.of(
                    input, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4, 8, 3),
                    taps, HostValue.doubles(Shape.of(4), 1, 2, 3, 4)));
            // SciPy resample_poly with the default Kaiser window and zero-padded boundaries.
            assertArrayEquals(new double[]{2.0012123471076, 1.4556140590668, 1.0117738344975, 3.0018185206613,
                    6.0270695992575, 7.2230227600707, 5.0030308677689, 1.0881737965037, 0.1927661213266,
                    4.0024246942151, 7.8105754950399, 6.9229322746609, 3.0018185206613, .3982273984391},
                    actual.get(0).toDoubleArray(), 1e-11);
            assertEquals(Shape.of(2, 6), actual.get(1).descriptor().shape());
            var oneRow = new double[]{1.6396244510098, 1.4706690701222, 7.0629460779913,
                    1.8899899163989, 3.9261813225184, 6.3186536970562};
            var samples = actual.get(1).toDoubleArray();
            assertArrayEquals(oneRow, java.util.Arrays.copyOfRange(samples, 0, 6), 1e-11);
            assertArrayEquals(oneRow, java.util.Arrays.copyOfRange(samples, 6, 12), 1e-11);
            assertArrayEquals(new double[]{2, 10, 16, 38, 4, 32, 9}, actual.get(2).toDoubleArray(), 1e-12);
        }
    }
}
