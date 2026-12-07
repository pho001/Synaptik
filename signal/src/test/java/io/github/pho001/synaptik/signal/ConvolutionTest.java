package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Convolution.Mode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ConvolutionTest {
    @Test void matchesScipyModesAndKeepsLagsAlignedWithTheCenteredSlice() {
        var firstShape = Shape.of(5);
        var secondShape = Shape.of(4);
        var first = Tensor.input(DataType.FLOAT32, firstShape);
        var second = Tensor.input(DataType.FLOAT32, secondShape);
        var expressions = new ArrayList<Tensor>();
        for (var mode : Mode.values()) {
            expressions.addAll(List.of(Convolution.convolve(first, second, mode), Convolution.correlate(first, second, mode),
                    Convolution.correlationLags(5, 4, mode)));
        }
        expressions.add(Convolution.correlate(second, first, Mode.VALID));
        expressions.add(Convolution.correlationLags(4, 5, Mode.VALID));
        var bindings = Map.of(first, HostValue.floats(firstShape, 1, 2, 3, 4, 5),
                second, HostValue.floats(secondShape, 1, 2, -1, .5f));

        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(expressions, bindings);
                assertArrayEquals(new float[]{1, 4, 6, 8.5f, 11, 7.5f, -3, 2.5f}, actual.get(0).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{.5f, 0, 1.5f, 4, 6.5f, 6, 14, 5}, actual.get(1).toFloatArray(), 1e-6f);
                assertArrayEquals(new long[]{-3, -2, -1, 0, 1, 2, 3, 4}, actual.get(2).toLongArray());
                assertArrayEquals(new float[]{4, 6, 8.5f, 11, 7.5f}, actual.get(3).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{0, 1.5f, 4, 6.5f, 6}, actual.get(4).toFloatArray(), 1e-6f);
                assertArrayEquals(new long[]{-2, -1, 0, 1, 2}, actual.get(5).toLongArray());
                assertArrayEquals(new float[]{8.5f, 11}, actual.get(6).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{4, 6.5f}, actual.get(7).toFloatArray(), 1e-6f);
                assertArrayEquals(new long[]{0, 1}, actual.get(8).toLongArray());
                assertArrayEquals(new float[]{6.5f, 4}, actual.get(9).toFloatArray(), 1e-6f);
                assertArrayEquals(new long[]{-1, 0}, actual.get(10).toLongArray());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Convolution.convolve(first, second.cast(DataType.FLOAT64), Mode.FULL));
        assertThrows(IllegalArgumentException.class, () -> Convolution.correlationLags(0, 4, Mode.SAME));
    }
}
