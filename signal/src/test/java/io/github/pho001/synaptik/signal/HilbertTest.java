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

class HilbertTest {
    @Test void matchesScipyForOddCroppedPaddedAndSingletonLengths() {
        var shape = Shape.of(5);
        var input = Tensor.input(DataType.FLOAT64, shape);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(Signal.hilbert(input), Signal.hilbert(input, 0, 4),
                    Signal.hilbert(input, 0, 6), Signal.hilbert(input, 0, 1)),
                    Map.of(input, HostValue.doubles(shape, 2, -1, 4, .5, 3)));
            assertEquals(Shape.of(5, 2), actual.get(0).descriptor().shape());
            assertArrayEquals(new double[]{2, 2.970726599343955, -1, -1.594344678872782,
                    4, -.777996555551504, .5, 1.051462224238267, 3, -1.649847589157937},
                    actual.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{2, .75, -1, -1, 4, -.75, .5, 1}, actual.get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{2, .577350269189626, -1, -1.154700538379252, 4, -.866025403784439,
                    .5, .577350269189626, 3, .288675134594813, 0, .577350269189626},
                    actual.get(2).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{2, 0}, actual.get(3).toDoubleArray(), 1e-12);
        }
        assertThrows(IllegalArgumentException.class, () -> Signal.hilbert(input, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> Signal.hilbert(Tensor.input(DataType.FLOAT32, Shape.of(0))));
        assertThrows(IllegalArgumentException.class, () -> Signal.hilbert(Tensor.input(DataType.INT64, shape)));
    }

    @Test void keepsTheBatchAxisAndPreservesDcAndNyquistOnBothBackends() {
        var shape = Shape.of(4, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var analytic = Signal.hilbert(input, -2);
        var envelope = analytic.l2Norm(-1);
        var bindings = Map.of(input, HostValue.floats(shape, 2, 5, 0, 3, -2, 5, 0, 3));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(analytic, envelope), bindings);
                assertEquals(Shape.of(4, 2, 2), result.get(0).descriptor().shape(), provider);
                assertArrayEquals(new float[]{2, 0, 5, 0, 0, 2, 3, 0, -2, 0, 5, 0, 0, -2, 3, 0},
                        result.get(0).toFloatArray(), 1e-6f, provider);
                assertArrayEquals(new float[]{2, 5, 2, 3, 2, 5, 2, 3}, result.get(1).toFloatArray(), 1e-6f, provider);
            }
        }
    }
}
