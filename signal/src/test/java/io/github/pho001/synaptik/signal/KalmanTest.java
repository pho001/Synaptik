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
import static org.junit.jupiter.api.Assertions.assertThrows;

class KalmanTest {
    @Test void filtersAndSmoothsIndependentMeasurementsAlongTheSelectedAxis() {
        var shape = Shape.of(2, 3);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var estimated = Kalman.filter(input, -1, 1, 2, 1);
        var smoothed = Kalman.smooth(input, -1, 1, 2, 1);
        var fixed = Kalman.smooth(input, -1, 0, 2, 0);
        var oneShape = Shape.of(2, 1);
        var one = Tensor.input(DataType.FLOAT64, oneShape);
        var singleton = Kalman.smooth(one, 1, 1, 2, 1);
        var bindings = Map.of(input, HostValue.floats(shape, 0, 2, 3, 10, 8, 7),
                one, HostValue.doubles(oneShape, 4, -5));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var values = Execution.on(runtime).compute(List.of(estimated.state(), estimated.variance(),
                        smoothed.state(), smoothed.variance(), fixed.state(), fixed.variance(),
                        singleton.state(), singleton.variance()), bindings);
                assertArrayEquals(new double[]{0, 1, 2, 10, 9, 8}, values.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 1, 1, 1, 1, 1}, values.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.75, 1.5, 2, 9.25, 8.5, 8}, values.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.6875, .75, 1, .6875, .75, 1}, values.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, 0, 0, 10, 10, 10}, values.get(4).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[6], values.get(5).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{4, -5}, values.get(6).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 1}, values.get(7).toDoubleArray(), 1e-12, provider);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Kalman.filter(input, -1, -1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> Kalman.filter(input, -1, 1, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> Kalman.smooth(input, -1, 1, 1, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> Kalman.filter(Tensor.input(DataType.FLOAT64, Shape.of(0)), 0, 1, 1, 1));
    }
}
