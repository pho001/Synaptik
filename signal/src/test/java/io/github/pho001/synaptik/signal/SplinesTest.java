package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SplinesTest {
    @Test void whittakerSolvesTheSecondDifferenceSystemForAnAudioBlock() {
        int length = 4096;
        var expected = new double[length];
        expected[0] = 1;
        expected[length / 2] = -1;
        expected[length - 1] = 2;
        // Construct observations from the known solution: y = x + 10 DᵀD x.
        var observations = expected.clone();
        for (int i = 0; i < length - 2; i++) {
            double difference = 10 * (expected[i] - 2 * expected[i + 1] + expected[i + 2]);
            observations[i] += difference;
            observations[i + 1] -= 2 * difference;
            observations[i + 2] += difference;
        }
        var shape = Shape.of(length);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var fit = Splines.whittakerHenderson(input, 10, 2);
        var shortInput = Tensor.input(DataType.FLOAT64, Shape.of(512));
        var shortFit = Splines.whittakerHenderson(shortInput, 10, 2);
        var shortGraph = new FunctionBody(List.of(shortInput), List.of(shortFit));
        var longGraph = new FunctionBody(List.of(input), List.of(fit));
        assertTrue(longGraph.producers().size() < 2 * shortGraph.producers().size(),
                "Increasing the sample count eightfold should not unroll the triangular solves");
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(fit, Map.of(input, HostValue.doubles(shape, observations)));
                assertArrayEquals(expected, result.toDoubleArray(), 1e-11, provider);
            }
        }
    }

    @Test void weightedFitInterpolatesMissingSamplesAndSplinesSolveMultipleColumns() {
        var series = Zpk.tensor(new double[]{1, Double.NaN, 5, 7});
        var fit = Splines.whittakerHenderson(series, 10, 2, 1, 0, 3, 2);
        var image = Zpk.tensor(new double[]{1, 2, 4, -1, 3, 7}).reshape(2, 3);
        var reconstructed = Splines.filter2d(image, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var outputs = Execution.on(runtime).compute(List.of(fit, reconstructed), Map.of());
            assertArrayEquals(new double[]{1, 3, 5, 7}, outputs.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1, 2, 4, -1, 3, 7}, outputs.get(1).toDoubleArray(), 1e-12);
        }
    }
}
