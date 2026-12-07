package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PeaksTest {
    @Test void matchesScipyForPlateausProminenceAndFractionalWidthOnBothBackends() {
        var shape = Shape.of(14);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var peaks = Peaks.findPeaks(input, new Peaks.Options(3, 2, 1, .75));
        var samples = HostValue.floats(shape, 0, 1, 1, 0, 4, 4, 4, 2, 2, 3, 1, 0, 5, 0);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = detect(runtime, input, samples, peaks.indices(), peaks.heights(), peaks.prominences(),
                        peaks.widths(), peaks.leftBases(), peaks.rightBases(), peaks.widthHeights(),
                        peaks.leftIntersections(), peaks.rightIntersections());
                assertArrayEquals(new long[]{5, 12}, result.get(0).toLongArray(), provider);
                assertArrayEquals(new double[]{4, 5}, result.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{4, 5}, result.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{6.75, 1.5}, result.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new long[]{3, 11}, result.get(4).toLongArray(), provider);
                assertArrayEquals(new long[]{11, 13}, result.get(5).toLongArray(), provider);
                assertArrayEquals(new double[]{1, 1.25}, result.get(6).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{3.25, 11.25}, result.get(7).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{10, 12.75}, result.get(8).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void equalHeightDoesNotStopProminenceAndFlatTopsRoundDown() {
        var shape = Shape.of(11);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var peaks = Peaks.findPeaks(input);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = detect(runtime, input, HostValue.doubles(shape, 0, 1, 1, 0, 3, 1, 3, 0, 4, 0, 0),
                    peaks.indices(), peaks.prominences(), peaks.leftBases(), peaks.rightBases(), peaks.widths());
            assertArrayEquals(new long[]{1, 4, 6, 8}, actual.get(0).toLongArray());
            assertArrayEquals(new double[]{1, 3, 3, 4}, actual.get(1).toDoubleArray());
            assertArrayEquals(new long[]{0, 3, 3, 7}, actual.get(2).toLongArray());
            assertArrayEquals(new long[]{3, 7, 7, 9}, actual.get(3).toLongArray());
            assertArrayEquals(new double[]{2, 1.25, 1.25, 1}, actual.get(4).toDoubleArray());
        }
    }

    @Test void distanceSuppressesByHeightBeforeWidthAndBreaksTiesAtTheRight() {
        var shape = Shape.of(11);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var filtered = Peaks.findPeaks(input, new Peaks.Options(4, 0, 2));
        var tiedShape = Shape.of(5);
        var tied = Tensor.input(DataType.FLOAT64, tiedShape);
        var distant = Peaks.findPeaks(tied, new Peaks.Options(3, 0, 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var empty = detect(runtime, input, HostValue.doubles(shape, 0, 0, 6, 0, 3, 4, 3, 0, 0, 2, 0),
                    filtered.indices(), filtered.widths());
            assertEquals(Shape.of(0), empty.get(0).descriptor().shape());
            assertEquals(Shape.of(0), empty.get(1).descriptor().shape());
            assertArrayEquals(new long[]{3}, detect(runtime, tied, HostValue.doubles(tiedShape, 0, 2, 0, 2, 0),
                    distant.indices()).getFirst().toLongArray());
            var noPeaks = Peaks.findPeaks(tied);
            var actual = detect(runtime, tied, HostValue.doubles(tiedShape, 1, 2, Double.NaN, 4, 5),
                    noPeaks.indices(), noPeaks.widths());
            assertArrayEquals(new long[0], actual.get(0).toLongArray());
            assertArrayEquals(new double[0], actual.get(1).toDoubleArray());
        }
        assertEquals(Shape.of(0), Peaks.findPeaks(Tensor.input(DataType.FLOAT64, Shape.of(0))).indices().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> new Peaks.Options(0, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new Peaks.Options(1, 0, Double.NaN));
    }

    private static List<HostValue> detect(DeviceRuntime runtime, Tensor input, HostValue samples, Tensor... outputs) {
        try (var function = Execution.on(runtime).function(outputs).inputs(input).compilePolymorphic()) {
            return function.run(List.of(samples));
        }
    }
}
