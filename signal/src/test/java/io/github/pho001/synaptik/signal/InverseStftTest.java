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

class InverseStftTest {
    @Test void overlapsOddRealFramesAndPreservesBatchesAndComplexComponents() {
        var type = DataType.FLOAT32;
        var realShape = Shape.of(2, 8, 1);
        var complexShape = Shape.of(1, 5, 2);
        var real = Tensor.input(type, realShape);
        var complex = Tensor.input(type, complexShape);
        var realValues = new float[]{2, 1, 3, 5, 7, -1, 3, 1, 0, 3, -5, 1, 2, 4, 3, 6};
        var complexValues = new float[]{2, 0, 1, -3, 3, 6, 5, 0, 7, 2};
        var realStft = Signal.stft(real, 3, null, SignalShapes.integer(5), true);
        var complexStft = Signal.stft(complex, 2, null, SignalShapes.integer(3), false);
        var realResult = Signal.istft(realStft, 3, null, 5, true);
        var complexResult = Signal.istft(complexStft, 2, null, 3, false);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var values = Execution.on(runtime).compute(List.of(realResult, complexResult),
                        Map.of(real, HostValue.floats(realShape, realValues), complex, HostValue.floats(complexShape, complexValues)));
                assertEquals(realShape, values.get(0).descriptor().shape());
                assertEquals(complexShape, values.get(1).descriptor().shape());
                assertArrayEquals(realValues, values.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(complexValues, values.get(1).toFloatArray(), 1e-5f, provider);
            }
        }
    }

    @Test void hannNormalizationLeavesOnlyUncoveredSamplesAtZero() {
        var shape = Shape.of(1, 8, 1);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var hann = WindowFunction.HANN.samples(4, true);
        var stft = Signal.stft(input, 2, hann, null, true);
        var windowed = Signal.istft(stft, 2, hann, 4, true);
        var gappedStft = Signal.stft(input, 5, null, SignalShapes.integer(3), true);
        var gapped = Signal.istft(gappedStft, 5, null, 3, true);
        var empty = Tensor.input(DataType.FLOAT64, Shape.of(2, 0, 3, 2));
        assertEquals(Shape.of(2, 0, 1), Signal.istft(empty, 2, hann, 4, true).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> Signal.istft(stft, 0, hann, 4, true));
        assertThrows(IllegalArgumentException.class, () -> Signal.istft(stft, 2, hann, 8, true));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(windowed, gapped),
                    Map.of(input, HostValue.doubles(shape, 2, 3, 4, 5, 6, 7, 8, 9)));
            assertArrayEquals(new double[]{0, 3, 4, 5, 6, 7, 8, 9}, actual.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{2, 3, 4, 0, 0, 7, 8, 9}, actual.get(1).toDoubleArray(), 1e-12);
        }
    }
}
