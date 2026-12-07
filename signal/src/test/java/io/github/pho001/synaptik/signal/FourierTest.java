package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Fourier.Mode;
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

class FourierTest {
    @Test void fastLengthsBracketTheTargetWithNativeRadixTwoLengths() {
        assertEquals(1L, Fourier.nextFastLen(1));
        assertEquals(1L, Fourier.prevFastLen(1));
        assertEquals(256L, Fourier.nextFastLen(256));
        assertEquals(256L, Fourier.prevFastLen(256));
        assertEquals(512L, Fourier.nextFastLen(333));
        assertEquals(256L, Fourier.prevFastLen(333));
    }

    @Test void fastLengthsRejectInvalidTargetsAndCheckOverflow() {
        long largest = 1L << 62;
        assertEquals(largest, Fourier.nextFastLen(largest - 1));
        assertEquals(largest, Fourier.nextFastLen(largest));
        assertEquals(largest, Fourier.prevFastLen(Long.MAX_VALUE));
        assertThrows(IllegalArgumentException.class, () -> Fourier.nextFastLen(largest + 1));
        assertThrows(IllegalArgumentException.class, () -> Fourier.nextFastLen(0));
        assertThrows(IllegalArgumentException.class, () -> Fourier.prevFastLen(Long.MIN_VALUE));
    }

    @Test void frequencyGridsAndShiftsPreserveEvenAndOddBinOrder() {
        var full = Fourier.fftfreq(4, .25);
        var real = Fourier.rfftfreq(4, .25);
        var odd = Fourier.fftfreq(5, .2);
        var oddShifted = Fourier.fftshift(odd);
        var evenGrid = Fourier.fftshift(full);
        var outputs = List.of(full, real, oddShifted, evenGrid, Fourier.ifftshift(oddShifted), Fourier.ifftshift(evenGrid));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(outputs, Map.of());
            assertArrayEquals(new double[]{0, 1, -2, -1}, actual.get(0).toDoubleArray());
            assertArrayEquals(new double[]{0, 1, 2}, actual.get(1).toDoubleArray());
            assertArrayEquals(new double[]{-2, -1, 0, 1, 2}, actual.get(2).toDoubleArray());
            assertArrayEquals(new double[]{-2, -1, 0, 1}, actual.get(3).toDoubleArray());
            assertArrayEquals(new double[]{0, 1, 2, -2, -1}, actual.get(4).toDoubleArray());
            assertArrayEquals(actual.get(0).toDoubleArray(), actual.get(5).toDoubleArray());
        }
        assertThrows(IllegalArgumentException.class, () -> Fourier.fftfreq(0));
        assertThrows(IllegalArgumentException.class, () -> Fourier.rfftfreq(3, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> Fourier.fftshift(odd, -1, 0));
    }

    @Test void shiftAndNormalizationWorkWithRuntimeSizes() {
        var dynamic = Shape.ofDimensions(new DynamicDimension("time"));
        var vector = Tensor.input(DataType.FLOAT32, dynamic);
        var shifted = Fourier.fftshift(vector, -1);
        var restored = Fourier.ifftshift(shifted, 0);
        assertEquals(dynamic, shifted.descriptor().shape());
        var length = Tensor.input(DataType.INT64, Shape.scalar());
        var axis = Tensor.input(DataType.INT64, Shape.scalar());
        var rfft = Fourier.transform(vector.expandDims(-1), axis, length, Mode.RFFT, Normalization.FORWARD);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(shifted, restored, rfft)
                     .inputs(vector, length, axis).compilePolymorphic()) {
            var actual = function.run(List.of(HostValue.floats(Shape.of(5), 1, 2, 3, 4, 5),
                    HostValue.longs(Shape.scalar(), 4), HostValue.longs(Shape.scalar(), 0)));
            assertArrayEquals(new float[]{4, 5, 1, 2, 3}, actual.get(0).toFloatArray());
            assertArrayEquals(new float[]{1, 2, 3, 4, 5}, actual.get(1).toFloatArray());
            assertArrayEquals(new float[]{2.5f, 0, -.5f, .5f, -.5f, 0}, actual.get(2).toFloatArray(), 1e-6f);
        }
    }

    @Test void multiAxisTransformsMatchNumpyAndInvertOddRealAxes() {
        var shape = Shape.of(3, 4, 1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var orthogonal = Fourier.transformNd(input, new int[]{0, 1}, new long[]{4, 2}, Mode.FORWARD, Normalization.ORTHO);
        var half = Fourier.transformNd(input, Mode.RFFT, Normalization.ORTHO, 1, -3);
        var back = Fourier.transformNd(half, new int[]{1, 0}, new long[]{4, 3}, Mode.IRFFT, Normalization.ORTHO);
        var full = Fourier.transformNd(input, Mode.FORWARD, Normalization.FORWARD);
        var fullBack = Fourier.transformNd(full, Mode.INVERSE, Normalization.FORWARD).select(-1, 0);
        var shiftedPlane = Fourier.fftshift(input, 0, 1).squeeze(-1);
        float[] samples = {1, 2, 4, 0, 0, -1, 3, 2, 5, 1, 7, 0};
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(List.of(orthogonal, half, back, full, fullBack, shiftedPlane),
                        Map.of(input, HostValue.floats(shape, samples)));
                assertEquals(Shape.of(4, 2, 2), actual.get(0).descriptor().shape());
                // NumPy fftn(x, s=(4, 2), axes=(0, 1), norm="ortho").
                assertArrayEquals(new float[]{2.82842712f, 0, 1.41421356f, 0, -1.06066017f, .35355339f,
                        -1.76776695f, -.35355339f, 3.53553391f, 0, .70710678f, 0,
                        -1.06066017f, -.35355339f, -1.76776695f, .35355339f}, actual.get(0).toFloatArray(), 1e-5f, provider);
                assertEquals(Shape.of(2, 4, 2), actual.get(1).descriptor().shape());
                // NumPy rfftn(x, axes=(1, 0), norm="ortho").
                assertArrayEquals(new float[]{6.92820323f, 0, -2.30940108f, 0, 4.61880215f, 0, -2.30940108f, 0,
                        -.43301270f, 2.25f, .85566243f, -.61602540f, -1.01036297f, 2.25f, -1.14433757f, 1.11602540f},
                        actual.get(1).toFloatArray(), 1e-5f, provider);
                assertEquals(shape, actual.get(2).descriptor().shape());
                assertArrayEquals(samples, actual.get(2).toFloatArray(), 1e-5f, provider);
                assertEquals(2, actual.get(3).toFloatArray()[0], 1e-6f, provider);
                assertArrayEquals(samples, actual.get(4).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{7, 0, 5, 1, 4, 0, 1, 2, 3, 2, 0, -1}, actual.get(5).toFloatArray());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Fourier.transformNd(input, Mode.IRFFT));
        assertThrows(IllegalArgumentException.class, () -> Fourier.transformNd(input, Mode.FORWARD, -1));
        assertThrows(IllegalArgumentException.class, () -> Fourier.transformNd(input, Mode.FORWARD, 0, -3));
        assertThrows(IllegalArgumentException.class,
                () -> Fourier.transformNd(input, new int[]{0}, new long[]{2, 3}, Mode.RFFT, Normalization.BACKWARD));
    }
}
