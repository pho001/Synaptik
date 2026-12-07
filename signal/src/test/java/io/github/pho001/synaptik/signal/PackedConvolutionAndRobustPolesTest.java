package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static io.github.pho001.synaptik.signal.Convolution.Mode.FULL;
import static io.github.pho001.synaptik.signal.Convolution.Mode.SAME;
import static io.github.pho001.synaptik.signal.Convolution.Mode.VALID;
import static io.github.pho001.synaptik.signal.Lti.PoleMethod.KNV0;
import static io.github.pho001.synaptik.signal.Lti.PoleMethod.YT;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PackedConvolutionAndRobustPolesTest {
    @Test void overlapAddsComplexTilesAndBroadcastsRealKernels() {
        var x = values(1, 2, 3, -1, 0, 2, 0, -1, 2, 1, -3, 1).reshape(2, 3, 2);
        var h = values(2, -1, 0, -1, 1, .5, 1, -2).reshape(2, 2, 2);
        var full = Convolution.overlapAddComplex(x, h, FULL, new int[]{-2, -3}, new long[]{2, 1});
        var valid = Convolution.overlapAddComplex(h, x, VALID, new int[]{0, 1}, new long[]{1, 1});
        var mixed = Convolution.overlapAddComplex(x.cast(DataType.FLOAT32), h.sliceAxis(-1, 0, 1).cast(DataType.FLOAT32), SAME);
        var batches = Convolution.overlapAddComplex(x, h.sliceAxis(0, 0, 1), SAME, new int[]{-2}, new long[]{1});
        assertEquals(Shape.of(3, 4, 2), full.descriptor().shape());
        assertEquals(DataType.FLOAT32, mixed.descriptor().dataType());
        assertThrows(IllegalArgumentException.class, () -> Convolution.overlapAddComplex(x, h, FULL, -1));
        assertThrows(IllegalArgumentException.class, () -> Convolution.overlapAddComplex(x.reshape(2, 2, 3), h, FULL));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var output = Execution.on(runtime).compute(List.of(full, valid, mixed, batches), Map.of());
                assertArrayEquals(new double[]{4, 3, 7, -6, 1, 1, 2, 0, -1, .5, 12.5, .5, -4, -2, 5, 5,
                        .5, -1, -.5, 1, .5, -3.5, -1, 7}, output.get(0).toDoubleArray(), 1e-12);
                assertArrayEquals(new double[]{12.5, .5, -4, -2}, output.get(1).toDoubleArray(), 1e-12);
                assertArrayEquals(new float[]{2, 4, 6, -2, 0, 4, 1, 0, 8, 3, -3, 3}, output.get(2).toFloatArray(), 1e-6f);
                assertArrayEquals(new double[]{4, 3, 7, -6, 1, 1, -1, -2, 4, 0, -4, 3}, output.get(3).toDoubleArray(), 1e-12);
            }
        }
    }

    @Test void robustMethodsPlaceRealPolesAndImproveEigenvectorVolume() {
        double[][] a = {{1.38, -.2077, 6.715, -5.676}, {-.5814, -4.29, 0, .675},
                {1.067, 4.273, -6.654, 5.893}, {.048, 4.273, 1.343, -2.104}};
        double[][] b = {{0, 5.679}, {1.136, 1.136}, {0, 0}, {-3.146, 0}};
        var realPoles = List.of(root(-.2, 0), root(-.5, 0), root(-5.0566, 0), root(-8.6659, 0));
        var complexPoles = List.of(root(-.2, .65), root(-.2, -.65), root(-5.0566, 0), root(-8.6659, 0));
        var repeatedPoles = List.of(root(-.2, 0), root(-.2, 0), root(-5.0566, 0), root(-8.6659, 0));
        var knv = Lti.placePoles(a, b, realPoles, KNV0);
        var yt = Lti.placePoles(a, b, realPoles, YT);
        var complex = Lti.placePoles(a, b, complexPoles, YT);
        var repeated = Lti.placePoles(a, b, repeatedPoles, YT);
        for (var design : List.of(knv, yt, complex, repeated)) {
            assertTrue(design.iterations() > 0 && design.iterations() <= 30);
            assertTrue(Math.exp(design.logAbsDeterminant()) > .64, () -> "Eigenvector volume " + Math.exp(design.logAbsDeterminant()));
        }
        var firstSweep = Lti.placePoles(a, b, realPoles, KNV0, 0, 1);
        assertEquals(1, firstSweep.iterations());
        assertTrue(knv.logAbsDeterminant() > firstSweep.logAbsDeterminant());
        assertThrows(IllegalArgumentException.class, () -> Lti.placePoles(a, b, complexPoles, KNV0));
        assertThrows(IllegalArgumentException.class, () -> Lti.placePoles(new double[][]{{1, 0}, {0, 2}},
                new double[][]{{1}, {0}}, List.of(root(-1, 0), root(-2, 0)), YT));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var matrix = matrix(a);
            var input = matrix(b);
            for (var design : List.of(knv, yt, complex, repeated)) assertPlacement(matrix, input, design, execution);
            double[][] fullInput = {{1, 0, 1}, {0, 2, 0}};
            var full = Lti.placePoles(new double[][]{{1, 2}, {3, 4}}, fullInput, List.of(root(-1, 2), root(-1, -2)), YT);
            assertEquals(0, full.iterations());
            assertEquals(0, full.logAbsDeterminant(), 1e-12);
            assertPlacement(values(1, 2, 3, 4).reshape(2, 2), matrix(fullInput), full, execution);
        }
    }

    private static void assertPlacement(Tensor a, Tensor b, Lti.PolePlacement design, Execution execution) {
        int n = design.poles().size();
        var target = new double[n][n];
        for (int i = 0; i < n; i++) {
            var pole = design.poles().get(i);
            target[i][i] = pole.real();
            if (pole.imaginary() != 0) target[i][i + (pole.imaginary() > 0 ? 1 : -1)] = pole.imaginary();
        }
        var closed = a.sub(b.matmul(design.gain()));
        var residual = closed.matmul(design.basis()).sub(design.basis().matmul(matrix(target))).abs().max();
        assertEquals(0, execution.compute(residual, Map.of()).toDoubleArray()[0], 1e-10);
    }

    private static Zpk.Root root(double real, double imaginary) { return new Zpk.Root(real, imaginary); }
    private static Tensor matrix(double[][] rows) {
        return values(Arrays.stream(rows).flatMapToDouble(Arrays::stream).toArray()).reshape(rows.length, rows[0].length);
    }
    private static Tensor values(double... samples) { return Zpk.tensor(samples); }
}
