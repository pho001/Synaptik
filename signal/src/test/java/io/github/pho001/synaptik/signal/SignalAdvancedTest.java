package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SignalAdvancedTest {
    @Test void placesComplexPolesWithTwoInputsOnAControllablePairWithNoCyclicOpenLoopInput() {
        var a = values(1, 0, 0, 0, 1, 0, 0, 0, 2).reshape(3, 3);
        var b = values(1, 0, 0, 1, 1, 1).reshape(3, 2);
        var poles = List.of(new Zpk.Root(-.75, .8), new Zpk.Root(-.75, -.8), new Zpk.Root(-2, 0));
        var k = Lti.placePoles(a, b, poles);
        assertEquals(Shape.of(2, 3), k.descriptor().shape());
        var closed = a.sub(b.matmul(k));
        var c = values(1, 0, 0).reshape(1, 3);
        var denominator = new Lti.Continuous(closed, b, c, values(0, 0).reshape(1, 2)).toTransferFunction().denominator();
        var rankDeficient = Lti.placePoles(a, values(1, 1, 0, 0, 1, 1).reshape(3, 2), poles);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(denominator, rankDeficient, k, closed), Map.of());
                assertArrayEquals(new double[]{1, 3.5, 4.2025, 2.405}, result.get(0).toDoubleArray(), 1e-10,
                        () -> provider + " K=" + Arrays.toString(result.get(2).toDoubleArray()) + " A-BK=" + Arrays.toString(result.get(3).toDoubleArray()));
                assertTrue(Arrays.stream(result.get(1).toDoubleArray()).anyMatch(Double::isNaN));
            }
        }
    }

    @Test void overlapAddsAcrossTilesPartialAxesAndBroadcastBatches() {
        var x = values(1, 2, 3, 4, 5, 6).reshape(2, 3);
        var y = values(1, 2, 3, -1).reshape(2, 2);
        var full = Convolution.overlapAddNd(x, y, Convolution.Mode.FULL, new int[]{1, 0}, new long[]{2, 1});
        var same = Convolution.overlapAddNd(x.expandDims(0), y.expandDims(0), Convolution.Mode.SAME,
                new int[]{-1, -2}, new long[]{2, 1});
        var valid = Convolution.overlapAddNd(y, x, Convolution.Mode.VALID, new int[]{0, 1}, new long[]{1, 1});
        var batch = Convolution.overlapAddNd(values(1, 2, 3, 4, 5).reshape(1, 5),
                values(1, 0, 0, 2, 1, 1).reshape(3, 2), Convolution.Mode.SAME, new int[]{1}, new long[]{2});
        var longX = values(1, 2, 1, 2).reshape(2, 2).pad(new long[]{10, 0}, new long[]{0, 0}, 0);
        var longY = values(1, 0, 2, 0).reshape(2, 2).pad(new long[]{0, 0}, new long[]{0, 12}, 0);
        var mixed = Convolution.overlapAddNd(longX, longY, Convolution.Mode.FULL);
        var reference = Convolution.fftConvolve(longX, longY, Convolution.Mode.FULL);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(full, same, valid, batch, mixed, reference), Map.of());
                assertArrayEquals(new double[]{1, 4, 7, 6, 7, 18, 23, 9, 12, 11, 13, -6}, out.get(0).toDoubleArray(), 1e-12);
                assertArrayEquals(new double[]{1, 4, 7, 7, 18, 23}, out.get(1).toDoubleArray(), 1e-12);
                assertArrayEquals(new double[]{18, 23}, out.get(2).toDoubleArray(), 1e-12);
                assertArrayEquals(new double[]{0, 2, 4, 6, 8}, out.get(3).toDoubleArray(), 1e-12);
                assertArrayEquals(out.get(5).toDoubleArray(), out.get(4).toDoubleArray(), 1e-12);
            }
        }
    }

    @Test void remlSelectsTheReferencePenaltyAndInterpolatesWithZeroWeights() {
        var positions = Tensor.iota(Shape.of(32), 0, DataType.INT64).cast(DataType.FLOAT64);
        var samples = values(IntStream.range(0, 32).mapToDouble(i -> Math.sin(.31 * i) + .17 * Math.sin(2. * i)).toArray());
        var fit = Splines.whittakerHendersonAuto(samples, 2);
        double[] weights = new double[32];
        Arrays.fill(weights, 1);
        Arrays.fill(weights, 10, 13, 0);
        weights[20] = .4;
        var missing = Tensor.where(positions.greaterOrEqual(real(10)).logicalAnd(positions.lessThan(real(13))),
                real(Double.NaN), samples);
        var weighted = Splines.whittakerHendersonAuto(missing, 2, weights);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var out = Execution.on(runtime).compute(List.of(fit.penalty(), fit.signal().sliceAxis(0, 7, 15),
                        weighted.penalty(), weighted.signal().sliceAxis(0, 10, 13)), Map.of());
                assertEquals(1.18063316848, out.get(0).toDoubleArray()[0], 5e-5);
                assertArrayEquals(new double[]{.833026613743, .603285554258, .328648221813, .056016525799,
                        -.262506406513, -.555589195577, -.755453184276, -.9171776674}, out.get(1).toDoubleArray(), 1e-6);
                assertEquals(1.012878541448, out.get(2).toDoubleArray()[0], 5e-5);
                assertArrayEquals(new double[]{.00611754, -.25343774, -.49135631}, out.get(3).toDoubleArray(), 1e-6);
            }
        }
    }

    private static Tensor values(double... samples) { return Zpk.tensor(samples); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
