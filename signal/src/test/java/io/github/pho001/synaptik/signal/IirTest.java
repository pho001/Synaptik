package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class IirTest {
    @Test void butterworthFiltersMatchScipyAndJoinChunksWithoutResettingDelays() {
        var type = DataType.FLOAT64;
        var shape = Shape.of(9);
        var input = Tensor.input(type, shape);
        var low = Iir.butterworthLowPass(3, 2, 16);
        var high = Iir.butterworthHighPass(4, 2, 16);
        var initial = Tensor.full(Shape.of(2, 2), ScalarValue.zero(type));
        var first = Iir.sosFilter(input.sliceAxis(0, 0, 3), low, initial);
        var second = Iir.sosFilter(input.sliceAxis(0, 3, 9), low, first.finalDelays());
        var whole = Tensor.concat(0, first.signal(), second.signal());
        var bindings = Map.of(input, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4, 8, 3));
        var results = List.of(whole, Iir.sosFilter(input, low), Iir.sosFilter(input, high),
                Iir.sosFilterZeroPhase(input, low, 3), Iir.sosFilterZeroPhase(input, high, 3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(results, bindings);
            assertArrayEquals(actual.get(0).toDoubleArray(), actual.get(1).toDoubleArray(), 1e-12);
            // SciPy butter(..., output="sos") with fs=16 and sosfilt / sosfiltfilt(padlen=3).
            assertArrayEquals(new double[]{.0633786876994, .3142967542273, .7811422322175, 1.5315973182054,
                    2.7265095187151, 3.9741519253325, 4.4431848783157, 4.1963970034095, 4.0997991678296},
                    actual.get(1).toDoubleArray(), 1e-11);
            assertArrayEquals(new double[]{.6936436156939, -1.0623652875642, .5197818357194, .9420430808017,
                    -2.3288378826565, -1.8999003739255, 4.0440241657376, 2.1744866823926, -3.8355971874087},
                    actual.get(2).toDoubleArray(), 1e-11);
            assertArrayEquals(new double[]{2.2009639046146, 3.0586199595063, 3.6988547333278, 4.0894024529890,
                    4.2161476651965, 4.1325718808761, 3.8968643456699, 3.5282949060762, 3.0941244534643},
                    actual.get(3).toDoubleArray(), 1e-11);
            assertArrayEquals(new double[]{-.0987942194455, -1.8752498879858, -.4930872684413, 2.9672620250361,
                    .5006253947629, -4.7608002058697, -.5596134025569, 4.3335997646041, .8238354240202},
                    actual.get(4).toDoubleArray(), 1e-11);
        }
        assertThrows(IllegalArgumentException.class, () -> Iir.butterworthLowPass(0, 2, 16));
        assertThrows(IllegalArgumentException.class, () -> Iir.butterworthHighPass(2, 8, 16));
        assertThrows(IllegalArgumentException.class, () -> Iir.sosFilterZeroPhase(input, low, 9));
    }

    @Test void bandDesignsMatchScipyCausalFilteringForOddAndEvenPrototypes() {
        var shape = Shape.of(9);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var pass = Iir.butterworthBandPass(3, 2, 5, 16);
        var stop = Iir.butterworthBandStop(4, 2, 5, 16);
        assertEquals(Shape.of(3, 6), pass.descriptor().shape());
        assertEquals(Shape.of(4, 6), stop.descriptor().shape());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(Iir.sosFilter(input, pass), Iir.sosFilter(input, stop)),
                    Map.of(input, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4, 8, 3)));
            // SciPy butter(order, [2, 5], fs=16, output="sos") and sosfilt.
            assertArrayEquals(new double[]{.1691330515656, .2322886739962, -.2187893225818, .0162488836064,
                    .440211258228, -1.3892649737185, -1.8279131783687, 2.3488777398375, 3.0661629923183},
                    actual.get(0).toDoubleArray(), 1e-11);
            assertArrayEquals(new double[]{.3810088216645, -.0796212450333, 1.5716096009889, 1.3745251442218,
                    2.3359479713253, 4.0135041905608, 4.3550723754013, 3.8876690893956, 5.2103913190897},
                    actual.get(1).toDoubleArray(), 1e-11);
        }
        assertThrows(IllegalArgumentException.class, () -> Iir.butterworthBandStop(0, 2, 5, 16));
        assertThrows(IllegalArgumentException.class, () -> Iir.butterworthBandPass(3, 5, 2, 16));
        assertThrows(IllegalArgumentException.class, () -> Iir.butterworthBandStop(3, 2, 8, 16));
    }
}
