package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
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

class SosConversionTest {
    @Test void orderThirteenButterworthRoundTripMatchesScipyAndFiltersOnBothBackends() {
        double samplePeriod = 1.0 / 1024;
        var original = Iir.butterworthLowPass(13, 96, 1024);
        var impulse = Tensor.iota(Shape.of(256), 0, DataType.INT64)
                .equalTo(SignalShapes.integer(0)).cast(DataType.FLOAT64);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var zpk = Zpk.Discrete.fromSos(execution.compute(original, Map.of()).toDoubleArray(), samplePeriod);
                assertEquals(13, zpk.zeros().size());
                assertEquals(13, zpk.poles().size());
                assertEquals(samplePeriod, zpk.samplePeriod());
                assertEquals(1.525005467521617e-8, zpk.gain(), 1e-21);
                assertEquals(.9351325769716277, zpk.poles().stream()
                        .mapToDouble(p -> Math.hypot(p.real(), p.imaginary())).max().orElseThrow(), 1e-14);
                for (var zero : zpk.zeros()) assertEquals(new Zpk.Root(-1, 0), zero);

                var rebuilt = zpk.toSos();
                assertEquals(Shape.of(7, 6), rebuilt.descriptor().shape());
                var before = Iir.sosFilter(impulse, original);
                var after = Iir.sosFilter(impulse, rebuilt);
                var result = execution.compute(List.of(before, after, before.sliceAxis(0, 0, 6)), Map.of());
                assertArrayEquals(result.get(0).toDoubleArray(), result.get(1).toDoubleArray(), 1e-13, provider);
                assertArrayEquals(new double[]{1.5250054675216170e-8, 3.2201574589331381e-7, 3.3296125440792713e-6,
                        2.2516286234418965e-5, 1.1223022702872213e-4, 4.4058886024640330e-4},
                        result.get(2).toDoubleArray(), 1e-15, provider);
            }
        }
    }

    @Test void digitalDelayAndAnalogFirstOrderRowsKeepTheirDistinctPowerConventions() {
        var digital = Zpk.Discrete.fromSos(new double[]{0, 0, 2, 2, 0, 0, 4, -2, 0, 2, 1, 0}, .1);
        var zero = new Zpk.Root(0, 0);
        assertEquals(2, digital.gain());
        assertEquals(List.of(new Zpk.Root(.5, 0)), digital.zeros());
        assertEquals(List.of(zero, zero, new Zpk.Root(-.5, 0)), digital.poles());
        var analog = Zpk.Continuous.fromSos(new double[]{0, 0, 5, 0, 1, 3, 0, 1, 0, 1, 2, 5});
        assertEquals(5, analog.gain());
        assertEquals(List.of(zero), analog.zeros());
        assertEquals(3, analog.poles().size());
        var differentiator = Zpk.Continuous.fromSos(new double[]{1, 0, 0, 0, 0, 1});
        assertEquals(List.of(zero, zero), differentiator.zeros());
        assertEquals(List.of(), differentiator.poles());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var result = execution.compute(List.of(digital.toSos(), analog.toSos(), differentiator.toSos()), Map.of());
            assertArrayEquals(new double[]{0, 0, 2, 1, 0, 0, 1, -.5, 0, 1, .5, 0}, result.get(0).toDoubleArray());
            assertArrayEquals(new double[]{0, 5, 0, 0, 1, 3, 0, 0, 1, 1, 2, 5}, result.get(1).toDoubleArray(), 1e-14);
            assertArrayEquals(new double[]{1, 0, 0, 0, 0, 1}, result.get(2).toDoubleArray());
        }
    }

    @Test void checksSosRowsAndPreservesRepresentableOverallGain() {
        var scaled = Zpk.Discrete.fromSos(new double[]{1e200, 0, 0, 1e-200, 0, 0,
                1e-200, 0, 0, 1e200, 0, 0}, .01);
        assertEquals(1, scaled.gain());
        assertEquals(List.of(), scaled.poles());
        var zero = Zpk.Discrete.fromSos(new double[]{0, 0, 0, 1, -.5, 0}, .1);
        assertEquals(0, zero.gain());
        assertEquals(List.of(), zero.zeros());
        assertEquals(List.of(new Zpk.Root(.5, 0)), zero.poles());
        assertThrows(IllegalArgumentException.class, () -> Zpk.Discrete.fromSos(new double[]{1}, .1));
        assertThrows(IllegalArgumentException.class, () -> Zpk.Discrete.fromSos(new double[]{1, 0, 0, 0, 1, 1}, .1));
        assertThrows(IllegalArgumentException.class, () -> Zpk.Continuous.fromSos(new double[]{1, 0, 0, 0, 0, 0}));
        assertThrows(IllegalArgumentException.class, () ->
                new Zpk.Discrete(List.of(new Zpk.Root(1, 0)), List.of(), 1, .1).toSos());
    }
}
